// Real gfx1151 HIP backend for libcrucible_inkling2.so (crucible_plugin_v1 family "inkling2").
// Links independently of engine/engine.hip (zero changes to Flash-Next or Qwen4 binaries).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../model/inkling2/gpu_arena.h"
#include "../model/inkling2/gpu_mtp_state.h"
#include "../model/inkling2/gpu_state.h"
#include "../model/inkling2/mtp_cpu_forward.h"
#include "inkling2_backend.h"

namespace crucible::inkling2 {
std::vector<float> RunInkling2ForwardTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode = ForwardLogitsMode::kAllRows,
    const std::function<void(int, const std::vector<float>&)>& on_app = nullptr,
    uint64_t on_app_mask = ~0ULL);

void RunInkling2MtpWarmTu(
    const Inkling2MtpDeviceWeights& dw, const float* h_target_taps, int n_tokens,
    Inkling2MtpDeviceState& st, Inkling2MtpDeviceWorkspace& ws,
    Inkling2DeviceWorkspace* exl3_ws, hipStream_t stream);

MtpProposal RunInkling2MtpProposeTu(
    const Inkling2MtpDeviceWeights& dw, const Inkling2MtpDeviceState& st, int anchor_token_id,
    const float* d_anchor_embed, const Inkling2LinearRef& unembed_ref, float final_logit_softcap,
    Inkling2MtpDeviceWorkspace& ws, Inkling2DeviceWorkspace* exl3_ws,
    bool capture_step_logits, hipStream_t stream);
}  // namespace crucible::inkling2

#include <algorithm>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace crucible::ffi {
namespace {

struct Inkling2GpuRequest {
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  crucible::sampling::Options sampling_opts;
  crucible::sampling::PenaltyHistory penalties;
  crucible::inkling2::Inkling2DeviceState state;
  std::optional<crucible::inkling2::Inkling2MtpDeviceState> mtp_state;
  int generated = 0;
  int last_token = 0;
  bool prefilled = false;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  Inkling2GpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g,
                     int ctx, const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(inkling2::SamplingOptionsFromRequest(req)),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts, g.unpadded_vocab)),
        state(g, ctx) {
    if (mtp_dw && req.spec > 0 && ctx <= mtp_dw->geom.max_context) {
      mtp_state.emplace(mtp_dw->geom, ctx);
    }
  }
};

class Inkling2GpuSession final : public SessionBackend {
 public:
  Inkling2GpuSession(const crucible::inkling2::Inkling2DeviceWeights& dw, int slots, int context, int prefill_rows,
                     std::vector<float>* last_logits,
                     const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw = nullptr)
      : dw_(dw),
        mtp_dw_(mtp_dw),
        ws_(dw.geom, std::max(std::max(1, prefill_rows), crucible::inkling2::kInkling2MaxSpecDrafts + 1),
            crucible::inkling2::kInkling2MaxSpecDrafts + 1),
        info_{slots, context, prefill_rows},
        last_logits_(last_logits) {
    if (mtp_dw_) {
      mtp_ws_ = std::make_unique<crucible::inkling2::Inkling2MtpDeviceWorkspace>(
          mtp_dw_->geom, std::max(std::max(1, prefill_rows), crucible::inkling2::kInkling2MaxSpecDrafts + 1));
      rollback_ = std::make_unique<crucible::inkling2::Inkling2DeviceRollbackBuffer>(
          dw_.geom, crucible::inkling2::kInkling2MaxSpecDrafts + 1);
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "inkling2 GPU session: all slots are busy");
    }
    const int slot_ctx = inkling2::ResolveSlotContext(request, info_.context);
    inkling2::ValidateOpenRequest(request, dw_.geom.unpadded_vocab, slot_ctx);
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: duplicate request id");
    }
    const uint64_t gen = next_generation_++;
    requests_.try_emplace(id, id, gen, request, dw_.geom, slot_ctx, mtp_dw_);
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = 0;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int /*every*/,
                 const PartCallback& /*part*/) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 GPU session: interleaved prefill decoders are not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: unknown request");
    Inkling2GpuRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: request already prefilled");
    }
    const double t0 = inkling2::SteadyNowSeconds();
    const int vocab = dw_.geom.unpadded_vocab;
    const int chunk = std::max(1, info_.pass_rows);
    std::vector<float> logits;
    bool mutated = false;
    try {
      for (size_t off = 0; off < r.req.ids.size(); off += size_t(chunk)) {
        const size_t n = std::min(size_t(chunk), r.req.ids.size() - off);
        const bool is_last = (off + n == r.req.ids.size());
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        mutated = true;
        const auto mode = is_last ? crucible::inkling2::ForwardLogitsMode::kLastRowOnly
                                  : crucible::inkling2::ForwardLogitsMode::kSkipLogits;
        std::optional<crucible::inkling2::Inkling2TapCollector> taps;
        std::function<void(int, const std::vector<float>&)> on_app_cb;
        uint64_t app_mask = ~0ULL;
        if (mtp_dw_ && mtp_ws_ && r.mtp_state) {
          taps.emplace(mtp_dw_->geom, int(n));
          app_mask = taps->AppMask();
          on_app_cb = [&](int app_idx, const std::vector<float>& h) { taps->RecordApp(app_idx, h, 0, int(n)); };
        }
        logits = crucible::inkling2::RunInkling2ForwardTu(
            dw_, slice, r.state, ws_, /*bf16_act_rounding=*/true, nullptr, mode, on_app_cb, app_mask);
        if (mtp_dw_ && mtp_ws_ && r.mtp_state && taps) {
          crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, taps->Data(), int(n), *r.mtp_state, *mtp_ws_, &ws_,
                                                   nullptr);
        }
      }
      r.prefill_seconds = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("inkling2 GPU prefill: unexpected last-row logits size");
      }
      const float* last_row = logits.data();
      last_logits_->assign(last_row, last_row + vocab);
      r.prefilled = true;
      return EmitSampled(r, last_row, vocab);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    ValidateStepIds(ids);
    Events out;
    const int vocab = dw_.geom.unpadded_vocab;
    std::vector<float> step_logits;
    step_logits.reserve(ids.size() * size_t(vocab));
    bool mutated = false;
    try {
      for (uint64_t id : ids) {
        auto it = requests_.find(id);
        Inkling2GpuRequest& r = it->second;
        const double t0 = inkling2::SteadyNowSeconds();
        mutated = true;
        std::optional<crucible::inkling2::Inkling2TapCollector> taps;
        std::function<void(int, const std::vector<float>&)> on_app_cb;
        uint64_t app_mask = ~0ULL;
        if (mtp_dw_ && mtp_ws_ && r.mtp_state) {
          taps.emplace(mtp_dw_->geom, 1);
          app_mask = taps->AppMask();
          on_app_cb = [&](int app_idx, const std::vector<float>& h) { taps->RecordApp(app_idx, h, 0, 1); };
        }
        const auto logits = crucible::inkling2::RunInkling2ForwardTu(
            dw_, std::vector<int>{r.last_token}, r.state, ws_, true, nullptr,
            crucible::inkling2::ForwardLogitsMode::kAllRows, on_app_cb, app_mask);
        if (mtp_dw_ && mtp_ws_ && r.mtp_state && taps) {
          crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, taps->Data(), 1, *r.mtp_state, *mtp_ws_, &ws_, nullptr);
        }
        r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        Events step_events = EmitSampled(r, logits.data(), vocab);
        out.insert(out.end(), step_events.begin(), step_events.end());
      }
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
    *last_logits_ = std::move(step_logits);
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    ValidateStepIds(ids);
    if (!mtp_dw_) return Step(ids);
    bool any_spec = false;
    for (uint64_t id : ids) {
      const auto& r = requests_.at(id);
      if (r.mtp_state && r.req.spec > 0) {
        any_spec = true;
        break;
      }
    }
    if (!any_spec) return Step(ids);
    Events out;
    std::vector<float> agg_logits;
    agg_logits.reserve(ids.size() * size_t(dw_.geom.unpadded_vocab));
    for (uint64_t id : ids) {
      auto it = requests_.find(id);
      if (it == requests_.end()) continue;
      Events sub = (it->second.mtp_state && it->second.req.spec > 0) ? SpecStep(id) : Step({id});
      agg_logits.insert(agg_logits.end(), last_logits_->begin(), last_logits_->end());
      out.insert(out.end(), sub.begin(), sub.end());
    }
    *last_logits_ = std::move(agg_logits);
    return out;
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: unknown request");
    Inkling2GpuRequest& r = it->second;
    if (!r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: request not prefilled");
    }
    if (!mtp_dw_ || !mtp_ws_ || !rollback_ || !r.mtp_state || r.req.spec <= 0 || !dw_.dense_embed) {
      return Step({id});
    }
    if (r.req.spec > crucible::inkling2::kInkling2MaxSpecDrafts) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: spec depth out of range");
    }
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.state.max_ctx - r.state.pos;
    if (remaining <= 1 || room_ctx <= 1 || mtp_dw_->geom.block_size > r.mtp_state->max_ctx - r.mtp_state->pos) {
      return Step({id});
    }

    const int max_drafts = std::min({r.req.spec, crucible::inkling2::kInkling2MaxSpecDrafts, remaining - 1,
                                     room_ctx - 1, mtp_dw_->geom.block_size - 1});
    if (max_drafts <= 0) return Step({id});

    auto is_stop = [&](int tok) -> bool {
      const bool hit_eos = r.req.default_stop && tok == dw_.geom.eos;
      const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
      return hit_eos || hit_id;
    };

    const double t0 = inkling2::SteadyNowSeconds();
    bool mutated = false;
    try {
      const float* d_anchor = dw_.dense_embed + size_t(r.last_token) * size_t(dw_.geom.hidden);
      const crucible::inkling2::MtpProposal prop = crucible::inkling2::RunInkling2MtpProposeTu(
          *mtp_dw_, *r.mtp_state, r.last_token, d_anchor, dw_.unembed, dw_.geom.final_logit_softcap,
          *mtp_ws_, &ws_, /*capture_step_logits=*/false, nullptr);
      const std::vector<int> drafts =
          crucible::inkling2::TrimSpecDrafts(prop.draft_tokens, max_drafts, dw_.geom.unpadded_vocab, is_stop);
      if (drafts.empty()) return Step({id});

      std::vector<int> verify_tokens;
      verify_tokens.reserve(1 + drafts.size());
      verify_tokens.push_back(r.last_token);
      verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());
      const int rows = int(verify_tokens.size());

      rollback_->Capture(r.state, rows, nullptr);
      crucible::inkling2::Inkling2TapCollector taps(mtp_dw_->geom, rows);
      auto on_app_cb = [&](int app_idx, const std::vector<float>& h) { taps.RecordApp(app_idx, h, 0, rows); };

      mutated = true;
      const std::vector<float> verify_logits = crucible::inkling2::RunInkling2ForwardTu(
          dw_, verify_tokens, r.state, ws_, /*bf16_act_rounding=*/true, nullptr,
          crucible::inkling2::ForwardLogitsMode::kAllRows, on_app_cb, taps.AppMask());

      const int vocab = dw_.geom.unpadded_vocab;
      const uint64_t base_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
      auto draw_row = [&](size_t row, const float* row_logits, int v) -> int {
        return inkling2::SampleInkling2Token(row_logits, v, r.sampling_opts, r.penalties, base_pos + uint64_t(row));
      };
      auto add_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Add(tok);
      };
      auto rem_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Remove(tok);
      };
      const crucible::inkling2::SpecVerifyResult res = crucible::inkling2::VerifyDraftRows(
          drafts, verify_logits.data(), vocab, remaining, draw_row, add_prov, rem_prov, is_stop);

      if (!res.done) {
        if (res.committed_rows < rows) {
          rollback_->RestorePreVerify(r.state, nullptr);
          std::vector<int> accepted_prefix(verify_tokens.begin(), verify_tokens.begin() + res.committed_rows);
          (void)crucible::inkling2::RunInkling2ForwardTu(
              dw_, accepted_prefix, r.state, ws_, /*bf16_act_rounding=*/true, nullptr,
              crucible::inkling2::ForwardLogitsMode::kSkipLogits, nullptr, ~0ULL);
        }

        if (res.committed_rows <= r.mtp_state->max_ctx - r.mtp_state->pos) {
          crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, taps.Data(), res.committed_rows, *r.mtp_state, *mtp_ws_,
                                                   &ws_, nullptr);
        }
      }
      r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      const float* tail_row = verify_logits.data() + size_t(res.committed_rows - 1) * size_t(vocab);
      last_logits_->assign(tail_row, tail_row + vocab);

      if (res.proposed > 0) {
        r.has_draft = true;
        r.draft_proposed += res.proposed;
        r.draft_accepted += res.accepted_drafts;
        r.draft_steps += 1;
      }

      Events out;
      out.reserve(res.verified_tokens.size() + (res.done ? 1 : 0));
      for (int tok : res.verified_tokens) {
        if (r.penalties.Active()) r.penalties.Add(tok);
        r.last_token = tok;
        ++r.generated;
        Event tok_ev;
        tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
        tok_ev.request_id = r.id;
        tok_ev.slot_generation = r.slot_generation;
        tok_ev.token = tok;
        tok_ev.prompt_tokens = r.req.ids.size();
        tok_ev.completion_tokens = uint64_t(r.generated);
        tok_ev.slot_context = r.state.max_ctx;
        out.push_back(tok_ev);
      }
      if (res.done) {
        Event done;
        done.kind = CRUCIBLE_EVENT_DONE;
        done.request_id = r.id;
        done.slot_generation = r.slot_generation;
        done.stopped = res.stopped;
        done.prompt_tokens = r.req.ids.size();
        done.completion_tokens = uint64_t(r.generated);
        done.slot_context = r.state.max_ctx;
        done.prefill_seconds = r.prefill_seconds;
        done.decode_seconds = r.decode_seconds;
        done.has_draft = r.has_draft;
        done.draft_proposed = r.draft_proposed;
        done.draft_accepted = r.draft_accepted;
        done.draft_steps = r.draft_steps;
        out.push_back(done);
        requests_.erase(r.id);
      }
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  void ValidateStepIds(const std::vector<uint64_t>& ids) const {
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: empty step request_ids");
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: duplicate request id in step");
      }
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: unknown request");
      if (!it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: request not prefilled");
      }
    }
  }

  Events EmitSampled(Inkling2GpuRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = inkling2::SampleInkling2Token(row_logits, vocab, r.sampling_opts, r.penalties, draw_pos);
    if (r.penalties.Active()) r.penalties.Add(tok);
    r.last_token = tok;
    ++r.generated;
    const bool hit_eos = r.req.default_stop && tok == dw_.geom.eos;
    const bool hit_stop = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_eos || hit_stop;

    Event tok_ev;
    tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
    tok_ev.request_id = r.id;
    tok_ev.slot_generation = r.slot_generation;
    tok_ev.token = tok;
    tok_ev.prompt_tokens = r.req.ids.size();
    tok_ev.completion_tokens = uint64_t(r.generated);
    tok_ev.slot_context = r.state.max_ctx;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.has_draft = r.has_draft;
      done.draft_proposed = r.draft_proposed;
      done.draft_accepted = r.draft_accepted;
      done.draft_steps = r.draft_steps;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  const crucible::inkling2::Inkling2DeviceWeights& dw_;
  const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw_ = nullptr;
  crucible::inkling2::Inkling2DeviceWorkspace ws_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWorkspace> mtp_ws_;
  std::unique_ptr<crucible::inkling2::Inkling2DeviceRollbackBuffer> rollback_;
  SessionInfo info_;
  std::vector<float>* last_logits_ = nullptr;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  std::map<uint64_t, Inkling2GpuRequest> requests_;
};

class Inkling2GpuEngine final : public EngineBackend {
 public:
  explicit Inkling2GpuEngine(const LoadConfig& config) {
    geom_ = inkling2::ResolveInkling2Geometry(config.checkpoint);
    if (config.context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 plugin: requested context must be positive, got " + std::to_string(config.context));
    }
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 plugin: requested context " + std::to_string(ctx) + " exceeds maximum " +
                        std::to_string(geom_.max_context));
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      summary_ = crucible::inkling2::ValidatePack(ck, geom_);
      if (summary_.format == crucible::inkling2::PackFormat::kDenseBf16) {
        const auto host_w = crucible::inkling2::LoadDenseWeights(ck, geom_);
        device_weights_ = std::make_unique<crucible::inkling2::Inkling2DeviceWeights>(
            crucible::inkling2::UploadInkling2DenseWeights(host_w));
        if (auto mtp_host = inkling2::TryLoadInkling2DenseMtp(config.checkpoint, geom_)) {
          mtp_device_weights_ = std::make_unique<crucible::inkling2::Inkling2MtpDeviceWeights>(
              crucible::inkling2::UploadInkling2MtpDenseWeights(*mtp_host));
        }
      }
    } catch (const Failure&) {
      throw;
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_ENGINE, e.what());
    }
    info_.vocab = geom_.unpadded_vocab;
    info_.context = ctx;
    info_.prefill_rows = config.prefill_rows >= 0 ? config.prefill_rows : 256;
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (!device_weights_) {
      throw Failure(CRUCIBLE_E_CONFIG,
                    "inkling2 GPU plugin: EXL3 checkpoint upload lands in Phase 4 (dense checkpoints are active)");
    }
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<Inkling2GpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                &last_logits_, mtp_device_weights_.get());
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  crucible::inkling2::Inkling2Geometry geom_;
  crucible::inkling2::PackSummary summary_;
  std::unique_ptr<crucible::inkling2::Inkling2DeviceWeights> device_weights_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWeights> mtp_device_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  return std::make_unique<Inkling2GpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  return std::make_unique<inkling2::Inkling2HostServe>(
      config, std::move(sink), [](const LoadConfig& lc) { return LoadEngineBackend(lc); });
}

}  // namespace crucible::ffi
