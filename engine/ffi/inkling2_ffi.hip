// Real gfx1151 HIP backend for libcrucible_inkling2.so (crucible_plugin_v1 family "inkling2").
// Links independently of engine/engine.hip (zero changes to Flash-Next or Qwen4 binaries).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../gfx1151/runtime_memory_policy.h"
#include "../model/inkling2/dflash_device_state.h"
#include "../model/inkling2/gpu_checkpoint.h"
#include "../model/inkling2/gpu_mtp_state.h"
#include "../model/inkling2/gpu_state.h"
#include "../model/inkling2/mtp_cpu_forward.h"
#include "../layers/numerics.h"
#include "inkling2_backend.h"

namespace crucible::inkling2 {
class Inkling2ForwardGraphs;
std::shared_ptr<Inkling2ForwardGraphs> CreateInkling2Graphs(const Inkling2DeviceWeights& dw);
std::vector<float> RunInkling2ForwardGraphTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify = nullptr,
    DFlashTapBuffer capture = {});
void CommitInkling2PrefixTu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, int keep, hipStream_t stream);
// One AR token for each of 1..8 distinct slots (gpu_slot_batch.h). Returns [B, unpadded_vocab].
std::vector<float> RunInkling2SlotBatchTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream, DFlashTapBuffer capture = {});

void RunInkling2MtpWarmTu(
    const Inkling2MtpDeviceWeights& dw, int n_tokens,
    Inkling2MtpDeviceState& st, Inkling2MtpDeviceWorkspace& ws,
    Inkling2DeviceWorkspace* exl3_ws, hipStream_t stream);

MtpProposal RunInkling2MtpProposeTu(
    const Inkling2MtpDeviceWeights& dw, const Inkling2MtpDeviceState& st, int anchor_token_id,
    const Inkling2DeviceWeights& target,
    Inkling2MtpDeviceWorkspace& ws, Inkling2DeviceWorkspace* exl3_ws,
    bool capture_step_logits, hipStream_t stream, int max_drafts);
}  // namespace crucible::inkling2

#include <algorithm>
#include <cmath>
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

struct ForwardStream {
  hipStream_t handle = nullptr;
  ForwardStream() { HIP_OK(hipStreamCreate(&handle)); }
  ForwardStream(const ForwardStream&) = delete;
  ForwardStream& operator=(const ForwardStream&) = delete;
  ~ForwardStream() { HIP_OK_CLEANUP(hipStreamDestroy(handle)); }
};

struct Inkling2GpuRequest {
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  crucible::sampling::Options sampling_opts;
  crucible::sampling::PenaltyHistory penalties;
  crucible::inkling2::Inkling2DeviceState state;
  std::optional<crucible::inkling2::Inkling2MtpDeviceState> mtp_state;
  std::optional<crucible::inkling2::Inkling2DFlashDeviceState> dflash_state;
  // Captured pointers remain valid until the request closes. Destroy graphs before state.
  std::shared_ptr<crucible::inkling2::Inkling2ForwardGraphs> graphs;
  bool HasDraft() const { return bool(mtp_state) || bool(dflash_state); }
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
                     int ctx, const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw,
                     const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(inkling2::SamplingOptionsFromRequest(req)),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts, g.unpadded_vocab)),
        state(g, ctx) {
    if (dflash && req.spec > 0 && ctx <= dflash->geom.max_context) {
      dflash_state.emplace(dflash->geom);
    } else if (mtp_dw && req.spec > 0 && ctx <= mtp_dw->geom.max_context) {
      mtp_state.emplace(mtp_dw->geom, ctx);
    }
  }
};

class Inkling2GpuSession final : public SessionBackend {
 public:
  Inkling2GpuSession(const crucible::inkling2::Inkling2DeviceWeights& dw, int slots, int context, int prefill_rows,
                     std::vector<float>* last_logits,
                     const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw,
                     const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash)
      : dw_(dw),
        dflash_(dflash),
        mtp_dw_(mtp_dw),
        ws_(dw.geom, std::max(std::max(1, prefill_rows), crucible::inkling2::kInkling2MaxSpecDrafts + 1),
            crucible::inkling2::kInkling2MaxSpecDrafts + 1),
        info_{slots, context, prefill_rows},
        last_logits_(last_logits) {
    if (mtp_dw_) {
      mtp_ws_ = std::make_unique<crucible::inkling2::Inkling2MtpDeviceWorkspace>(
          mtp_dw_->geom, std::max(std::max(1, prefill_rows), crucible::inkling2::kInkling2MaxSpecDrafts + 1));
    }
    if (dflash_) {
      const auto& g = dflash_->geom;
      draft_ws_ = std::make_unique<crucible::inkling2::Inkling2DFlashDeviceWorkspace>(g);
      draft_taps_ = crucible::inkling2::DeviceArena(crucible::inkling2::CheckedMul3(
          size_t(ws_.max_tokens), size_t(g.FeatureWidth()), sizeof(float)));
    }
    if (dflash_ || mtp_dw_) {
      staging_ = std::make_unique<crucible::inkling2::Inkling2VerifyStaging>(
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
    auto graphs = crucible::inkling2::CreateInkling2Graphs(dw_);
    auto it = requests_.try_emplace(id, id, gen, request, dw_.geom, slot_ctx, mtp_dw_, dflash_).first;
    it->second.graphs = std::move(graphs);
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
        logits = ForwardAndWarm(r, slice, mode);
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
    // Fold consecutive requests (including --dflash bursts) into one multi-slot AR step (B = 2..8).
    // Rows keep the order of ids, so logits and events are bit-exact with serial B = 1.
    // For slots carrying dflash_state with spec > 0, EnqueueSlotBatch captures target taps and
    // ScatterDFlashTapsSlotsTu stages them in per-slot deferred rings (~2 us/step), flushing lazily in a
    // single batched CommitDFlashContextTu if the slot returns to solo B <= 2 or reaches kPendingCap.
    const size_t max_group = size_t(std::min({kSlotBatchMax, ws_.max_tokens, ws_.max_logit_rows}));
    try {
      for (size_t i = 0; i < ids.size();) {
        std::vector<Inkling2GpuRequest*> group;
        std::vector<uint64_t> group_ids;
        while (i + group.size() < ids.size() && group.size() < max_group) {
          const uint64_t gid = ids[i + group.size()];
          Inkling2GpuRequest& next = requests_.find(gid)->second;
          group.push_back(&next);
          group_ids.push_back(gid);
        }
        if (group.size() < 2) {
          Inkling2GpuRequest& r = requests_.find(ids[i])->second;
          const double t0 = inkling2::SteadyNowSeconds();
          mutated = true;
          const auto logits = ForwardAndWarm(r, {r.last_token}, crucible::inkling2::ForwardLogitsMode::kAllRows);
          r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
          step_logits.insert(step_logits.end(), logits.begin(), logits.end());
          Events step_events = EmitSampled(r, logits.data(), vocab);
          out.insert(out.end(), step_events.begin(), step_events.end());
          ++i;
          continue;
        }
        bool any_mtp = false;
        bool any_dflash = false;
        for (Inkling2GpuRequest* r : group) {
          if (r->mtp_state) any_mtp = true;
          if (r->dflash_state && r->req.spec > 0) any_dflash = true;
        }
        if (any_mtp) {
          // Ensure any prior async RunInkling2MtpWarmTu on stream_ completes before freeing mtp_state.
          HIP_OK(hipStreamSynchronize(stream_.handle));
          for (Inkling2GpuRequest* r : group) r->mtp_state.reset();
        }
        std::vector<int> tokens;
        std::vector<crucible::inkling2::Inkling2DeviceState*> states;
        tokens.reserve(group.size());
        states.reserve(group.size());
        for (Inkling2GpuRequest* r : group) {
          tokens.push_back(r->last_token);
          states.push_back(&r->state);
        }
        crucible::inkling2::DFlashTapBuffer batch_cap{};
        if (any_dflash && dflash_) {
          batch_cap = {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
        }
        const double t0 = inkling2::SteadyNowSeconds();
        mutated = true;
        if (!slot_graphs_) slot_graphs_ = crucible::inkling2::CreateInkling2Graphs(dw_);
        const auto logits = crucible::inkling2::RunInkling2SlotBatchTu(*slot_graphs_, dw_, tokens, states, ws_,
                                                                        true, stream_.handle, batch_cap);
        const double dt = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        // EmitSampled may erase a finished request. Collect surviving dflash_states after EmitSampled so
        // async ScatterDFlashTapsSlotsTu / CommitDFlashContextTu never references a freed request's DFlash arena.
        for (size_t k = 0; k < group.size(); ++k) {
          group[k]->decode_seconds += dt;
          Events step_events = EmitSampled(*group[k], logits.data() + k * size_t(vocab), vocab);
          out.insert(out.end(), step_events.begin(), step_events.end());
        }
        if (batch_cap.geom) {
          std::vector<float*> dst_rows(group.size(), nullptr);
          std::vector<Inkling2GpuRequest*> to_flush;
          bool any_scatter = false;
          for (size_t k = 0; k < group_ids.size(); ++k) {
            auto live_it = requests_.find(group_ids[k]);
            if (live_it == requests_.end()) continue;
            auto& lr = live_it->second;
            if (lr.dflash_state && lr.req.spec > 0 && lr.state.pos <= dflash_->geom.max_context) {
              auto& ds = *lr.dflash_state;
              const int tok_pos = lr.state.pos - 1;
              // Guard against non-contiguous pending sequence (flush first if needed).
              if (ds.pending_count > 0 && ds.pending_pos0 + ds.pending_count != tok_pos) {
                FlushPendingDraft(lr);
              }
              dst_rows[k] = ds.EnsurePendingRow(tok_pos);
              any_scatter = true;
              if (ds.pending_count >= crucible::inkling2::Inkling2DFlashDeviceState::kPendingCap) {
                to_flush.push_back(&lr);
              }
            }
          }
          if (any_scatter) {
            crucible::inkling2::ScatterDFlashTapsSlotsTu(batch_cap.rows, dst_rows, dflash_->geom.FeatureWidth(),
                                                         stream_.handle);
          }
          for (Inkling2GpuRequest* lr : to_flush) FlushPendingDraft(*lr);
        }
        i += group.size();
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
    if (!mtp_dw_ && !dflash_) return Step(ids);
    if (ids.size() == 1) {
      return requests_.at(ids[0]).HasDraft() ? SpecStep(ids[0]) : Step(ids);
    }
    // Crossover: at B == 2 with --dflash, serial DFlash (~81-140 tok/s) beats B=2 batched AR (~67 tok/s).
    // At B >= 3 (or any non-DFlash B >= 2 batch), route directly into multi-slot batched AR (Step) with
    // deferred tap staging (~2 us/step -> ~155-160 tok/s at B=8) and instant zero-gap DFlash resume at B <= 2.
    if (ids.size() == 2 && dflash_) {
      bool any_dflash_spec = false;
      for (uint64_t id : ids) {
        const auto& r = requests_.at(id);
        if (r.dflash_state && r.req.spec > 0) {
          any_dflash_spec = true;
          break;
        }
      }
      if (any_dflash_spec) {
        Events out;
        std::vector<float> agg_logits;
        agg_logits.reserve(ids.size() * size_t(dw_.geom.unpadded_vocab));
        for (uint64_t id : ids) {
          Events sub = requests_.at(id).HasDraft() ? SpecStep(id) : Step({id});
          agg_logits.insert(agg_logits.end(), last_logits_->begin(), last_logits_->end());
          out.insert(out.end(), sub.begin(), sub.end());
        }
        *last_logits_ = std::move(agg_logits);
        return out;
      }
    }
    return Step(ids);
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: unknown request");
    Inkling2GpuRequest& r = it->second;
    if (!r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: request not prefilled");
    }
    if (!staging_ || !r.HasDraft() || r.req.spec <= 0) {
      return Step({id});
    }
    if (r.req.spec > crucible::inkling2::kInkling2MaxSpecDrafts) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU session: spec depth out of range");
    }
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.state.max_ctx - r.state.pos;
    const int block = dflash_ ? dflash_->geom.block_size : mtp_dw_->geom.block_size;
    const int draft_room = dflash_ ? dflash_->geom.max_context - r.state.pos
                                   : r.mtp_state->max_ctx - r.mtp_state->pos;
    if (remaining <= 1 || room_ctx <= 1 || block > draft_room) {
      return Step({id});
    }

    const int requested = std::min({r.req.spec, crucible::inkling2::kInkling2MaxSpecDrafts, remaining - 1,
                                    room_ctx - 1, block - 1});
    const int max_drafts = crucible::NumericsExact() ? requested
        : crucible::inkling2::SplitVerifyRows(r.state.pos, requested + 1) - 1;
    if (max_drafts <= 0) return Step({id});

    auto is_stop = [&](int tok) -> bool {
      const bool hit_eos = r.req.default_stop && tok == dw_.geom.eos;
      const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
      return hit_eos || hit_id;
    };

    const double t0 = inkling2::SteadyNowSeconds();
    bool mutated = false;
    try {
      if (r.dflash_state && r.dflash_state->pending_count > 0) mutated = true;
      FlushPendingDraft(r);
      const auto proposal = Propose(r, max_drafts);
      const std::vector<int> drafts =
          crucible::inkling2::TrimSpecDrafts(proposal, max_drafts, dw_.geom.unpadded_vocab, is_stop);
      if (drafts.empty()) return Step({id});

      std::vector<int> verify_tokens;
      verify_tokens.reserve(1 + drafts.size());
      verify_tokens.push_back(r.last_token);
      verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());

      mutated = true;
      const std::vector<float> verify_logits = crucible::inkling2::RunInkling2ForwardGraphTu(
          *r.graphs, dw_, verify_tokens, r.state, ws_, true, stream_.handle,
          crucible::inkling2::ForwardLogitsMode::kAllRows, mtp_ws_.get(), staging_.get(), Capture(r));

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

      if (res.done) {
        staging_->source = nullptr;
      } else {
        crucible::inkling2::CommitInkling2PrefixTu(r.state, *staging_, res.committed_rows, stream_.handle);
        if (r.dflash_state) {
          CommitDraft(r, res.committed_rows);
        } else if (res.committed_rows <= r.mtp_state->max_ctx - r.mtp_state->pos) {
          crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, res.committed_rows, *r.mtp_state, *mtp_ws_,
                                                   &ws_, stream_.handle);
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
        Close(r.id);
      }
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  ~Inkling2GpuSession() override {
    // Drain async DFlash/MTP work on stream_ before member arenas in requests_ are destroyed.
    if (stream_.handle) (void)hipStreamSynchronize(stream_.handle);
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override {
    // Best-effort drain of async DFlash/MTP work on stream_ before freeing state arenas;
    // never throw on a poisoned/faulted stream so requests_.erase always runs.
    auto it = requests_.find(id);
    if (stream_.handle && it != requests_.end() && (it->second.dflash_state || it->second.mtp_state)) {
      (void)hipStreamSynchronize(stream_.handle);
    }
    // A captured group can include any active state. Drop all references before freeing it.
    slot_graphs_.reset();
    requests_.erase(id);
  }

 private:
  crucible::inkling2::DFlashTapBuffer Capture(const Inkling2GpuRequest& r) const {
    if (!r.dflash_state) return {};
    return {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
  }

  void FlushPendingDraft(Inkling2GpuRequest& r) {
    if (!r.dflash_state || r.dflash_state->pending_count <= 0) return;
    auto& ds = *r.dflash_state;
    crucible::inkling2::CommitDFlashContextTu(*dflash_, ds.pending_taps, ds.pending_count, ds.pending_pos0,
                                              ds, *draft_ws_, stream_.handle);
    ds.ClearPending();
  }

  void CommitDraft(Inkling2GpuRequest& r, int rows) {
    FlushPendingDraft(r);
    // Rejected suffixes must never enter the draft context.
    crucible::inkling2::CommitDFlashContextTu(*dflash_, Capture(r).rows, rows, r.state.pos - rows,
                                             *r.dflash_state, *draft_ws_, stream_.handle);
  }

  std::vector<int> Propose(Inkling2GpuRequest& r, int count) {
    if (!r.dflash_state) {
      return crucible::inkling2::RunInkling2MtpProposeTu(*mtp_dw_, *r.mtp_state, r.last_token, dw_,
          *mtp_ws_, &ws_, false, stream_.handle, count).draft_tokens;
    }
    crucible::inkling2::DFlashProposeOptions options;
    options.max_tokens = count;
    options.temperature = float(r.req.temperature);
    // Share the target's keyed noise. Verification still uses the complete target distribution.
    options.seed = r.req.seed;
    return crucible::inkling2::ProposeDFlashBlockTu(*dflash_, crucible::inkling2::DFlashTargetHeadFrom(dw_),
        &ws_, *r.dflash_state, *draft_ws_, r.last_token, r.state.pos, options, stream_.handle);
  }

  std::vector<float> ForwardAndWarm(Inkling2GpuRequest& r, const std::vector<int>& tokens,
                                    crucible::inkling2::ForwardLogitsMode mode) {
    auto* taps = r.mtp_state ? mtp_ws_.get() : nullptr;
    auto logits = crucible::inkling2::RunInkling2ForwardGraphTu(
        *r.graphs, dw_, tokens, r.state, ws_, true, stream_.handle, mode, taps, nullptr, Capture(r));
    if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, int(tokens.size()));
    if (taps) {
      crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, int(tokens.size()), *r.mtp_state, *taps, &ws_, stream_.handle);
    }
    return logits;
  }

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
      Close(r.id);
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
      Close(r.id);
    }
    return out;
  }

  const crucible::inkling2::Inkling2DeviceWeights& dw_;
  const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash_ = nullptr;
  std::unique_ptr<crucible::inkling2::Inkling2DFlashDeviceWorkspace> draft_ws_;
  crucible::inkling2::DeviceArena draft_taps_;
  const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw_ = nullptr;
  crucible::inkling2::Inkling2DeviceWorkspace ws_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWorkspace> mtp_ws_;
  std::unique_ptr<crucible::inkling2::Inkling2VerifyStaging> staging_;
  SessionInfo info_;
  std::vector<float>* last_logits_ = nullptr;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  ForwardStream stream_;
  static constexpr int kSlotBatchMax = 8;  // kInkling2MaxDecodeSlots in gpu_slot_batch.h.
  static_assert(crucible::inkling2::kDFlashMaxSlotBatch >= kSlotBatchMax,
                "kDFlashMaxSlotBatch must cover kSlotBatchMax");
  std::map<uint64_t, Inkling2GpuRequest> requests_;
  std::shared_ptr<crucible::inkling2::Inkling2ForwardGraphs> slot_graphs_;
};

class Inkling2GpuEngine final : public EngineBackend {
 public:
  explicit Inkling2GpuEngine(const LoadConfig& config, const std::string& draft_path = {}) {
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
    if (!draft_path.empty()) {
      try {
        const auto dg = crucible::inkling2::ParseDFlashConfigJson(draft_path + "/config.json", geom_);
        const auto dh = crucible::inkling2::ReadDFlashSafetensorsHeader(draft_path + "/model.safetensors");
        (void)crucible::inkling2::ValidateDFlashHeader(dh, dg);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_CONFIG, e.what());
      }
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      device_weights_ = std::make_unique<crucible::inkling2::Inkling2DeviceWeights>(
          crucible::inkling2::UploadInkling2Checkpoint(ck, geom_));
      if (!draft_path.empty()) {
        dflash_ = crucible::inkling2::LoadDFlashDeviceWeights(draft_path, geom_);
      } else if (auto mg = inkling2::TryReadInkling2MtpGeometry(ck, config.checkpoint, geom_)) {
        const auto pack = inkling2::ValidateInkling2Draft(ck, *mg);
        mtp_device_weights_ = std::make_unique<crucible::inkling2::Inkling2MtpDeviceWeights>(
            crucible::inkling2::UploadInkling2MtpCheckpoint(ck, *mg, pack));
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
    info_.prefill_rows = config.prefill_rows >= 0 ? config.prefill_rows : (crucible::NumericsExact() ? 256 : 2048);
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<Inkling2GpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                &last_logits_, mtp_device_weights_.get(), dflash_.get());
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
  std::unique_ptr<crucible::inkling2::Inkling2DeviceWeights> device_weights_;
  std::unique_ptr<crucible::inkling2::Inkling2DFlashDeviceWeights> dflash_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWeights> mtp_device_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  return std::make_unique<Inkling2GpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  return std::make_unique<inkling2::Inkling2HostServe>(
      config, std::move(sink), [](const LoadConfig& lc, const std::string& draft_path) {
        return std::make_unique<Inkling2GpuEngine>(lc, draft_path);
      });
}

}  // namespace crucible::ffi
