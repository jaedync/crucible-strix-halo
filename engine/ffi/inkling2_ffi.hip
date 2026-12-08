// Real gfx1151 HIP backend for libcrucible_inkling2.so (crucible_plugin_v1 family "inkling2").
// Links independently of engine/engine.hip (zero changes to Flash-Next or Qwen4 binaries).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../model/inkling2/gpu_arena.h"
#include "../model/inkling2/gpu_state.h"
#include "inkling2_backend.h"

namespace crucible::inkling2 {
std::vector<float> RunInkling2ForwardTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream);
}  // namespace crucible::inkling2

#include <algorithm>
#include <map>
#include <memory>
#include <new>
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
  int generated = 0;
  int last_token = 0;
  bool prefilled = false;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;

  Inkling2GpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g,
                     int ctx)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(inkling2::SamplingOptionsFromRequest(req)),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts, g.unpadded_vocab)),
        state(g, ctx) {}
};

class Inkling2GpuSession final : public SessionBackend {
 public:
  Inkling2GpuSession(const crucible::inkling2::Inkling2DeviceWeights& dw, int slots, int context, int prefill_rows,
                     std::vector<float>* last_logits)
      : dw_(dw),
        ws_(dw.geom, std::max(1, prefill_rows)),
        info_{slots, context, prefill_rows},
        last_logits_(last_logits) {}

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
    requests_.try_emplace(id, id, gen, request, dw_.geom, slot_ctx);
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
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        mutated = true;
        logits = crucible::inkling2::RunInkling2ForwardTu(dw_, slice, r.state, ws_, /*bf16_act_rounding=*/true, nullptr);
      }
      r.prefill_seconds = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      const size_t rows = logits.size() / size_t(vocab);
      const float* last_row = logits.data() + (rows - 1) * size_t(vocab);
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
        const auto logits =
            crucible::inkling2::RunInkling2ForwardTu(dw_, std::vector<int>{r.last_token}, r.state, ws_, true, nullptr);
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

  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  Events SpecStep(uint64_t id) override { return Step({id}); }
  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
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
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  const crucible::inkling2::Inkling2DeviceWeights& dw_;
  crucible::inkling2::Inkling2DeviceWorkspace ws_;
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
                                                &last_logits_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row + rows > avail) {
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
