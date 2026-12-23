// Real gfx1151 HIP backend for libcrucible_inkling2.so (crucible_plugin_v1 family "inkling2").
// Links independently of engine/engine.hip (zero changes to Flash-Next or Qwen4 binaries).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif
#define MODULAR_ABLATION_INPLACE_DECL_ONLY 1

#include "../gfx1151/runtime_memory_policy.h"
#include "../runtime/batch_admission.h"
#include "../model/inkling2/dflash_device_state.h"
#include "../model/inkling2/forward_graph_cache.h"
#include "../model/inkling2/gpu_checkpoint.h"
#include "../model/inkling2/gpu_mtp_state.h"
#include "../model/inkling2/gpu_state.h"
#include "../model/inkling2/mtp_cpu_forward.h"
#include "../layers/ablation_inplace_device.h"
#include "../layers/moe_routing_config.h"
#include "../layers/numerics.h"
#include "inkling2_backend.h"

namespace crucible::inkling2 {
class Inkling2ForwardGraphs;
void RestoreInkling2LogitsTu(const Inkling2DeviceWeights&, Inkling2DeviceWorkspace&, int, hipStream_t);
std::shared_ptr<Inkling2ForwardGraphs> CreateInkling2Graphs(const Inkling2DeviceWeights& dw);
std::vector<float> RunInkling2ForwardGraphTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify = nullptr,
    DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {});
void RunInkling2TreeTu(const Inkling2DeviceWeights& dw, const dflash::Tree& tree,
                       const dflash::TreePaths& paths, Inkling2DeviceState& st,
                       Inkling2DeviceWorkspace& ws, Inkling2VerifyStaging& stage,
                       DFlashTapBuffer taps, hipStream_t stream);

void CommitInkling2TreeTu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, DFlashTapBuffer taps,
                          const dflash::TreePaths& paths, int last, hipStream_t stream);

void CommitInkling2PrefixTu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, int keep, hipStream_t stream);
// One AR token for each of 1..8 distinct slots (gpu_slot_batch.h). Returns [B, unpadded_vocab].
std::vector<float> RunInkling2SlotBatchTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream, DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {});
void RunInkling2ForwardOnDeviceTu(
    Inkling2ForwardGraphs& graphs, const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify = nullptr,
    DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {});
void RunInkling2SlotBatchOnDeviceTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream, DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {});
void RunInkling2VerifySlotBatchOnDeviceTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots,
    const std::vector<Inkling2VerifyStaging*>& stagings, int kv_rows,
    Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {});
std::vector<int> SampleInkling2LogitsGpuTu(
    Inkling2DeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream);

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
#include <stdexcept>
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

// Every target forward in this backend passes bf16_act_rounding = true, so its KV rows fit in BF16 without loss.
constexpr auto kTargetKvFormat = crucible::inkling2::KvFormat::kBf16;

struct Inkling2GpuRequest : inkling2::Inkling2Request<crucible::inkling2::Inkling2DeviceState> {
  std::optional<crucible::inkling2::Inkling2MtpDeviceState> mtp_state;
  std::optional<crucible::inkling2::Inkling2DFlashDeviceState> dflash_state;
  // Captured pointers remain valid until the request closes. Destroy graphs before state.
  std::shared_ptr<crucible::inkling2::Inkling2ForwardGraphs> graphs;
  bool HasDraft() const { return bool(mtp_state) || bool(dflash_state); }
  bool Phased() const {
    const int k = req.phases.think_moe_top_k;
    return req.phases.HasSampling() || (k && (k != state.geom.NativeTopK() || k != state.geom.top_k));
  }

  bool CanBatchWith(const Inkling2GpuRequest& other) const {
    // Slot decode does not collect MTP taps. Keep those requests warm for verification after </think>.
    return state.route == other.state.route && !(mtp_state && Phased()) && !(other.mtp_state && other.Phased());
  }

  Inkling2GpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g,
                     int ctx, const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw,
                     const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash)
      : Inkling2Request(req_id, gen, std::move(r), g, ctx, kTargetKvFormat) {
    if (dflash && req.spec > 0 && ctx <= dflash->geom.max_context) {
      dflash_state.emplace(dflash->geom);
    } else if (mtp_dw && req.spec > 0 && ctx <= mtp_dw->geom.max_context) {
      mtp_state.emplace(mtp_dw->geom, ctx);
    }
  }
};

struct Inkling2GpuLogitView {
  std::vector<float> host_logits;
  const float* gpu_logits = nullptr;
  int gpu_stride = 0;
  std::vector<int> gpu_row_indices;
  std::function<void()> restore;

  void Materialize() {
    if (restore) restore();
    restore = {};
  }
  void SetHost(std::vector<float> rows) {
    restore = {};
    gpu_logits = nullptr;
    gpu_stride = 0;
    gpu_row_indices.clear();
    host_logits = std::move(rows);
  }
  void SetDevice(const float* base, int stride, std::vector<int> rows) {
    restore = {};
    host_logits.clear();
    gpu_logits = base;
    gpu_stride = stride;
    gpu_row_indices = std::move(rows);
  }
  void Clear() {
    restore = {};
    host_logits.clear();
    gpu_logits = nullptr;
    gpu_stride = 0;
    gpu_row_indices.clear();
  }
};

inline bool CanGpuSample(const crucible::sampling::Options& o) noexcept {
  if (o.Penalized()) return false;
  if (!o.HostDraw()) return true;  // Exact GPU argmax matches host bit-for-bit.
  if (crucible::NumericsExact()) return false;
  return o.temperature > 0.0 && static_cast<float>(o.temperature) > 0.0f &&
         o.top_k == 0 && o.top_p == 1.0 && o.min_p == 0.0;
}

// Use the same sampler for serial and speculative draws, even if only a later phase needs the host.
inline bool CanGpuSampleRequest(const Inkling2GpuRequest& r) {
  return r.AllSamplers(CanGpuSample);
}

inline int CheckGpuSampledToken(int tok) {
  if (tok == -1) throw std::invalid_argument("nonfinite model logits");
  if (tok < 0) throw std::invalid_argument("model logits have no finite value");
  return tok;
}

class Inkling2GpuSession final : public SessionBackend {
 public:
  Inkling2GpuSession(const crucible::inkling2::Inkling2DeviceWeights& dw, int slots, int context, int prefill_rows,
                     Inkling2GpuLogitView* logit_view,
                     const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw,
                     const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash,
                     const crucible::FamilyDeviceAblation* abl, bool tree)
      : dw_(dw),
        abl_(abl),
        dflash_(dflash),
        mtp_dw_(mtp_dw),
        tree_enabled_(tree && !abl),
        ws_(dw.geom,
            std::max({VerifyCapacity(), prefill_rows,
                      (dflash ? std::min(std::max(1, slots), kSlotBatchMax) : 1) *
                          (crucible::inkling2::kInkling2MaxSpecDrafts + 1)}),
            std::max(VerifyCapacity(),
                     (dflash ? std::min(std::max(1, slots), kSlotBatchMax) : 1) *
                         (crucible::inkling2::kInkling2MaxSpecDrafts + 1))),
        info_{slots, context, prefill_rows},
        logit_view_(logit_view) {
    if (mtp_dw_) {
      mtp_ws_ = std::make_unique<crucible::inkling2::Inkling2MtpDeviceWorkspace>(
          mtp_dw_->geom, std::max(std::max(1, prefill_rows), crucible::inkling2::kInkling2MaxSpecDrafts + 1));
    }
    if (dflash_) {
      const auto& g = dflash_->geom;
      const int max_draft_batch = std::min(std::max(1, slots), kSlotBatchMax);
      draft_ws_ = std::make_unique<crucible::inkling2::Inkling2DFlashDeviceWorkspace>(g, 256, max_draft_batch);
      draft_taps_ = crucible::inkling2::DeviceArena(crucible::inkling2::CheckedMul3(
          size_t(ws_.max_tokens), size_t(g.FeatureWidth()), sizeof(float)));
      verify_stagings_.reserve(size_t(max_draft_batch));
      for (int i = 0; i < max_draft_batch; ++i) {
        verify_stagings_.push_back(std::make_unique<crucible::inkling2::Inkling2VerifyStaging>(
            dw_.geom, crucible::inkling2::kInkling2MaxSpecDrafts + 1, kTargetKvFormat));
      }
    }
    if (dflash_ || mtp_dw_) {
      staging_ = std::make_unique<crucible::inkling2::Inkling2VerifyStaging>(
          dw_.geom, VerifyCapacity(), kTargetKvFormat);
    }
    InitScreen();
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "inkling2 GPU session: all slots are busy");
    }
    const int slot_ctx = inkling2::ResolveSlotContext(request, info_.context);
    inkling2::ValidateOpenRequest(request, dw_.geom.unpadded_vocab, slot_ctx, dw_.geom.MaxRouteK());
    if (request.ablate && (!abl_ || !abl_->request_mode)) {
      throw Failure(CRUCIBLE_E_REFUSED,
                    "inkling2 GPU session: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
    }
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
    std::vector<float> logits;
    bool mutated = false;
    try {
      r.PrefillChunks(info_.pass_rows, [&](const auto& slice, int, bool is_last) {
        mutated = true;
        const auto mode = is_last ? crucible::inkling2::ForwardLogitsMode::kLastRowOnly
                                  : crucible::inkling2::ForwardLogitsMode::kSkipLogits;
        logits = ForwardAndWarm(r, slice, mode);
      });
      r.prefill_seconds = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("inkling2 GPU prefill: unexpected last-row logits size");
      }
      const float* last_row = logits.data();
      logit_view_->SetHost(std::vector<float>(last_row, last_row + vocab));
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
    const int unembed_stride = dw_.unembed.IsExl3() ? dw_.unembed.out_dim : vocab;
    const size_t max_group = size_t(std::min({kSlotBatchMax, ws_.max_tokens, ws_.max_logit_rows}));
    bool single_gpu_batch = (ids.size() <= max_group);
    if (single_gpu_batch) {
      const auto& first = requests_.at(ids.front());
      for (uint64_t gid : ids) {
        const auto& r = requests_.find(gid)->second;
        if (!CanGpuSampleRequest(r) || (ids.size() > 1 && !first.CanBatchWith(r))) {
          single_gpu_batch = false;
          break;
        }
      }
    }
    if (single_gpu_batch && ids.size() == 1) {
      bool mutated = false;
      try {
        Inkling2GpuRequest& r = requests_.find(ids[0])->second;
        const double t0 = inkling2::SteadyNowSeconds();
        mutated = true;
        auto* taps = r.mtp_state ? mtp_ws_.get() : nullptr;
        const auto mode = TargetMode(r, 1);
        crucible::inkling2::RunInkling2ForwardOnDeviceTu(
            *r.graphs, dw_, {r.last_token}, r.state, ws_, true, stream_.handle,
            mode, taps, nullptr, Capture(r),
            crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
        const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
        const uint64_t seed = r.Active().seed;
        const float temp = float(r.Active().temperature);
        const auto drawn = crucible::inkling2::SampleInkling2LogitsGpuTu(
            ws_, 1, vocab, unembed_stride, &seed, &draw_pos, &temp, temp > 0.0f, stream_.handle);
        if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, 1);
        if (taps) {
          crucible::inkling2::RunInkling2MtpWarmTu(*mtp_dw_, 1, *r.mtp_state, *taps, &ws_, stream_.handle);
        }
        r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
        PublishTarget(mode, 0, unembed_stride);
        return EmitToken(r, CheckGpuSampledToken(drawn[0]));
      } catch (...) {
        if (mutated) poisoned_ = true;
        throw;
      }
    }
    if (single_gpu_batch && ids.size() >= 2) {
      bool mutated = false;
      try {
        std::vector<Inkling2GpuRequest*> group;
        group.reserve(ids.size());
        bool any_mtp = false, any_dflash = false, any_sampled = false;
        std::vector<int> tokens;
        std::vector<crucible::inkling2::Inkling2DeviceState*> states;
        std::vector<bool> row_ablate;
        std::vector<uint64_t> seeds, positions;
        std::vector<float> temps;
        tokens.reserve(ids.size());
        states.reserve(ids.size());
        row_ablate.reserve(ids.size());
        seeds.reserve(ids.size());
        positions.reserve(ids.size());
        temps.reserve(ids.size());
        for (uint64_t gid : ids) {
          Inkling2GpuRequest& r = requests_.find(gid)->second;
          group.push_back(&r);
          if (r.mtp_state) any_mtp = true;
          if (r.dflash_state && r.req.spec > 0) any_dflash = true;
          tokens.push_back(r.last_token);
          states.push_back(&r.state);
          row_ablate.push_back(r.req.ablate);
          seeds.push_back(r.Active().seed);
          positions.push_back(uint64_t(r.req.ids.size()) + uint64_t(r.generated));
          const float t = float(r.Active().temperature);
          temps.push_back(t);
          if (t > 0.0f) any_sampled = true;
        }
        const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, row_ablate);
        if (any_mtp) {
          HIP_OK(hipStreamSynchronize(stream_.handle));
          for (Inkling2GpuRequest* r : group) r->mtp_state.reset();
        }
        crucible::inkling2::DFlashTapBuffer batch_cap{};
        if (any_dflash && dflash_) {
          batch_cap = {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
        }
        const double t0 = inkling2::SteadyNowSeconds();
        mutated = true;
        if (!slot_graphs_) slot_graphs_ = crucible::inkling2::CreateInkling2Graphs(dw_);
        crucible::inkling2::RunInkling2SlotBatchOnDeviceTu(*slot_graphs_, dw_, tokens, states, ws_, true,
                                                           stream_.handle, batch_cap, abl_pass);
        const auto drawn = crucible::inkling2::SampleInkling2LogitsGpuTu(
            ws_, int(group.size()), vocab, unembed_stride, seeds.data(), positions.data(), temps.data(),
            any_sampled, stream_.handle);
        const double dt = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
        std::vector<int> row_indices(group.size());
        for (size_t k = 0; k < group.size(); ++k) row_indices[k] = int(k);
        logit_view_->SetDevice(ws_.logits, unembed_stride, std::move(row_indices));
        for (size_t k = 0; k < group.size(); ++k) {
          group[k]->decode_seconds += dt;
          Events step_events = EmitToken(*group[k], CheckGpuSampledToken(drawn[k]));
          out.insert(out.end(), step_events.begin(), step_events.end());
        }
        if (batch_cap.geom) {
          std::vector<float*> dst_rows(group.size(), nullptr);
          std::vector<Inkling2GpuRequest*> to_flush;
          bool any_scatter = false;
          for (size_t k = 0; k < ids.size(); ++k) {
            auto live_it = requests_.find(ids[k]);
            if (live_it == requests_.end()) continue;
            auto& lr = live_it->second;
            if (lr.dflash_state && lr.req.spec > 0 && lr.state.pos <= dflash_->geom.max_context) {
              auto& ds = *lr.dflash_state;
              const int tok_pos = lr.state.pos - 1;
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
        return out;
      } catch (...) {
        if (mutated) poisoned_ = true;
        throw;
      }
    }

    std::vector<float> step_logits;
    step_logits.reserve(ids.size() * size_t(vocab));
    bool mutated = false;
    // Fold consecutive requests (including --dflash bursts) into one multi-slot AR step (B = 2..8).
    // Rows keep the order of ids, so logits and events are bit-exact with serial B = 1.
    // For slots carrying dflash_state with spec > 0, EnqueueSlotBatch captures target taps and
    // ScatterDFlashTapsSlotsTu stages them in per-slot deferred rings (~2 us/step), flushing lazily in a
    // single batched CommitDFlashContextTu if the slot returns to solo B <= 2 or reaches kPendingCap.
    try {
      for (size_t i = 0; i < ids.size();) {
        std::vector<Inkling2GpuRequest*> group;
        std::vector<uint64_t> group_ids;
        while (i + group.size() < ids.size() && group.size() < max_group) {
          const uint64_t gid = ids[i + group.size()];
          Inkling2GpuRequest& next = requests_.find(gid)->second;
          if (!group.empty() && !group.front()->CanBatchWith(next)) break;
          group.push_back(&next);
          group_ids.push_back(gid);
        }
        if (group.size() < 2) {
          Inkling2GpuRequest& r = requests_.find(ids[i])->second;
          const double t0 = inkling2::SteadyNowSeconds();
          mutated = true;
          const auto mode = ids.size() == 1 ? TargetMode(r, 1) : crucible::inkling2::ForwardLogitsMode::kAllRows;
          const auto logits = ForwardAndWarm(r, {r.last_token}, mode);
          r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
          if (ScreenBlocks(mode)) {
            PublishTarget(mode, 0, unembed_stride);
            return EmitSampled(r, logits.data(), vocab);
          }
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
        std::vector<bool> row_ablate;
        tokens.reserve(group.size());
        states.reserve(group.size());
        row_ablate.reserve(group.size());
        for (Inkling2GpuRequest* r : group) {
          tokens.push_back(r->last_token);
          states.push_back(&r->state);
          row_ablate.push_back(r->req.ablate);
        }
        const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, row_ablate);
        crucible::inkling2::DFlashTapBuffer batch_cap{};
        if (any_dflash && dflash_) {
          batch_cap = {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
        }
        const double t0 = inkling2::SteadyNowSeconds();
        mutated = true;
        if (!slot_graphs_) slot_graphs_ = crucible::inkling2::CreateInkling2Graphs(dw_);
        const auto logits = crucible::inkling2::RunInkling2SlotBatchTu(*slot_graphs_, dw_, tokens, states, ws_,
                                                                        true, stream_.handle, batch_cap, abl_pass);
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
    logit_view_->SetHost(std::move(step_logits));
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 GPU session: session is poisoned");
    ValidateStepIds(ids);
    if (!mtp_dw_ && !dflash_) return Step(ids);
    if (ids.size() == 1) {
      return requests_.at(ids[0]).HasDraft() ? SpecStep(ids[0]) : Step(ids);
    }
    // Batched Multi-Stream DFlash2 (B = 2..8): amortizes EXL3 experts, projections, DFlash2
    // drafter weights, and lm_head across all B speculative streams in one target verify pass.
    if (!crucible::NumericsExact() && dflash_ && ids.size() >= 2 && ids.size() <= size_t(kSlotBatchMax) &&
        ids.size() <= verify_stagings_.size()) {
      const int block = dflash_->geom.block_size;
      bool all_batch_dflash = (int(ids.size()) * block <= ws_.max_tokens) &&
                              (int(ids.size()) * block <= ws_.max_logit_rows) &&
                              (int(ids.size()) * block <= crucible::inkling2::Inkling2DeviceWorkspace::kSampleMaxRows);
      for (uint64_t id : ids) {
        if (!all_batch_dflash) break;
        const auto& r = requests_.at(id);
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.state.max_ctx - r.state.pos;
        const int draft_room = dflash_->geom.max_context - r.state.pos;
        if (!r.dflash_state || r.req.spec <= 0 || r.req.spec > crucible::inkling2::kInkling2MaxSpecDrafts ||
            r.MaySwitchRoute() || r.state.route != requests_.at(ids.front()).state.route || !CanGpuSampleRequest(r) ||
            remaining <= 1 || room_ctx < block || block > draft_room ||
            r.state.pos + block >= crucible::inkling2::kSplitStart) {
          all_batch_dflash = false;
          break;
        }
        const int requested = std::min({r.req.spec, crucible::inkling2::kInkling2MaxSpecDrafts, remaining - 1,
                                        room_ctx - 1, block - 1});
        if (crucible::inkling2::SplitVerifyRows(r.state.pos, requested + 1) - 1 <= 0) {
          all_batch_dflash = false;
          break;
        }
      }
      if (all_batch_dflash) {
        return BatchedDFlashStep(ids);
      }
    }
    // Serial DFlash beats batched AR for two slots. Also use serial verification for
    // phased requests so each slot can switch routes and keep MTP or DFlash taps warm.
    {
      const bool serial = std::any_of(ids.begin(), ids.end(), [&](uint64_t id) {
        const auto& r = requests_.at(id);
        return r.HasDraft() && (r.Phased() || (ids.size() == 2 && dflash_));
      });
      if (serial) {
        Events out;
        std::vector<float> agg_logits;
        const size_t vocab = size_t(dw_.geom.unpadded_vocab);
        agg_logits.reserve(ids.size() * vocab);
        for (uint64_t id : ids) {
          Events sub = requests_.at(id).HasDraft() ? SpecStep(id) : Step({id});
          logit_view_->Materialize();
          if (!logit_view_->host_logits.empty()) {
            agg_logits.insert(agg_logits.end(), logit_view_->host_logits.begin(), logit_view_->host_logits.end());
          } else if (logit_view_->gpu_logits && !logit_view_->gpu_row_indices.empty()) {
            const size_t base_sz = agg_logits.size();
            agg_logits.resize(base_sz + logit_view_->gpu_row_indices.size() * vocab);
            for (size_t ri = 0; ri < logit_view_->gpu_row_indices.size(); ++ri) {
              const int gr = logit_view_->gpu_row_indices[ri];
              HIP_OK(hipMemcpy(agg_logits.data() + base_sz + ri * vocab,
                               logit_view_->gpu_logits + size_t(gr) * size_t(logit_view_->gpu_stride),
                               vocab * sizeof(float), hipMemcpyDeviceToHost));
            }
          }
          out.insert(out.end(), sub.begin(), sub.end());
        }
        logit_view_->SetHost(std::move(agg_logits));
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
    if (!staging_ || !r.HasDraft() || r.req.spec <= 0 || r.MaySwitchRoute()) {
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
      const bool use_tree = tree_enabled_ && room_ctx >= dflash::kTreeRows && !r.Phased() &&
                            !r.penalties.Active() && !ws_.screen;
      std::vector<int> candidates;
      const auto proposal = Propose(r, max_drafts, use_tree ? &candidates : nullptr);
      const std::vector<int> drafts =
          crucible::inkling2::TrimSpecDrafts(proposal, max_drafts, dw_.geom.unpadded_vocab, is_stop);
      if (drafts.empty()) return Step({id});

      std::vector<int> verify_tokens;
      verify_tokens.reserve(1 + drafts.size());
      verify_tokens.push_back(r.last_token);
      verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());

      mutated = true;
      const int vocab = dw_.geom.unpadded_vocab;
      const int unembed_stride = dw_.unembed.IsExl3() ? dw_.unembed.out_dim : vocab;
      auto add_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Add(tok);
      };
      auto rem_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Remove(tok);
      };
      crucible::inkling2::SpecVerifyResult res;
      const auto mode = TargetMode(r, int(verify_tokens.size()));
      const crucible::FamilyAblationPass abl_pass = crucible::MakeSingleRowAblationPass(abl_, r.req.ablate);
      if (use_tree) {
        const auto tree = dflash::Plan(r.last_token, drafts, candidates, dflash_->geom.selector_top_k);
        res = VerifyTree(r, tree, remaining, unembed_stride, is_stop);
        r.decode_seconds += std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      } else if (CanGpuSampleRequest(r) && verify_tokens.size() <= size_t(crucible::inkling2::kMaxGraphForwardTokens)) {
        crucible::inkling2::RunInkling2ForwardOnDeviceTu(
            *r.graphs, dw_, verify_tokens, r.state, ws_, true, stream_.handle,
            mode, mtp_ws_.get(), staging_.get(), Capture(r), abl_pass);
        const int n_ver = int(verify_tokens.size());
        std::array<uint64_t, crucible::inkling2::Inkling2DeviceWorkspace::kSampleMaxRows> seeds{}, positions{};
        std::array<float, crucible::inkling2::Inkling2DeviceWorkspace::kSampleMaxRows> temps{};
        const bool sampled = r.FillVerifyParams(drafts, n_ver, seeds.data(), positions.data(), temps.data());
        const auto drawn = crucible::inkling2::SampleInkling2LogitsGpuTu(
            ws_, n_ver, vocab, unembed_stride, seeds.data(), positions.data(), temps.data(), sampled, stream_.handle);
        auto draw_row = [&](size_t row, const float*, int) -> int {
          return CheckGpuSampledToken(drawn[row]);
        };
        res = crucible::inkling2::VerifyDraftRows(
            drafts, ws_.logits, vocab, remaining, draw_row, add_prov, rem_prov, is_stop);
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
        PublishTarget(mode, res.committed_rows - 1, unembed_stride);
      } else {
        const std::vector<float> verify_logits = crucible::inkling2::RunInkling2ForwardGraphTu(
            *r.graphs, dw_, verify_tokens, r.state, ws_, true, stream_.handle,
            mode, mtp_ws_.get(), staging_.get(), Capture(r), abl_pass);
        res = crucible::inkling2::VerifyDraftRows(
            drafts, verify_logits.data(), vocab, remaining, r.DrawRows(), add_prov, rem_prov, is_stop);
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
        if (ScreenBlocks(mode)) {
          PublishTarget(mode, res.committed_rows - 1, unembed_stride);
        } else {
          const float* tail_row = verify_logits.data() + size_t(res.committed_rows - 1) * size_t(vocab);
          logit_view_->SetHost(std::vector<float>(tail_row, tail_row + vocab));
        }
      }

      if (res.proposed > 0) {
        r.has_draft = true;
        r.draft_proposed += res.proposed;
        r.draft_accepted += res.accepted_drafts;
        r.draft_steps += 1;
      }

      Events out;
      out.reserve(res.verified_tokens.size() + (res.done ? 1 : 0));
      for (int tok : res.verified_tokens) {
        r.Commit(tok);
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
    if (logit_view_ && logit_view_->gpu_logits == ws_.logits) logit_view_->Clear();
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
  int VerifyCapacity() const {
    return tree_enabled_ ? dflash::kTreeRows : crucible::inkling2::kInkling2MaxSpecDrafts + 1;
  }

  // Only single-phase requests without penalties use the parallel draws.
  // The sampler key follows logical depth, including for lateral rows.
  crucible::inkling2::SpecVerifyResult VerifyTree(Inkling2GpuRequest& r, const dflash::Tree& tree,
                                                   int remaining, int stride, const auto& is_stop) {
    const auto paths = dflash::Layout(tree);
    const auto taps = Capture(r);
    const int vocab = dw_.geom.unpadded_vocab;
    const bool device = CanGpuSampleRequest(r);
    std::vector<int> drawn;
    std::vector<float> logits(device ? 0 : vocab);
    auto host_draw = r.DrawRows();
    crucible::inkling2::RunInkling2TreeTu(dw_, tree, paths, r.state, ws_, *staging_, taps, stream_.handle);
    if (device) {
      std::array<uint64_t, dflash::kTreeRows> seeds, positions;
      std::array<float, dflash::kTreeRows> temperatures;
      for (int i = 0; i < tree.count; ++i) {
        seeds[i] = r.Active().seed;
        positions[i] = r.req.ids.size() + r.generated + paths.depth[i];
        temperatures[i] = float(r.Active().temperature);
      }
      drawn = crucible::inkling2::SampleInkling2LogitsGpuTu(ws_, tree.count, vocab, stride, seeds.data(),
          positions.data(), temperatures.data(), r.Active().temperature > 0, stream_.handle);
    }
    auto draw = [&](int row, int depth) {
      if (device) return CheckGpuSampledToken(drawn[row]);
      HIP_OK(hipMemcpyAsync(logits.data(), ws_.logits + size_t(row) * stride, size_t(vocab) * sizeof(float),
                            hipMemcpyDeviceToHost, stream_.handle));
      HIP_OK(hipStreamSynchronize(stream_.handle));
      return host_draw(depth, logits.data(), vocab);
    };
    crucible::inkling2::SpecVerifyResult res;
    res.proposed = tree.count - 1;
    const int last = dflash::Walk(tree, draw, [&](int token, bool matched) {
      res.verified_tokens.push_back(token);
      res.accepted_drafts += matched;
      res.stopped = is_stop(token);
      res.done = res.stopped || int(res.verified_tokens.size()) == remaining;
      return res.done;
    });
    res.committed_rows = paths.depth[last] + 1;
    if (res.done) {
      staging_->source = nullptr;
    } else {
      crucible::inkling2::CommitInkling2TreeTu(r.state, *staging_, taps, paths, last, stream_.handle);
      CommitDraft(r, res.committed_rows);
    }
    PublishTarget(crucible::inkling2::ForwardLogitsMode::kAllRows, last, stride);
    return res;
  }

  void InitScreen() {
    const auto& head = dw_.unembed;
    if (!crucible::HeadScreenFromEnv() || abl_ || !head.IsExl3() ||
        !crucible::HeadScreenSupportsEngineOrder(head.in_dim, head.out_dim, head.k)) return;
    const size_t need = crucible::HeadScreenTotalBytes(head.in_dim, head.out_dim);
    size_t free = 0, total = 0;
    HIP_OK(hipMemGetInfo(&free, &total));
    if (!crucible::HeadScreenFitsMemory(free, crucible::AvailableHostMemoryForStart().value_or(free), need)) return;
    try {
      ws_.screen = std::make_unique<crucible::inkling2::Inkling2HeadScreen>(head);
      std::fprintf(stderr, "inkling2 head screen: K=%d, Q2 g64, %zu bytes\n", head.k, need);
    } catch (const std::bad_alloc&) {
      std::fprintf(stderr, "inkling2: insufficient memory for the head screen, using the full head\n");
    } catch (const std::domain_error& e) {
      std::fprintf(stderr, "inkling2: %s, using the full head\n", e.what());
    }
  }

  crucible::inkling2::ForwardLogitsMode TargetMode(const Inkling2GpuRequest& r, int rows) const {
    return r.HeadMode(rows, ws_.screen != nullptr);
  }

  void PublishTarget(crucible::inkling2::ForwardLogitsMode mode, int row, int stride) {
    logit_view_->SetDevice(ws_.logits, stride, {row});
    if (ScreenBlocks(mode)) {
      // The public logit view lives until the next draw or session destruction, not just request close.
      logit_view_->restore = [this, row] { RestoreInkling2LogitsTu(dw_, ws_, row, stream_.handle); };
    }
  }

  Events BatchedDFlashStep(const std::vector<uint64_t>& ids) {
    const int B = int(ids.size());
    const int vocab = dw_.geom.unpadded_vocab;
    const int unembed_stride = dw_.unembed.IsExl3() ? dw_.unembed.out_dim : vocab;
    const int block = dflash_->geom.block_size;
    std::vector<Inkling2GpuRequest*> reqs;
    reqs.reserve(size_t(B));
    std::vector<int> max_drafts(size_t(B), 0);
    for (int b = 0; b < B; ++b) {
      Inkling2GpuRequest& r = requests_.at(ids[size_t(b)]);
      reqs.push_back(&r);
      const int remaining = r.req.max_tokens - r.generated;
      const int room_ctx = r.state.max_ctx - r.state.pos;
      const int requested = std::min({r.req.spec, crucible::inkling2::kInkling2MaxSpecDrafts, remaining - 1,
                                      room_ctx - 1, block - 1});
      max_drafts[size_t(b)] = crucible::inkling2::SplitVerifyRows(r.state.pos, requested + 1) - 1;
    }

    auto make_is_stop = [&](const Inkling2GpuRequest& r) {
      return [&, this](int tok) -> bool {
        const bool hit_eos = r.req.default_stop && tok == dw_.geom.eos;
        const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
        return hit_eos || hit_id;
      };
    };

    const double t0 = inkling2::SteadyNowSeconds();
    bool mutated = false;
    try {
      for (int b = 0; b < B; ++b) {
        if (reqs[size_t(b)]->dflash_state->pending_count > 0) mutated = true;
        FlushPendingDraft(*reqs[size_t(b)]);
      }

      std::vector<crucible::inkling2::DFlashBatchSlotReq> dreqs;
      dreqs.reserve(size_t(B));
      for (int b = 0; b < B; ++b) {
        Inkling2GpuRequest& r = *reqs[size_t(b)];
        crucible::inkling2::DFlashBatchSlotReq dq{};
        dq.state = &(*r.dflash_state);
        dq.anchor_token = r.last_token;
        dq.pos = r.state.pos;
        dq.max_tokens = max_drafts[size_t(b)];
        dq.temperature = float(r.Active().temperature);
        dq.seed = r.Active().seed;
        dreqs.push_back(dq);
      }

      const auto proposals = crucible::inkling2::ProposeDFlashBatchTu(
          *dflash_, crucible::inkling2::DFlashTargetHeadFrom(dw_), &ws_, dreqs, *draft_ws_, stream_.handle);
      std::vector<std::vector<int>> drafts(static_cast<size_t>(B));
      int max_draft_len = 0;
      for (int b = 0; b < B; ++b) {
        drafts[size_t(b)] = crucible::inkling2::TrimSpecDrafts(
            proposals[size_t(b)], max_drafts[size_t(b)], vocab, make_is_stop(*reqs[size_t(b)]));
        max_draft_len = std::max(max_draft_len, int(drafts[size_t(b)].size()));
      }
      if (max_draft_len <= 0) {
        return Step(ids);
      }

      const int kv_rows = 1 + max_draft_len;
      const int n_total = B * kv_rows;
      std::vector<int> verify_tokens(size_t(n_total), 0);
      std::vector<crucible::inkling2::Inkling2DeviceState*> states(size_t(B), nullptr);
      std::vector<crucible::inkling2::Inkling2VerifyStaging*> stagings(size_t(B), nullptr);
      std::array<uint64_t, crucible::inkling2::Inkling2DeviceWorkspace::kSampleMaxRows> seeds{}, positions{};
      std::array<float, crucible::inkling2::Inkling2DeviceWorkspace::kSampleMaxRows> temps{};
      bool any_sampled = false;
      for (int b = 0; b < B; ++b) {
        Inkling2GpuRequest& r = *reqs[size_t(b)];
        states[size_t(b)] = &r.state;
        stagings[size_t(b)] = verify_stagings_[size_t(b)].get();
        const int base = b * kv_rows;
        verify_tokens[size_t(base)] = r.last_token;
        for (int t = 0; t < int(drafts[size_t(b)].size()); ++t) {
          verify_tokens[size_t(base + 1 + t)] = drafts[size_t(b)][size_t(t)];
        }
        for (int t = 1 + int(drafts[size_t(b)].size()); t < kv_rows; ++t) {
          verify_tokens[size_t(base + t)] = r.last_token;
        }
        any_sampled |= r.FillVerifyParams(drafts[size_t(b)], kv_rows, seeds.data() + base,
                                          positions.data() + base, temps.data() + base);
      }

      struct SyncGuard {
        hipStream_t s;
        bool armed = true;
        ~SyncGuard() {
          if (armed) (void)hipStreamSynchronize(s);
        }
      } sync_guard{stream_.handle};

      mutated = true;
      std::vector<bool> row_ablate;
      row_ablate.reserve(size_t(n_total));
      for (int b = 0; b < B; ++b) {
        row_ablate.insert(row_ablate.end(), size_t(kv_rows), reqs[size_t(b)]->req.ablate);
      }
      const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, row_ablate);
      const crucible::inkling2::DFlashTapBuffer batch_cap{
          &dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
      crucible::inkling2::RunInkling2VerifySlotBatchOnDeviceTu(
          dw_, verify_tokens, states, stagings, kv_rows, ws_, true, stream_.handle, batch_cap, abl_pass);
      const auto drawn = crucible::inkling2::SampleInkling2LogitsGpuTu(
          ws_, n_total, vocab, unembed_stride, seeds.data(), positions.data(), temps.data(),
          any_sampled, stream_.handle);
      sync_guard.armed = false;

      std::vector<crucible::inkling2::SpecVerifyResult> results(static_cast<size_t>(B));
      std::vector<crucible::inkling2::DFlashBatchCommitReq> commit_reqs;
      commit_reqs.reserve(size_t(B));
      std::vector<int> tail_rows(size_t(B), 0);
      for (int b = 0; b < B; ++b) {
        Inkling2GpuRequest& r = *reqs[size_t(b)];
        const int base = b * kv_rows;
        const int remaining = r.req.max_tokens - r.generated;
        auto add_prov = [](int) {};
        auto rem_prov = [](int) {};
        auto draw_row = [&](size_t row, const float*, int) -> int {
          return CheckGpuSampledToken(drawn[size_t(base) + row]);
        };
        results[size_t(b)] = crucible::inkling2::VerifyDraftRows(
            drafts[size_t(b)], ws_.logits, vocab, remaining, draw_row, add_prov, rem_prov, make_is_stop(r));
        auto& res = results[size_t(b)];
        tail_rows[size_t(b)] = base + res.committed_rows - 1;
        if (res.done) {
          stagings[size_t(b)]->source = nullptr;
        } else {
          crucible::inkling2::CommitInkling2PrefixTu(r.state, *stagings[size_t(b)], res.committed_rows, stream_.handle);
          if (r.state.pos <= dflash_->geom.max_context) {
            crucible::inkling2::DFlashBatchCommitReq cq{};
            cq.state = &(*r.dflash_state);
            cq.src_row0 = base;
            cq.count = res.committed_rows;
            cq.pos0 = r.state.pos - res.committed_rows;
            commit_reqs.push_back(cq);
          }
        }
      }
      if (!commit_reqs.empty()) {
        crucible::inkling2::CommitDFlashContextBatchTu(*dflash_, batch_cap.rows, commit_reqs, *draft_ws_,
                                                       stream_.handle);
      }

      const double dt = std::max(0.0, inkling2::SteadyNowSeconds() - t0);
      logit_view_->SetDevice(ws_.logits, unembed_stride, std::move(tail_rows));

      Events out;
      std::vector<uint64_t> to_close;
      for (int b = 0; b < B; ++b) {
        Inkling2GpuRequest& r = *reqs[size_t(b)];
        const auto& res = results[size_t(b)];
        r.decode_seconds += dt;
        if (res.proposed > 0) {
          r.has_draft = true;
          r.draft_proposed += res.proposed;
          r.draft_accepted += res.accepted_drafts;
          r.draft_steps += 1;
        }
        for (int tok : res.verified_tokens) {
          r.Commit(tok);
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
          to_close.push_back(r.id);
        }
      }
      for (uint64_t cid : to_close) Close(cid);
      return out;
    } catch (...) {
      if (stream_.handle) (void)hipStreamSynchronize(stream_.handle);
      for (auto& stg : verify_stagings_) {
        if (stg) stg->source = nullptr;
      }
      if (mutated) poisoned_ = true;
      throw;
    }
  }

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

  std::vector<int> Propose(Inkling2GpuRequest& r, int count, std::vector<int>* candidates) {
    if (!r.dflash_state) {
      return crucible::inkling2::RunInkling2MtpProposeTu(*mtp_dw_, *r.mtp_state, r.last_token, dw_,
          *mtp_ws_, &ws_, false, stream_.handle, count).draft_tokens;
    }
    crucible::inkling2::DFlashProposeOptions options;
    options.max_tokens = count;
    options.cand_ids = candidates;
    options.temperature = float(r.Active().temperature);
    // Share the target's keyed noise. Verification still uses the complete target distribution.
    options.seed = r.Active().seed;
    return crucible::inkling2::ProposeDFlashBlockTu(*dflash_, crucible::inkling2::DFlashTargetHeadFrom(dw_),
        &ws_, *r.dflash_state, *draft_ws_, r.last_token, r.state.pos, options, stream_.handle);
  }

  std::vector<float> ForwardAndWarm(Inkling2GpuRequest& r, const std::vector<int>& tokens,
                                    crucible::inkling2::ForwardLogitsMode mode) {
    auto* taps = r.mtp_state ? mtp_ws_.get() : nullptr;
    auto logits = crucible::inkling2::RunInkling2ForwardGraphTu(
        *r.graphs, dw_, tokens, r.state, ws_, true, stream_.handle, mode, taps, nullptr, Capture(r),
        crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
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

  Events EmitToken(Inkling2GpuRequest& r, int tok) {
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
    r.Commit(tok);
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

  Events EmitSampled(Inkling2GpuRequest& r, const float* row_logits, int vocab) {
    if (r.req.max_tokens <= 0) return EmitToken(r, 0);
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = inkling2::SampleInkling2Token(row_logits, vocab, r.Active(), r.penalties, draw_pos);
    return EmitToken(r, tok);
  }

  const crucible::inkling2::Inkling2DeviceWeights& dw_;
  const crucible::FamilyDeviceAblation* abl_ = nullptr;
  const crucible::inkling2::Inkling2DFlashDeviceWeights* dflash_ = nullptr;
  std::unique_ptr<crucible::inkling2::Inkling2DFlashDeviceWorkspace> draft_ws_;
  crucible::inkling2::DeviceArena draft_taps_;
  const crucible::inkling2::Inkling2MtpDeviceWeights* mtp_dw_ = nullptr;
  const bool tree_enabled_;
  crucible::inkling2::Inkling2DeviceWorkspace ws_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWorkspace> mtp_ws_;
  std::unique_ptr<crucible::inkling2::Inkling2VerifyStaging> staging_;
  std::vector<std::unique_ptr<crucible::inkling2::Inkling2VerifyStaging>> verify_stagings_;
  SessionInfo info_;
  Inkling2GpuLogitView* logit_view_ = nullptr;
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
  explicit Inkling2GpuEngine(const LoadConfig& config, const std::string& draft_path = {}, bool tree = false)
      : tree_(tree) {
    geom_ = inkling2::ResolveInkling2Geometry(config.checkpoint);
    try {
      static_assert(crucible::inkling2::kInkling2Mini.MaxRouteK() == crucible::kMaxRuntimeMoeTopK);
      const int max_top_k = geom_.MaxRouteK();
      const auto moe_cfg = crucible::MoeRoutingConfigFromEnv(geom_.top_k, geom_.n_experts, max_top_k);
      geom_.native_top_k = geom_.top_k;
      geom_.top_k = moe_cfg.top_k;
      geom_.moe_alpha_norm = moe_cfg.alpha_norm;
      if (moe_cfg.IsOverride() || moe_cfg.alpha_norm) {
        std::fprintf(stderr, "inkling2 moe routing: top_k=%d (native=%d) alpha_norm=%d\n",
                     geom_.top_k, geom_.native_top_k, geom_.moe_alpha_norm ? 1 : 0);
      }
    } catch (const std::invalid_argument& e) {
      throw Failure(CRUCIBLE_E_CONFIG, e.what());
    }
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
    try {
      const crucible::AblationGeometry abl_geom{geom_.layers, geom_.hidden, 0, false, "inkling2",
                                                geom_.LogicalApps(), /*allow_gated=*/true, /*allow_post_conv=*/true};
      ablation_ = crucible::LoadFamilyDeviceAblationFromEnv(abl_geom);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
    }
    info_.vocab = geom_.unpadded_vocab;
    info_.context = ctx;
    info_.prefill_rows = config.prefill_rows >= 0 ? config.prefill_rows : (crucible::NumericsExact() ? 256 : 2048);
    if (geom_.top_k != geom_.NativeTopK()) {
      info_.prefill_rows = crucible::inkling2::Inkling2MaxPrefillRowsForTopK(info_.prefill_rows, geom_.top_k);
    }
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
    info_.ablate_request = ablation_.has_value() && ablation_->request_mode;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<Inkling2GpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                &logit_view_, mtp_device_weights_.get(), dflash_.get(),
                                                ablation_ ? &(*ablation_) : nullptr, tree_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 GPU plugin: CopyLogits row range out of bounds");
    }
    if (rows == 0) return;
    const size_t vocab = size_t(info_.vocab);
    logit_view_.Materialize();
    if (!logit_view_.host_logits.empty()) {
      std::copy_n(logit_view_.host_logits.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
      return;
    }
    for (int r = 0; r < rows; ++r) {
      const int gpu_row = logit_view_.gpu_row_indices[size_t(first_row + r)];
      HIP_OK(hipMemcpy(dst + size_t(r) * vocab,
                       logit_view_.gpu_logits + size_t(gpu_row) * size_t(logit_view_.gpu_stride),
                       vocab * sizeof(float), hipMemcpyDeviceToHost));
    }
  }

  int LogitRows() const override {
    if (info_.vocab <= 0) return 0;
    if (!logit_view_.host_logits.empty()) return int(logit_view_.host_logits.size() / size_t(info_.vocab));
    if (logit_view_.gpu_logits != nullptr) return int(logit_view_.gpu_row_indices.size());
    return 0;
  }

 private:
  const bool tree_;
  crucible::inkling2::Inkling2Geometry geom_;
  std::unique_ptr<crucible::inkling2::Inkling2DeviceWeights> device_weights_;
  std::unique_ptr<crucible::inkling2::Inkling2DFlashDeviceWeights> dflash_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpDeviceWeights> mtp_device_weights_;
  std::optional<crucible::FamilyDeviceAblation> ablation_;
  EngineInfo info_;
  Inkling2GpuLogitView logit_view_;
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
      config, std::move(sink), [](const LoadConfig& lc, const std::string& draft_path, bool tree) {
        return std::make_unique<Inkling2GpuEngine>(lc, draft_path, tree);
      });
}

}  // namespace crucible::ffi
