// SPDX-License-Identifier: Apache-2.0
// Real gfx1151 HIP backend for libcrucible_muse_glimmer.so (crucible_plugin_v1 family "muse_glimmer").
// Supports Meta Muse-Glimmer-1.5-30B EXL3 (exl3-SC and standard exl3, K=2..8 + 2.5/3.5) and dense checkpoints,
// GPU LRU prefix caching, rollback/restore, multi-stream AR (C=1..8), linear DFlash2 (C=1..8),
// and 31-node --dflash-tree verification (both C=1 and batched C=2..8!).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/numerics.h"
#include "../model/muse_glimmer/gpu_arena.h"
#include "../model/muse_glimmer/gpu_state.h"
#include "../model/muse_glimmer/verify_plan.h"
#include "../runtime/batch_admission.h"
#include "muse_glimmer_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::muse_glimmer {

enum class ForwardLogitsMode : int {
  kSkipLogits = 0,
  kLastRowOnly = 1,
  kAllRows = 2,
};

struct MuseDFlashTapBuffer {
  const MuseGlimmerDFlashGeometry* geom = nullptr;
  float* rows = nullptr;
  int capacity = 0;
};

struct MuseForwardGraphs;
struct MuseDFlashGraphs;
size_t MuseGraphCapturesTu(const MuseForwardGraphs& forward, const MuseDFlashGraphs& draft);

MuseForwardGraphs* CreateMuseForwardGraphsTu();
void DestroyMuseForwardGraphsTu(MuseForwardGraphs* g);
void EvictMuseForwardGraphsKvTu(MuseForwardGraphs* g, const void* kv_base);

MuseDFlashGraphs* CreateMuseDFlashGraphsTu();
void DestroyMuseDFlashGraphsTu(MuseDFlashGraphs* g);
void EvictMuseDFlashGraphsRingTu(MuseDFlashGraphs* g, const void* ring_base);

std::vector<float> RunMuseForwardTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage, MuseDFlashTapBuffer taps, const dflash::TreePaths* tree, bool force_exact,
    MuseForwardGraphs* graphs, std::span<const VisionSpan> images = {});

std::vector<float> RunMuseVisionTu(const VisionDeviceWeights& device, VisionWorkspace& buf, MuseDeviceWorkspace& ws,
                                   int height, int width, std::span<const uint8_t> rgb, hipStream_t stream);

void RunMuseForwardOnDeviceTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage, MuseDFlashTapBuffer taps, const dflash::TreePaths* tree, bool force_exact,
    MuseForwardGraphs* graphs);

void RunMuseForwardSlotsOnDeviceTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens,
    const std::vector<MuseDeviceState*>& slots, const std::vector<MuseVerifyStaging*>& stagings,
    int rows_per_slot, MuseDeviceWorkspace& ws, bool bf16_act, hipStream_t stream,
    MuseDFlashTapBuffer taps, const std::vector<dflash::TreePaths>* trees, bool force_exact,
    MuseForwardGraphs* graphs);

void CompactMuseTreeTu(MuseDeviceState& st, MuseVerifyStaging& stage, MuseDFlashTapBuffer taps,
                       int tap_row_base, const dflash::TreePaths& paths, int last, hipStream_t stream);

void CommitMuseVerifyPrefixTu(MuseDeviceState& st, MuseVerifyStaging& stage, int keep, hipStream_t stream);

std::vector<int> SampleMuseLogitsGpuTu(
    MuseDeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream);

void CommitMuseDFlashContextTu(const MuseDFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                               MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, hipStream_t stream);

void ScatterMuseDFlashTapsSlotsTu(const float* d_src_taps, const std::vector<float*>& dst_rows,
                                  int feat_width, hipStream_t stream);

void CommitMuseDFlashContextBatchTu(const MuseDFlashDeviceWeights& w, const float* d_taps,
                                    const std::vector<DFlashBatchCommitReq>& reqs,
                                    MuseDFlashDeviceWorkspace& ws, hipStream_t stream);

std::vector<int> ProposeMuseDFlashBlockTu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, int anchor_token, int pos,
    const DFlashProposeOptions& opt, hipStream_t stream, MuseDFlashGraphs* graphs);

std::vector<std::vector<int>> ProposeMuseDFlashBatchTu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const std::vector<DFlashBatchSlotReq>& reqs, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
    std::vector<std::vector<int>>* out_cand_ids, std::vector<std::vector<float>>* out_q_rows,
    MuseDFlashGraphs* graphs);

}  // namespace crucible::muse_glimmer

namespace crucible::ffi {
namespace {

using muse_glimmer::DraftMode;

struct ForwardStream {
  hipStream_t handle = nullptr;
  ForwardStream() { HIP_OK(hipStreamCreate(&handle)); }
  ForwardStream(const ForwardStream&) = delete;
  ForwardStream& operator=(const ForwardStream&) = delete;
  ~ForwardStream() { HIP_OK_CLEANUP(hipStreamDestroy(handle)); }
};

constexpr auto kTargetKvFormat = crucible::muse_glimmer::KvFormat::kBf16;

struct MuseGpuRequest : muse_glimmer::MuseRequest<crucible::muse_glimmer::MuseDeviceState> {
  std::optional<crucible::muse_glimmer::MuseDFlashDeviceState> dflash_state;

  crucible::muse_glimmer::MuseDraftHistory draft_history;

  void ObserveDraft(const muse_glimmer::SpecVerifyResult& res, int cap, int block) {
    // Ignore terminal and truncated proposals, including stop and length tails.
    if (!res.done && res.proposed == std::min({cap, req.spec, block - 1})) {
      draft_history.Observe(res.accepted_drafts, cap < std::min(req.spec, block - 1) ? cap : 0);
    }
  }

  bool HasDraft() const noexcept { return bool(dflash_state); }

  MuseGpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r,
                 const crucible::muse_glimmer::MuseGlimmerGeometry& g, int ctx,
                 const crucible::muse_glimmer::MuseDFlashDeviceWeights* dflash)
      : MuseRequest(req_id, gen, std::move(r), g.vocab, g, ctx, kTargetKvFormat) {
    if (dflash && req.spec > 0 && ctx <= dflash->geom.max_context) {
      dflash_state.emplace(dflash->geom);
    }
  }
};

struct MuseGpuLogitView {
  std::vector<float> host_logits;
  const float* gpu_logits = nullptr;
  int gpu_stride = 0;
  std::vector<int> gpu_row_indices;

  void SetHost(std::vector<float> rows) {
    gpu_logits = nullptr;
    gpu_stride = 0;
    gpu_row_indices.clear();
    host_logits = std::move(rows);
  }
  void SetDevice(const float* base, int stride, std::vector<int> rows) {
    host_logits.clear();
    gpu_logits = base;
    gpu_stride = stride;
    gpu_row_indices = std::move(rows);
  }
  void Clear() {
    host_logits.clear();
    gpu_logits = nullptr;
    gpu_stride = 0;
    gpu_row_indices.clear();
  }
};

inline bool CanGpuSample(const crucible::sampling::Options& o) noexcept {
  if (o.Penalized()) return false;
  if (!o.HostDraw()) return true;
  if (crucible::NumericsExact()) return false;
  return o.temperature > 0.0 && static_cast<float>(o.temperature) > 0.0f &&
         o.top_k == 0 && o.top_p == 1.0 && o.min_p == 0.0;
}

inline int CheckGpuSampledToken(int tok) {
  if (tok == -1) throw std::invalid_argument("nonfinite model logits");
  if (tok < 0) throw std::invalid_argument("model logits have no finite value");
  return tok;
}

class MuseGlimmerGpuSession final : public muse_glimmer::MuseSessionBase {
 public:
  MuseGlimmerGpuSession(const crucible::muse_glimmer::MuseDeviceWeights& dw, int slots, int context,
                        int prefill_rows, int cache_mib, MuseGpuLogitView* logit_view,
                        const crucible::muse_glimmer::MuseDFlashDeviceWeights* dflash, DraftMode mode, uint64_t reserve,
                        const crucible::muse_glimmer::VisionDeviceWeights* vision)
      : vision_(vision), dw_(dw),
        dflash_(dflash),
        tree_enabled_(mode == DraftMode::Tree && dflash != nullptr),
        adaptive_width_(mode == DraftMode::Adaptive && dflash != nullptr && !crucible::NumericsExact()),
        ws_(dw.geom,
            std::max({prefill_rows, VerifyCapacity(),
                      (dflash ? std::min(std::max(1, slots), crucible::muse_glimmer::kMaxSlotBatch) : 1) *
                          VerifyCapacity()}),
            std::max({VerifyCapacity(),
                      (dflash ? std::min(std::max(1, slots), crucible::muse_glimmer::kMaxSlotBatch) : 1) *
                          VerifyCapacity()}),
            dw.lm_head.out_dim),
        prefix_cache_(cache_mib > 0 ? size_t(cache_mib) * 1024u * 1024u : 0u),
        reserve_(reserve),
        info_{slots, context, prefill_rows, prefill_rows},
        logit_view_(logit_view),
        forward_graphs_(crucible::muse_glimmer::CreateMuseForwardGraphsTu(),
                        crucible::muse_glimmer::DestroyMuseForwardGraphsTu),
        dflash_graphs_(dflash ? crucible::muse_glimmer::CreateMuseDFlashGraphsTu() : nullptr,
                       crucible::muse_glimmer::DestroyMuseDFlashGraphsTu) {
    crucible::muse_glimmer::ReserveFp16Tile(ws_, dw_, crucible::NumericsExact());
    if (vision_) {
      ws_.vision = &vision_->tower.geom;
      vision_ws_ = std::make_unique<crucible::muse_glimmer::VisionWorkspace>(
          vision_->tower.geom, context, [&](size_t bytes) {
            if (reserve_ && !muse_glimmer::FitsHostReserve(AvailableHostMemoryForStart().value_or(0), bytes, reserve_)) {
              throw Failure(CRUCIBLE_E_REFUSED, "Muse-Glimmer vision workspace exceeds the host reserve");
            }
          });
    }
    if (dflash_) {
      const auto& g = dflash_->geom;
      const int max_b = std::min(std::max(1, slots), crucible::muse_glimmer::kMaxSlotBatch);
      draft_ws_ = std::make_unique<crucible::muse_glimmer::MuseDFlashDeviceWorkspace>(g, 256, max_b);
      draft_taps_ = crucible::muse_glimmer::DeviceArena(crucible::muse_glimmer::CheckedMul3(
          size_t(ws_.max_tokens), size_t(g.FeatureWidth()), sizeof(float)));
      verify_stagings_.reserve(size_t(max_b));
      for (int i = 0; i < max_b; ++i) {
        verify_stagings_.push_back(std::make_unique<crucible::muse_glimmer::MuseVerifyStaging>(
            dw_.geom, VerifyCapacity(), kTargetKvFormat));
      }
      staging_ = std::make_unique<crucible::muse_glimmer::MuseVerifyStaging>(
          dw_.geom, VerifyCapacity(), kTargetKvFormat);
    }
  }

  ~MuseGlimmerGpuSession() override {
    if (stream_.handle) HIP_OK_CLEANUP(hipStreamSynchronize(stream_.handle));
    forward_graphs_.reset();
    dflash_graphs_.reset();
    if (logit_view_ && logit_view_->gpu_logits == ws_.logits) logit_view_->Clear();
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request, std::vector<muse_glimmer::MuseImage> images) override {
    if (!images.empty() && !vision_) throw Failure(CRUCIBLE_E_REFUSED, "muse_glimmer: vision is disabled");
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "muse_glimmer GPU session: all slots are busy");
    }
    const int slot_ctx = muse_glimmer::ResolveSlotContext(request, info_.context);
    muse_glimmer::ValidateOpenRequest(request, dw_.geom.vocab, slot_ctx);
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: duplicate request id");
    }
    const uint64_t gen = next_generation_++;
    auto it = requests_.try_emplace(id, id, gen, request, dw_.geom, slot_ctx, dflash_).first;
    auto& r = it->second;
    r.images = std::move(images);

    if (prefix_cache_.max_bytes > 0 && r.req.cache_control == "auto" && r.req.ids.size() >= 2) {
      const double t0 = muse_glimmer::SteadyNowSeconds();
      auto* df_ptr = r.dflash_state ? &(*r.dflash_state) : nullptr;
      const int restored = prefix_cache_.RestoreBestPrefix(r.req.tenant, r.req.ids, r.state, df_ptr, stream_.handle);
      if (restored > 0) {
        HIP_OK(hipStreamSynchronize(stream_.handle));
        r.cached_tokens = restored;
        r.kv_tokens.assign(r.req.ids.begin(), r.req.ids.begin() + restored);
        r.last_captured_len = size_t(restored);
        r.cache_bytes = prefix_cache_.used_bytes;
        r.restore_seconds = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
      }
    }

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = uint64_t(r.cached_tokens);
    return {ev};
  }

  Events PrefillChunk(uint64_t id, size_t& cursor) override {
    auto& r = PrefillRequest(requests_, id);
    const double t0 = muse_glimmer::SteadyNowSeconds();
    const int vocab = dw_.geom.vocab;
    const auto slice = r.NextPrefillChunk(info_.pass_rows);
    const bool is_last = size_t(r.state.pos) + slice.size() == r.req.ids.size();
    try {
      const auto mode = is_last ? crucible::muse_glimmer::ForwardLogitsMode::kLastRowOnly
                                : crucible::muse_glimmer::ForwardLogitsMode::kSkipLogits;
      const auto spans = r.ChunkImages(slice.size(), dw_.geom.hidden, [&](const muse_glimmer::MuseImage& img) {
        return crucible::muse_glimmer::RunMuseVisionTu(*vision_, *vision_ws_, ws_, img.height, img.width, img.rgb,
                                                       stream_.handle);
      });
      auto logits = ForwardAndWarm(r, slice, mode, spans);
      r.ReleaseConsumedImages();
      r.AppendKv(slice);
      r.prefill_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
      cursor = size_t(r.state.pos);
      if (!is_last) return {};

      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("muse_glimmer GPU prefill: unexpected last-row logits size");
      }
      logit_view_->SetHost(logits);
      r.prefilled = true;
      CaptureSnapshot(r);
      return EmitSampled(r, logits.data(), vocab);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer GPU session: session is poisoned");
    ValidateStepIds(ids);
    const int vocab = dw_.geom.vocab;
    const int stride = dw_.lm_head.out_dim;
    const size_t max_b = size_t(std::min({crucible::muse_glimmer::kMaxSlotBatch, ws_.max_tokens, ws_.max_logit_rows}));
    bool all_gpu_sample = (ids.size() <= max_b);
    for (uint64_t gid : ids) {
      if (!CanGpuSample(requests_.at(gid).sampling_opts)) {
        all_gpu_sample = false;
        break;
      }
    }

    bool mutated = false;
    try {
      if (all_gpu_sample && ids.size() == 1) {
        MuseGpuRequest& r = requests_.at(ids[0]);
        const double t0 = muse_glimmer::SteadyNowSeconds();
        mutated = true;
        const int tok_in[1] = {r.last_token};
        crucible::muse_glimmer::RunMuseForwardOnDeviceTu(
            dw_, tok_in, r.state, ws_, /*bf16_act=*/false, stream_.handle,
            crucible::muse_glimmer::ForwardLogitsMode::kAllRows, nullptr, Capture(r), nullptr, false,
            forward_graphs_.get());
        const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
        const uint64_t seed = r.sampling_opts.seed;
        const float temp = float(r.sampling_opts.temperature);
        const auto drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
            ws_, 1, vocab, stride, &seed, &draw_pos, &temp, temp > 0.0f, stream_.handle);
        if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, 1);
        r.kv_tokens.push_back(r.last_token);
        r.decode_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
        logit_view_->SetDevice(ws_.logits, stride, {0});
        return EmitToken(r, CheckGpuSampledToken(drawn[0]));
      }

      if (all_gpu_sample && ids.size() >= 2) {
        const int B = int(ids.size());
        std::vector<MuseGpuRequest*> group;
        std::vector<int> tokens;
        std::vector<crucible::muse_glimmer::MuseDeviceState*> states;
        std::array<uint64_t, crucible::muse_glimmer::kMaxSlotBatch> seeds{}, positions{};
        std::array<float, crucible::muse_glimmer::kMaxSlotBatch> temps{};
        bool any_sampled = false, any_dflash = false;
        for (int b = 0; b < B; ++b) {
          MuseGpuRequest& r = requests_.at(ids[size_t(b)]);
          group.push_back(&r);
          tokens.push_back(r.last_token);
          states.push_back(&r.state);
          seeds[size_t(b)] = r.sampling_opts.seed;
          positions[size_t(b)] = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
          temps[size_t(b)] = float(r.sampling_opts.temperature);
          any_sampled |= (temps[size_t(b)] > 0.0f);
          any_dflash |= (r.dflash_state.has_value() && r.req.spec > 0);
        }
        crucible::muse_glimmer::MuseDFlashTapBuffer batch_cap{};
        if (any_dflash && dflash_) {
          batch_cap = {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
        }
        const double t0 = muse_glimmer::SteadyNowSeconds();
        mutated = true;
        crucible::muse_glimmer::RunMuseForwardSlotsOnDeviceTu(
            dw_, tokens, states, {}, 1, ws_, /*bf16_act=*/false, stream_.handle, batch_cap, nullptr, false,
            forward_graphs_.get());
        const auto drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
            ws_, B, vocab, stride, seeds.data(), positions.data(), temps.data(), any_sampled, stream_.handle);
        const double dt = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
        std::vector<int> row_indices(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) row_indices[size_t(b)] = b;
        logit_view_->SetDevice(ws_.logits, stride, std::move(row_indices));

        for (int b = 0; b < B; ++b) group[size_t(b)]->kv_tokens.push_back(group[size_t(b)]->last_token);
        if (batch_cap.geom) ScatterPendingTaps(ids, batch_cap);
        Events out;
        for (int b = 0; b < B; ++b) {
          group[size_t(b)]->decode_seconds += dt;
          Events sub = EmitToken(*group[size_t(b)], CheckGpuSampledToken(drawn[size_t(b)]));
          out.insert(out.end(), sub.begin(), sub.end());
        }
        return out;
      }

      // Host-sampled fallback (top_k / top_p / min_p / penalties or > max_b): batch target forward, sample on host.
      Events out;
      std::vector<float> agg_logits;
      for (size_t off = 0; off < ids.size(); off += max_b) {
        const size_t n = std::min(max_b, ids.size() - off);
        std::vector<uint64_t> sub_ids(ids.begin() + std::ptrdiff_t(off), ids.begin() + std::ptrdiff_t(off + n));
        std::vector<int> tokens;
        std::vector<crucible::muse_glimmer::MuseDeviceState*> states;
        bool any_dflash = false;
        for (uint64_t gid : sub_ids) {
          auto& r = requests_.at(gid);
          tokens.push_back(r.last_token);
          states.push_back(&r.state);
          any_dflash |= (r.dflash_state.has_value() && r.req.spec > 0);
        }
        crucible::muse_glimmer::MuseDFlashTapBuffer batch_cap{};
        if (any_dflash && dflash_) {
          batch_cap = {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
        }
        const double t0 = muse_glimmer::SteadyNowSeconds();
        mutated = true;
        if (n == 1) {
          auto& r = requests_.at(sub_ids[0]);
          auto row = ForwardAndWarm(r, tokens, crucible::muse_glimmer::ForwardLogitsMode::kAllRows);
          r.kv_tokens.push_back(r.last_token);
          r.decode_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
          agg_logits.insert(agg_logits.end(), row.begin(), row.end());
          auto evs = EmitSampled(r, row.data(), vocab);
          out.insert(out.end(), evs.begin(), evs.end());
        } else {
          crucible::muse_glimmer::RunMuseForwardSlotsOnDeviceTu(
              dw_, tokens, states, {}, 1, ws_, /*bf16_act=*/false, stream_.handle, batch_cap, nullptr, false,
              forward_graphs_.get());
          std::vector<float> rows(n * size_t(vocab));
          for (size_t k = 0; k < n; ++k) {
            HIP_OK(hipMemcpyAsync(rows.data() + k * size_t(vocab), ws_.logits + k * size_t(stride),
                                  size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost, stream_.handle));
          }
          HIP_OK(hipStreamSynchronize(stream_.handle));
          const double dt = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
          agg_logits.insert(agg_logits.end(), rows.begin(), rows.end());
          for (size_t k = 0; k < n; ++k) {
            auto& r = requests_.at(sub_ids[k]);
            r.kv_tokens.push_back(r.last_token);
          }
          if (batch_cap.geom) ScatterPendingTaps(sub_ids, batch_cap);
          for (size_t k = 0; k < n; ++k) {
            auto& r = requests_.at(sub_ids[k]);
            r.decode_seconds += dt;
            auto evs = EmitSampled(r, rows.data() + k * size_t(vocab), vocab);
            out.insert(out.end(), evs.begin(), evs.end());
          }
        }
      }
      logit_view_->SetHost(std::move(agg_logits));
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer GPU session: session is poisoned");
    ValidateStepIds(ids);
    if (!dflash_) return Step(ids);
    if (ids.size() == 1) {
      return requests_.at(ids[0]).HasDraft() ? SpecStep(ids[0]) : Step(ids);
    }

    // Batched multi-stream DFlash2 (B = 2..8): supports BOTH linear AND 31-node --dflash-tree!
    // On dense 30B, C=4 tree = 128 rows in ONE Exl3Wmma128 weight read!
    if (!crucible::NumericsExact() && ids.size() >= 2 &&
        ids.size() <= size_t(crucible::muse_glimmer::kMaxSlotBatch) &&
        ids.size() <= verify_stagings_.size()) {
      const int B = int(ids.size());
      const int block = dflash_->geom.block_size;
      const bool try_tree = tree_enabled_ && (B * dflash::kTreeRows <= ws_.max_tokens) &&
                            (B * dflash::kTreeRows <= ws_.max_logit_rows) &&
                            (B * dflash::kTreeRows <= crucible::muse_glimmer::kSampleMaxRows);
      const bool try_lin = (B * block <= ws_.max_tokens) && (B * block <= ws_.max_logit_rows) &&
                           (B * block <= crucible::muse_glimmer::kSampleMaxRows);
      if (try_tree || try_lin) {
        bool all_tree = try_tree;
        bool all_lin = try_lin;
        // A linear batch can use the same host sampler as a solo step. Keep mixed
        // CPU/GPU sampling, penalties and host-sampled trees on the serial path.
        const bool gpu_sample = CanGpuSample(requests_.at(ids.front()).sampling_opts);
        crucible::muse_glimmer::MuseDraftWidth width;
        for (uint64_t id : ids) {
          const auto& r = requests_.at(id);
          const int remaining = r.req.max_tokens - r.generated;
          const int room_ctx = r.state.max_ctx - r.state.pos;
          const int draft_room = dflash_->geom.max_context - r.state.pos;
          if (!r.dflash_state || r.req.spec <= 0 || remaining <= 1 || block > draft_room ||
              CanGpuSample(r.sampling_opts) != gpu_sample ||
              (!gpu_sample && (tree_enabled_ || r.sampling_opts.Penalized()))) {
            all_tree = false;
            all_lin = false;
            break;
          }
          if (room_ctx < dflash::kTreeRows) all_tree = false;
          if (room_ctx < block) all_lin = false;
          if (adaptive_width_ && !gpu_sample) width.Include(r.draft_history, std::min(r.req.spec, block - 1));
        }
        if (all_tree) return BatchedDFlashTreeStep(ids);
        if (all_lin) return BatchedDFlashLinearStep(ids, gpu_sample, width.Cap(draft_costs_[B]));
      }
    }

    // Fallback: serial SpecStep per slot.
    Events out;
    std::vector<float> agg_logits;
    const size_t vocab = size_t(dw_.geom.vocab);
    for (uint64_t id : ids) {
      Events sub = requests_.at(id).HasDraft() ? SpecStepImpl(id, false) : Step({id});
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

  Events SpecStep(uint64_t id) override { return SpecStepImpl(id, adaptive_width_); }

  Events SpecStepImpl(uint64_t id, bool adapt) {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: unknown request");
    MuseGpuRequest& r = it->second;
    if (!r.prefilled) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: request not prefilled");
    if (!dflash_ || !staging_ || !r.HasDraft() || r.req.spec <= 0) return Step({id});

    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.state.max_ctx - r.state.pos;
    const int block = dflash_->geom.block_size;
    const int draft_room = dflash_->geom.max_context - r.state.pos;
    if (remaining <= 1 || room_ctx <= 1 || block > draft_room) return Step({id});

    adapt = adapt && !CanGpuSample(r.sampling_opts) && !r.sampling_opts.Penalized();
    crucible::muse_glimmer::MuseDraftWidth width;
    if (adapt) width.Include(r.draft_history, std::min(r.req.spec, block - 1));
    const int cap = width.Cap(draft_costs_[1]);
    const int max_drafts = std::min({r.req.spec, cap, remaining - 1,
                                     room_ctx - 1, block - 1});
    if (max_drafts <= 0) return Step({id});

    auto is_stop = [&](int tok) { return r.IsStop(dw_.geom, tok); };
    const double t0 = muse_glimmer::SteadyNowSeconds();
    bool mutated = false;
    try {
      if (r.dflash_state->pending_count > 0) mutated = true;
      FlushPendingDraft(r);
      const auto timer = adapt ? StartDraftTimer() : DraftTimer{};

      const bool use_tree = tree_enabled_ && room_ctx >= dflash::kTreeRows && !r.penalties.Active();
      std::vector<int> candidates;
      crucible::muse_glimmer::DFlashProposeOptions popt{};
      popt.max_tokens = max_drafts;
      popt.cand_ids = use_tree ? &candidates : nullptr;
      popt.temperature = float(r.sampling_opts.temperature);
      popt.seed = r.sampling_opts.seed;
      const auto proposal = crucible::muse_glimmer::ProposeMuseDFlashBlockTu(
          *dflash_, dw_, &ws_, *r.dflash_state, *draft_ws_, r.last_token, r.state.pos, popt, stream_.handle,
          dflash_graphs_.get());
      const auto drafts = muse_glimmer::TrimSpecDrafts(proposal, max_drafts, dw_.geom.vocab, is_stop);
      if (drafts.empty()) return Step({id});

      mutated = true;
      const int vocab = dw_.geom.vocab;
      const int stride = dw_.lm_head.out_dim;
      muse_glimmer::SpecVerifyResult res;

      if (use_tree) {
        const auto tree = dflash::Plan(r.last_token, drafts, candidates, dflash_->geom.selector_top_k);
        res = VerifyTreeSingle(r, tree, remaining, stride, is_stop);
        r.decode_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
      } else {
        std::vector<int> verify_tokens;
        verify_tokens.reserve(1 + drafts.size());
        verify_tokens.push_back(r.last_token);
        verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());
        const int n_ver = int(verify_tokens.size());

        if (CanGpuSample(r.sampling_opts)) {
          crucible::muse_glimmer::RunMuseForwardOnDeviceTu(
              dw_, verify_tokens, r.state, ws_, /*bf16_act=*/false, stream_.handle,
              crucible::muse_glimmer::ForwardLogitsMode::kAllRows, staging_.get(), Capture(r), nullptr, false,
              forward_graphs_.get());
          std::array<uint64_t, crucible::muse_glimmer::kSampleMaxRows> seeds{}, positions{};
          std::array<float, crucible::muse_glimmer::kSampleMaxRows> temps{};
          const bool sampled = r.FillVerifyParams(n_ver, seeds.data(), positions.data(), temps.data());
          const auto drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
              ws_, n_ver, vocab, stride, seeds.data(), positions.data(), temps.data(), sampled, stream_.handle);
          auto draw_row = [&](size_t row, const float*, int) { return CheckGpuSampledToken(drawn[row]); };
          auto noop = [](int) {};
          res = muse_glimmer::VerifyDraftRows(drafts, ws_.logits, vocab, remaining, draw_row, noop, noop, is_stop);
          CommitLinearVerify(r, verify_tokens, res);
          r.decode_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
          logit_view_->SetDevice(ws_.logits, stride, {res.committed_rows - 1});
        } else {
          const auto verify_logits = crucible::muse_glimmer::RunMuseForwardTu(
              dw_, verify_tokens, r.state, ws_, /*bf16_act=*/false, stream_.handle,
              crucible::muse_glimmer::ForwardLogitsMode::kAllRows, staging_.get(), Capture(r), nullptr, false,
              forward_graphs_.get());
          res = r.VerifyHostDraftRows(drafts, verify_logits.data(), vocab, remaining, is_stop);
          CommitLinearVerify(r, verify_tokens, res);
          const double dt = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
          if (adapt) {
            r.ObserveDraft(res, cap, block);
            if (res.proposed == cap) RecordDraftCost(1, cap, timer);
          }
          r.decode_seconds += dt;
          const float* tail = verify_logits.data() + size_t(res.committed_rows - 1) * size_t(vocab);
          logit_view_->SetHost(std::vector<float>(tail, tail + vocab));
        }
      }

      return EmitSpecResult(r, res);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override {
    auto it = requests_.find(id);
    if (it == requests_.end()) return;
    auto cleanup = [&]() {
      if (stream_.handle) (void)hipStreamSynchronize(stream_.handle);
      crucible::muse_glimmer::EvictMuseForwardGraphsKvTu(forward_graphs_.get(), it->second.state.kv_arena.base);
      if (it->second.dflash_state) {
        crucible::muse_glimmer::EvictMuseDFlashGraphsRingTu(dflash_graphs_.get(), it->second.dflash_state->arena.base);
      }
      requests_.erase(it);
    };
    try {
      CaptureSnapshot(it->second);
    } catch (...) {
      poisoned_ = true;
      cleanup();
      throw;
    }
    cleanup();
  }

 private:
  bool ShouldCaptureTurnEnd(const MuseGpuRequest& r) const noexcept {
    return prefix_cache_.max_bytes > 0 && !poisoned_ && r.prefilled && r.req.cache_control != "bypass";
  }

  void CaptureSnapshot(MuseGpuRequest& r) {
    if (!ShouldCaptureTurnEnd(r)) return;
    if (r.kv_tokens.empty() || r.kv_tokens.size() != size_t(r.state.pos)) return;
    if (r.kv_tokens.size() <= r.last_captured_len) return;
    const double ct0 = muse_glimmer::SteadyNowSeconds();
    if (r.dflash_state && r.dflash_state->pending_count > 0) FlushPendingDraft(r);
    auto* df_ptr = r.dflash_state ? &(*r.dflash_state) : nullptr;
    if (reserve_) {
      const auto* geom = df_ptr && df_ptr->end == r.state.pos ? &df_ptr->geom : nullptr;
      const size_t bytes = prefix_cache_.SnapshotBytes(r.state.geom, r.state.pos, r.state.kv_format, geom);
      const size_t need = crucible::muse_glimmer::CheckedAddBytes(bytes, r.kv_tokens.size() * sizeof(int));
      if (!muse_glimmer::FitsHostReserve(AvailableHostMemory().value_or(0), need, reserve_)) {
        // FlushPendingDraft can still own the request buffers when a capture is skipped.
        HIP_OK(hipStreamSynchronize(stream_.handle));
        return;
      }
    }
    prefix_cache_.Capture(r.req.tenant, r.kv_tokens, r.state, df_ptr, stream_.handle,
                          /*refresh=*/(r.req.cache_control == "refresh"));
    HIP_OK(hipStreamSynchronize(stream_.handle));
    r.cache_bytes = prefix_cache_.used_bytes;
    r.last_captured_len = r.kv_tokens.size();
    r.capture_seconds += std::max(0.0, muse_glimmer::SteadyNowSeconds() - ct0);
  }

  void CommitLinearVerify(MuseGpuRequest& r, std::span<const int> verify_tokens,
                          const muse_glimmer::SpecVerifyResult& res) {
    if (!res.done || ShouldCaptureTurnEnd(r)) {
      crucible::muse_glimmer::CommitMuseVerifyPrefixTu(r.state, *staging_, res.committed_rows, stream_.handle);
      if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, res.committed_rows);
      r.AppendKv(verify_tokens.first(size_t(res.committed_rows)));
    } else {
      staging_->source = nullptr;
    }
  }
  int VerifyCapacity() const noexcept {
    return tree_enabled_ ? dflash::kTreeRows : (muse_glimmer::kMuseMaxSpecDrafts + 1);
  }

  crucible::muse_glimmer::MuseDFlashTapBuffer Capture(const MuseGpuRequest& r) const noexcept {
    if (!r.dflash_state) return {};
    return {&dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
  }

  struct DraftTimer {
    size_t captures;
    double start;
  };

  DraftTimer StartDraftTimer() {
    // Keep pending prefill/commit work out of the controller's sample.
    HIP_OK(hipStreamSynchronize(stream_.handle));
    return {crucible::muse_glimmer::MuseGraphCapturesTu(*forward_graphs_, *dflash_graphs_),
            muse_glimmer::SteadyNowSeconds()};
  }

  void RecordDraftCost(int batch, int cap, DraftTimer timer) {
    if (timer.captures == crucible::muse_glimmer::MuseGraphCapturesTu(*forward_graphs_, *dflash_graphs_)) {
      draft_costs_[batch].Observe(cap, muse_glimmer::SteadyNowSeconds() - timer.start);
    }
  }

  void FlushPendingDraft(MuseGpuRequest& r) {
    if (!r.dflash_state || r.dflash_state->pending_count <= 0) return;
    auto& ds = *r.dflash_state;
    crucible::muse_glimmer::CommitMuseDFlashContextTu(
        *dflash_, ds.pending_taps, ds.pending_count, ds.pending_pos0, ds, *draft_ws_, stream_.handle);
    ds.ClearPending();
  }

  void CommitDraft(MuseGpuRequest& r, int rows, int tap_row_base = 0) {
    FlushPendingDraft(r);
    const size_t fw = size_t(dflash_->geom.FeatureWidth());
    crucible::muse_glimmer::CommitMuseDFlashContextTu(
        *dflash_, Capture(r).rows + size_t(tap_row_base) * fw, rows, r.state.pos - rows,
        *r.dflash_state, *draft_ws_, stream_.handle);
  }

  void ScatterPendingTaps(const std::vector<uint64_t>& ids, crucible::muse_glimmer::MuseDFlashTapBuffer batch_cap) {
    std::vector<float*> dst_rows(ids.size(), nullptr);
    std::vector<MuseGpuRequest*> to_flush;
    bool any_scatter = false;
    for (size_t k = 0; k < ids.size(); ++k) {
      auto it = requests_.find(ids[k]);
      if (it == requests_.end()) continue;
      auto& lr = it->second;
      if (lr.dflash_state && lr.req.spec > 0 && lr.state.pos <= dflash_->geom.max_context) {
        auto& ds = *lr.dflash_state;
        const int tok_pos = lr.state.pos - 1;
        if (ds.pending_count > 0 && ds.pending_pos0 + ds.pending_count != tok_pos) FlushPendingDraft(lr);
        dst_rows[k] = ds.EnsurePendingRow(tok_pos);
        any_scatter = true;
        if (ds.pending_count >= crucible::muse_glimmer::MuseDFlashDeviceState::kPendingCap) {
          to_flush.push_back(&lr);
        }
      }
    }
    if (any_scatter) {
      crucible::muse_glimmer::ScatterMuseDFlashTapsSlotsTu(
          batch_cap.rows, dst_rows, dflash_->geom.FeatureWidth(), stream_.handle);
    }
    for (MuseGpuRequest* lr : to_flush) FlushPendingDraft(*lr);
  }

  muse_glimmer::SpecVerifyResult VerifyTreeSingle(MuseGpuRequest& r, const dflash::Tree& tree,
                                                  int remaining, int stride, const auto& is_stop) {
    const auto paths = dflash::Layout(tree);
    const auto taps = Capture(r);
    const int vocab = dw_.geom.vocab;
    const bool device = CanGpuSample(r.sampling_opts);
    const auto inputs = tree.Inputs();
    crucible::muse_glimmer::RunMuseForwardOnDeviceTu(
        dw_, inputs, r.state, ws_, /*bf16_act=*/false, stream_.handle,
        crucible::muse_glimmer::ForwardLogitsMode::kAllRows, staging_.get(), taps, &paths, false,
        forward_graphs_.get());

    std::vector<int> drawn;
    std::vector<float> host_row(device ? 0 : size_t(vocab));
    const uint64_t base_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    if (device) {
      std::array<uint64_t, dflash::kTreeRows> seeds{}, positions{};
      std::array<float, dflash::kTreeRows> temps{};
      for (int i = 0; i < tree.count; ++i) {
        seeds[size_t(i)] = r.sampling_opts.seed;
        positions[size_t(i)] = base_pos + uint64_t(paths.depth[i]);
        temps[size_t(i)] = float(r.sampling_opts.temperature);
      }
      drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
          ws_, tree.count, vocab, stride, seeds.data(), positions.data(), temps.data(),
          r.sampling_opts.temperature > 0.0, stream_.handle);
    }
    auto draw = [&](int row, int depth) -> int {
      if (device) return CheckGpuSampledToken(drawn[size_t(row)]);
      HIP_OK(hipMemcpyAsync(host_row.data(), ws_.logits + size_t(row) * stride,
                            size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost, stream_.handle));
      HIP_OK(hipStreamSynchronize(stream_.handle));
      return muse_glimmer::SampleMuseToken(host_row.data(), vocab, r.sampling_opts, r.penalties,
                                           base_pos + uint64_t(depth));
    };

    muse_glimmer::SpecVerifyResult res;
    res.proposed = int(tree.count) - 1;
    const int last = dflash::Walk(tree, draw, [&](int token, bool matched) {
      res.verified_tokens.push_back(token);
      res.accepted_drafts += matched ? 1 : 0;
      res.stopped = is_stop(token);
      res.done = res.stopped || int(res.verified_tokens.size()) >= remaining;
      return res.done;
    });
    res.committed_rows = paths.depth[last] + 1;
    if (!res.done || ShouldCaptureTurnEnd(r)) {
      crucible::muse_glimmer::CompactMuseTreeTu(r.state, *staging_, taps, 0, paths, last, stream_.handle);
      crucible::muse_glimmer::CommitMuseVerifyPrefixTu(r.state, *staging_, res.committed_rows, stream_.handle);
      if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, res.committed_rows);
      r.AppendTreeKv(tree, paths, last);
    } else {
      staging_->source = nullptr;
    }
    logit_view_->SetDevice(ws_.logits, stride, {last});
    return res;
  }

  Events BatchedDFlashLinearStep(const std::vector<uint64_t>& ids, bool gpu_sample, int cap) {
    const int B = int(ids.size());
    const int vocab = dw_.geom.vocab;
    const int stride = dw_.lm_head.out_dim;
    const int block = dflash_->geom.block_size;
    const double t0 = muse_glimmer::SteadyNowSeconds();
    bool mutated = false;
    try {
      std::vector<MuseGpuRequest*> reqs(size_t(B), nullptr);
      std::vector<crucible::muse_glimmer::DFlashBatchSlotReq> dreqs(static_cast<size_t>(B));
      std::vector<int> max_drafts(size_t(B), 0);
      for (int b = 0; b < B; ++b) {
        auto& r = requests_.at(ids[size_t(b)]);
        reqs[size_t(b)] = &r;
        if (r.dflash_state->pending_count > 0) mutated = true;
        FlushPendingDraft(r);
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.state.max_ctx - r.state.pos;
        max_drafts[size_t(b)] = std::min({r.req.spec, cap,
                                          remaining - 1, room_ctx - 1, block - 1});
        dreqs[size_t(b)] = {&(*r.dflash_state), r.last_token, r.state.pos, max_drafts[size_t(b)],
                            float(r.sampling_opts.temperature), r.sampling_opts.seed};
      }
      const bool adapt = adaptive_width_ && !gpu_sample;
      const auto timer = adapt ? StartDraftTimer() : DraftTimer{};
      const auto proposals = crucible::muse_glimmer::ProposeMuseDFlashBatchTu(
          *dflash_, dw_, &ws_, dreqs, *draft_ws_, stream_.handle, nullptr, nullptr, dflash_graphs_.get());
      std::vector<std::vector<int>> drafts(static_cast<size_t>(B));
      int max_d = 0;
      for (int b = 0; b < B; ++b) {
        auto is_stop = [&](int tok) { return reqs[size_t(b)]->IsStop(dw_.geom, tok); };
        drafts[size_t(b)] = muse_glimmer::TrimSpecDrafts(proposals[size_t(b)], max_drafts[size_t(b)], vocab, is_stop);
        max_d = std::max(max_d, int(drafts[size_t(b)].size()));
      }
      if (max_d <= 0) return Step(ids);

      const int kv_rows = 1 + max_d;
      const int n_total = B * kv_rows;
      std::vector<int> verify_tokens(size_t(n_total), 0);
      std::vector<crucible::muse_glimmer::MuseDeviceState*> states(size_t(B), nullptr);
      std::vector<crucible::muse_glimmer::MuseVerifyStaging*> stagings(size_t(B), nullptr);
      std::array<uint64_t, crucible::muse_glimmer::kSampleMaxRows> seeds{}, positions{};
      std::array<float, crucible::muse_glimmer::kSampleMaxRows> temps{};
      bool any_sampled = false;
      for (int b = 0; b < B; ++b) {
        auto& r = *reqs[size_t(b)];
        states[size_t(b)] = &r.state;
        stagings[size_t(b)] = verify_stagings_[size_t(b)].get();
        const int base = b * kv_rows;
        verify_tokens[size_t(base)] = r.last_token;
        for (int t = 0; t < int(drafts[size_t(b)].size()); ++t) verify_tokens[size_t(base + 1 + t)] = drafts[size_t(b)][size_t(t)];
        for (int t = 1 + int(drafts[size_t(b)].size()); t < kv_rows; ++t) verify_tokens[size_t(base + t)] = r.last_token;
        if (gpu_sample) {
          any_sampled |= r.FillVerifyParams(kv_rows, seeds.data() + base, positions.data() + base, temps.data() + base);
        }
      }

      mutated = true;
      const crucible::muse_glimmer::MuseDFlashTapBuffer batch_cap{
          &dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
      crucible::muse_glimmer::RunMuseForwardSlotsOnDeviceTu(
          dw_, verify_tokens, states, stagings, kv_rows, ws_, /*bf16_act=*/false, stream_.handle,
          batch_cap, nullptr, false, forward_graphs_.get());
      std::vector<int> drawn;
      if (gpu_sample) {
        drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
            ws_, n_total, vocab, stride, seeds.data(), positions.data(), temps.data(), any_sampled, stream_.handle);
      } else {
        // Strip any LM head padding and synchronize once for the whole batch.
        // Reserve once on first use so vector growth stays within the UMA estimate.
        host_verify_logits_.reserve(verify_stagings_.size() * block * vocab);
        host_verify_logits_.resize(size_t(n_total) * vocab);
        const size_t width = size_t(vocab) * sizeof(float);
        HIP_OK(hipMemcpy2DAsync(host_verify_logits_.data(), width, ws_.logits, size_t(stride) * sizeof(float),
                                width, n_total, hipMemcpyDeviceToHost, stream_.handle));
        HIP_OK(hipStreamSynchronize(stream_.handle));
      }

      std::vector<muse_glimmer::SpecVerifyResult> results(static_cast<size_t>(B));
      std::vector<crucible::muse_glimmer::DFlashBatchCommitReq> commit_reqs;
      std::vector<int> tail_rows(size_t(B), 0);
      for (int b = 0; b < B; ++b) {
        auto& r = *reqs[size_t(b)];
        const int base = b * kv_rows;
        const int remaining = r.req.max_tokens - r.generated;
        auto is_stop = [&](int tok) { return r.IsStop(dw_.geom, tok); };
        auto& res = results[size_t(b)];
        if (gpu_sample) {
          auto noop = [](int) {};
          auto draw_row = [&](size_t row, const float*, int) { return CheckGpuSampledToken(drawn[size_t(base) + row]); };
          res = muse_glimmer::VerifyDraftRows(drafts[b], ws_.logits, vocab, remaining, draw_row, noop, noop, is_stop);
        } else {
          const float* logits = host_verify_logits_.data() + size_t(base) * vocab;
          res = r.VerifyHostDraftRows(drafts[b], logits, vocab, remaining, is_stop);
          if (adapt) r.ObserveDraft(res, cap, block);
        }
        tail_rows[size_t(b)] = base + res.committed_rows - 1;
        if (!res.done || ShouldCaptureTurnEnd(r)) {
          crucible::muse_glimmer::CommitMuseVerifyPrefixTu(r.state, *stagings[size_t(b)], res.committed_rows, stream_.handle);
          if (r.state.pos <= dflash_->geom.max_context) {
            commit_reqs.push_back({&(*r.dflash_state), base, res.committed_rows, r.state.pos - res.committed_rows});
          }
          r.AppendKv(std::span<const int>(verify_tokens).subspan(size_t(base), size_t(res.committed_rows)));
        } else {
          stagings[size_t(b)]->source = nullptr;
        }
      }
      if (!commit_reqs.empty()) {
        crucible::muse_glimmer::CommitMuseDFlashContextBatchTu(
            *dflash_, batch_cap.rows, commit_reqs, *draft_ws_, stream_.handle);
      }
      const double dt = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
      if (adapt && max_d == cap) RecordDraftCost(B, cap, timer);
      logit_view_->SetDevice(ws_.logits, stride, std::move(tail_rows));
      return EmitBatchSpecResults(reqs, results, dt);
    } catch (...) {
      if (stream_.handle) (void)hipStreamSynchronize(stream_.handle);
      for (auto& stg : verify_stagings_) if (stg) stg->source = nullptr;
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events BatchedDFlashTreeStep(const std::vector<uint64_t>& ids) {
    const int B = int(ids.size());
    const int vocab = dw_.geom.vocab;
    const int stride = dw_.lm_head.out_dim;
    const int block = dflash_->geom.block_size;
    const double t0 = muse_glimmer::SteadyNowSeconds();
    bool mutated = false;
    try {
      std::vector<MuseGpuRequest*> reqs(size_t(B), nullptr);
      std::vector<crucible::muse_glimmer::DFlashBatchSlotReq> dreqs(static_cast<size_t>(B));
      std::vector<int> max_drafts(size_t(B), 0);
      for (int b = 0; b < B; ++b) {
        auto& r = requests_.at(ids[size_t(b)]);
        reqs[size_t(b)] = &r;
        if (r.dflash_state->pending_count > 0) mutated = true;
        FlushPendingDraft(r);
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.state.max_ctx - r.state.pos;
        max_drafts[size_t(b)] = std::min({r.req.spec, muse_glimmer::kMuseMaxSpecDrafts,
                                          remaining - 1, room_ctx - 1, block - 1});
        dreqs[size_t(b)] = {&(*r.dflash_state), r.last_token, r.state.pos, max_drafts[size_t(b)],
                            float(r.sampling_opts.temperature), r.sampling_opts.seed};
      }
      std::vector<std::vector<int>> all_cands;
      const auto proposals = crucible::muse_glimmer::ProposeMuseDFlashBatchTu(
          *dflash_, dw_, &ws_, dreqs, *draft_ws_, stream_.handle, &all_cands, nullptr, dflash_graphs_.get());

      std::vector<dflash::Tree> trees(static_cast<size_t>(B));
      std::vector<dflash::TreePaths> paths(static_cast<size_t>(B));
      int max_rows = 0;
      for (int b = 0; b < B; ++b) {
        auto is_stop = [&](int tok) { return reqs[size_t(b)]->IsStop(dw_.geom, tok); };
        const auto drafts = muse_glimmer::TrimSpecDrafts(proposals[size_t(b)], max_drafts[size_t(b)], vocab, is_stop);
        if (drafts.empty()) return Step(ids);
        trees[size_t(b)] = dflash::Plan(reqs[size_t(b)]->last_token, drafts, all_cands[size_t(b)],
                                        dflash_->geom.selector_top_k);
        paths[size_t(b)] = dflash::Layout(trees[size_t(b)]);
        max_rows = std::max(max_rows, trees[size_t(b)].count);
      }

      const int n_total = B * max_rows;
      std::vector<int> verify_tokens(size_t(n_total), 0);
      std::vector<crucible::muse_glimmer::MuseDeviceState*> states(size_t(B), nullptr);
      std::vector<crucible::muse_glimmer::MuseVerifyStaging*> stagings(size_t(B), nullptr);
      std::array<uint64_t, crucible::muse_glimmer::kSampleMaxRows> seeds{}, positions{};
      std::array<float, crucible::muse_glimmer::kSampleMaxRows> temps{};
      bool any_sampled = false;
      for (int b = 0; b < B; ++b) {
        auto& r = *reqs[size_t(b)];
        states[size_t(b)] = &r.state;
        stagings[size_t(b)] = verify_stagings_[size_t(b)].get();
        const int base = b * max_rows;
        const auto inp = trees[size_t(b)].Inputs();
        const uint64_t base_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
        const float t = float(r.sampling_opts.temperature);
        any_sampled |= (t > 0.0f);
        for (int i = 0; i < trees[size_t(b)].count; ++i) {
          verify_tokens[size_t(base + i)] = inp[size_t(i)];
          seeds[size_t(base + i)] = r.sampling_opts.seed;
          positions[size_t(base + i)] = base_pos + uint64_t(paths[size_t(b)].depth[i]);
          temps[size_t(base + i)] = t;
        }
        // Pad any shorter tree with root copies cleanly (never selected by walk).
        for (int i = trees[size_t(b)].count; i < max_rows; ++i) {
          verify_tokens[size_t(base + i)] = r.last_token;
          paths[size_t(b)].depth[i] = 0;
          paths[size_t(b)].key[i][0] = 0;
          seeds[size_t(base + i)] = r.sampling_opts.seed;
          positions[size_t(base + i)] = base_pos;
          temps[size_t(base + i)] = t;
        }
      }

      mutated = true;
      const crucible::muse_glimmer::MuseDFlashTapBuffer batch_cap{
          &dflash_->geom, reinterpret_cast<float*>(draft_taps_.base), ws_.max_tokens};
      crucible::muse_glimmer::RunMuseForwardSlotsOnDeviceTu(
          dw_, verify_tokens, states, stagings, max_rows, ws_, /*bf16_act=*/false, stream_.handle,
          batch_cap, &paths, false, forward_graphs_.get());
      const auto drawn = crucible::muse_glimmer::SampleMuseLogitsGpuTu(
          ws_, n_total, vocab, stride, seeds.data(), positions.data(), temps.data(), any_sampled, stream_.handle);

      std::vector<muse_glimmer::SpecVerifyResult> results(static_cast<size_t>(B));
      std::vector<crucible::muse_glimmer::DFlashBatchCommitReq> commit_reqs;
      std::vector<int> tail_rows(size_t(B), 0);
      for (int b = 0; b < B; ++b) {
        auto& r = *reqs[size_t(b)];
        const int base = b * max_rows;
        const int remaining = r.req.max_tokens - r.generated;
        auto draw = [&](int row, int) { return CheckGpuSampledToken(drawn[size_t(base + row)]); };
        auto is_stop = [&](int tok) { return r.IsStop(dw_.geom, tok); };
        auto& res = results[size_t(b)];
        res.proposed = trees[size_t(b)].count - 1;
        const int last = dflash::Walk(trees[size_t(b)], draw, [&](int token, bool matched) {
          res.verified_tokens.push_back(token);
          res.accepted_drafts += matched ? 1 : 0;
          res.stopped = is_stop(token);
          res.done = res.stopped || int(res.verified_tokens.size()) >= remaining;
          return res.done;
        });
        res.committed_rows = paths[size_t(b)].depth[last] + 1;
        tail_rows[size_t(b)] = base + last;
        if (!res.done || ShouldCaptureTurnEnd(r)) {
          crucible::muse_glimmer::CompactMuseTreeTu(
              r.state, *stagings[size_t(b)], batch_cap, base, paths[size_t(b)], last, stream_.handle);
          crucible::muse_glimmer::CommitMuseVerifyPrefixTu(
              r.state, *stagings[size_t(b)], res.committed_rows, stream_.handle);
          if (r.state.pos <= dflash_->geom.max_context) {
            commit_reqs.push_back({&(*r.dflash_state), base, res.committed_rows, r.state.pos - res.committed_rows});
          }
          r.AppendTreeKv(trees[size_t(b)], paths[size_t(b)], last);
        } else {
          stagings[size_t(b)]->source = nullptr;
        }
      }
      if (!commit_reqs.empty()) {
        crucible::muse_glimmer::CommitMuseDFlashContextBatchTu(
            *dflash_, batch_cap.rows, commit_reqs, *draft_ws_, stream_.handle);
      }
      const double dt = std::max(0.0, muse_glimmer::SteadyNowSeconds() - t0);
      logit_view_->SetDevice(ws_.logits, stride, std::move(tail_rows));
      return EmitBatchSpecResults(reqs, results, dt);
    } catch (...) {
      if (stream_.handle) (void)hipStreamSynchronize(stream_.handle);
      for (auto& stg : verify_stagings_) if (stg) stg->source = nullptr;
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  std::vector<float> ForwardAndWarm(MuseGpuRequest& r, const std::vector<int>& tokens,
                                    crucible::muse_glimmer::ForwardLogitsMode mode,
                                    std::span<const crucible::muse_glimmer::VisionSpan> images = {}) {
    auto logits = crucible::muse_glimmer::RunMuseForwardTu(
        dw_, tokens, r.state, ws_, /*bf16_act=*/false, stream_.handle, mode, nullptr, Capture(r), nullptr, false,
        forward_graphs_.get(), images);
    if (r.dflash_state && r.state.pos <= dflash_->geom.max_context) CommitDraft(r, int(tokens.size()));
    return logits;
  }

  void ValidateStepIds(const std::vector<uint64_t>& ids) const {
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: empty step request_ids");
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: duplicate request id in step");
      }
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: unknown request");
      if (!it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU session: request not prefilled");
      }
    }
  }

  Events EmitSpecResult(MuseGpuRequest& r, const muse_glimmer::SpecVerifyResult& res) {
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
      Event ev;
      ev.kind = CRUCIBLE_EVENT_TOKEN;
      ev.request_id = r.id;
      ev.slot_generation = r.slot_generation;
      ev.token = tok;
      ev.prompt_tokens = r.req.ids.size();
      ev.completion_tokens = uint64_t(r.generated);
      ev.slot_context = r.state.max_ctx;
      out.push_back(ev);
    }
    if (res.done) {
      CaptureSnapshot(r);
      out.push_back(MakeDoneEvent(r, res.stopped));
      Close(r.id);
    }
    return out;
  }

  Events EmitBatchSpecResults(const std::vector<MuseGpuRequest*>& reqs,
                              const std::vector<muse_glimmer::SpecVerifyResult>& results, double dt) {
    Events out;
    std::vector<uint64_t> to_close;
    for (size_t b = 0; b < reqs.size(); ++b) {
      MuseGpuRequest& r = *reqs[b];
      const auto& res = results[b];
      r.decode_seconds += dt;
      if (res.proposed > 0) {
        r.has_draft = true;
        r.draft_proposed += res.proposed;
        r.draft_accepted += res.accepted_drafts;
        r.draft_steps += 1;
      }
      for (int tok : res.verified_tokens) {
        r.Commit(tok);
        Event ev;
        ev.kind = CRUCIBLE_EVENT_TOKEN;
        ev.request_id = r.id;
        ev.slot_generation = r.slot_generation;
        ev.token = tok;
        ev.prompt_tokens = r.req.ids.size();
        ev.completion_tokens = uint64_t(r.generated);
        ev.slot_context = r.state.max_ctx;
        out.push_back(ev);
      }
      if (res.done) {
        CaptureSnapshot(r);
        out.push_back(MakeDoneEvent(r, res.stopped));
        to_close.push_back(r.id);
      }
    }
    for (uint64_t cid : to_close) Close(cid);
    return out;
  }

  Event MakeDoneEvent(const MuseGpuRequest& r, bool stopped) const noexcept {
    Event done;
    done.kind = CRUCIBLE_EVENT_DONE;
    done.request_id = r.id;
    done.slot_generation = r.slot_generation;
    done.stopped = stopped;
    done.prompt_tokens = r.req.ids.size();
    done.completion_tokens = uint64_t(r.generated);
    done.cached_tokens = uint64_t(r.cached_tokens);
    done.cache_bytes = r.cache_bytes;
    done.restore_seconds = r.restore_seconds;
    done.capture_seconds = r.capture_seconds;
    done.slot_context = r.state.max_ctx;
    done.prefill_seconds = r.prefill_seconds;
    done.decode_seconds = r.decode_seconds;
    done.has_draft = r.has_draft;
    done.draft_proposed = r.draft_proposed;
    done.draft_accepted = r.draft_accepted;
    done.draft_steps = r.draft_steps;
    return done;
  }

  Events EmitToken(MuseGpuRequest& r, int tok) {
    Events out;
    if (r.req.max_tokens <= 0) {
      CaptureSnapshot(r);
      out.push_back(MakeDoneEvent(r, false));
      Close(r.id);
      return out;
    }
    r.Commit(tok);
    const bool stopped = r.IsStop(dw_.geom, tok);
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
      CaptureSnapshot(r);
      out.push_back(MakeDoneEvent(r, stopped));
      Close(r.id);
    }
    return out;
  }

  Events EmitSampled(MuseGpuRequest& r, const float* row_logits, int vocab) {
    if (r.req.max_tokens <= 0) return EmitToken(r, 0);
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = muse_glimmer::SampleMuseToken(row_logits, vocab, r.sampling_opts, r.penalties, draw_pos);
    return EmitToken(r, tok);
  }

  const crucible::muse_glimmer::VisionDeviceWeights* vision_;
  std::unique_ptr<crucible::muse_glimmer::VisionWorkspace> vision_ws_;
  const crucible::muse_glimmer::MuseDeviceWeights& dw_;
  const crucible::muse_glimmer::MuseDFlashDeviceWeights* dflash_ = nullptr;
  const bool tree_enabled_;
  const bool adaptive_width_;
  crucible::muse_glimmer::MuseDeviceWorkspace ws_;
  crucible::muse_glimmer::MuseDraftCosts draft_costs_[crucible::muse_glimmer::kMaxSlotBatch + 1]{};
  std::vector<float> host_verify_logits_;
  std::unique_ptr<crucible::muse_glimmer::MuseDFlashDeviceWorkspace> draft_ws_;
  crucible::muse_glimmer::DeviceArena draft_taps_;
  std::unique_ptr<crucible::muse_glimmer::MuseVerifyStaging> staging_;
  std::vector<std::unique_ptr<crucible::muse_glimmer::MuseVerifyStaging>> verify_stagings_;
  crucible::muse_glimmer::MusePrefixCache prefix_cache_;
  const uint64_t reserve_;
  SessionInfo info_;
  MuseGpuLogitView* logit_view_ = nullptr;
  std::unique_ptr<crucible::muse_glimmer::MuseForwardGraphs, void (*)(crucible::muse_glimmer::MuseForwardGraphs*)>
      forward_graphs_;
  std::unique_ptr<crucible::muse_glimmer::MuseDFlashGraphs, void (*)(crucible::muse_glimmer::MuseDFlashGraphs*)>
      dflash_graphs_;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  ForwardStream stream_;
  std::map<uint64_t, MuseGpuRequest> requests_;
};

class MuseGlimmerGpuEngine final : public EngineBackend {
 public:
  explicit MuseGlimmerGpuEngine(const LoadConfig& config, const std::string& draft_path = {},
                                DraftMode mode = DraftMode::Linear)
      : mode_(mode), reserve_(uint64_t(std::max(0, config.host_reserve_mib)) << 20) {
    geom_ = muse_glimmer::ResolveMuseGeometry(config.checkpoint);
    if (config.context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: requested context must be positive, got " + std::to_string(config.context));
    }
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer plugin: requested context exceeds maximum");
    }
    if (!draft_path.empty()) {
      try {
        const auto dg = crucible::muse_glimmer::ParseDFlashConfigJson(draft_path + "/config.json", geom_);
        (void)crucible::muse_glimmer::ValidateDFlashPack(draft_path + "/model.safetensors", dg);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_CONFIG, e.what());
      }
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      const auto check = [this](size_t bytes) {
        if (reserve_ && !muse_glimmer::FitsHostReserve(AvailableHostMemoryForStart().value_or(0), bytes, reserve_)) {
          throw Failure(CRUCIBLE_E_REFUSED, "Muse-Glimmer weights exceed available memory after the host reserve");
        }
      };
      if (config.vision) {
        using namespace crucible::muse_glimmer;
        const auto v = ParseVisionConfig(ReadConfigFileBounded(config.checkpoint + "/config.json"), geom_);
        vision_ = UploadVisionCheckpoint(ck, v, check);
        info_.has_vision = true;
      }
      device_weights_ = std::make_unique<crucible::muse_glimmer::MuseDeviceWeights>(
          crucible::muse_glimmer::UploadMuseCheckpoint(ck, geom_, check));
      if (!draft_path.empty()) {
        dflash_ = crucible::muse_glimmer::LoadDFlashDeviceWeights(draft_path, geom_, check);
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
    if (config.prefill_rows < 0 || config.prefill_rows > muse_glimmer::kMuseMaxPrefillRows) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: prefill_rows out of range [0, " +
                        std::to_string(muse_glimmer::kMuseMaxPrefillRows) + "]");
    }
    info_.vocab = geom_.vocab;
    info_.context = ctx;
    const int default_prefill = std::min(ctx, crucible::NumericsExact() ? 256 : 2048);
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : default_prefill;
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<MuseGlimmerGpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                   config.cache_mib, &logit_view_, dflash_.get(), mode_, reserve_,
                                                   vision_.get());
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer GPU plugin: CopyLogits row range out of bounds");
    }
    if (rows == 0) return;
    const size_t vocab = size_t(info_.vocab);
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
  const DraftMode mode_;
  const uint64_t reserve_;
  crucible::muse_glimmer::MuseGlimmerGeometry geom_;
  std::unique_ptr<crucible::muse_glimmer::VisionDeviceWeights> vision_;
  std::unique_ptr<crucible::muse_glimmer::MuseDeviceWeights> device_weights_;
  std::unique_ptr<crucible::muse_glimmer::MuseDFlashDeviceWeights> dflash_;
  EngineInfo info_;
  MuseGpuLogitView logit_view_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  return std::make_unique<MuseGlimmerGpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  return std::make_unique<muse_glimmer::MuseGlimmerHostServe>(
      config, std::move(sink), [](const LoadConfig& lc, const std::string& draft_path, DraftMode mode) {
        return std::make_unique<MuseGlimmerGpuEngine>(lc, draft_path, mode);
      });
}

}  // namespace crucible::ffi
