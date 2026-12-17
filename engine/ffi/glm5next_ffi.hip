// Standalone gfx1151 HIP plugin backend for libcrucible_glm5next.so (crucible_plugin_v1 family "glm5next").
// Links independently of engine/engine.hip (zero changes to Flash-Next, Qwen4, or Inkling 2 binaries).
// Streams real EXL3 mul1 (K=2..8 + half-integer K2.5/K3.5 routed experts) and dense checkpoints into 3 GPU arenas,
// runs the full multimodal text + vision + 1-layer MTP speculative runtime, and serves live batch-v1 streaming.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif
#define MODULAR_ABLATION_INPLACE_DECL_ONLY 1

#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/ablation_inplace_device.h"
#include "../layers/moe_routing_config.h"
#include "../layers/numerics.h"
#include "../model/glm5next/gpu_state.h"
#include "../model/glm5next/gpu_weights.h"
#include "../serve/glm5next_reserved_frontiers.h"
#include "../runtime/batch_admission.h"
#include "../runtime/draft_policy.h"
#include "../runtime/sampling_topk_gpu.h"
#include "../serve/batch_conversation_cache.h"
#include "glm5next_backend.h"
#include "glm5next_drafting.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::glm5next {

struct Glm5NextMtpWarmSlot {
  Glm5NextDeviceState* state = nullptr;
  const float* d_prev_hidden = nullptr;
  const float* d_trunk_hidden = nullptr;
  std::vector<int> tokens;
  int anchor_token = -1;
  int mtp_pos0 = 0;
  bool set_exact_watermark = true;
};

std::vector<float> RunGlm5NextForwardTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                        const std::vector<float>* image_embeds, const std::vector<int>* image_slot_map,
                                        Glm5NextDeviceState& st, Glm5NextDeviceWorkspace& ws, bool last_row_only,
                                        bool warm_mtp, hipStream_t stream,
                                        const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                        crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextForwardArgmaxTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                            const std::vector<float>* image_embeds,
                                            const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                            Glm5NextDeviceWorkspace& ws, bool last_row_only, bool warm_mtp,
                                            hipStream_t stream,
                                            const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                            crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextBatchedDecodeTu(const Glm5NextDeviceWeights& dw,
                                              const std::vector<Glm5NextDeviceState*>& states,
                                              const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                              bool warm_mtp, hipStream_t stream,
                                              crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextBatchedDecodeArgmaxTu(const Glm5NextDeviceWeights& dw,
                                                  const std::vector<Glm5NextDeviceState*>& states,
                                                  const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                                  bool warm_mtp, hipStream_t stream,
                                                  crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextBatchedVerifyTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextBatchedVerifyArgmaxTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextVisionTu(const Glm5NextDeviceWeights& dw, const float* h_pixels_cthw, int grid_h,
                                       int grid_w, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

Glm5NextMtpDraftResult RunGlm5NextMtpDraftTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

std::vector<int> RunGlm5NextMtpDraftChainTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                            hipStream_t stream);

Glm5NextMtpDraftChainResult RunGlm5NextMtpDraftChainProbsTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                            int anchor_token, int max_drafts,
                                                            Glm5NextDeviceWorkspace& ws, bool compute_probs,
                                                            hipStream_t stream, DraftSelector* selector,
                                                            const float* early_stop_floors = nullptr);

std::vector<std::vector<int>> RunGlm5NextMtpDraftBatchChainTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

Glm5NextMtpDraftBatchChainResult RunGlm5NextMtpDraftBatchChainProbsTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, bool compute_probs,
    hipStream_t stream, DraftSelectors selectors);

void RunGlm5NextWarmAcceptedMtpTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                  int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextWarmAcceptedMtpBatchTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                       const int* accepted_toks, int count, int mtp_pos0,
                                       Glm5NextDeviceWorkspace& ws, hipStream_t stream, int anchor_tok,
                                       int trunk_row_offset = 0);

void RunGlm5NextWarmAcceptedMtpMultiSlotTu(const Glm5NextDeviceWeights& dw,
                                           const std::vector<Glm5NextMtpWarmSlot>& slots, Glm5NextDeviceWorkspace& ws,
                                           hipStream_t stream, bool sync_stream = false);

void RunGlm5NextWarmMtpFromLastHiddenTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int next_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextRestoreVerifyStepTu(const Glm5NextKdaRollbackBuffer& rb, int step_idx, Glm5NextDeviceState& st,
                                   const float* trunk_h_at_step, hipStream_t stream);

void RunGlm5NextInitDraftHeadQ2Tu(Glm5NextDeviceWeights& dw, size_t host_free, hipStream_t stream);

const void* Glm5NextKernelTableAnchor() noexcept;

}  // namespace crucible::glm5next

namespace crucible::ffi {
namespace {

struct Glm5NextCacheEntry {
  std::vector<int> hist;
  ConversationResume resume;
  crucible::glm5next::PrefixSnapshot state;
  std::vector<crucible::glm5next::Glm5NextCachedImageMeta> images;
};

struct Glm5NextGpuLogitView {
  std::vector<float> host_logits;
  const float* gpu_logits = nullptr;
  std::vector<int> gpu_row_indices;

  void SetHost(std::vector<float> h) {
    gpu_logits = nullptr;
    gpu_row_indices.clear();
    host_logits = std::move(h);
  }
  void SetGpu(const float* d_ptr, std::vector<int> rows) {
    host_logits.clear();
    gpu_logits = d_ptr;
    gpu_row_indices = std::move(rows);
  }
  void CopyRows(size_t first, size_t rows, size_t vocab, float* dst) const {
    if (!host_logits.empty()) {
      std::copy_n(host_logits.data() + first * vocab, rows * vocab, dst);
      return;
    }
    for (size_t r = 0; r < rows; ++r) {
      const size_t row = size_t(gpu_row_indices.at(first + r));
      HIP_OK(hipMemcpy(dst + r * vocab, gpu_logits + row * vocab, vocab * sizeof(float), hipMemcpyDeviceToHost));
    }
  }
  void ClearIfGpu(const float* d_ptr) noexcept {
    if (gpu_logits == d_ptr) {
      gpu_logits = nullptr;
      gpu_row_indices.clear();
    }
  }
};

using GlmSlots = crucible::glm5next::ReservedFrontiers<crucible::glm5next::Glm5NextDeviceState,
                                                      crucible::glm5next::Glm5NextPinnedBuffer>;

struct Glm5NextGpuRequest {
  ConversationPolicy cache_policy;
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  glm5next::SamplingState sampling_opts;
  crucible::sampling::PenaltyHistory penalties;
  GlmSlots::Lease slot;
  crucible::glm5next::Glm5NextAdaptiveDraftState adaptive_draft;
  glm5next::DraftFeedback draft_feedback;
  std::vector<glm5next::Glm5NextImageInput> images;
  std::vector<int> image_cache_key;  // Empty when images.empty() for zero text-only overhead.
  std::vector<glm5next::Glm5NextCachedImageMeta> image_meta;
  std::vector<glm5next::Glm5NextStagedImage> staged_images;
  std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans;
  std::vector<uint8_t> encoded_image_flags;
  std::optional<LookupIndex> history;

  crucible::glm5next::Glm5NextDeviceState& State() noexcept { return *slot->state; }
  const crucible::glm5next::Glm5NextDeviceState& State() const noexcept { return *slot->state; }

  std::span<const int> CacheKey() const noexcept {
    return image_cache_key.empty() ? std::span<const int>(req.ids) : std::span<const int>(image_cache_key);
  }

  void ClearImageState() noexcept {
    images.clear();
    image_cache_key.clear();
    image_meta.clear();
    staged_images.clear();
    encoded_spans.clear();
    encoded_image_flags.clear();
  }

  // Never put unverified proposals in the suffix index. Plain steps, mixed batches
  // and speculative steps all append through this function.
  void Record(int token) {
    last_token = token;
    sampling_opts.Record(token);
    ++generated;
    if (history) history->Append({&token, 1});
  }

  std::vector<int> CopyDraft(int limit, const crucible::glm5next::Glm5NextConfig& cfg) const {
    if (!history || limit < 2) return {};
    auto copy = history->StackedDraft(std::min(req.lookup, limit));
    for (size_t i = 0; i < copy.size(); ++i) {
      const int token = copy[i];
      if ((req.default_stop && glm5next::IsGlm5NextEos(cfg, token)) ||
          std::find(req.stop_ids.begin(), req.stop_ids.end(), token) != req.stop_ids.end()) {
        copy.resize(i);
        break;
      }
    }
    return copy;
  }
  int generated = 0;
  int last_token = 0;
  bool prefill_started = false;
  bool prefilled = false;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  int cached_tokens = 0;
  size_t cache_bytes = 0, device_bytes = 0, checkpoint_bytes = 0;
  double capture_seconds = 0, restore_seconds = 0;

  uint64_t NextPosition() const { return uint64_t(req.ids.size()) + uint64_t(generated); }

  std::unique_ptr<glm5next::DraftSampler> NewSampler(int k_draft) {
    if (sampling_opts.base.temperature <= 0 && !sampling_opts.phases.HasSampling()) return nullptr;
    auto sampler = std::make_unique<glm5next::DraftSampler>(sampling_opts, penalties, NextPosition(), draft_feedback,
                                                           size_t(k_draft));
    if (!sampler->Enabled()) return nullptr;
    return sampler;
  }

  glm5next::VerifiedDraft Verify(std::span<const int> drafts, int offset, int vocab,
                                std::span<const int> greedy, std::span<const float> logits,
                                sampling::CandidateRows& candidates, bool copied, auto stop) {
    const glm5next::TargetRows rows{size_t(offset), vocab, greedy, logits, candidates};
    auto result = rows.Verify(drafts, req.max_tokens - generated, penalties, sampling_opts, NextPosition(), stop);
    if (!copied) draft_feedback.Observe(drafts, result.emitted);
    return result;
  }

  void SetDoneMetrics(Event& event) const {
    event.prefill_seconds = prefill_seconds;
    event.decode_seconds = decode_seconds;
    event.cached_tokens = cached_tokens;
    event.cache_bytes = cache_bytes;
    event.slot_device_bytes = device_bytes;
    event.slot_checkpoint_bytes = checkpoint_bytes;
    event.capture_seconds = capture_seconds;
    event.restore_seconds = restore_seconds;
  }

  Glm5NextGpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::glm5next::Glm5NextConfig& cfg,
                     GlmSlots::Lease owner)
      : cache_policy(owner->policy),
        id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(glm5next::SamplingOptionsFromRequest(req), req.phases),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts.base, req.phases, cfg.geom.vocab_size)),
        slot(std::move(owner)) {
    if (req.spec > 0 && req.lookup > 1) {
      history.emplace(req.lookup_min);
      history->Append(req.ids);
    }
  }
};

class Glm5NextGpuSession final : public glm5next::Glm5NextSessionBase {
 public:
  static std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> MakeConcRollbacks(
      const crucible::glm5next::Glm5NextConfig& cfg, int slots, bool enabled) {
    std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> out;
    if (!enabled || slots <= 1) return out;
    out.reserve(static_cast<size_t>(slots - 1));
    for (int i = 1; i < slots; ++i) {
      out.push_back(std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(cfg));
    }
    return out;
  }

  Glm5NextGpuSession(const crucible::glm5next::Glm5NextDeviceWeights& dw, int slots, int context, int prefill_rows,
                     bool mtp_enabled, Glm5NextGpuLogitView* logit_view, const SessionConfig& settings,
                     const crucible::FamilyDeviceAblation* abl = nullptr)
      : Glm5NextSessionBase(slots, settings),
        dw_(dw),
        abl_(abl),
        ws_(dw.cfg, crucible::glm5next::Glm5NextWorkspaceRows(slots, prefill_rows), context, dw.max_kda_rank,
            crucible::glm5next::Glm5NextLogitRows(slots)),
        rollback_(mtp_enabled && !dw.mtp_layers.empty() ?
                      std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(dw.cfg) : nullptr),
        conc_rollbacks_(MakeConcRollbacks(dw.cfg, slots, mtp_enabled && !dw.mtp_layers.empty())),
        info_{slots, context, prefill_rows},
        mtp_enabled_(mtp_enabled && !dw.mtp_layers.empty()),
        logit_view_(logit_view),
        reserved_(dw.cfg, settings.slot_contexts.empty() ? std::vector<int>(slots, context) : settings.slot_contexts,
                  settings.slot_checkpoints ? size_t(settings.cache_mib) << 20 : 0,
                  (uint64_t(settings.host_reserve_mib) << 20) + PendingRollbackBytes(),
                  AvailableHostMemory().value_or(0), !settings.slot_contexts.empty()),
        cache_((size_t(settings.cache_mib) << 20) - reserved_.ReservedBytes(), {}, slots,
               uint64_t(settings.host_reserve_mib) << 20, settings.cache_probation, 60.0 * settings.cache_idle_minutes) {
    if (settings.slot_checkpoints) {
      std::fprintf(stderr, "glm5next reserved_frontier_bytes=%zu regular_cache_budget=%zu slot_device_budget=%zu\n",
                   reserved_.ReservedBytes(), cache_.Budget(), reserved_.PendingBytes());
    }
  }

  ~Glm5NextGpuSession() override {
    if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }
  uint64_t VisionImagesEncoded() const noexcept override { return vision_images_encoded_; }

  // Legacy two-step multimodal attachment; production serve uses OpenWithImages atomically to preserve
  // single-slot reserved cuts and OPENED/DONE cached_tokens parity.
  void AttachImages(uint64_t id, std::vector<glm5next::Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request id for AttachImages");
    }
    if (it->second.prefilled || it->second.prefill_started) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: cannot attach images after prefill starts");
    }
    if (!it->second.images.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: images already attached to request");
    }
    if (images.empty()) return;
    if (!dw_.vision.loaded) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: checkpoint has no loaded vision tower");
    }
    auto& r = it->second;
    try {
      glm5next::ValidateGlm5NextImages(images, r.req.ids, dw_.cfg);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    const int slot_ctx = r.State().max_ctx;
    const ConversationPolicy policy = r.cache_policy;
    const bool reuse = (cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && r.req.cache_control == "auto";
    const bool needs_mtp = mtp_enabled_ && r.req.spec > 0;
    std::vector<int> image_cache_key = glm5next::BuildGlm5NextCacheKey(r.req.ids, images, dw_.cfg.vision);
    std::vector<glm5next::Glm5NextCachedImageMeta> req_image_meta =
        glm5next::ExtractGlm5NextCachedImageMeta(images, dw_.cfg.vision, r.req.ids.size());
    const std::span<const int> cache_key(image_cache_key);

    auto hit = (reuse && cache_key.size() > 1)
                   ? cache_.FindMatching(cache_key, policy, cache_key.size() - 1,
                                         [&](const auto& entry) {
                                           const auto& snap = *entry.snapshot;
                                           if (needs_mtp && !snap.resume.have_carry) return false;
                                           if (!BatchCacheConsumerCompatible(snap.resume, cache_key.size(), 0,
                                                                             cache_key.size() - 1, info_.pass_rows)) {
                                             return false;
                                           }
                                           const size_t len = snap.hist.size();
                                           if (glm5next::ClampGlm5NextCachedTokens(len, images, dw_.cfg.vision) != len) {
                                             return false;
                                           }
                                           return glm5next::Glm5NextImagesPrefixMatch(snap.images, images,
                                                                                      dw_.cfg.vision, len);
                                         })
                   : nullptr;
    const size_t host_hit_len = hit ? hit->snapshot->hist.size() : 0u;
    const size_t slot_hit_len =
        reuse ? reserved_.PeekMatchLength(slot_ctx, cache_key, policy, needs_mtp, host_hit_len, req_image_meta,
                                          r.slot.get())
              : 0u;
    const size_t planned_restored = slot_hit_len > 0 ? slot_hit_len : host_hit_len;

    std::vector<glm5next::Glm5NextStagedImage> staged_images(images.size());
    std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans(images.size());
    std::vector<uint8_t> encoded_image_flags(images.size(), 0u);
    const auto need_encode = glm5next::Glm5NextImagesToEncode(images, dw_.cfg.vision, planned_restored);
    try {
      size_t staged_bytes = 0;
      for (size_t idx : need_encode) {
        const size_t nbytes = images[idx].Bytes();
        const bool keep_rgb = (staged_bytes + nbytes <= glm5next::kGlm5NextStagedRgbBudgetBytes);
        staged_images[idx] = glm5next::VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
        if (keep_rgb) staged_bytes += nbytes;
      }
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    const double start = glm5next::SteadyNowSeconds();
    try {
      r.slot.reset();
      r.slot = reserved_.Acquire(slot_ctx, reuse ? cache_key : std::span<const int>{}, policy, needs_mtp, host_hit_len,
                                 req_image_meta);
      if (hit && !r.slot->state->pos) hit->snapshot->state.Restore(*r.slot->state);
      r.cache_policy = r.slot->policy;
      r.cached_tokens = r.State().pos;
      r.restore_seconds = r.cached_tokens ? (glm5next::SteadyNowSeconds() - start) : 0.0;
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    r.images = std::move(images);
    r.image_cache_key = std::move(image_cache_key);
    r.image_meta = std::move(req_image_meta);
    r.staged_images = std::move(staged_images);
    r.encoded_spans = std::move(encoded_spans);
    r.encoded_image_flags = std::move(encoded_image_flags);
  }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request,
                        std::vector<glm5next::Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: all slots are busy");
    }
    const int slot_ctx = glm5next::ResolveSlotContext(request, info_.context);
    glm5next::ValidateOpenRequest(request, dw_.cfg.geom, slot_ctx);
    if (request.ablate && (!abl_ || !abl_->request_mode)) {
      throw Failure(CRUCIBLE_E_REFUSED,
                    "glm5next GPU session: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
    }
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: duplicate request id");
    }
    if (!images.empty()) {
      if (!dw_.vision.loaded) {
        throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: checkpoint has no loaded vision tower");
      }
      try {
        glm5next::ValidateGlm5NextImages(images, request.ids, dw_.cfg);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    ConversationPolicy policy;
    policy.prefill_rows = info_.pass_rows;
    // Reserved cuts and portable snapshots use the same route and continuation boundary.
    policy.tenant = crucible::PhaseTenant(request.tenant, request.phases);
    const bool reuse = (cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && request.cache_control == "auto";
    const bool needs_mtp = mtp_enabled_ && request.spec > 0;

    std::vector<int> image_cache_key;
    std::vector<glm5next::Glm5NextCachedImageMeta> req_image_meta;
    if (!images.empty()) {
      image_cache_key = glm5next::BuildGlm5NextCacheKey(request.ids, images, dw_.cfg.vision);
      req_image_meta = glm5next::ExtractGlm5NextCachedImageMeta(images, dw_.cfg.vision, request.ids.size());
    }
    const std::span<const int> cache_key =
        image_cache_key.empty() ? std::span<const int>(request.ids) : std::span<const int>(image_cache_key);

    auto hit = (reuse && cache_key.size() > 1)
                   ? cache_.FindMatching(cache_key, policy, cache_key.size() - 1,
                                         [&](const auto& entry) {
                                           const auto& snap = *entry.snapshot;
                                           if (needs_mtp && !snap.resume.have_carry) return false;
                                           if (!BatchCacheConsumerCompatible(snap.resume, cache_key.size(), 0,
                                                                             cache_key.size() - 1, info_.pass_rows)) {
                                             return false;
                                           }
                                           const size_t len = snap.hist.size();
                                           if (glm5next::ClampGlm5NextCachedTokens(len, images, dw_.cfg.vision) != len) {
                                             return false;
                                           }
                                           return glm5next::Glm5NextImagesPrefixMatch(snap.images, images,
                                                                                      dw_.cfg.vision, len);
                                         })
                   : nullptr;
    const size_t host_hit_len = hit ? hit->snapshot->hist.size() : 0u;

    // Uncached images are read and SHA-256 verified before slot acquisition; cached images trust the
    // digest produced by crucible-server's vision decoder (matching Flash-Next and DeepSeek-V4.1).
    std::vector<glm5next::Glm5NextStagedImage> staged_images;
    std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;
    if (!images.empty()) {
      const size_t slot_hit_len =
          reuse ? reserved_.PeekMatchLength(slot_ctx, cache_key, policy, needs_mtp, host_hit_len, req_image_meta) : 0u;
      const size_t planned_restored = slot_hit_len > 0 ? slot_hit_len : host_hit_len;
      staged_images.resize(images.size());
      encoded_spans.resize(images.size());
      encoded_image_flags.assign(images.size(), 0u);
      const auto need_encode = glm5next::Glm5NextImagesToEncode(images, dw_.cfg.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= glm5next::kGlm5NextStagedRgbBudgetBytes);
          staged_images[idx] = glm5next::VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    const uint64_t gen = next_generation_++;
    const double start = glm5next::SteadyNowSeconds();
    try {
      auto owner = reserved_.Acquire(slot_ctx, reuse ? cache_key : std::span<const int>{}, policy, needs_mtp,
                                     host_hit_len, req_image_meta);
      if (hit && !owner->state->pos) hit->snapshot->state.Restore(*owner->state);
      auto& r = requests_.try_emplace(id, id, gen, request, dw_.cfg, std::move(owner)).first->second;
      r.cached_tokens = r.State().pos;
      if (r.cached_tokens) r.restore_seconds = glm5next::SteadyNowSeconds() - start;
      if (!images.empty()) {
        r.images = std::move(images);
        r.image_cache_key = std::move(image_cache_key);
        r.image_meta = std::move(req_image_meta);
        r.staged_images = std::move(staged_images);
        r.encoded_spans = std::move(encoded_spans);
        r.encoded_image_flags = std::move(encoded_image_flags);
      }
    } catch (const crucible::FatalError&) {
      poisoned_ = true;
      throw;
    }
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = requests_.at(id).cached_tokens;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int /*every*/,
                 const PartCallback& /*part*/) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "glm5next GPU session: interleaved prefill decoders are not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
    Glm5NextGpuRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request already prefilled");
    }
    r.prefill_started = true;

    const double t0 = glm5next::SteadyNowSeconds();
    const int vocab = dw_.cfg.geom.vocab_size;
    const int chunk = std::max(1, info_.pass_rows);
    if (!r.images.empty() && !dw_.vision.loaded) {
      return FailRequestRecoverable(r, "glm5next GPU session: checkpoint has no loaded vision tower");
    }

    const bool save_end = reserved_.ReservedBytes() && r.req.cache_control != "bypass";
    const bool greedy = !r.sampling_opts.Active().HostDraw() && !save_end;
    const bool warm_req_mtp = (mtp_enabled_ && r.req.spec > 0);
    std::vector<float> logits;
    int greedy_tok = -1;
    bool mutated = false;
    try {
      // A full hit supplies raw logits, never another request's first token or penalty history.
      if (!r.slot->logits.empty()) logits.assign(r.slot->logits.begin(), r.slot->logits.end());
      std::vector<CacheFrontier> frontiers;
      if ((cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && r.req.cache_control != "bypass" &&
          r.req.ids.size() > 1) {
        const size_t limit = r.req.ids.size() - 1;
        const size_t boundary = r.req.cache_prefix_tokens ? std::min(size_t(r.req.cache_prefix_tokens), limit) : limit;
        frontiers = glm5next::Glm5NextCacheFrontiers(r.req.ids.size(), boundary, chunk,
                                                     size_t(r.req.shared_prefix_tokens), r.images, dw_.cfg.vision);
      }
      // The state owns the committed position. cached_tokens counts only restored rows.
      while (size_t(r.State().pos) < r.req.ids.size()) {
        const size_t off = size_t(r.State().pos);
        const auto pass = r.sampling_opts.Prefill(dw_.cfg.geom, off, r.req.ids.size(), size_t(chunk));
        ws_.moe_route = pass.moe;
        const size_t n = pass.rows;
        std::vector<float> chunk_embeds;
        std::vector<int> chunk_slots;
        if (!r.images.empty()) {
          std::vector<PreparedChunkImage> prepared;
          try {
            prepared = PrepareChunkImages(r, off, off + n);
          } catch (const crucible::FatalError&) {
            poisoned_ = true;
            throw;
          } catch (const std::exception& e) {
            if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
            return FailRequestRecoverable(r, e.what(), mutated);
          }
          if (!prepared.empty()) {
            mutated = true;
            EncodePreparedChunkImages(r, prepared);
          }
          glm5next::CollectGlm5NextChunkImageEmbeds(r.encoded_spans, off, n, dw_.cfg.geom.hidden_size, chunk_embeds,
                                                    chunk_slots);
        }
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        mutated = true;
        const bool is_last = (off + n >= r.req.ids.size());
        const crucible::FamilyAblationPass abl_pass = crucible::MakeSingleRowAblationPass(abl_, r.req.ablate);
        if (greedy || !is_last) {
          const std::vector<int> am = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
              dw_, slice, chunk_embeds.empty() ? nullptr : &chunk_embeds,
              chunk_slots.empty() ? nullptr : &chunk_slots, r.State(), ws_,
              /*last_row_only=*/true, /*warm_mtp=*/warm_req_mtp, nullptr, nullptr, abl_pass);
          if (is_last) {
            if (am.size() != 1u || am[0] < 0) throw std::invalid_argument("nonfinite model logits");
            greedy_tok = am[0];
          }
        } else {
          logits = crucible::glm5next::RunGlm5NextForwardTu(
              dw_, slice, chunk_embeds.empty() ? nullptr : &chunk_embeds,
              chunk_slots.empty() ? nullptr : &chunk_slots, r.State(), ws_,
              /*last_row_only=*/true, /*warm_mtp=*/warm_req_mtp, nullptr, nullptr, abl_pass);
        }
        if (size_t(r.State().pos) != off + n) throw std::runtime_error("glm5next: unexpected forward position");
        if (!r.images.empty()) ReleaseConsumedImageSpans(r, off + n);
        for (const auto& frontier : frontiers) {
          if (off + n == frontier.position) SavePrefix(r, frontier);
        }
        if (is_last && save_end) {
          const double start = glm5next::SteadyNowSeconds();
          if (!r.slot->Save(r.CacheKey(), r.cache_policy, warm_req_mtp, logits, r.image_meta))
            throw std::runtime_error("glm5next: inconsistent prompt-end checkpoint");
          r.capture_seconds += glm5next::SteadyNowSeconds() - start;
        }
        // Vision embeddings live only for this call. Text can release the shared workspace between chunks.
        if (!is_last && r.images.empty()) {
          if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
          r.prefill_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          return YieldPrefill(size_t(r.State().pos));
        }
      }
      r.cache_bytes = cache_.Bytes() + reserved_.ReservedBytes();
      r.device_bytes = reserved_.DeviceBytes();
      r.checkpoint_bytes = reserved_.UsedBytes();
      r.prefill_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      r.prefilled = true;
      r.ClearImageState();
      if (greedy) {
        if (logit_view_) logit_view_->SetGpu(ws_.logits, {0});
        return EmitGreedyToken(r, greedy_tok);
      }
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("glm5next GPU prefill: unexpected last-row logits size");
      }
      if (logit_view_) logit_view_->SetHost(logits);
      return EmitSampled(r, logits.data(), vocab);
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    ValidateStepIds(ids);
    const auto route = BatchRoute(ids);
    if (!route) return SplitStep(ids, false);
    ws_.moe_route = route->moe;
    ScopedHeadScreenHint head(ws_, BatchTarget(ids).hint);
    Events out;
    const int vocab = dw_.cfg.geom.vocab_size;
    bool mutated = false;
    try {
      if (ids.size() >= 2 && int(ids.size()) <= ws_.max_logit_rows && int(ids.size()) <= ws_.max_r) {
        // Batched multi-slot decode: share all 101.3 GiB weight reads across active streams in one GPU pass!
        std::vector<crucible::glm5next::Glm5NextDeviceState*> states;
        std::vector<int> toks;
        std::vector<bool> row_ablate;
        states.reserve(ids.size());
        toks.reserve(ids.size());
        row_ablate.reserve(ids.size());
        bool all_greedy = true;
        bool any_spec = false;
        for (uint64_t id : ids) {
          Glm5NextGpuRequest& r = requests_.at(id);
          states.push_back(&r.State());
          toks.push_back(r.last_token);
          row_ablate.push_back(r.req.ablate);
          if (r.sampling_opts.Active().HostDraw()) all_greedy = false;
          if (r.req.spec > 0) any_spec = true;
        }
        const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, row_ablate);
        const bool batch_warm_mtp = (mtp_enabled_ && any_spec);
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        if (all_greedy) {
          const std::vector<int> batch_argmax = crucible::glm5next::RunGlm5NextBatchedDecodeArgmaxTu(
              dw_, states, toks, ws_, /*warm_mtp=*/batch_warm_mtp, nullptr, abl_pass);
          const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          std::vector<int> gpu_rows(ids.size(), 0);
          for (size_t i = 0; i < ids.size(); ++i) {
            if (batch_argmax[i] < 0) throw std::invalid_argument("nonfinite model logits");
            gpu_rows[i] = static_cast<int>(i);
            Glm5NextGpuRequest& r = requests_.at(ids[i]);
            r.decode_seconds += dt;
            Events evs = EmitGreedyToken(r, batch_argmax[i]);
            out.insert(out.end(), evs.begin(), evs.end());
          }
          if (logit_view_) logit_view_->SetGpu(ws_.logits, std::move(gpu_rows));
          return out;
        }
        const std::vector<float> batch_logits = crucible::glm5next::RunGlm5NextBatchedDecodeTu(
            dw_, states, toks, ws_, /*warm_mtp=*/batch_warm_mtp, nullptr, abl_pass);
        const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        for (size_t i = 0; i < ids.size(); ++i) {
          Glm5NextGpuRequest& r = requests_.at(ids[i]);
          r.decode_seconds += dt;
          Events evs = EmitSampled(r, batch_logits.data() + i * size_t(vocab), vocab);
          out.insert(out.end(), evs.begin(), evs.end());
        }
        if (logit_view_) logit_view_->SetHost(batch_logits);
        return out;
      }

      if (ids.size() == 1) {
        Glm5NextGpuRequest& r = requests_.at(ids[0]);
        if (!r.sampling_opts.Active().HostDraw()) {
          const double t0 = glm5next::SteadyNowSeconds();
          mutated = true;
          const std::vector<int> am = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
              dw_, std::vector<int>{r.last_token}, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/true,
              /*warm_mtp=*/(mtp_enabled_ && r.req.spec > 0), nullptr, nullptr,
              crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
          r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          if (am.size() != 1u || am[0] < 0) throw std::invalid_argument("nonfinite model logits");
          if (logit_view_) logit_view_->SetGpu(ws_.logits, {0});
          return EmitGreedyToken(r, am[0]);
        }
      }

      std::vector<float> step_logits;
      step_logits.reserve(ids.size() * size_t(vocab));
      for (uint64_t id : ids) {
        Glm5NextGpuRequest& r = requests_.at(id);
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        const std::vector<float> logits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, std::vector<int>{r.last_token}, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/true,
            /*warm_mtp=*/(mtp_enabled_ && r.req.spec > 0), nullptr, nullptr,
            crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
        r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        Events evs = EmitSampled(r, logits.data(), vocab);
        out.insert(out.end(), evs.begin(), evs.end());
      }
      if (logit_view_) logit_view_->SetHost(std::move(step_logits));
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    ValidateStepIds(ids);
    if (!mtp_enabled_ || !rollback_) return Step(ids);
    if (ids.size() == 1) {
      auto it = requests_.find(ids[0]);
      if (it == requests_.end()) return {};
      return (it->second.req.spec > 0) ? SpecStep(ids[0]) : Step(ids);
    }

    const auto route = BatchRoute(ids);
    if (!route) return SplitStep(ids, true);
    if (route->single_step) return Step(ids);
    ws_.moe_route = route->moe;
    const auto plan = BatchTarget(ids);
    ScopedHeadScreenHint head(ws_, plan.hint);
    // Batched concurrent speculative verify across C = 2..8 streams in ONE shared-weight trunk pass!
    const int B = static_cast<int>(ids.size());
    const int vocab = dw_.cfg.geom.vocab_size;
    const int H = dw_.cfg.geom.hidden_size;
    const bool exact_mode = crucible::NumericsExact();

    // Safe per-slot fallback BEFORE any state mutation if B exceeds workspace bounds or unsupported config mode.
    if (B > ws_.max_r || B > ws_.max_logit_rows || B > crucible::glm5next::kGlm5NextDsaScoreBatch ||
        !dw_.cfg.geom.index_kpool_always_select_tail || dw_.cfg.geom.qk_rope_head_dim > 0) {
      return SplitStep(ids, true, /*single=*/true);
    }

    // Defensive guard: rollback buffers for all slots are pre-allocated in Glm5NextGpuSession.
    while (static_cast<int>(conc_rollbacks_.size()) + 1 < B) {
      conc_rollbacks_.push_back(std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(dw_.cfg));
    }
    auto get_rb = [&](int b) -> crucible::glm5next::Glm5NextKdaRollbackBuffer* {
      return (b == 0) ? rollback_.get() : conc_rollbacks_[static_cast<size_t>(b - 1)].get();
    };

    const double t0 = glm5next::SteadyNowSeconds();
    bool mutated = false;
    try {
      std::vector<crucible::glm5next::Glm5NextDeviceState*> states(static_cast<size_t>(B), nullptr);
      std::vector<std::vector<int>> tokens_per_slot(static_cast<size_t>(B));
      std::vector<std::vector<int>> drafts_per_slot(static_cast<size_t>(B));
      std::vector<const crucible::glm5next::Glm5NextKdaRollbackBuffer*> snaps(static_cast<size_t>(B), nullptr);
      std::vector<int> saved_pos(static_cast<size_t>(B), 0);
      std::vector<int> row_off(static_cast<size_t>(B), 0);
      int total_rows = 0;

      // Batch MTP drafting across all eligible concurrent streams (reads Layer-45 + 475 MB lm_head ONCE per step!).
      std::vector<int> spec_k_cap(static_cast<size_t>(B), 0);
      std::vector<int> spec_k_draft(static_cast<size_t>(B), 0);
      std::vector<int> slot_to_di(static_cast<size_t>(B), -1);
      std::vector<int> draft_slots;
      std::vector<crucible::glm5next::Glm5NextDeviceState*> draft_states;
      std::vector<int> draft_anchors;
      int max_k_batch = 0;
      std::vector<bool> copied(B, false);
      std::vector<std::vector<int>> copy_cands(static_cast<size_t>(B));
      std::vector<int> copy_keep(static_cast<size_t>(B), 0);
      const int ws_budget = std::min(ws_.max_r, ws_.max_logit_rows);
      const int per_slot_ws = std::max(0, (ws_budget / B) - 1);
      const int max_copy_any = std::max(0, std::min(crucible::glm5next::Glm5NextKdaRollbackBuffer::kMaxDraftTokens,
                                                    ws_budget - B));
      int used_draft_rows = 0;
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        states[static_cast<size_t>(b)] = &r.State();
        saved_pos[static_cast<size_t>(b)] = r.State().pos;
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.State().max_ctx - r.State().pos;
        const int k_cap = std::min({r.req.spec, crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth,
                                    remaining - 1, room_ctx - 1, per_slot_ws});
        const int k_copy_room = std::min({r.req.lookup, max_copy_any, remaining - 1, room_ctx - 1});
        if (r.req.spec > 0 && k_copy_room > 0) {
          auto copy = r.CopyDraft(k_copy_room, dw_.cfg);
          if (!copy.empty()) {
            const int avail_draft = std::max(0, (ws_budget - B) - used_draft_rows);
            const int base_keep = std::min({static_cast<int>(copy.size()), std::max(1, per_slot_ws), avail_draft});
            if (base_keep > 0) {
              copied[b] = true;
              copy_keep[static_cast<size_t>(b)] = base_keep;
              copy_cands[static_cast<size_t>(b)] = std::move(copy);
              used_draft_rows += base_keep;
              continue;
            }
          }
        }
        if (r.req.spec > 0 && k_cap > 0) {
          spec_k_cap[static_cast<size_t>(b)] = k_cap;
          const int k_draft = exact_mode ? k_cap : r.adaptive_draft.ChooseDraftDepth(k_cap, B);
          spec_k_draft[static_cast<size_t>(b)] = k_draft;
          used_draft_rows += k_draft;
          if (k_draft > 0) {
            get_rb(b)->CaptureMtpOnly(r.State(), nullptr);
            mutated = true;
            slot_to_di[static_cast<size_t>(b)] = static_cast<int>(draft_slots.size());
            draft_slots.push_back(b);
            draft_states.push_back(&r.State());
            draft_anchors.push_back(r.last_token);
            if (k_draft > max_k_batch) max_k_batch = k_draft;
          }
        }
      }
      // Donate unused verify rows in mixed batches to zero-cost StackedDraft copies (capped by ws_budget).
      int slack = (ws_budget - B) - used_draft_rows;
      for (bool grew = true; slack > 0 && grew;) {
        grew = false;
        for (int b = 0; b < B && slack > 0; ++b) {
          if (copied[b] && copy_keep[static_cast<size_t>(b)] < static_cast<int>(copy_cands[static_cast<size_t>(b)].size())) {
            ++copy_keep[static_cast<size_t>(b)];
            --slack;
            grew = true;
          }
        }
      }
      for (int b = 0; b < B; ++b) {
        if (!copied[b]) continue;
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        auto& copy = copy_cands[static_cast<size_t>(b)];
        copy.resize(static_cast<size_t>(copy_keep[static_cast<size_t>(b)]));
        get_rb(b)->CaptureMtpOnly(r.State(), nullptr);
        mutated = true;
        tokens_per_slot[b] = {r.last_token};
        tokens_per_slot[b].insert(tokens_per_slot[b].end(), copy.begin(), copy.end());
        drafts_per_slot[b] = std::move(copy);
        snaps[b] = get_rb(b);
      }

      crucible::glm5next::Glm5NextMtpDraftBatchChainResult batch_chain;
      if (!draft_slots.empty() && max_k_batch > 0) {
        // The selectors must leave scope before verification to undo tentative penalty counts.
        std::vector<std::unique_ptr<glm5next::DraftSampler>> samplers;
        std::vector<crucible::glm5next::DraftSelector*> selectors;
        // A previously sampled request may now be greedy. Begin clears the preceding chain's feedback.
        for (int b : draft_slots) {
          samplers.push_back(requests_.at(ids[size_t(b)]).NewSampler(spec_k_draft[size_t(b)]));
          selectors.push_back(samplers.back().get());
        }
        if (std::none_of(selectors.begin(), selectors.end(), [](auto* s) { return s != nullptr; })) selectors.clear();
        batch_chain = crucible::glm5next::RunGlm5NextMtpDraftBatchChainProbsTu(
            dw_, draft_states, draft_anchors, max_k_batch, ws_, /*compute_probs=*/!exact_mode, nullptr, selectors);
      }

      for (size_t di = 0; di < draft_slots.size(); ++di) {
        const int b = draft_slots[di];
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };
        const int k_draft = spec_k_draft[static_cast<size_t>(b)];
        const int avail_raw = std::min(k_draft, static_cast<int>(batch_chain.tokens[di].size()));
        if (!exact_mode) r.draft_feedback.Calibrate(batch_chain.probs[di], r.adaptive_draft);
        const int conf_keep =
            exact_mode ? avail_raw : r.adaptive_draft.PruneByConfidence(batch_chain.probs[di].data(), avail_raw, B);
        std::vector<int> drafts;
        drafts.reserve(static_cast<size_t>(conf_keep));
        for (int j = 0; j < conf_keep; ++j) {
          const int d = batch_chain.tokens[di][static_cast<size_t>(j)];
          if (d < 0 || d >= vocab || is_stop(d)) break;
          drafts.push_back(d);
        }
        if (drafts.empty()) {
          get_rb(b)->RestoreMtpOnly(r.State(), nullptr);
          tokens_per_slot[static_cast<size_t>(b)] = {r.last_token};
        } else {
          tokens_per_slot[static_cast<size_t>(b)].reserve(drafts.size() + 1u);
          tokens_per_slot[static_cast<size_t>(b)].push_back(r.last_token);
          tokens_per_slot[static_cast<size_t>(b)].insert(tokens_per_slot[static_cast<size_t>(b)].end(),
                                                         drafts.begin(), drafts.end());
          drafts_per_slot[static_cast<size_t>(b)] = std::move(drafts);
          snaps[static_cast<size_t>(b)] = get_rb(b);
        }
      }

      // C2: Batched pre-verify warm of mtp_mla[0] at saved_pos[b] - 1 for any k == 0 slot BEFORE verify overwrites last_hidden!
      std::vector<crucible::glm5next::Glm5NextMtpWarmSlot> pre_warm_slots;
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        if (tokens_per_slot[static_cast<size_t>(b)].empty()) {
          tokens_per_slot[static_cast<size_t>(b)] = {r.last_token};
        }
        if (drafts_per_slot[b].empty() && r.req.spec > 0 && !dw_.mtp_layers.empty() &&
            !r.State().mtp_mla.empty() && saved_pos[static_cast<size_t>(b)] > 0 &&
            r.State().mtp_warmed_pos <= saved_pos[static_cast<size_t>(b)] - 1) {
          mutated = true;
          crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
          ws_slot.state = &r.State();
          ws_slot.d_trunk_hidden = r.State().last_hidden;
          ws_slot.tokens = {r.last_token};
          ws_slot.mtp_pos0 = saved_pos[static_cast<size_t>(b)] - 1;
          ws_slot.set_exact_watermark = false;
          pre_warm_slots.push_back(std::move(ws_slot));
        }
        row_off[static_cast<size_t>(b)] = total_rows;
        total_rows += static_cast<int>(tokens_per_slot[static_cast<size_t>(b)].size());
      }
      if (!pre_warm_slots.empty()) {
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, pre_warm_slots, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }

      mutated = true;
      std::vector<bool> verify_row_ablate;
      verify_row_ablate.reserve(static_cast<size_t>(total_rows));
      for (int b = 0; b < B; ++b) {
        const bool is_abl = requests_.at(ids[static_cast<size_t>(b)]).req.ablate;
        verify_row_ablate.insert(verify_row_ablate.end(), tokens_per_slot[static_cast<size_t>(b)].size(), is_abl);
      }
      const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, verify_row_ablate);
      std::vector<float> vlogits;
      std::vector<int> vargmax;
      sampling::CandidateRows candidates;
      if (plan.can_compact) {
        vargmax = crucible::glm5next::RunGlm5NextBatchedVerifyArgmaxTu(dw_, states, tokens_per_slot, snaps, ws_,
                                                                       nullptr, abl_pass);
        if (!plan.all_greedy) candidates = ReadShortlist(total_rows, plan.max_top_k, vlogits);
      } else {
        vlogits =
            crucible::glm5next::RunGlm5NextBatchedVerifyTu(dw_, states, tokens_per_slot, snaps, ws_, nullptr, abl_pass);
      }

      const bool device_tail = plan.all_greedy || !candidates.empty();
      Events out;
      std::vector<float> agg_logits;
      std::vector<int> gpu_tail_rows;
      if (device_tail) {
        gpu_tail_rows.reserve(static_cast<size_t>(B));
      } else {
        agg_logits.reserve(static_cast<size_t>(B) * static_cast<size_t>(vocab));
      }
      const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      std::vector<crucible::glm5next::Glm5NextMtpWarmSlot> post_warm_slots;
      post_warm_slots.reserve(static_cast<size_t>(B));

      for (int b = 0; b < B; ++b) {
        const uint64_t req_id = ids[static_cast<size_t>(b)];
        Glm5NextGpuRequest& r = requests_.at(req_id);
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };

        const auto& drafts = drafts_per_slot[static_cast<size_t>(b)];
        const int k = static_cast<int>(drafts.size());
        const int r_off = row_off[static_cast<size_t>(b)];
        auto [emitted, n_accepted, stopped, done] = r.Verify(drafts, r_off, vocab, vargmax, vlogits, candidates, copied[b], is_stop);

        if (copied[b]) r.history->ObserveCopy(k, n_accepted);
        if (!exact_mode && spec_k_cap[static_cast<size_t>(b)] > 0) {
          const int di = slot_to_di[static_cast<size_t>(b)];
          const int k_drafted =
              (di >= 0) ? std::min(spec_k_draft[static_cast<size_t>(b)],
                                   static_cast<int>(batch_chain.tokens[static_cast<size_t>(di)].size()))
                        : 0;
          const float* probs_ptr =
              (di >= 0 && k_drafted > 0 &&
               static_cast<int>(batch_chain.probs[static_cast<size_t>(di)].size()) >= k_drafted)
                  ? batch_chain.probs[static_cast<size_t>(di)].data()
                  : nullptr;
          r.adaptive_draft.Observe(k_drafted, k, n_accepted, probs_ptr, spec_k_cap[static_cast<size_t>(b)]);
        }

        if (!done && k > 0) {
          auto* rb = get_rb(b);
          float* prev_h_b = ws_.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H);
          if (n_accepted < k) {
            crucible::glm5next::RunGlm5NextRestoreVerifyStepTu(
                *rb, n_accepted, r.State(),
                ws_.mtp_trunk_h + static_cast<size_t>(r_off + n_accepted) * static_cast<size_t>(H), nullptr);
          }
          int anchor_rebuild = -1;
          if (rb->save_mtp_idx || copied[b]) {
            rb->RestoreMtpIdxAndPrevHidden(r.State(), prev_h_b, nullptr);
            anchor_rebuild = r.last_token;
          }
          crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
          ws_slot.state = &r.State();
          ws_slot.d_prev_hidden = prev_h_b;
          ws_slot.d_trunk_hidden = ws_.mtp_trunk_h + static_cast<size_t>(r_off) * static_cast<size_t>(H);
          ws_slot.tokens.assign(emitted.begin(), emitted.begin() + n_accepted);
          ws_slot.anchor_token = anchor_rebuild;
          ws_slot.mtp_pos0 = saved_pos[static_cast<size_t>(b)];
          ws_slot.set_exact_watermark = true;
          post_warm_slots.push_back(std::move(ws_slot));
        }

        r.decode_seconds += dt;
        const size_t tail_idx = static_cast<size_t>(r_off) + (emitted.size() - 1u);
        if (device_tail) {
          gpu_tail_rows.push_back(static_cast<int>(tail_idx));
        } else {
          const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
          agg_logits.insert(agg_logits.end(), tail_row, tail_row + vocab);
        }

        if (k > 0) {
          r.has_draft = true;
          r.draft_proposed += k;
          r.draft_accepted += n_accepted;
          r.draft_steps += 1;
        }

        for (int tok : emitted) {
          r.Record(tok);
          Event ev;
          ev.kind = CRUCIBLE_EVENT_TOKEN;
          ev.request_id = r.id;
          ev.slot_generation = r.slot_generation;
          ev.token = tok;
          ev.prompt_tokens = r.req.ids.size();
          ev.completion_tokens = uint64_t(r.generated);
          ev.slot_context = r.State().max_ctx;
          out.push_back(ev);
        }
        if (done) {
          Event d;
          d.kind = CRUCIBLE_EVENT_DONE;
          d.request_id = r.id;
          d.slot_generation = r.slot_generation;
          d.stopped = stopped;
          d.prompt_tokens = r.req.ids.size();
          d.completion_tokens = uint64_t(r.generated);
          d.slot_context = r.State().max_ctx;
          r.SetDoneMetrics(d);
          d.has_draft = r.has_draft;
          d.draft_proposed = r.draft_proposed;
          d.draft_accepted = r.draft_accepted;
          d.draft_steps = r.draft_steps;
          out.push_back(d);
          requests_.erase(r.id);
        }
      }
      if (!post_warm_slots.empty()) {
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, post_warm_slots, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }
      if (logit_view_) {
        if (device_tail) {
          logit_view_->SetGpu(ws_.logits, std::move(gpu_tail_rows));
        } else {
          logit_view_->SetHost(std::move(agg_logits));
        }
      }
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
    Glm5NextGpuRequest& r = it->second;
    if (!r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request not prefilled");
    }
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.State().max_ctx - r.State().pos;
    const auto route = r.sampling_opts.Route(dw_.cfg.geom);
    if (!mtp_enabled_ || !rollback_ || r.req.spec <= 0 || remaining <= 1 || room_ctx <= 1 || route.single_step) {
      return Step({id});
    }
    ws_.moe_route = route.moe;

    auto is_stop = [&](int tok) -> bool {
      const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
      const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
      return hit_eos || hit_id;
    };

    const int vocab = dw_.cfg.geom.vocab_size;
    const bool exact_mode = crucible::NumericsExact();
    const int max_ws_drafts = std::min(ws_.max_r, ws_.max_logit_rows) - 1;
    const int k_copy_cap = std::min({r.req.lookup, crucible::glm5next::Glm5NextKdaRollbackBuffer::kMaxDraftTokens,
                                     remaining - 1, room_ctx - 1, max_ws_drafts});
    const int k_cap = std::min({r.req.spec, crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth, remaining - 1,
                                room_ctx - 1, max_ws_drafts});
    if (k_copy_cap <= 0 && k_cap <= 0) return Step({id});

    auto drafts = (k_copy_cap > 0) ? r.CopyDraft(k_copy_cap, dw_.cfg) : std::vector<int>{};
    const bool copied = !drafts.empty();
    const int k_draft = exact_mode ? k_cap : r.adaptive_draft.ChooseDraftDepth(k_cap, 1);
    if (!copied && k_draft <= 0) {
      r.adaptive_draft.Observe(0, 0, 0, nullptr, k_cap);
      return Step({id});
    }

    const double t0 = glm5next::SteadyNowSeconds();
    bool mutated = false;
    try {
      const int saved_pos = r.State().pos;
      rollback_->CaptureMtpOnly(r.State(), nullptr);
      mutated = true;

      crucible::glm5next::Glm5NextMtpDraftChainResult chain;
      if (!copied) {
        {
          auto sampler = r.NewSampler(k_draft);
          float early_floors[crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth]{};
          const float* early_ptr = nullptr;
          if (!exact_mode && !sampler && !r.adaptive_draft.ProbeDue() && k_draft > 1) {
            for (int j = 0; j < crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth; ++j) {
              early_floors[j] = crucible::glm5next::Glm5NextAdaptiveDraftState::VerifyConfidenceFloor(j, 1);
            }
            early_ptr = early_floors;
          }
          chain = crucible::glm5next::RunGlm5NextMtpDraftChainProbsTu(
              dw_, r.State(), r.last_token, k_draft, ws_, /*compute_probs=*/!exact_mode, nullptr, sampler.get(),
              early_ptr);
        }
        if (!exact_mode) r.draft_feedback.Calibrate(chain.probs, r.adaptive_draft);
        const int avail_raw = static_cast<int>(chain.tokens.size());
        const int conf_keep =
            exact_mode ? avail_raw : r.adaptive_draft.PruneByConfidence(chain.probs.data(), avail_raw, 1);
        drafts.reserve(static_cast<size_t>(conf_keep));
        for (int j = 0; j < conf_keep; ++j) {
          const int d = chain.tokens[static_cast<size_t>(j)];
          if (d < 0 || d >= vocab || is_stop(d)) break;
          drafts.push_back(d);
        }
      }
      if (drafts.empty()) {
        rollback_->RestoreMtpOnly(r.State(), nullptr);
        if (!exact_mode) r.adaptive_draft.Observe(static_cast<int>(chain.tokens.size()), 0, 0, chain.probs.data(), k_cap);
        mutated = false;
        return Step({id});
      }

      const int k = static_cast<int>(drafts.size());
      std::vector<int> verify_toks;
      verify_toks.reserve(static_cast<size_t>(k + 1));
      verify_toks.push_back(r.last_token);
      verify_toks.insert(verify_toks.end(), drafts.begin(), drafts.end());

      const auto plan = BatchTarget({&id, 1});
      ScopedHeadScreenHint head(ws_, plan.hint);
      sampling::CandidateRows candidates;
      std::vector<float> vlogits;
      std::vector<int> vargmax;
      const crucible::FamilyAblationPass abl_pass = crucible::MakeSingleRowAblationPass(abl_, r.req.ablate);
      if (plan.can_compact) {
        vargmax = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
            dw_, verify_toks, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/false, /*warm_mtp=*/false, nullptr,
            rollback_.get(), abl_pass);
        if (!plan.all_greedy) candidates = ReadShortlist(k + 1, plan.max_top_k, vlogits);
      } else {
        vlogits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, verify_toks, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/false, /*warm_mtp=*/false, nullptr,
            rollback_.get(), abl_pass);
      }

      auto [emitted, n_accepted, stopped, done] = r.Verify(drafts, 0, vocab, vargmax, vlogits, candidates, copied, is_stop);

      if (copied) r.history->ObserveCopy(k, n_accepted);
      else if (!exact_mode) {
        r.adaptive_draft.Observe(static_cast<int>(chain.tokens.size()), k, n_accepted, chain.probs.data(), k_cap);
      }

      if (!done) {
        const int H = dw_.cfg.geom.hidden_size;
        if (n_accepted < k) {
          crucible::glm5next::RunGlm5NextRestoreVerifyStepTu(
              *rollback_, n_accepted, r.State(),
              ws_.mtp_trunk_h + static_cast<size_t>(n_accepted) * static_cast<size_t>(H), nullptr);
        }
        int anchor_rebuild = -1;
        // A copy skips the neural pass that normally writes the anchor. Warm it
        // with the accepted rows, using the hidden state from before verification.
        if (rollback_->save_mtp_idx || copied) {
          rollback_->RestoreMtpIdxAndPrevHidden(r.State(), ws_.prev_last_hidden, nullptr);
          anchor_rebuild = r.last_token;
        }
        crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
        ws_slot.state = &r.State();
        ws_slot.d_prev_hidden = ws_.prev_last_hidden;
        ws_slot.d_trunk_hidden = ws_.mtp_trunk_h;
        ws_slot.tokens.assign(emitted.begin(), emitted.begin() + n_accepted);
        ws_slot.anchor_token = anchor_rebuild;
        ws_slot.mtp_pos0 = saved_pos;
        ws_slot.set_exact_watermark = true;
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, {std::move(ws_slot)}, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }

      r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      const size_t tail_idx = emitted.size() - 1u;
      if (logit_view_) {
        if (plan.all_greedy || !candidates.empty()) {
          logit_view_->SetGpu(ws_.logits, {static_cast<int>(tail_idx)});
        } else {
          const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
          logit_view_->SetHost(std::vector<float>(tail_row, tail_row + vocab));
        }
      }

      r.has_draft = true;
      r.draft_proposed += k;
      r.draft_accepted += n_accepted;
      r.draft_steps += 1;

      Events out;
      out.reserve(emitted.size() + (done ? 1 : 0));
      for (int tok : emitted) {
        r.Record(tok);
        Event ev;
        ev.kind = CRUCIBLE_EVENT_TOKEN;
        ev.request_id = r.id;
        ev.slot_generation = r.slot_generation;
        ev.token = tok;
        ev.prompt_tokens = r.req.ids.size();
        ev.completion_tokens = uint64_t(r.generated);
        ev.slot_context = r.State().max_ctx;
        out.push_back(ev);
      }
      if (done) {
        Event d;
        d.kind = CRUCIBLE_EVENT_DONE;
        d.request_id = r.id;
        d.slot_generation = r.slot_generation;
        d.stopped = stopped;
        d.prompt_tokens = r.req.ids.size();
        d.completion_tokens = uint64_t(r.generated);
        d.slot_context = r.State().max_ctx;
        r.SetDoneMetrics(d);
        d.has_draft = r.has_draft;
        d.draft_proposed = r.draft_proposed;
        d.draft_accepted = r.draft_accepted;
        d.draft_steps = r.draft_steps;
        out.push_back(d);
        requests_.erase(r.id);
      }
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  Events FailRequestRecoverable(Glm5NextGpuRequest& r, std::string msg, bool truncate_slot = false) {
    if (truncate_slot && r.slot) r.slot->Truncate(0);
    Event ev;
    ev.kind = CRUCIBLE_EVENT_ERROR;
    ev.request_id = r.id;
    ev.slot_generation = r.slot_generation;
    ev.message = std::move(msg);
    requests_.erase(r.id);
    return {ev};
  }

  size_t PendingRollbackBytes() const {
    return rollback_ ? (size_t(info_.slots) - 1 - conc_rollbacks_.size()) * rollback_->total_bytes : 0;
  }

  glm5next::TargetPlan BatchTarget(std::span<const uint64_t> ids) const {
    glm5next::TargetPlan plan;
    for (const auto id : ids) plan.Include(requests_.at(id).sampling_opts);
    if (!dw_.FrontQ2() || abl_ || NumericsExact()) plan.hint = HeadScreenHint::kExact;
    return plan;
  }

  std::optional<glm5next::StepRoute> BatchRoute(std::span<const uint64_t> ids) const {
    const auto route = requests_.at(ids.front()).sampling_opts.Route(dw_.cfg.geom);
    for (const auto id : ids.subspan(1)) {
      if (requests_.at(id).sampling_opts.Route(dw_.cfg.geom) != route) return std::nullopt;
    }
    return route;
  }

  Events SplitStep(const std::vector<uint64_t>& ids, bool verify, bool single = false) {
    const size_t vocab = size_t(dw_.cfg.geom.vocab_size);
    std::vector<float> agg(logit_view_ ? ids.size() * vocab : 0);
    auto route = [&](uint64_t id) { return requests_.at(id).sampling_opts.Route(dw_.cfg.geom); };
    try {
      auto out = glm5next::SplitSteps(ids, single, route, [&](const auto& group, auto index) {
        Events events = verify ? VerifyStep(group) : Step(group);
        // The next group can overwrite the same device workspace.
        if (logit_view_) {
          for (size_t i = 0; i < group.size(); ++i) {
            logit_view_->CopyRows(i, 1, vocab, agg.data() + index(group[i]) * vocab);
          }
        }
        return events;
      });
      if (logit_view_) logit_view_->SetHost(std::move(agg));
      return out;
    } catch (...) {
      // An earlier slot may already have advanced, even if the failing call did not start its pass.
      poisoned_ = true;
      throw;
    }
  }

  struct PreparedChunkImage {
    size_t index = 0;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<float> cthw;
  };

  std::vector<PreparedChunkImage> PrepareChunkImages(Glm5NextGpuRequest& r, size_t chunk_off, size_t chunk_end) const {
    const auto& v = dw_.cfg.vision;
    std::vector<PreparedChunkImage> out;
    for (size_t i = 0; i < r.images.size(); ++i) {
      const auto& img = r.images[i];
      const size_t img_s = static_cast<size_t>(img.offset);
      const size_t img_e = static_cast<size_t>(img.End(v));
      if (img_s < chunk_end && img_e > chunk_off && r.encoded_image_flags[i] == 0u) {
        const std::vector<uint8_t> rgb =
            (i < r.staged_images.size()) ? glm5next::ConsumeGlm5NextStagedImage(r.staged_images[i], img)
                                         : glm5next::ReadGlm5NextImageRgb(img);
        std::vector<float> cthw =
            glm5next::NormalizeGlm5NextRgbToCthw(rgb, img.height, img.width, v.temporal_patch_size);
        out.push_back({i, img.height / v.patch_size, img.width / v.patch_size, std::move(cthw)});
      }
    }
    return out;
  }

  void EncodePreparedChunkImages(Glm5NextGpuRequest& r, const std::vector<PreparedChunkImage>& prepared) {
    const auto& v = dw_.cfg.vision;
    for (const auto& item : prepared) {
      const auto& img = r.images[item.index];
      std::vector<float> emb =
          crucible::glm5next::RunGlm5NextVisionTu(dw_, item.cthw.data(), item.grid_h, item.grid_w, ws_, nullptr);
      r.encoded_spans[item.index] = {img.offset, img.End(v), std::move(emb)};
      r.encoded_image_flags[item.index] = 1u;
      ++vision_images_encoded_;
    }
  }

  static void ReleaseConsumedImageSpans(Glm5NextGpuRequest& r, size_t cursor_end) noexcept {
    for (size_t i = 0; i < r.encoded_spans.size(); ++i) {
      if (r.encoded_image_flags[i] == 1u && static_cast<size_t>(r.encoded_spans[i].end) <= cursor_end) {
        r.encoded_spans[i].embeds.clear();
        r.encoded_spans[i].embeds.shrink_to_fit();
        r.encoded_image_flags[i] = 2u;
      }
    }
  }

  void SavePrefix(Glm5NextGpuRequest& r, const CacheFrontier& frontier) {
    // Key only the rows actually committed by the forward pass, even if its scheduling changes.
    if (size_t(r.State().pos) != frontier.position) return;
    if (glm5next::ClampGlm5NextCachedTokens(frontier.position, r.images, dw_.cfg.vision) != frontier.position) return;
    const double start = glm5next::SteadyNowSeconds();
    const auto key_prefix = r.CacheKey().first(frontier.position);
    const auto ids = std::span<const int>(r.req.ids).first(frontier.position);
    auto prefix_meta = r.image_meta.empty()
                           ? std::vector<crucible::glm5next::Glm5NextCachedImageMeta>{}
                           : glm5next::ExtractGlm5NextCachedImageMeta(r.images, dw_.cfg.vision, frontier.position);
    // Other slots can use a shared prefix only if it has a portable host copy.
    const bool local = r.slot->Save(key_prefix, r.cache_policy, mtp_enabled_ && r.req.spec > 0, {}, prefix_meta);
    if (local && frontier.retention != CacheRetention::Shared) {
      r.capture_seconds += glm5next::SteadyNowSeconds() - start;
      return;
    }
    // Both the cache index and immutable snapshot keep the token key.
    const size_t payload = crucible::glm5next::PrefixSnapshot::Bytes(r.State());
    size_t meta_bytes = 0;
    for (const auto& m : prefix_meta) meta_bytes += sizeof(m) + m.digest.capacity();
    const size_t charge =
        payload + 2 * ids.size_bytes() + sizeof(Glm5NextCacheEntry) + meta_bytes + kConversationPolicyBytes;
    // MemAvailable already excludes allocated slots, including idle owners. Protect the remaining
    // concurrency before admitting a portable host copy on a unified-memory machine.
    const size_t pending = reserved_.PendingBytes() + PendingRollbackBytes();
    const uint64_t free = AvailableHostMemory().value_or(0);
    cache_.Capture(
        r.CacheKey(), r.cache_policy, frontier, charge, free > pending ? free - pending : 0,
        [&] {
          auto resume = BatchFrontierResume(frontier.position, 0);
          if (mtp_enabled_ && r.req.spec > 0) {
            resume.have_carry = true;
            resume.mpos = r.State().mtp_warmed_pos;
          }
          return std::make_shared<Glm5NextCacheEntry>(Glm5NextCacheEntry{
              {ids.begin(), ids.end()}, std::move(resume), {r.State(), payload}, std::move(prefix_meta)});
        },
        r.req.ids);
    r.capture_seconds += glm5next::SteadyNowSeconds() - start;
  }

  void ValidateStepIds(const std::vector<uint64_t>& ids) const {
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: empty step request_ids");
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: duplicate request id in step");
      }
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
      if (!it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request not prefilled");
      }
    }
  }

  // A common maximum k is safe for mixed requests. Each row sorts by the
  // original tie rule and cuts to its own k before normalization.
  sampling::CandidateRows ReadShortlist(int rows, int k, std::vector<float>& full) {
    const int vocab = dw_.cfg.geom.vocab_size;
    auto result = shortlist_.Select(ws_.logits, rows, vocab, vocab, k);
    if (result.empty()) {
      full.resize(size_t(rows) * vocab);
      HIP_OK(hipMemcpy(full.data(), ws_.logits, full.size() * sizeof(float), hipMemcpyDeviceToHost));
    }
    return result;
  }

  Events EmitGreedyToken(Glm5NextGpuRequest& r, int tok) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.State().max_ctx;
      r.SetDoneMetrics(done);
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    if (r.penalties.Active()) r.penalties.Add(tok);
    r.Record(tok);
    const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
    const bool hit_stop = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_eos || hit_stop;

    Event tok_ev;
    tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
    tok_ev.request_id = r.id;
    tok_ev.slot_generation = r.slot_generation;
    tok_ev.token = tok;
    tok_ev.prompt_tokens = r.req.ids.size();
    tok_ev.completion_tokens = uint64_t(r.generated);
    tok_ev.slot_context = r.State().max_ctx;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = r.State().max_ctx;
      r.SetDoneMetrics(done);
      done.has_draft = r.has_draft;
      done.draft_proposed = r.draft_proposed;
      done.draft_accepted = r.draft_accepted;
      done.draft_steps = r.draft_steps;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  Events EmitSampled(Glm5NextGpuRequest& r, const float* row_logits, int vocab) {
    if (r.req.max_tokens <= 0) return EmitGreedyToken(r, 0);
    const uint64_t draw_pos = r.NextPosition();
    const int tok = glm5next::SampleGlm5NextToken(row_logits, vocab, r.sampling_opts.Active(), r.penalties, draw_pos);
    return EmitGreedyToken(r, tok);
  }

  const crucible::glm5next::Glm5NextDeviceWeights& dw_;
  const crucible::FamilyDeviceAblation* abl_ = nullptr;
  crucible::glm5next::Glm5NextDeviceWorkspace ws_;
  sampling::GpuShortlist shortlist_;
  std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer> rollback_;
  std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> conc_rollbacks_;
  SessionInfo info_;
  bool mtp_enabled_ = false;
  Glm5NextGpuLogitView* logit_view_ = nullptr;
  GlmSlots reserved_;
  BatchConversationCache<Glm5NextCacheEntry> cache_;
  uint64_t next_generation_ = 1;
  uint64_t vision_images_encoded_ = 0;
  bool poisoned_ = false;
  std::map<uint64_t, Glm5NextGpuRequest> requests_;
};

class Glm5NextGpuEngine final : public EngineBackend {
 public:
  explicit Glm5NextGpuEngine(const LoadConfig& config, bool batch_serve = false)
      : cfg_(glm5next::LoadValidatedConfig(config.checkpoint)), mtp_enabled_(config.mtp_window != 0) {
    if (cfg_.geom.n_routed_experts > 0 && cfg_.geom.num_experts_per_tok > 0) {
      const int group_cap = (cfg_.geom.n_group > 0)
                                ? (cfg_.geom.n_routed_experts / cfg_.geom.n_group) * cfg_.geom.topk_group
                                : cfg_.geom.n_routed_experts;
      const int max_top_k = std::min({cfg_.geom.n_routed_experts, group_cap, crucible::kMaxRuntimeMoeTopK});
      try {
        const auto moe_cfg = crucible::MoeRoutingConfigFromEnv(
            cfg_.geom.num_experts_per_tok, cfg_.geom.n_routed_experts, max_top_k);
        cfg_.geom.native_num_experts_per_tok = cfg_.geom.num_experts_per_tok;
        cfg_.geom.num_experts_per_tok = moe_cfg.top_k;
        cfg_.geom.moe_alpha_norm = moe_cfg.alpha_norm;
        if (moe_cfg.IsOverride() || moe_cfg.alpha_norm) {
          std::fprintf(stderr, "glm5next moe routing: top_k=%d (native=%d) alpha_norm=%d\n",
                       cfg_.geom.num_experts_per_tok, cfg_.geom.native_num_experts_per_tok,
                       cfg_.geom.moe_alpha_norm ? 1 : 0);
        }
      } catch (const std::invalid_argument& e) {
        throw Failure(CRUCIBLE_E_CONFIG, e.what());
      }
    }
    const int ctx = config.context > 0 ? config.context : cfg_.geom.max_position_embeddings;
    if (ctx <= 0 || ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_CONFIG, "glm5next GPU plugin: requested context exceeds max_position_embeddings");
    }
    const int prefill = config.prefill_rows > 0 ? config.prefill_rows : std::min(2048, ctx);

    namespace fs = std::filesystem;
    const fs::path dir(config.checkpoint);
    // Only batch-v1 consumes token IDs exclusively. The raw engine API can call CopyLogits after any step.
    bool screen, forced = false;
    try {
      screen = HeadScreenFromEnv(&forced) && batch_serve;
    } catch (const std::invalid_argument& e) {
      throw Failure(CRUCIBLE_E_CONFIG, e.what());
    }
    const bool has_weights = fs::exists(dir / "model.safetensors.index.json");
    if (has_weights) {
      try {
        device_weights_ = std::make_unique<crucible::glm5next::Glm5NextDeviceWeights>(
            crucible::glm5next::LoadGlm5NextGpuWeightsFromCheckpoint(config.checkpoint, cfg_));
        if ((mtp_enabled_ || screen) && !NumericsExact()) {
          using Mode = crucible::glm5next::Glm5NextHeadMode;
          if (screen) device_weights_->head_mode = forced ? Mode::kOn : Mode::kAuto;
          crucible::glm5next::RunGlm5NextInitDraftHeadQ2Tu(*device_weights_, AvailableHostMemory().value_or(0), nullptr);
          if (!device_weights_->draft_head_q2_vocab) device_weights_->head_mode = Mode::kOff;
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
    }

    try {
      const crucible::AblationGeometry abl_geom{cfg_.geom.num_hidden_layers, cfg_.geom.hidden_size, 0, false,
                                                "glm5next"};
      ablation_ = crucible::LoadFamilyDeviceAblationFromEnv(abl_geom);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
    }

    info_.vocab = cfg_.geom.vocab_size;
    info_.context = ctx;
    info_.prefill_rows = prefill;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
    info_.ablate_request = ablation_.has_value() && ablation_->request_mode;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    if (!device_weights_) {
      return std::make_unique<glm5next::Glm5NextHostSession>(cfg_, slots, info_.context, config);
    }
    return std::make_unique<Glm5NextGpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                mtp_enabled_, &logit_view_, config,
                                                ablation_ ? &(*ablation_) : nullptr);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU plugin: CopyLogits row range out of bounds");
    }
    if (rows == 0) return;
    logit_view_.CopyRows(size_t(first_row), size_t(rows), size_t(info_.vocab), dst);
  }

  int LogitRows() const override {
    if (info_.vocab <= 0) return 0;
    if (!logit_view_.host_logits.empty()) return int(logit_view_.host_logits.size() / size_t(info_.vocab));
    if (logit_view_.gpu_logits != nullptr) return int(logit_view_.gpu_row_indices.size());
    return 0;
  }

 private:
  crucible::glm5next::Glm5NextConfig cfg_;
  bool mtp_enabled_ = true;
  std::unique_ptr<crucible::glm5next::Glm5NextDeviceWeights> device_weights_;
  std::optional<crucible::FamilyDeviceAblation> ablation_;
  EngineInfo info_;
  Glm5NextGpuLogitView logit_view_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<Glm5NextGpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<glm5next::Glm5NextHostServe>(
      config, std::move(sink), [](const LoadConfig& lc) {
        return std::make_unique<Glm5NextGpuEngine>(lc, /*batch_serve=*/true);
      });
}

}  // namespace crucible::ffi
