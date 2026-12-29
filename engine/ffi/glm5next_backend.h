// Pure-host GLM-5.3-Flash (glm5_next) backend and shared batch-v1 serve loop for the Crucible C ABI
// (backend.h / crucible_plugin_v1.h). Validates config.json fail-closed through LoadGlm5NextConfig and serves the
// full batch-v1 protocol (ready, open, prefill, step, verify_step, spec_step, close, ping, shutdown) over either
// the pure-host skeleton (libcrucible_glm5next_host.so) or the live gfx1151 GPU engine (libcrucible_glm5next.so).
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/glm5next/arena_plan.h"
#include "../model/glm5next/config.h"
#include "../model/glm5next/geometry.h"
#include "../model/glm5next/prefix_snapshot.h"
#include "../model/glm5next/vision_cache.h"
#include "../runtime/batch_admission.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/sha256.h"
#include "../serve/batch_conversation_cache.h"
#include "glm5next_reserved_frontiers.h"
#include "backend.h"
#include "plugin_batch_serve.h"

namespace crucible::ffi::glm5next {

inline constexpr int kGlm5NextMaxServeStreams = 8;
inline constexpr int kGlm5NextMaxPrefillRows = 4096;
inline constexpr std::string_view kGlm5NextSessionLabel = "glm5next session: ";
using crucible::glm5next::kGlm5NextMaxImagePath;
using crucible::glm5next::kGlm5NextMaxImages;
using crucible::SteadyNowSeconds;
using ffi::SamplingOptionsFromRequest;

inline crucible::glm5next::Glm5NextConfig LoadValidatedConfig(const std::string& dir) {
  if (!crucible::glm5next::IsGlm5NextCheckpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "glm5next plugin: checkpoint is not model_type \"glm5_next\": " + dir);
  }
  try {
    return crucible::glm5next::LoadGlm5NextConfig(dir);
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
}

inline bool IsGlm5NextEos(const crucible::glm5next::Glm5NextConfig& cfg, int tok) noexcept {
  if (cfg.eos_token_ids.empty()) return tok == cfg.PrimaryEos();
  return std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), tok) != cfg.eos_token_ids.end();
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  return ffi::ResolveSlotContext(req, session_context, kGlm5NextSessionLabel);
}

inline void ValidateOpenRequest(const OpenRequest& req, const crucible::glm5next::Glm5NextGeometry& g,
                                int slot_context) {
  ValidateCommonOpenRequest(req, g.vocab_size, slot_context, /*max_spec=*/16,
                            crucible::glm5next::Glm5NextMaxThinkingTopK(g), kGlm5NextSessionLabel);
  if (req.lookup < 0 || req.lookup > 7 || req.lookup_min < 1 || req.lookup_min > 32) {
    RefuseOpen(kGlm5NextSessionLabel, "lookup must be in [0,7] and lookup_min in [1,32]");
  }
  if (req.phases.think_moe_alpha_norm && !g.norm_topk_prob) {
    RefuseOpen(kGlm5NextSessionLabel, "think_moe_alpha_norm requires norm_topk_prob");
  }
  try {
    ValidateCacheBreakpoints(req.cache_breakpoints, req.ids.size());
  } catch (const std::exception& e) {
    RefuseOpen(kGlm5NextSessionLabel, e.what());
  }
}

inline int SampleGlm5NextToken(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                               const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  return SampleHostToken("glm5next", row_logits, vocab, opts, penalties, position);
}

// ---------------------------------------------------------------------------
// Multimodal image validation, staging, and image-aware cache helpers
// (defined in engine/model/glm5next/vision_cache.h and glm5next_reserved_frontiers.h)
// ---------------------------------------------------------------------------

using crucible::glm5next::AsciiEqualIgnoreCase;
using crucible::glm5next::BuildGlm5NextCacheKey;
using crucible::glm5next::CheckGlm5NextImageFile;
using crucible::glm5next::ClampGlm5NextCachedTokens;
using crucible::glm5next::CollectGlm5NextChunkImageEmbeds;
using crucible::glm5next::ConsumeGlm5NextStagedImage;
using crucible::glm5next::ExtractGlm5NextCachedImageMeta;
using crucible::glm5next::Glm5NextCachedImageMeta;
using crucible::glm5next::Glm5NextCachedImageMetaPrefixMatch;
using crucible::glm5next::Glm5NextCacheFrontiers;
using crucible::glm5next::Glm5NextEncodedImageSpan;
using crucible::glm5next::Glm5NextImageDigest;
using crucible::glm5next::Glm5NextImageInput;
using crucible::glm5next::Glm5NextImagesPrefixMatch;
using crucible::glm5next::Glm5NextImagesToEncode;
using crucible::glm5next::Glm5NextImageTokenKey;
using crucible::glm5next::Glm5NextStagedImage;
using crucible::glm5next::IsValidGlm5NextHex64;
using crucible::glm5next::kGlm5NextStagedRgbBudgetBytes;
using crucible::glm5next::LowercaseGlm5NextHex;
using crucible::glm5next::NormalizeGlm5NextRgbToCthw;
using crucible::glm5next::OpenGlm5NextImageFile;
using crucible::glm5next::ParseGlm5NextImage;
using crucible::glm5next::ParseGlm5NextImages;
using crucible::glm5next::ReadGlm5NextImageRgb;
using crucible::glm5next::ValidateGlm5NextImages;
using crucible::glm5next::VerifyAndStageGlm5NextImage;

// ---------------------------------------------------------------------------
// Session base with optional multimodal image attachment
// ---------------------------------------------------------------------------

class Glm5NextSessionBase : public SessionBackend {
 public:
  Glm5NextSessionBase(int slots, const SessionConfig& settings) {
    if (!settings.slot_contexts.empty() && settings.slot_contexts.size() != size_t(slots)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slot_contexts must have one entry per slot");
    }
  }

  virtual void AttachImages(uint64_t id, std::vector<Glm5NextImageInput> images) = 0;

  virtual Events OpenWithImages(uint64_t id, const OpenRequest& request, std::vector<Glm5NextImageInput> images) {
    Events events = Open(id, request);
    if (!images.empty()) AttachImages(id, std::move(images));
    return events;
  }

  virtual uint64_t VisionImagesEncoded() const noexcept { return 0; }

  // A terminal event can free the request. Only an unfinished command needs a live cursor.
  Events PrefillChunk(uint64_t id, size_t length, std::optional<size_t>& cursor) {
    yielded_.reset();
    Events events = Prefill(id, {}, 0, {});
    if (events.empty() != yielded_.has_value() || (yielded_ && (*yielded_ == 0 || *yielded_ >= length))) {
      throw Failure(CRUCIBLE_E_ENGINE, "glm5next: invalid prefill progress");
    }
    cursor = yielded_.value_or(length);
    return events;
  }

 protected:
  Events YieldPrefill(size_t position) {
    yielded_ = position;
    return {};
  }

 private:
  std::optional<size_t> yielded_;
};

// Pure-host contiguous slot state and buffer matching Glm5NextDeviceState / PrefixSnapshot layout.
struct Glm5NextHostPinnedBuffer {
  std::unique_ptr<uint8_t[]> data;
  uint8_t* Allocate(size_t bytes) {
    data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    return data.get();
  }
};

struct Glm5NextHostSlotState {
  crucible::glm5next::Glm5NextConfig cfg;
  int max_ctx = 0;
  int pos = 0;
  int mtp_warmed_pos = 0;
  size_t total_bytes = 0;
  std::vector<crucible::glm5next::Glm5NextKdaSlotState> kda;
  std::vector<crucible::glm5next::Glm5NextMlaSlotState> mla;
  std::vector<crucible::glm5next::Glm5NextMlaSlotState> mtp_mla;
  float* last_hidden = nullptr;
  std::vector<uint8_t> storage;

  Glm5NextHostSlotState(const crucible::glm5next::Glm5NextConfig& c, int max_context)
      : cfg(c),
        max_ctx(max_context),
        total_bytes(crucible::glm5next::ComputeGlm5NextDeviceStateAllocBytes(c, max_context)),
        storage(total_bytes, 0) {
    const auto& g = cfg.geom;
    const size_t conv_elems =
        static_cast<size_t>(std::max(0, g.kda_short_conv_kernel - 1)) * 3u * static_cast<size_t>(g.KdaProjWidth());
    const size_t kda_s_elems =
        static_cast<size_t>(g.kda_num_heads) * static_cast<size_t>(g.kda_head_dim) * static_cast<size_t>(g.kda_head_dim);
    const size_t kv_fp8_elems = static_cast<size_t>(max_ctx) * static_cast<size_t>(g.kv_lora_rank);
    const size_t n_blocks =
        crucible::glm5next::CeilDiv(static_cast<size_t>(max_ctx), static_cast<size_t>(g.index_kpool));
    const size_t pool_elems = n_blocks * static_cast<size_t>(g.index_head_dim);
    const size_t tail_elems = static_cast<size_t>(g.index_kpool) * static_cast<size_t>(g.index_head_dim);

    size_t off = 0;
    auto take = [&]<class T>(T*& ptr, size_t n) {
      ptr = reinterpret_cast<T*>(storage.data() + off);
      off += crucible::glm5next::Align256(n * sizeof(T));
    };

    const size_t num_layers = static_cast<size_t>(g.num_hidden_layers);
    const size_t num_mtp = static_cast<size_t>(g.num_nextn_predict_layers);
    kda.resize(num_layers);
    mla.resize(num_layers);
    int last_mla = -1;
    for (size_t l = 0; l < num_layers; ++l) {
      if (cfg.layer_types[l] == crucible::glm5next::LayerKind::kLinearKda) {
        take(kda[l].conv_state, conv_elems);
        take(kda[l].recurrent_state_bf16, kda_s_elems);
      } else {
        last_mla = static_cast<int>(l);
        take(mla[l].latent_kv_fp8, kv_fp8_elems);
        take(mla[l].latent_kv_scale, static_cast<size_t>(max_ctx));
        take(mla[l].idx_kpool_bf16, pool_elems);
        take(mla[l].idx_tail_k, tail_elems);
        take(mla[l].idx_tail_gate, tail_elems);
      }
    }
    const bool share_mtp_idx = g.index_share_for_mtp_iteration && (last_mla >= 0);
    mtp_mla.resize(num_mtp);
    for (size_t m = 0; m < num_mtp; ++m) {
      take(mtp_mla[m].latent_kv_fp8, kv_fp8_elems);
      take(mtp_mla[m].latent_kv_scale, static_cast<size_t>(max_ctx));
      if (!share_mtp_idx) {
        take(mtp_mla[m].idx_kpool_bf16, pool_elems);
        take(mtp_mla[m].idx_tail_k, tail_elems);
        take(mtp_mla[m].idx_tail_gate, tail_elems);
      }
    }
    take(last_hidden, static_cast<size_t>(g.hidden_size));
  }

  void Reset() {
    std::fill(storage.begin(), storage.end(), uint8_t{0});
    pos = 0;
    mtp_warmed_pos = 0;
  }

  static void CopyToHost(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
  static void CopyFromHost(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
};

struct Glm5NextHostRunner {
  bool has_vision = false;
  std::function<std::vector<float>(const float* cthw, int grid_h, int grid_w)> encode_vision;
  std::function<std::vector<float>(const std::vector<int>& tokens, const std::vector<float>* image_embeds,
                                   const std::vector<int>* image_slot_map, Glm5NextHostSlotState& state, bool warm_mtp,
                                   const crucible::glm5next::Glm5NextMoeRoute& route)>
      forward;
};

struct Glm5NextHostCacheEntry {
  std::vector<int> hist;
  ConversationResume resume;
  crucible::glm5next::PrefixSnapshot state;
  std::vector<Glm5NextCachedImageMeta> images;
};

// Pure-host executable GLM-5.3-Flash session wiring the production ReservedFrontiers + BatchConversationCache +
// PrefixSnapshot image-aware prefix caching flow for CPU tests and serve-loop verification.
class Glm5NextCachedHostSession final : public Glm5NextSessionBase {
 public:
  using HostSlots = crucible::glm5next::ReservedFrontiers<Glm5NextHostSlotState, Glm5NextHostPinnedBuffer>;

  Glm5NextCachedHostSession(const crucible::glm5next::Glm5NextConfig& cfg, int slots, int context, int prefill_rows,
                            bool mtp_enabled, const SessionConfig& settings, Glm5NextHostRunner runner)
      : Glm5NextSessionBase(slots, settings),
        cfg_(cfg),
        info_{slots, context, std::max(1, prefill_rows)},
        mtp_enabled_(mtp_enabled),
        runner_(std::move(runner)),
        reserved_(cfg_, settings.slot_contexts.empty() ? std::vector<int>(slots, context) : settings.slot_contexts,
                  settings.slot_checkpoints ? (size_t(settings.cache_mib) << 20) : 0,
                  uint64_t(settings.host_reserve_mib) << 20, AvailableHostMemory().value_or(UINT64_MAX),
                  !settings.slot_contexts.empty()),
        cache_((size_t(settings.cache_mib) << 20) - reserved_.ReservedBytes(), {}, slots,
               uint64_t(settings.host_reserve_mib) << 20, settings.cache_probation,
               60.0 * settings.cache_idle_minutes) {
    if (slots <= 0 || slots > kGlm5NextMaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slots must be in 1..8");
    }
    if (context <= 0 || context > cfg.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: context out of range");
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }
  uint64_t VisionImagesEncoded() const noexcept override { return vision_images_encoded_; }
  const std::vector<float>& LastCompletedLogits() const noexcept { return last_completed_logits_; }
  void SetStagedRgbBudgetForTest(size_t bytes) noexcept { staged_rgb_budget_ = bytes; }
  size_t ActiveRequestsForTest() const noexcept { return requests_.size(); }
  size_t DeviceBytesForTest() const noexcept { return reserved_.DeviceBytes(); }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request,
                        std::vector<Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next host session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next host session: all slots are busy");
    }
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, cfg_.geom, slot_ctx);
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: duplicate request id");
    }
    if (!images.empty()) {
      if (!runner_.has_vision || !runner_.encode_vision) {
        throw Failure(CRUCIBLE_E_REFUSED, "glm5next host session: checkpoint has no loaded vision tower");
      }
      try {
        ValidateGlm5NextImages(images, request.ids, cfg_);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    ConversationPolicy policy;
    policy.prefill_rows = info_.pass_rows;
    policy.tenant = crucible::PhaseTenant(request.tenant, request.phases);
    const bool reuse = (cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && request.cache_control == "auto";
    const bool needs_mtp = mtp_enabled_ && request.spec > 0;

    std::vector<int> image_cache_key;
    std::vector<Glm5NextCachedImageMeta> req_image_meta;
    if (!images.empty()) {
      image_cache_key = BuildGlm5NextCacheKey(request.ids, images, cfg_.vision);
      req_image_meta = ExtractGlm5NextCachedImageMeta(images, cfg_.vision, request.ids.size());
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
                                           if (ClampGlm5NextCachedTokens(len, images, cfg_.vision) != len) return false;
                                           return Glm5NextImagesPrefixMatch(snap.images, images, cfg_.vision, len);
                                         })
                   : nullptr;
    const size_t host_hit_len = hit ? hit->snapshot->hist.size() : 0u;

    // Uncached images are read and SHA-256 verified before slot acquisition; cached images trust the
    // digest produced by crucible-server's vision decoder (matching Flash-Next and DeepSeek-V4.1).
    std::vector<Glm5NextStagedImage> staged_images;
    std::vector<Glm5NextEncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;
    if (!images.empty()) {
      const size_t slot_hit_len =
          reuse ? reserved_.PeekMatchLength(slot_ctx, cache_key, policy, needs_mtp, host_hit_len, req_image_meta) : 0u;
      const size_t planned_restored = slot_hit_len > 0 ? slot_hit_len : host_hit_len;
      staged_images.resize(images.size());
      encoded_spans.resize(images.size());
      encoded_image_flags.assign(images.size(), 0u);
      const auto need_encode = Glm5NextImagesToEncode(images, cfg_.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= staged_rgb_budget_);
          staged_images[idx] = VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    const uint64_t gen = next_generation_++;
    const double start = SteadyNowSeconds();
    auto owner = reserved_.Acquire(slot_ctx, reuse ? cache_key : std::span<const int>{}, policy, needs_mtp,
                                   host_hit_len, req_image_meta);
    if (hit && !owner->state->pos) hit->snapshot->state.Restore(*owner->state);
    Events out;
    out.reserve(1);
    auto& r = requests_.try_emplace(id, id, gen, request, cfg_, std::move(owner)).first->second;
    r.cached_tokens = r.State().pos;
    if (r.cached_tokens) r.restore_seconds = SteadyNowSeconds() - start;
    if (!images.empty()) {
      r.images = std::move(images);
      r.image_cache_key = std::move(image_cache_key);
      r.image_meta = std::move(req_image_meta);
      r.staged_images = std::move(staged_images);
      r.encoded_spans = std::move(encoded_spans);
      r.encoded_image_flags = std::move(encoded_image_flags);
    }

    out.push_back(OpenedEvent(id, gen, slot_ctx, uint64_t(r.cached_tokens)));
    return out;
  }

  // Legacy two-step multimodal attachment; production serve uses OpenWithImages atomically to preserve
  // single-slot reserved cuts and OPENED/DONE cached_tokens parity.
  void AttachImages(uint64_t id, std::vector<Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next host session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: unknown request id for AttachImages");
    }
    if (it->second.prefilled || it->second.prefill_started) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: cannot attach images after prefill starts");
    }
    if (!it->second.images.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: images already attached to request");
    }
    if (images.empty()) return;
    if (!runner_.has_vision || !runner_.encode_vision) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next host session: checkpoint has no loaded vision tower");
    }
    auto& r = it->second;
    try {
      ValidateGlm5NextImages(images, r.req.ids, cfg_);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    const int slot_ctx = r.State().max_ctx;
    ConversationPolicy policy = r.cache_policy;
    const bool reuse = (cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && r.req.cache_control == "auto";
    const bool needs_mtp = mtp_enabled_ && r.req.spec > 0;
    std::vector<int> image_cache_key = BuildGlm5NextCacheKey(r.req.ids, images, cfg_.vision);
    std::vector<Glm5NextCachedImageMeta> req_image_meta =
        ExtractGlm5NextCachedImageMeta(images, cfg_.vision, r.req.ids.size());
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
                                           if (ClampGlm5NextCachedTokens(len, images, cfg_.vision) != len) return false;
                                           return Glm5NextImagesPrefixMatch(snap.images, images, cfg_.vision, len);
                                         })
                   : nullptr;
    const size_t host_hit_len = hit ? hit->snapshot->hist.size() : 0u;
    const size_t slot_hit_len =
        reuse ? reserved_.PeekMatchLength(slot_ctx, cache_key, policy, needs_mtp, host_hit_len, req_image_meta,
                                          r.slot.get())
              : 0u;
    const size_t planned_restored = slot_hit_len > 0 ? slot_hit_len : host_hit_len;

    std::vector<Glm5NextStagedImage> staged_images(images.size());
    std::vector<Glm5NextEncodedImageSpan> encoded_spans(images.size());
    std::vector<uint8_t> encoded_image_flags(images.size(), 0u);
    const auto need_encode = Glm5NextImagesToEncode(images, cfg_.vision, planned_restored);
    try {
      size_t staged_bytes = 0;
      for (size_t idx : need_encode) {
        const size_t nbytes = images[idx].Bytes();
        const bool keep_rgb = (staged_bytes + nbytes <= staged_rgb_budget_);
        staged_images[idx] = VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
        if (keep_rgb) staged_bytes += nbytes;
      }
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    const double start = SteadyNowSeconds();
    try {
      r.slot.reset();
      auto acquired = reserved_.Acquire(slot_ctx, reuse ? cache_key : std::span<const int>{}, policy, needs_mtp,
                                        host_hit_len, req_image_meta);
      if (hit && !acquired->state->pos) hit->snapshot->state.Restore(*acquired->state);
      r.slot = std::move(acquired);
      r.cache_policy = r.slot->policy;
      r.cached_tokens = r.State().pos;
      r.restore_seconds = r.cached_tokens ? (SteadyNowSeconds() - start) : 0.0;
    } catch (...) {
      // Remove the request once its slot lease has been dropped so no zombie entry with a null lease survives.
      requests_.erase(it);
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

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int, const PartCallback&) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next host session: session is poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: interleaved prefill is not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: unknown request");
    HostRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: request already prefilled");
    }
    if (!runner_.forward) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next host session: no host forward runner configured");
    }
    r.prefill_started = true;

    const double t0 = SteadyNowSeconds();
    const int vocab = cfg_.geom.vocab_size;
    const int chunk = std::max(1, info_.pass_rows);
    const bool save_end = reserved_.ReservedBytes() && r.req.cache_control != "bypass";
    const bool warm_req_mtp = (mtp_enabled_ && r.req.spec > 0);
    std::vector<float> logits;
    // A later image can fail after an earlier command saved a cut in this slot.
    bool mutated = r.State().pos > r.cached_tokens;
    try {
      if (!r.slot->logits.empty()) logits.assign(r.slot->logits.begin(), r.slot->logits.end());
      std::vector<CacheFrontier> frontiers;
      if ((cache_.Budget() > 0 || reserved_.ReservedBytes() > 0) && r.req.cache_control != "bypass" &&
          r.req.ids.size() > 1) {
        const size_t limit = r.req.ids.size() - 1;
        const size_t boundary = r.req.cache_prefix_tokens ? std::min(size_t(r.req.cache_prefix_tokens), limit) : limit;
        frontiers = Glm5NextCacheFrontiers(r.req.ids.size(), boundary, chunk, size_t(r.req.shared_prefix_tokens),
                                           r.images, cfg_.vision);
      }

      while (size_t(r.State().pos) < r.req.ids.size()) {
        const size_t off = size_t(r.State().pos);
        const auto [route, n] = NextPrefillPass(r, off, size_t(chunk));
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
            return FailRequestRecoverable(r, e.what(), mutated);
          }
          if (!prepared.empty()) {
            mutated = true;
            EncodePreparedChunkImages(r, prepared);
          }
          CollectGlm5NextChunkImageEmbeds(r.encoded_spans, off, n, cfg_.geom.hidden_size, chunk_embeds, chunk_slots);
        }
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        mutated = true;
        logits = runner_.forward(slice, chunk_embeds.empty() ? nullptr : &chunk_embeds,
                                 chunk_slots.empty() ? nullptr : &chunk_slots, r.State(), warm_req_mtp, route);
        if (size_t(r.State().pos) != off + n) throw std::runtime_error("glm5next host: unexpected forward position");
        if (!r.images.empty()) ReleaseConsumedImageSpans(r, off + n);
        for (const auto& frontier : frontiers) {
          if (off + n == frontier.position) SavePrefix(r, frontier);
        }
        const bool is_last = (off + n >= r.req.ids.size());
        if (is_last && save_end) {
          const double start = SteadyNowSeconds();
          if (!r.slot->Save(r.CacheKey(), r.cache_policy, warm_req_mtp, logits, r.image_meta)) {
            throw std::runtime_error("glm5next host: inconsistent prompt-end checkpoint");
          }
          r.capture_seconds += SteadyNowSeconds() - start;
        }
        if (!is_last) {
          r.prefill_seconds += std::max(0.0, SteadyNowSeconds() - t0);
          return YieldPrefill(size_t(r.State().pos));
        }
      }
      r.cache_bytes = cache_.Bytes() + reserved_.ReservedBytes();
      r.device_bytes = reserved_.DeviceBytes();
      r.checkpoint_bytes = reserved_.UsedBytes();
      r.prefill_seconds += std::max(0.0, SteadyNowSeconds() - t0);
      r.prefilled = true;
      r.ClearImageState();
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("glm5next host prefill: unexpected last-row logits size");
      }
      last_completed_logits_ = logits;
      return EmitSampled(r, logits.data(), vocab);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next host session: session is poisoned");
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: empty request_ids");
    Events out;
    const int vocab = cfg_.geom.vocab_size;
    for (uint64_t id : ids) {
      auto it = requests_.find(id);
      if (it == requests_.end() || !it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next host session: request not prefilled");
      }
      HostRequest& r = it->second;
      const double t0 = SteadyNowSeconds();
      const auto route = RouteForPhase(r, r.phase);
      const std::vector<float> logits =
          runner_.forward({r.last_token}, nullptr, nullptr, r.State(), mtp_enabled_ && r.req.spec > 0, route);
      r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
      last_completed_logits_ = logits;
      Events evs = EmitSampled(r, logits.data(), vocab);
      out.insert(out.end(), evs.begin(), evs.end());
    }
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  Events SpecStep(uint64_t id) override { return Step({id}); }
  void Settle() override {}
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  struct HostRequest {
    ConversationPolicy cache_policy;
    uint64_t id = 0;
    uint64_t slot_generation = 0;
    OpenRequest req;
    crucible::sampling::Options base_sampling;
    crucible::sampling::Phase phase;
    crucible::sampling::PenaltyHistory penalties;
    HostSlots::Lease slot;
    std::vector<Glm5NextImageInput> images;
    std::vector<int> image_cache_key;
    std::vector<Glm5NextCachedImageMeta> image_meta;
    std::vector<Glm5NextStagedImage> staged_images;
    std::vector<Glm5NextEncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;
    int generated = 0;
    int last_token = 0;
    bool prefill_started = false;
    bool prefilled = false;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    int cached_tokens = 0;
    size_t cache_bytes = 0, device_bytes = 0, checkpoint_bytes = 0;
    double capture_seconds = 0.0, restore_seconds = 0.0;

    Glm5NextHostSlotState& State() noexcept { return *slot->state; }
    const Glm5NextHostSlotState& State() const noexcept { return *slot->state; }
    std::span<const int> CacheKey() const noexcept {
      return image_cache_key.empty() ? std::span<const int>(req.ids) : std::span<const int>(image_cache_key);
    }
    uint64_t NextPosition() const noexcept { return uint64_t(req.ids.size()) + uint64_t(generated); }
    const crucible::sampling::Options& ActiveSampling() const { return req.phases.Active(base_sampling, phase); }
    void ClearImageState() noexcept {
      images.clear();
      image_cache_key.clear();
      image_meta.clear();
      staged_images.clear();
      encoded_spans.clear();
      encoded_image_flags.clear();
    }

    HostRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::glm5next::Glm5NextConfig& cfg,
                HostSlots::Lease owner)
        : cache_policy(owner->policy),
          id(req_id),
          slot_generation(gen),
          req(std::move(r)),
          base_sampling(SamplingOptionsFromRequest(req)),
          phase(req.phases.Initial()),
          penalties(crucible::sampling::RequestPenalties(req.ids, base_sampling, req.phases, cfg.geom.vocab_size)),
          slot(std::move(owner)) {}
  };

  crucible::glm5next::Glm5NextMoeRoute RouteForPhase(const HostRequest& r, crucible::sampling::Phase p) const {
    const auto& g = cfg_.geom;
    const int k = r.req.phases.RouteK(p, g.num_experts_per_tok, g.NativeTopK());
    return {k, k != g.NativeTopK() && r.req.phases.RouteAlpha(p, g.moe_alpha_norm)};
  }

  std::pair<crucible::glm5next::Glm5NextMoeRoute, size_t> NextPrefillPass(const HostRequest& r, size_t off,
                                                                          size_t chunk) const {
    const size_t rows = std::min(r.req.ids.size() - off, chunk - off % chunk);
    const auto current = RouteForPhase(r, r.phase);
    if (r.req.phases.think_moe_end > 0 && off < size_t(r.req.phases.think_moe_end)) {
      const auto thinking = RouteForPhase(r, crucible::sampling::Phase::Thinking);
      if (thinking != current) return {thinking, std::min(rows, size_t(r.req.phases.think_moe_end) - off)};
    }
    return {current, rows};
  }

  struct PreparedChunkImage {
    size_t index = 0;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<float> cthw;
  };

  std::vector<PreparedChunkImage> PrepareChunkImages(HostRequest& r, size_t chunk_off, size_t chunk_end) const {
    const auto& v = cfg_.vision;
    std::vector<PreparedChunkImage> out;
    for (size_t i = 0; i < r.images.size(); ++i) {
      const auto& img = r.images[i];
      const size_t img_s = static_cast<size_t>(img.offset);
      const size_t img_e = static_cast<size_t>(img.End(v));
      if (img_s < chunk_end && img_e > chunk_off && r.encoded_image_flags[i] == 0u) {
        const std::vector<uint8_t> rgb =
            (i < r.staged_images.size()) ? ConsumeGlm5NextStagedImage(r.staged_images[i], img)
                                         : ReadGlm5NextImageRgb(img);
        std::vector<float> cthw = NormalizeGlm5NextRgbToCthw(rgb, img.height, img.width, v.temporal_patch_size);
        out.push_back({i, img.height / v.patch_size, img.width / v.patch_size, std::move(cthw)});
      }
    }
    return out;
  }

  void EncodePreparedChunkImages(HostRequest& r, const std::vector<PreparedChunkImage>& prepared) {
    const auto& v = cfg_.vision;
    for (const auto& item : prepared) {
      const auto& img = r.images[item.index];
      std::vector<float> emb = runner_.encode_vision(item.cthw.data(), item.grid_h, item.grid_w);
      r.encoded_spans[item.index] = {img.offset, img.End(v), std::move(emb)};
      r.encoded_image_flags[item.index] = 1u;
      ++vision_images_encoded_;
    }
  }

  static void ReleaseConsumedImageSpans(HostRequest& r, size_t cursor_end) noexcept {
    for (size_t i = 0; i < r.encoded_spans.size(); ++i) {
      if (r.encoded_image_flags[i] == 1u && static_cast<size_t>(r.encoded_spans[i].end) <= cursor_end) {
        r.encoded_spans[i].embeds.clear();
        r.encoded_spans[i].embeds.shrink_to_fit();
        r.encoded_image_flags[i] = 2u;
      }
    }
  }

  void SavePrefix(HostRequest& r, const CacheFrontier& frontier) {
    if (size_t(r.State().pos) != frontier.position) return;
    if (ClampGlm5NextCachedTokens(frontier.position, r.images, cfg_.vision) != frontier.position) return;
    const double start = SteadyNowSeconds();
    const auto key_prefix = r.CacheKey().first(frontier.position);
    const auto raw_ids = std::span<const int>(r.req.ids).first(frontier.position);
    auto prefix_meta = r.image_meta.empty() ? std::vector<Glm5NextCachedImageMeta>{}
                                            : ExtractGlm5NextCachedImageMeta(r.images, cfg_.vision, frontier.position);
    const bool local = r.slot->Save(key_prefix, r.cache_policy, mtp_enabled_ && r.req.spec > 0, {}, prefix_meta);
    if (local && frontier.retention != CacheRetention::Shared) {
      r.capture_seconds += SteadyNowSeconds() - start;
      return;
    }
    const size_t payload = crucible::glm5next::PrefixSnapshot::Bytes(r.State());
    size_t meta_bytes = 0;
    for (const auto& m : prefix_meta) meta_bytes += sizeof(m) + m.digest.capacity();
    const size_t charge =
        payload + 2 * raw_ids.size_bytes() + sizeof(Glm5NextHostCacheEntry) + meta_bytes + kConversationPolicyBytes;
    const size_t pending = reserved_.PendingBytes();
    const uint64_t free = AvailableHostMemory().value_or(UINT64_MAX);
    cache_.Capture(
        r.CacheKey(), r.cache_policy, frontier, charge, free > pending ? free - pending : 0,
        [&] {
          auto resume = BatchFrontierResume(frontier.position, 0);
          if (mtp_enabled_ && r.req.spec > 0) {
            resume.have_carry = true;
            resume.mpos = r.State().mtp_warmed_pos;
          }
          return std::make_shared<Glm5NextHostCacheEntry>(Glm5NextHostCacheEntry{
              {raw_ids.begin(), raw_ids.end()}, std::move(resume), {r.State(), payload}, std::move(prefix_meta)});
        },
        r.req.ids);
    r.capture_seconds += SteadyNowSeconds() - start;
  }

  Events FailRequestRecoverable(HostRequest& r, std::string msg, bool truncate_slot = false) {
    if (truncate_slot && r.slot) r.slot->Truncate(0);
    Event ev;
    ev.kind = CRUCIBLE_EVENT_ERROR;
    ev.request_id = r.id;
    ev.slot_generation = r.slot_generation;
    ev.message = std::move(msg);
    requests_.erase(r.id);
    return {ev};
  }

  static Event MakeDone(const HostRequest& r, bool stopped) {
    Event done = DoneEvent(r, stopped, r.State().max_ctx);
    done.cached_tokens = r.cached_tokens;
    done.cache_bytes = r.cache_bytes;
    done.slot_device_bytes = r.device_bytes;
    done.slot_checkpoint_bytes = r.checkpoint_bytes;
    done.capture_seconds = r.capture_seconds;
    done.restore_seconds = r.restore_seconds;
    return done;
  }

  Events EmitSampled(HostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      out.push_back(MakeDone(r, /*stopped=*/false));
      requests_.erase(r.id);
      return out;
    }
    const int tok = SampleGlm5NextToken(row_logits, vocab, r.ActiveSampling(), r.penalties, r.NextPosition());
    if (r.penalties.Active()) r.penalties.Add(tok);
    r.last_token = tok;
    r.phase = r.req.phases.Next(r.phase, tok);
    ++r.generated;

    const bool hit_eos = r.req.default_stop && IsGlm5NextEos(cfg_, tok);
    const bool hit_stop = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_eos || hit_stop;

    out.push_back(TokenEvent(r, tok, r.State().max_ctx));

    if (stopped || r.generated >= r.req.max_tokens) {
      out.push_back(MakeDone(r, stopped));
      requests_.erase(r.id);
    }
    return out;
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  SessionInfo info_;
  bool mtp_enabled_ = false;
  Glm5NextHostRunner runner_;
  HostSlots reserved_;
  BatchConversationCache<Glm5NextHostCacheEntry> cache_;
  uint64_t next_generation_ = 1;
  uint64_t vision_images_encoded_ = 0;
  size_t staged_rgb_budget_ = kGlm5NextStagedRgbBudgetBytes;
  bool poisoned_ = false;
  std::vector<float> last_completed_logits_;
  std::map<uint64_t, HostRequest> requests_;
};

class Glm5NextHostSession : public Glm5NextSessionBase {
 public:
  Glm5NextHostSession(const crucible::glm5next::Glm5NextConfig& cfg, int slots, int context, const SessionConfig& settings)
      : Glm5NextSessionBase(slots, settings), cfg_(cfg), info_{slots, context, 1} {
    if (slots <= 0 || slots > kGlm5NextMaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slots must be in 1..8");
    }
    if (context <= 0 || context > cfg.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: context out of range");
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  void AttachImages(uint64_t id, std::vector<Glm5NextImageInput>) override {
    if (active_.count(id) == 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: unknown request id for AttachImages");
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next session: session is poisoned");
    if (int(active_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next session: all slots are busy");
    }
    if (active_.count(id) != 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: duplicate request id");
    }
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, cfg_.geom, slot_ctx);
    const uint64_t gen = ++next_gen_;
    active_[id] = ActiveSlot{gen, slot_ctx};
    return {OpenedEvent(id, gen, slot_ctx, /*cached_tokens=*/0)};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) override {
    if (active_.count(id) == 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: unknown request id");
    }
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for forward execution");
  }

  Events Step(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for decode execution");
  }

  Events VerifyStep(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for verify execution");
  }

  Events SpecStep(uint64_t) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for speculative execution");
  }

  void Settle() override {}
  void Close(uint64_t id) override { active_.erase(id); }

 private:
  struct ActiveSlot {
    uint64_t generation = 0;
    int slot_context = 0;
  };

  crucible::glm5next::Glm5NextConfig cfg_;
  SessionInfo info_;
  bool poisoned_ = false;
  uint64_t next_gen_ = 0;
  std::map<uint64_t, ActiveSlot> active_;
};

class Glm5NextHostEngine : public EngineBackend {
 public:
  explicit Glm5NextHostEngine(const LoadConfig& config) : cfg_(LoadValidatedConfig(config.checkpoint)) {
    const int ctx = config.context > 0 ? config.context : cfg_.geom.max_position_embeddings;
    if (ctx <= 0 || ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_CONFIG, "glm5next plugin: requested context exceeds max_position_embeddings");
    }
    const int prefill = config.prefill_rows > 0 ? config.prefill_rows : 512;
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = ctx;
    info_.prefill_rows = prefill;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<Glm5NextHostSession>(cfg_, config.slots, info_.context, config);
  }

  void CopyLogits(int, int, float*) override {
    throw Failure(CRUCIBLE_E_REFUSED, "glm5next host plugin: no logits produced without GPU weights");
  }

  int LogitRows() const override { return 0; }

 protected:
  crucible::glm5next::Glm5NextConfig cfg_;
  EngineInfo info_;
};

// ---------------------------------------------------------------------------
// Batch-v1 serve (the shared loop is plugin_batch_serve.h)
// ---------------------------------------------------------------------------

inline constexpr std::string_view kGlm5NextUnsupportedFields[] = {
    "constraint", "constraint_from", "top_logprobs", "ablate_id", "loop_passes", "loop_id", "lora_ids", "steer_ids"};

// The session keys its cache with PhaseTenant, so the serve derives the ablated tenant only.
inline constexpr PluginServeCaps kGlm5NextServeCaps{
    .family = "glm5next",
    .arch = "glm5_next",
    .request = {.label = "glm5next serve: ", .max_spec = 16, .ablate = true, .unsupported = kGlm5NextUnsupportedFields},
    .derive_ablate_in_serve = true};

inline OpenRequest ParseGlm5NextServeRequest(std::string_view json_obj, int vocab,
                                             std::vector<Glm5NextImageInput>& out_images) {
  out_images.clear();
  return ParsePluginOpenRequest(kGlm5NextServeCaps, json_obj, vocab, crucible::kMaxRuntimeMoeTopK,
                                [&](const std::string& key, st::Scanner& s, OpenRequest& req) {
                                  if (key == "images") out_images = ParseGlm5NextImages(s);
                                  else if (key == "cache_breakpoints") req.cache_breakpoints = ParseCacheBreakpoints(s);
                                  else return false;
                                  return true;
                                });
}

struct Glm5NextOpen {
  OpenRequest request;
  std::vector<Glm5NextImageInput> images;
};

class Glm5NextHostServe final : public PluginBatchServe<Glm5NextHostServe> {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&)>;
  static constexpr const PluginServeCaps& kCaps = kGlm5NextServeCaps;

  Glm5NextHostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : PluginBatchServe(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }
    PluginServeStart start = ParseFlags(config, cfg_.geom.max_position_embeddings);
    auto& sc = start.session;
    vision_enabled_ = start.load.vision;
    std::vector<int> contexts;
    StartEngine(
        [&]() -> std::unique_ptr<EngineBackend> {
          if (factory) return factory(start.load);
          return std::make_unique<Glm5NextHostEngine>(start.load);
        },
        sc, [&](const EngineInfo& info) { sc.slot_contexts = contexts = SplitSlotContexts(start, info.context); });
    slots_ = SlotTable(contexts);

    const bool kv_pool = !session_->KvPoolStatusJson().empty();
    if (sc.prefill_checkpoint_interval > 0 && !kv_pool) {
      RefuseServeStart(kCaps.family, "--prefill-checkpoint-interval requires unified paged KV");
    }
    const auto slot_bytes = crucible::glm5next::PlanGlm5NextSlotBytes(cfg_, info_.context).TotalBytes();
    Emit(FormatReadyHead(kCaps, info_, info_.context, contexts) + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
         R"(,"has_vision":)" + (cfg_.has_vision && vision_enabled_ ? "true" : "false") +
         R"(,"output_sampling":1,"tool_sampling":1,"thinking_dry":1,"think_moe_top_k_max":)" +
         std::to_string(crucible::glm5next::Glm5NextMaxThinkingTopK(cfg_.geom)) +
         (info_.ablate_request ? R"(,"ablate_request":1)" : "") +
         (kv_pool ? R"(,"kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true)" : "") +
         R"(,"ping":true,"cache_tail":false,"prefill_interleave":false)" + FormatReadyTail(kCaps, info_));
  }

 private:
  friend class PluginBatchServe<Glm5NextHostServe>;

  static PluginServeStart ParseFlags(const ServeConfig& config, int max_context) {
    const CommonServeLimits limits{.max_context = max_context,
                                   .max_streams = kGlm5NextMaxServeStreams,
                                   .max_short_streams = kGlm5NextMaxServeStreams,
                                   .max_prefill = kGlm5NextMaxPrefillRows};
    PluginServeStart start;
    auto& lc = start.load;
    lc.checkpoint = config.checkpoint;
    lc.context = std::min(262144, max_context);
    lc.prefill_rows = 0;
    ServeArgs args(kCaps.family, config.args);
    while (args.Next()) {
      if (ParseCommonServeFlag(args, limits, start) || ParsePagedServeFlag(args, start)) {
      } else if (args.Is("--fit")) {
        const auto mode = args.Value();
        start.session.fit = mode == "1" || mode == "true" || mode == "on" || mode == "auto";
      } else if (args.Is("--no-mtp")) {
        lc.mtp_window = 0;
      } else {
        args.Refuse("unsupported flag " + args.Flag());
      }
    }
    CheckPagedServeStart(kCaps.family, start.session);
    CheckShortStreams(kCaps.family, start, "< --streams");
    CheckShortContext(kCaps.family, start, lc.context, "in 1..ctx-1");
    if (lc.prefill_rows <= 0) lc.prefill_rows = std::min(2048, lc.context);
    lc.host_reserve_mib = start.session.host_reserve_mib;
    lc.vision = start.vision;
    start.session.slots = start.streams;
    return start;
  }

  void ParseCommand(std::string_view line, BatchEnvelope& cmd) const {
    cmd = ParseStrictBatchEnvelope(line, {.label = kCaps.request.label,
                                          .max_ids = kGlm5NextMaxServeStreams,
                                          .max_every = std::max(1, info_.layers),
                                          .every_text = "prefill interval out of layer range",
                                          .kv_pool = true});
  }
  Glm5NextOpen ParseOpen(std::string_view json) const {
    Glm5NextOpen open;
    open.request = ParseGlm5NextServeRequest(json, info_.vocab, open.images);
    return open;
  }
  void CheckOpen(const Glm5NextOpen& open) const {
    if (open.images.empty()) return;
    if (!vision_enabled_) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next serve: request contains images but --vision 1 is not enabled");
    }
    ValidateGlm5NextImages(open.images, open.request.ids, cfg_);
  }
  void ValidateOpen(const OpenRequest& req) const { ValidateOpenRequest(req, cfg_.geom, req.slot_context); }
  Events OpenSession(uint64_t id, Glm5NextOpen& open) {
    if (auto* session = dynamic_cast<Glm5NextSessionBase*>(session_.get())) {
      return session->OpenWithImages(id, open.request, std::move(open.images));
    }
    return session_->Open(id, open.request);
  }
  Events PrefillSession(uint64_t id, size_t prompt, std::optional<size_t>& cursor) {
    return dynamic_cast<Glm5NextSessionBase&>(*session_).PrefillChunk(id, prompt, cursor);
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  bool vision_enabled_ = false;
};

}  // namespace crucible::ffi::glm5next
