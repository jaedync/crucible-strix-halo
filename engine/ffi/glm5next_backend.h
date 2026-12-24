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
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../layers/numerics.h"
#include "../model/glm5next/arena_plan.h"
#include "../model/glm5next/config.h"
#include "../model/glm5next/geometry.h"
#include "../model/glm5next/prefix_snapshot.h"
#include "../model/glm5next/vision_cache.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/ablate_request.h"
#include "../runtime/batch_admission.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/sha256.h"
#include "../serve/batch_conversation_cache.h"
#include "../serve/glm5next_reserved_frontiers.h"
#include "../serve/phase_protocol.h"
#include "backend.h"

namespace crucible::ffi::glm5next {

inline constexpr int kGlm5NextMaxServeStreams = 8;
inline constexpr int kGlm5NextMaxPrefillRows = 4096;
inline constexpr int kGlm5NextServeLineBytes = 16 * 1024 * 1024;
inline constexpr int kGlm5NextMaxMtpWindow = 262144;  // C ABI limit, independent of the checkpoint context.
using crucible::glm5next::kGlm5NextMaxImagePath;
using crucible::glm5next::kGlm5NextMaxImages;

inline double SteadyNowSeconds() noexcept {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

inline std::string JsonQuote(std::string_view value) {
  std::string out = "\"";
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += char(c);
    }
  }
  out += '"';
  return out;
}

inline int ParseStrictIntArg(std::string_view sv, int min_v, int max_v, const char* flag_name) {
  if (sv.empty()) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("glm5next serve: empty value for ") + flag_name);
  }
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || value < min_v || value > max_v) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string("glm5next serve: invalid ") + flag_name + " value (expected " +
                         std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return value;
}

inline int ReadServeInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("glm5next serve: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline std::vector<int> ReadServeIntArray(st::Scanner& s, const char* field) {
  const auto wide = s.IntArray();
  std::vector<int> out;
  out.reserve(wide.size());
  for (int64_t v : wide) {
    if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("glm5next serve: ") + field + " entry exceeds 32-bit integer range");
    }
    out.push_back(static_cast<int>(v));
  }
  return out;
}

inline bool IsValidTenantHex64(std::string_view sv) noexcept {
  if (sv.size() != 64) return false;
  for (unsigned char c : sv) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!hex) return false;
  }
  return true;
}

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

inline crucible::sampling::Options SamplingOptionsFromRequest(const OpenRequest& req) {
  crucible::sampling::Options o;
  o.temperature = req.temperature;
  o.top_k = req.top_k;
  o.top_p = req.top_p;
  o.min_p = req.min_p;
  o.seed = req.seed;
  o.presence_penalty = req.presence_penalty;
  o.frequency_penalty = req.frequency_penalty;
  o.repetition_penalty = req.repetition_penalty;
  o.penalty_prompt = req.penalty_prompt;
  return o;
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  if (req.slot_context == 0) return session_context;
  if (req.slot_context < 0 || req.slot_context > session_context) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: requested slot_context out of range");
  }
  return req.slot_context;
}

inline void ValidateOpenRequest(const OpenRequest& req, const crucible::glm5next::Glm5NextGeometry& g,
                                int slot_context) {
  const int vocab = g.vocab_size;
  if (slot_context <= 0 || vocab <= 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: invalid session geometry");
  }
  if (req.ids.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt ids must be non-empty");
  }
  if (req.max_tokens < 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: max_tokens must be nonnegative");
  }
  if (req.spec < 0 || req.spec > 16) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: spec depth out of range");
  }
  if (req.lookup < 0 || req.lookup > 7 || req.lookup_min < 1 || req.lookup_min > 32) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: lookup must be in [0,7] and lookup_min in [1,32]");
  }
  const uint64_t prompt_len = uint64_t(req.ids.size());
  const uint64_t need = req.max_tokens > 0 ? (prompt_len + uint64_t(req.max_tokens) - 1u) : prompt_len;
  if (prompt_len > uint64_t(slot_context) || need > uint64_t(slot_context)) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt and max_tokens exceed slot context");
  }
  for (int tok : req.ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt token id out of vocabulary range");
    }
  }
  for (int tok : req.stop_ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: stop token id out of vocabulary range");
    }
  }
  const int max_route = crucible::glm5next::Glm5NextMaxThinkingTopK(g);
  if (const auto err = req.phases.Error(vocab, max_route); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: " + err);
  }
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: think_moe_end exceeds prompt length");
  }
  if (req.phases.think_moe_alpha_norm && !g.norm_topk_prob) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: think_moe_alpha_norm requires norm_topk_prob");
  }
  const crucible::sampling::Options opts = SamplingOptionsFromRequest(req);
  if (const std::string err = opts.Error(vocab); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: " + err);
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: penalty_prompt exceeds prompt length");
  }
  try {
    ValidateCacheBreakpoints(req.cache_breakpoints, req.ids.size());
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string("glm5next session: ") + e.what());
  }
}

inline int SampleGlm5NextToken(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                               const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  if (!row_logits || vocab <= 0) {
    throw std::invalid_argument("glm5next sampling: empty logits row");
  }
  if (!opts.HostDraw()) {
    bool found = false;
    int best_tok = 0;
    float best_val = 0.0f;
    for (int i = 0; i < vocab; ++i) {
      const float v = row_logits[i];
      if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("nonfinite model logits");
      }
      if (!std::isfinite(v)) continue;
      if (!found || v > best_val) {
        found = true;
        best_val = v;
        best_tok = i;
      }
    }
    if (!found) throw std::invalid_argument("model logits have no finite value");
    return best_tok;
  }
  return crucible::sampling::Draw(std::span<const float>(row_logits, size_t(vocab)), opts, penalties, position);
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

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = r.cached_tokens;
    return {ev};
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
      r.slot = reserved_.Acquire(slot_ctx, reuse ? cache_key : std::span<const int>{}, policy, needs_mtp, host_hit_len,
                                 req_image_meta);
      if (hit && !r.slot->state->pos) hit->snapshot->state.Restore(*r.slot->state);
      r.cache_policy = r.slot->policy;
      r.cached_tokens = r.State().pos;
      r.restore_seconds = r.cached_tokens ? (SteadyNowSeconds() - start) : 0.0;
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
    bool mutated = false;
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
        if (!is_last && r.images.empty()) {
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

  Events EmitSampled(HostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.State().max_ctx;
      done.cached_tokens = r.cached_tokens;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.cache_bytes = r.cache_bytes;
      done.slot_device_bytes = r.device_bytes;
      done.slot_checkpoint_bytes = r.checkpoint_bytes;
      done.capture_seconds = r.capture_seconds;
      done.restore_seconds = r.restore_seconds;
      out.push_back(done);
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
      done.cached_tokens = r.cached_tokens;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.cache_bytes = r.cache_bytes;
      done.slot_device_bytes = r.device_bytes;
      done.slot_checkpoint_bytes = r.checkpoint_bytes;
      done.capture_seconds = r.capture_seconds;
      done.restore_seconds = r.restore_seconds;
      out.push_back(done);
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
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    return {ev};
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
// Batch-v1 command parser & event serializer (mirrors inkling2_backend.h)
// ---------------------------------------------------------------------------

struct Glm5NextServeCommand {
  std::string op;
  uint64_t request_id = 0;
  std::vector<uint64_t> request_ids;
  int every = 0;
  uint32_t target_segments = 0;
  std::optional<OpenRequest> open_req;
  std::vector<Glm5NextImageInput> open_images;
  std::optional<std::string> open_error;
};

inline OpenRequest ParseGlm5NextServeRequest(std::string_view json_obj, int vocab,
                                             std::vector<Glm5NextImageInput>& out_images) {
  out_images.clear();
  st::Scanner s(json_obj, "glm5next-request", /*recover=*/true);
  OpenRequest req;
  crucible::PhaseParser phases;
  req.max_tokens = 32;
  req.default_stop = true;
  std::set<std::string> fields;
  bool saw_tenant = false;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second && key != "tenant") {
      throw std::runtime_error("duplicate request field: " + key);
    }
    s.Expect(':');
    if (key == "ids") {
      req.ids = ReadServeIntArray(s, "ids");
    } else if (key == "max_tokens") {
      req.max_tokens = ReadServeInt32(s, "max_tokens");
    } else if (key == "spec") {
      req.spec = ReadServeInt32(s, "spec");
      if (req.spec < 0 || req.spec > 16) throw std::runtime_error("spec must be in [0, 16]");
    } else if (key == "stop_ids") {
      req.default_stop = false;
      req.stop_ids = ReadServeIntArray(s, "stop_ids");
    } else if (key == "temperature") {
      req.temperature = s.Real();
    } else if (key == "top_k") {
      req.top_k = ReadServeInt32(s, "top_k");
    } else if (key == "top_p") {
      req.top_p = s.Real();
    } else if (key == "min_p") {
      req.min_p = s.Real();
    } else if (key == "seed") {
      req.seed = s.Uint();
    } else if (key == "presence_penalty") {
      req.presence_penalty = s.Real();
    } else if (key == "frequency_penalty") {
      req.frequency_penalty = s.Real();
    } else if (key == "repetition_penalty") {
      req.repetition_penalty = s.Real();
    } else if (key == "penalty_prompt") {
      req.penalty_prompt = ReadServeInt32(s, "penalty_prompt");
    } else if (key == "images") {
      out_images = ParseGlm5NextImages(s);
    } else if (key == "cache_control") {
      const std::string v = s.Str();
      if (v != "auto" && v != "bypass" && v != "refresh") {
        throw std::runtime_error("cache_control must be auto, bypass, or refresh");
      }
      req.cache_control = v;
    } else if (key == "cache_tail") {
      const std::string v = s.Str();
      if (v != "auto" && v != "guard") throw std::runtime_error("cache_tail must be auto or guard");
    } else if (key == "cache_prefix_tokens" || key == "shared_prefix_tokens") {
      const int v = ReadServeInt32(s, key.c_str());
      if (v < 0) throw std::runtime_error(key + " must be nonnegative");
      if (key == "cache_prefix_tokens") req.cache_prefix_tokens = v;
      else req.shared_prefix_tokens = v;
    } else if (key == "cache_breakpoints") {
      req.cache_breakpoints = ParseCacheBreakpoints(s);
    } else if (key == "draft_q") {
      (void)s.Real();
    } else if (key == "draft_head" || key == "rope") {
      (void)s.Str();
    } else if (key == "lookup") {
      req.lookup = ReadServeInt32(s, key.c_str());
    } else if (key == "lookup_min") {
      req.lookup_min = ReadServeInt32(s, key.c_str());
    } else if (key == "mtp_prefix" || key == "draft_adapt" || key == "draft_detail") {
      (void)ReadServeInt32(s, key.c_str());
    } else if (key == "tenant") {
      if (saw_tenant || !s.Peek('"')) {
        s.Skip();
        throw std::runtime_error("tenant must be 64 hex characters");
      }
      saw_tenant = true;
      const auto tenant = ParseTenantHex(s.Str());
      if (!tenant) throw std::runtime_error("tenant must be 64 hex characters");
      req.tenant = *tenant;
    } else if (key == "ablate") {
      const int v = ReadServeInt32(s, "ablate");
      if (v != 0 && v != 1) throw std::runtime_error("ablate must be 0 or 1");
      if (v == 1 && !crucible::AblateRequestMode()) {
        throw std::runtime_error("ablate requires CRUCIBLE_ABLATE_MODE=request");
      }
      req.ablate = (v == 1);
    } else if (phases.Read(key, s)) {
      // Apply patches after all base options are known.
    } else if (key == "constraint" || key == "constraint_from" || key == "top_logprobs" || key == "ablate_id" ||
               key == "loop_passes" || key == "loop_id" || key == "lora_ids" || key == "steer_ids") {
      s.Skip();
      throw std::runtime_error("glm5next serve: request feature \"" + key + "\" is not supported");
    } else {
      throw std::runtime_error("glm5next serve: unknown request field \"" + key + "\"");
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (req.max_tokens <= 0) {
    throw std::runtime_error("glm5next serve: max_tokens must be positive");
  }
  const auto base = SamplingOptionsFromRequest(req);
  if (const std::string err = base.Error(vocab); !err.empty()) throw std::runtime_error(err);
  phases.Apply(req.phases, base, vocab, crucible::kMaxRuntimeMoeTopK);
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw std::runtime_error("think_moe_end exceeds prompt length");
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  }
  ValidateCacheBreakpoints(req.cache_breakpoints, req.ids.size());
  if (req.ablate) req.tenant = crucible::AblatedTenant(req.tenant);
  return req;
}

inline Glm5NextServeCommand ParseGlm5NextBatchCommand(std::string_view line, int vocab, int max_layers) {
  Glm5NextServeCommand cmd;
  std::set<std::string> fields;
  std::string raw_request;
  bool has_request = false;
  st::Scanner s(line, "batch-cmd", /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate batch command field");
    s.Expect(':');
    if (key == "op") {
      cmd.op = s.Str();
    } else if (key == "cmd") {
      if (cmd.op.empty()) cmd.op = s.Str();
      else (void)s.Str();
    } else if (key == "request_id") {
      cmd.request_id = s.Uint();
    } else if (key == "every") {
      const uint64_t ev = s.Uint();
      if (ev < 1 || ev > uint64_t(std::max(1, max_layers))) {
        throw std::runtime_error("prefill interval out of layer range");
      }
      cmd.every = int(ev);
    } else if (key == "target_segments") {
      cmd.target_segments = ParseKvReleaseTarget(s.Uint());
    } else if (key == "request") {
      const size_t start = s.pos();
      s.Skip();
      raw_request = std::string(line.substr(start, s.pos() - start));
      has_request = true;
    } else if (key == "request_ids") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (cmd.request_ids.size() >= size_t(kGlm5NextMaxServeStreams)) {
          throw std::runtime_error("batch command exceeds maximum streams");
        }
        cmd.request_ids.push_back(s.Uint());
        s.Separator(']');
      }
      s.Expect(']');
    } else {
      throw std::runtime_error("unknown batch command field: " + key);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  if (cmd.op == "open") {
    if (fields != std::set<std::string>{"op", "request_id", "request"} || cmd.request_id == 0 || !has_request) {
      throw std::runtime_error("open requires a positive request_id and request object");
    }
    try {
      cmd.open_req = ParseGlm5NextServeRequest(raw_request, vocab, cmd.open_images);
    } catch (const std::exception& e) {
      cmd.open_error = e.what();
    }
  } else if (cmd.op == "step" || cmd.op == "verify_step") {
    const auto& ids = cmd.request_ids;
    if (fields != std::set<std::string>{"op", "request_ids"} || ids.empty() ||
        std::set<uint64_t>(ids.begin(), ids.end()).size() != ids.size() ||
        std::find(ids.begin(), ids.end(), 0) != ids.end()) {
      throw std::runtime_error("step and verify_step require unique positive request_ids");
    }
  } else if (cmd.op == "prefill" && fields.contains("request_ids")) {
    if (fields != std::set<std::string>{"op", "request_id", "request_ids", "every"} || cmd.request_id == 0 ||
        cmd.request_ids.empty()) {
      throw std::runtime_error("invalid interleaved prefill command");
    }
  } else if (cmd.op == "prefill" || cmd.op == "close" || cmd.op == "spec_step") {
    if (fields != std::set<std::string>{"op", "request_id"} || cmd.request_id == 0) {
      throw std::runtime_error(cmd.op + " requires a positive request_id");
    }
  } else if (cmd.op == "kv_pool_release") {
    if (fields != std::set<std::string>{"op", "target_segments"})
      throw std::runtime_error("kv_pool_release takes only target_segments");
  } else if (cmd.op == "ping" || cmd.op == "shutdown" || cmd.op == "kv_pool_status") {
    if (fields.size() != 1) throw std::runtime_error(cmd.op + " takes no extra fields");
  } else {
    throw std::runtime_error("glm5next serve: unsupported batch op \"" + cmd.op + "\"");
  }
  return cmd;
}

inline std::string FormatGlm5NextBatchEventJson(const Event& ev, int slot_context_override) {
  const auto id = static_cast<unsigned long long>(ev.request_id);
  const auto gen = static_cast<unsigned long long>(ev.slot_generation);
  const int ctx = slot_context_override > 0 ? slot_context_override : ev.slot_context;
  if (ev.kind == CRUCIBLE_EVENT_OPENED) {
    return "{\"event\":\"opened\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"slot_context\":" + std::to_string(ctx) +
           ",\"cached_tokens\":" + std::to_string(static_cast<unsigned long long>(ev.cached_tokens)) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
    return "{\"event\":\"token\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"id\":" + std::to_string(ev.token) + "}";
  }
  if (ev.kind == kEventPaused) {
    return "{\"event\":\"paused\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"reason\":" +
           JsonQuote(ev.message.empty() ? std::string("kv_pool_lifo") : ev.message) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_DONE) {
    const unsigned long long pt = static_cast<unsigned long long>(ev.prompt_tokens);
    const unsigned long long ct = static_cast<unsigned long long>(ev.completion_tokens);
    const unsigned long long cached = static_cast<unsigned long long>(ev.cached_tokens);
    const unsigned long long prefill_toks = pt >= cached ? (pt - cached) : 0ull;
    char pf_s[64];
    char dc_s[64];
    std::snprintf(pf_s, sizeof(pf_s), "%.9f", std::isfinite(ev.prefill_seconds) ? std::max(0.0, ev.prefill_seconds) : 0.0);
    std::snprintf(dc_s, sizeof(dc_s), "%.9f", std::isfinite(ev.decode_seconds) ? std::max(0.0, ev.decode_seconds) : 0.0);
    std::string out;
    out.reserve(512);
    out += "{\"event\":\"done\",\"request_id\":";
    out += std::to_string(id);
    out += ",\"slot_generation\":";
    out += std::to_string(gen);
    out += ",\"prompt_tokens\":";
    out += std::to_string(pt);
    out += ",\"completion_tokens\":";
    out += std::to_string(ct);
    out += ",\"finish_reason\":\"";
    out += (ev.stopped ? "stop" : "length");
    out += "\"";
    if (ev.pool_limit) out += ",\"pool_limit\":true";
    out += ",\"prefill_seconds\":";
    out += pf_s;
    out += ",\"decode_seconds\":";
    out += dc_s;
    out += ",\"cache_hit\":";
    out += (cached ? "true" : "false");
    out += ",\"cached_tokens\":";
    out += std::to_string(cached);
    out += ",\"prefill_tokens\":";
    out += std::to_string(prefill_toks);
    char cache_stats[176];
    std::snprintf(cache_stats, sizeof(cache_stats),
                  ",\"cache_bytes\":%zu,\"restore_seconds\":%.9f,\"capture_seconds\":%.9f,\"slot_context\":",
                  ev.cache_bytes, ev.restore_seconds, ev.capture_seconds);
    out += cache_stats;
    out += std::to_string(ctx);
    if (ev.slot_device_bytes) {
      out += R"(,"slot_device_bytes":)" + std::to_string(ev.slot_device_bytes);
      out += R"(,"slot_checkpoint_bytes":)" + std::to_string(ev.slot_checkpoint_bytes);
    }
    if (ev.has_draft) {
      out += ",\"draft_proposed\":";
      out += std::to_string(ev.draft_proposed);
      out += ",\"draft_accepted\":";
      out += std::to_string(ev.draft_accepted);
      out += ",\"spec_steps\":";
      out += std::to_string(ev.draft_steps);
    }
    out += "}";
    return out;
  }
  return "{\"event\":\"error\",\"request_id\":" + std::to_string(id) + ",\"slot_generation\":" + std::to_string(gen) +
         ",\"error\":" + JsonQuote(ev.message) + ",\"recoverable\":true}";
}

inline std::string FormatGlm5NextBatchEndJson(const std::string& op, std::optional<size_t> cursor, double engine_s) {
  char sec[64];
  std::snprintf(sec, sizeof(sec), "%.6f", std::max(0.0, engine_s));
  std::string out = "{\"event\":\"batch_end\",\"op\":" + JsonQuote(op);
  if (cursor) out += ",\"cursor\":" + std::to_string(*cursor);
  out += ",\"engine_s\":";
  out += sec;
  out += "}";
  return out;
}

class Glm5NextHostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&)>;

  Glm5NextHostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : sink_(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }

    int ctx = std::min(262144, cfg_.geom.max_position_embeddings);
    int short_streams = 0;
    int short_ctx = 0;
    int prefill_rows = 0;
    int mtp_window = -1;
    SessionConfig sc;

    for (size_t i = 0; i < config.args.size(); ++i) {
      const std::string& a = config.args[i];
      auto need_val = [&](const char* flag) -> std::string_view {
        if (i + 1 >= config.args.size()) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("glm5next serve: missing value for ") + flag);
        }
        return config.args[++i];
      };
      if (a == "--ctx") {
        ctx = ParseStrictIntArg(need_val("--ctx"), 1, cfg_.geom.max_position_embeddings, "--ctx");
      } else if (a == "--streams") {
        streams_ = ParseStrictIntArg(need_val("--streams"), 1, kGlm5NextMaxServeStreams, "--streams");
      } else if (a == "--short-streams") {
        short_streams = ParseStrictIntArg(need_val("--short-streams"), 0, kGlm5NextMaxServeStreams, "--short-streams");
      } else if (a == "--short-ctx") {
        short_ctx = ParseStrictIntArg(need_val("--short-ctx"), 1, cfg_.geom.max_position_embeddings, "--short-ctx");
      } else if (a == "--prefill") {
        prefill_rows = ParseStrictIntArg(need_val("--prefill"), 0, kGlm5NextMaxPrefillRows, "--prefill");
      } else if (a == "--vision") {
        vision_enabled_ = ParseStrictIntArg(need_val("--vision"), 0, 1, "--vision") == 1;
      } else if (a == "--session-replay") {
        (void)ParseStrictIntArg(need_val("--session-replay"), 0, 1, "--session-replay");
      } else if (a == "--slot-resume") {
        (void)ParseStrictIntArg(need_val("--slot-resume"), 0, 1, "--slot-resume");
      } else if (a == "--slot-checkpoints") {
        sc.slot_checkpoints = ParseStrictIntArg(need_val("--slot-checkpoints"), 0, 1, "--slot-checkpoints") == 1;
      } else if (a == "--cache-probation") {
        sc.cache_probation = ParseStrictIntArg(need_val("--cache-probation"), 0, 1, "--cache-probation");
      } else if (a == "--cache-idle-minutes") {
        sc.cache_idle_minutes = ParseStrictIntArg(need_val("--cache-idle-minutes"), 0, 10080, "--cache-idle-minutes");
      } else if (a == "--kv-idle-shrink-seconds") {
        sc.kv_idle_shrink_seconds = ParseKvIdleShrinkSeconds(need_val(a.c_str()));
      } else if (a == "--kv-cold-max-idle-seconds") {
        sc.kv_cold_max_idle_seconds = ParseKvColdMaxIdleSeconds(need_val(a.c_str()));
      } else if (a == "--kv-min-segments") {
        sc.kv_min_segments = uint32_t(ParseStrictIntArg(need_val(a.c_str()), 0, 256, a.c_str()));
      } else if (a == "--prefill-checkpoint-interval") {
        sc.prefill_checkpoint_interval =
            ParseStrictIntArg(need_val("--prefill-checkpoint-interval"), 0, kMaxPrefillCheckpointInterval,
                              "--prefill-checkpoint-interval");
      } else if (a == "--state-disk-gib") {
        sc.state_disk_gib = ParseStrictIntArg(need_val("--state-disk-gib"), 1, 65536, "--state-disk-gib");
      } else if (a == "--state-disk-write-gib-per-day") {
        sc.state_disk_write_gib_per_day = ParseServeDiskLimit(ParseDailyWriteGiB, need_val(a.c_str()));
      } else if (a == "--state-disk-max-temp-c") {
        sc.state_disk_max_temp_c = ParseServeDiskLimit(ParseDiskMaxTemp, need_val(a.c_str()));
      } else if (a == "--state-disk-write-delay-ms") {
        sc.state_disk_write_delay_ms =
            ParseStrictIntArg(need_val("--state-disk-write-delay-ms"), 0, 60000, "--state-disk-write-delay-ms");
      } else if (a == "--mtp-window") {
        mtp_window = ParseStrictIntArg(need_val("--mtp-window"), 0, kGlm5NextMaxMtpWindow, "--mtp-window");
      } else if (a == "--conversation-cache-mib") {
        sc.cache_mib = ParseStrictIntArg(need_val("--conversation-cache-mib"), 0, 131072, "--conversation-cache-mib");
      } else if (a == "--host-reserve-mib") {
        sc.host_reserve_mib = ParseStrictIntArg(need_val("--host-reserve-mib"), 1024, 131072, "--host-reserve-mib");
      } else if (a == "--state-dir") {
        sc.state_dir = std::string(need_val("--state-dir"));
      } else if (a == "--fit") {
        const std::string_view v = need_val("--fit");
        sc.fit = (v == "1" || v == "true" || v == "on" || v == "auto");
      } else if (a == "--no-mtp") {
        mtp_window = 0;
      } else if (a == "--batched") {
        continue;
      } else {
        throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: unsupported flag " + a);
      }
    }

    CheckKvColdMaxIdle(sc.kv_idle_shrink_seconds, sc.kv_cold_max_idle_seconds);
    try {
      CheckPrefillCheckpointInterval(sc.prefill_checkpoint_interval, NumericsExact());
    } catch (const std::invalid_argument& e) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("glm5next serve: ") + e.what());
    }
    if (short_streams >= streams_ && short_streams > 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-streams must be < --streams");
    }
    if (short_ctx > 0 && short_streams == 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx requires --short-streams > 0");
    }
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= ctx)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx must be in 1..ctx-1");
    }

    if (prefill_rows <= 0) prefill_rows = std::min(2048, std::max(1, ctx));

    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    lc.context = ctx;
    lc.prefill_rows = prefill_rows;
    lc.mtp_window = mtp_window;
    lc.host_reserve_mib = sc.host_reserve_mib;
    lc.vision = vision_enabled_;
    try {
      engine_ = factory ? factory(lc) : std::make_unique<Glm5NextHostEngine>(lc);
      info_ = engine_->Info();
      sc.slots = streams_;
      slot_contexts_.assign(size_t(streams_), info_.context);
      std::fill_n(slot_contexts_.end() - short_streams, short_streams, short_ctx);
      sc.slot_contexts = slot_contexts_;
      session_ = engine_->CreateSession(sc);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 2, f.what());
    }

    slot_busy_.assign(size_t(streams_), false);
    std::string slot_ctxs = "[";
    for (int i = 0; i < streams_; ++i) {
      if (i > 0) slot_ctxs += ',';
      slot_ctxs += std::to_string(slot_contexts_[size_t(i)]);
    }
    slot_ctxs += ']';

    const auto slot_bytes = crucible::glm5next::PlanGlm5NextSlotBytes(cfg_, info_.context).TotalBytes();
    const bool ready_vision = cfg_.has_vision && vision_enabled_;
    const bool ready_kv_pool = session_ && !session_->KvPoolStatusJson().empty();
    if (sc.prefill_checkpoint_interval > 0 && !ready_kv_pool) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                       "glm5next serve: --prefill-checkpoint-interval requires unified paged KV");
    }
    const std::string ready =
        std::string(R"({"event":"ready","protocol":"batch-v1","family":"glm5next","vocab":)") +
        std::to_string(info_.vocab) + R"(,"context":)" + std::to_string(info_.context) + R"(,"eos":)" +
        std::to_string(info_.eos) + R"(,"layers":)" + std::to_string(info_.layers) + R"(,"streams":)" +
        std::to_string(streams_) + R"(,"prefill_rows":)" + std::to_string(info_.prefill_rows) +
        R"(,"slot_contexts":)" + slot_ctxs + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
        R"(,"has_vision":)" + (ready_vision ? "true" : "false") +
        R"(,"output_sampling":1,"tool_sampling":1,"thinking_dry":1,"think_moe_top_k_max":)" +
        std::to_string(crucible::glm5next::Glm5NextMaxThinkingTopK(cfg_.geom)) +
        (info_.ablate_request ? R"(,"ablate_request":1)" : "") +
        (ready_kv_pool ? R"(,"kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true)" : "") +
        R"(,"ping":true,"cache_tail":false,"prefill_interleave":false,"line_bytes":)" + std::to_string(kGlm5NextServeLineBytes) +
        R"(,"model":{"arch":"glm5_next","vocab":)" + std::to_string(info_.vocab) + R"(,"eos":)" +
        std::to_string(info_.eos) + R"(,"layers":)" + std::to_string(info_.layers) + R"(,"hidden":)" +
        std::to_string(info_.hidden) + "}}";
    Emit(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (finished_) return std::nullopt;
    const double start_s = SteadyNowSeconds();
    std::string op;
    std::optional<size_t> cursor;
    bool open_recoverable = false;
    try {
      if (line.size() > size_t(kGlm5NextServeLineBytes)) {
        throw std::runtime_error("request exceeds the serve JSON-line limit");
      }
      Glm5NextServeCommand cmd = ParseGlm5NextBatchCommand(line, info_.vocab, info_.layers);
      op = cmd.op;
      if (op == "ping") {
        if (session_) session_->TickMaintenance();
        Emit(FormatGlm5NextBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }
      if (op == "kv_pool_status") {
        if (session_) session_->TickMaintenance();
        const std::string status = session_ ? session_->KvPoolStatusJson() : std::string{};
        if (!status.empty()) {
          Emit(R"({"event":"kv_pool","data":)" + status + "}");
        } else {
          Emit(R"({"event":"kv_pool","data":{"object":"crucible.kv_pool","schema_version":1,"supported":false}})");
        }
        Emit(FormatGlm5NextBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }
      if (op == "kv_pool_release") {
        const std::string reply = session_ ? session_->KvPoolReleaseJson(cmd.target_segments) : std::string{};
        Emit(R"({"event":"kv_pool_release","data":)" + (reply.empty() ? std::string(kKvPoolReleaseUnsupportedJson) : reply) + "}");
      }
      if (op == "shutdown") {
        finished_ = true;
        Emit(FormatGlm5NextBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }

      Events events;
      if (op == "open") {
        open_recoverable = true;
        if (cmd.open_error) throw std::runtime_error(*cmd.open_error);
        OpenRequest req = *cmd.open_req;
        if (req.ablate && !info_.ablate_request) {
          throw Failure(CRUCIBLE_E_REFUSED,
                        "glm5next serve: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
        }
        if (!cmd.open_images.empty()) {
          if (!vision_enabled_) {
            throw Failure(CRUCIBLE_E_REFUSED, "glm5next serve: request contains images but --vision 1 is not enabled");
          }
          ValidateGlm5NextImages(cmd.open_images, req.ids, cfg_);
        }
        if (active_.contains(cmd.request_id)) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: duplicate active request_id");
        }
        const uint64_t need = req.max_tokens > 0 ? (uint64_t(req.ids.size()) + uint64_t(req.max_tokens) - 1u)
                                                 : uint64_t(req.ids.size());
        const int slot_idx = FindSmallestFreeSlot(need);
        if (slot_idx < 0) {
          throw Failure(CRUCIBLE_E_REFUSED, "glm5next serve: no free slot fits the requested prompt and max_tokens");
        }
        const int slot_ctx = slot_contexts_[size_t(slot_idx)];
        req.slot_context = slot_ctx;
        ValidateOpenRequest(req, cfg_.geom, slot_ctx);
        if (auto* v_sess = dynamic_cast<Glm5NextSessionBase*>(session_.get())) {
          events = v_sess->OpenWithImages(cmd.request_id, req, std::move(cmd.open_images));
        } else {
          events = session_->Open(cmd.request_id, req);
        }
        slot_busy_[size_t(slot_idx)] = true;
        active_[cmd.request_id] = ActiveSlot{slot_idx, slot_ctx, req.ids.size()};
      } else if (op == "prefill") {
        if (!cmd.request_ids.empty()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: interleaved prefill is not supported");
        }
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: unknown request_id for prefill");
        }
        events = dynamic_cast<Glm5NextSessionBase&>(*session_).PrefillChunk(
            cmd.request_id, it->second.prompt_len, cursor);
      } else if (op == "step") {
        events = session_->Step(cmd.request_ids);
      } else if (op == "verify_step") {
        events = session_->VerifyStep(cmd.request_ids);
      } else if (op == "spec_step") {
        events = session_->SpecStep(cmd.request_id);
      } else if (op == "close") {
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: unknown request_id for close");
        }
        session_->Close(cmd.request_id);
        ReleaseSlot(cmd.request_id);
      }

      for (const Event& ev : events) {
        int slot_ctx = ev.slot_context;
        if (auto it = active_.find(ev.request_id); it != active_.end()) {
          slot_ctx = it->second.slot_ctx;
        }
        Emit(FormatGlm5NextBatchEventJson(ev, slot_ctx));
        if (ev.kind == CRUCIBLE_EVENT_DONE || ev.kind == CRUCIBLE_EVENT_ERROR || ev.kind == kEventPaused) {
          ReleaseSlot(ev.request_id);
        }
      }
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::exception& err) {
      const bool recoverable = open_recoverable && (!session_ || !session_->Poisoned());
      Emit("{\"event\":\"error\",\"error\":" + JsonQuote(err.what()) + ",\"recoverable\":" +
           (recoverable ? "true" : "false") + "}");
    }
    Emit(FormatGlm5NextBatchEndJson(op.empty() ? std::string("invalid") : op, cursor, SteadyNowSeconds() - start_s));
    if (session_ && session_->Poisoned()) {
      finished_ = true;
      return 1;
    }
    return std::nullopt;
  }

  int Finish() override {
    finished_ = true;
    return session_ && session_->Poisoned() ? 1 : 0;
  }

 private:
  struct ActiveSlot {
    int slot_idx = -1;
    int slot_ctx = 0;
    size_t prompt_len = 0;
  };

  int FindSmallestFreeSlot(uint64_t need) const noexcept {
    int best_idx = -1;
    int best_ctx = std::numeric_limits<int>::max();
    for (int s = 0; s < int(slot_contexts_.size()); ++s) {
      if (slot_busy_[size_t(s)]) continue;
      const int c = slot_contexts_[size_t(s)];
      if (uint64_t(c) >= need && c < best_ctx) {
        best_ctx = c;
        best_idx = s;
      }
    }
    return best_idx;
  }

  void ReleaseSlot(uint64_t id) noexcept {
    auto it = active_.find(id);
    if (it == active_.end()) return;
    if (it->second.slot_idx >= 0 && size_t(it->second.slot_idx) < slot_busy_.size()) {
      slot_busy_[size_t(it->second.slot_idx)] = false;
    }
    active_.erase(it);
  }

  void Emit(std::string_view line) {
    if (sink_) sink_(line);
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  LineSink sink_;
  int streams_ = 1;
  bool vision_enabled_ = false;
  bool finished_ = false;
  EngineInfo info_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  std::vector<int> slot_contexts_;
  std::vector<bool> slot_busy_;
  std::map<uint64_t, ActiveSlot> active_;
};

}  // namespace crucible::ffi::glm5next
