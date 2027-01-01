// SPDX-License-Identifier: Apache-2.0
// Leaf descriptor for the Meta Muse-Glimmer-1.5-30B family (muse_glimmer / muse_glimmer_text).
// Standard library headers only: may be included by any module rank.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace crucible::muse_glimmer {

inline constexpr int kMaxSlotBatch = 8;
inline constexpr int kMaxLayers = 64;
inline constexpr int kMaxSpecDrafts = 15;  // DFlash2 block_size = 16 -> 15 proposals + 1 anchor

struct MuseGlimmerGeometry {
  int hidden = 0;
  int intermediate = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int vocab = 0;
  int sliding_window = 0;    // HF semantics: includes self (2048 -> self + 2047 past keys)
  int full_attn_stride = 0;  // global full-attention NoPE when (layer % stride) == stride - 1
  int max_context = 0;

  int bos = 0;
  int eos = 0;
  int pad = 0;

  float rope_theta = 0.0f;           // sliding layers only; global full layers use NoPE (theta = 0)
  float rms_norm_eps = 0.0f;         // embed_norm, input_layernorm, pre_feedforward_layernorm, qk_norm, final norm
  float post_norm_eps = 0.0f;        // post_attention_layernorm, post_feedforward_layernorm
  float qk_scale_factor = 0.0f;      // Q multiplier after weightless qk_norm (folds into qk_scale / sqrt(head_dim))
  float output_multiplier = 0.0f;    // pre-scale before final_logit_softcap
  float final_logit_softcap = 0.0f;  // T * tanh(logits * output_multiplier / T)

  constexpr int QDim() const noexcept { return q_heads * head_dim; }
  constexpr int KvDim() const noexcept { return kv_heads * head_dim; }
  constexpr int GqaRatio() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
  constexpr bool IsFullAttn(int layer) const noexcept {
    return full_attn_stride > 0 && (layer % full_attn_stride) == (full_attn_stride - 1);
  }
  constexpr bool UsesRope(int layer) const noexcept { return !IsFullAttn(layer) && rope_theta > 0.0f; }

  constexpr int FullLayerIndex(int layer) const noexcept {
    if (!IsFullAttn(layer) || full_attn_stride <= 0) return -1;
    return layer / full_attn_stride;
  }

  constexpr int SlidingLayerIndex(int layer) const noexcept {
    if (IsFullAttn(layer) || full_attn_stride <= 0) return layer;
    return layer - (layer / full_attn_stride);
  }

  constexpr int TotalFullLayers() const noexcept {
    int count = 0;
    for (int l = 0; l < layers; ++l) {
      if (IsFullAttn(l)) ++count;
    }
    return count;
  }

  constexpr int TotalSlidingLayers() const noexcept { return layers - TotalFullLayers(); }

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() && x != -std::numeric_limits<float>::infinity();
  }

  constexpr bool IsValid() const noexcept {
    if (hidden <= 0 || intermediate <= 0 || layers <= 0 || layers > kMaxLayers) return false;
    if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 || head_dim <= 0 || (head_dim % 2) != 0) {
      return false;
    }
    if (vocab <= 0 || sliding_window <= 0 || full_attn_stride <= 0 || max_context <= 0) return false;
    if (!IsFinite(rope_theta) || !(rope_theta > 0.0f)) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps > 0.0f)) return false;
    if (!IsFinite(post_norm_eps) || !(post_norm_eps > 0.0f)) return false;
    if (!IsFinite(qk_scale_factor) || !(qk_scale_factor > 0.0f)) return false;
    if (!IsFinite(output_multiplier) || !(output_multiplier > 0.0f)) return false;
    if (!IsFinite(final_logit_softcap) || !(final_logit_softcap > 0.0f)) return false;
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (hidden > kMaxInt / 2 || intermediate > kMaxInt / 2) return false;
    return true;
  }

  constexpr bool operator==(const MuseGlimmerGeometry&) const = default;
};

// Upstream meta-models/Muse-Glimmer-1.5-30B (and Honkware EXL3 / EXL3-SC packs).
inline constexpr MuseGlimmerGeometry kMuseGlimmer15_30B = {
    .hidden = 6656,
    .intermediate = 19968,
    .layers = 52,
    .q_heads = 32,
    .kv_heads = 2,
    .head_dim = 128,
    .vocab = 202048,
    .sliding_window = 2048,
    .full_attn_stride = 4,
    .max_context = 1048576,
    .bos = 200000,
    .eos = 200001,
    .pad = 200018,
    .rope_theta = 500000.0f,
    .rms_norm_eps = 1e-5f,
    .post_norm_eps = 1e-8f,
    .qk_scale_factor = 3.87f,
    .output_multiplier = 0.19611613513818404f,
    .final_logit_softcap = 20.0f,
};

// Synthetic oracle geometry: all projection dimensions are multiples of 128 and head_dim == 128,
// so both EXL3 mul1 packs (including K=3.5) and production WMMA kernels run on CPU and GPU.
// vocab = 250 tests non-128-aligned vocabulary tail masking against a 256-row EXL3 lm_head.
inline constexpr MuseGlimmerGeometry kMuseGlimmerTiny = {
    .hidden = 128,
    .intermediate = 256,
    .layers = 8,
    .q_heads = 2,
    .kv_heads = 1,
    .head_dim = 128,
    .vocab = 250,
    .sliding_window = 8,
    .full_attn_stride = 4,
    .max_context = 64,
    .bos = 1,
    .eos = 2,
    .pad = 0,
    .rope_theta = 500000.0f,
    .rms_norm_eps = 1e-5f,
    .post_norm_eps = 1e-8f,
    .qk_scale_factor = 3.87f,
    .output_multiplier = 0.19611613513818404f,
    .final_logit_softcap = 20.0f,
};

// Each image patch supplies both temporal planes. Four patches make one LM row.
struct VisionGeometry {
  int hidden, intermediate, q_heads, layers, side, projector, text, image_id, video_id;
  static constexpr int patch = 14;
  static constexpr int merge = 2;
  static constexpr int patch_dim = 2 * 3 * patch * patch;
  static constexpr int max_tokens = 4096;
  static constexpr float theta = 10000.0f;
  static constexpr float eps = 1e-5f;
  constexpr int HeadDim() const { return hidden / q_heads; }
  // HF masks reserved IDs before lookup, even when the model generated the ID itself.
  constexpr int TargetToken(int id) const { return id == image_id || id == video_id ? 0 : id; }
  constexpr bool Full(int layer) const { return (layer + 1) % 4 == 0 || layer == layers - 1; }
  constexpr bool operator==(const VisionGeometry&) const = default;
};

inline constexpr VisionGeometry kMuseVision{1536, 8960, 16, 50, 32, 4096, 6656, 200092, 200091};
inline constexpr VisionGeometry kTinyVision{128, 256, 4, 2, 4, 128, 128, 248, 247};

struct VisionGrid {
  int rows, cols, patches, tokens;
  VisionGrid(int height, int width) {
    constexpr int unit = VisionGeometry::patch * VisionGeometry::merge;
    if (height <= 0 || width <= 0 || height % unit || width % unit ||
        int64_t(height / unit) * (width / unit) > VisionGeometry::max_tokens) {
      throw std::invalid_argument("muse_glimmer: image dimensions must use a 28-pixel grid with at most 4096 tokens");
    }
    rows = height / VisionGeometry::patch;
    cols = width / VisionGeometry::patch;
    patches = rows * cols;
    tokens = patches / 4;
  }
  size_t Bytes() const { return size_t(patches) * (VisionGeometry::patch_dim / 2); }
};

}  // namespace crucible::muse_glimmer
