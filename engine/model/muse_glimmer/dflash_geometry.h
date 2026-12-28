// SPDX-License-Identifier: Apache-2.0
// Pure-host DFlash 2 drafter geometry, config.json parser, KV sizing, and shared BF16/RoPE helpers
// for Meta Muse-Glimmer-1.5-30B (meta-models/Muse-Glimmer-1.5-30B-assistant and
// Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-{3,4,6,8}.0bpw).
//
// Verified conventions against transformers/sglang/exllamav3:
//   - target_layer_ids = [1, 13, 25, 37, 49] capture the residual stream AFTER each named target layer
//     (matching HF hidden_states[id + 1] / ExLlamaV3 tap_shift = 0).
//   - Noise block input rows [anchor, MASK x (block_size - 1)] use RAW target embed_tokens WITHOUT embed_norm.
//   - Candidate unary logits use RAW target lm_head WITHOUT target output_multiplier or final_logit_softcapping.
#pragma once

#include "../../exl3/safetensors.h"
#include "../../runtime/dflash_tree.h"
#include "family.h"
#include "geometry.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define MUSE_DFLASH_HD __host__ __device__
#else
#define MUSE_DFLASH_HD
#endif

namespace crucible::muse_glimmer {

inline constexpr int kDFlashMaxTaps = 8;
inline constexpr int kDFlashMaxBlock = dflash::kBlockRows;
inline constexpr int kDFlashMaxTopK = 32;

struct MuseGlimmerDFlashGeometry {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int intermediate = 0;
  int vocab = 0;
  int block_size = 0;       // anchor + (block_size - 1) proposals (16 for Muse-Glimmer-1.5)
  int conv_taps = 0;        // 2
  int conv_group_size = 0;  // 16
  int selector_rank = 0;    // 256
  int selector_top_k = 0;   // 16
  int mask_token_id = 0;    // 201818
  int sliding_window = 0;   // 2048 (HF semantics: includes self)
  int num_taps = 0;
  std::array<int, kDFlashMaxTaps> target_layer_ids = {};  // sorted target layer indices (post-layer outputs)
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  float output_multiplier = 1.0f;    // optional drafter-side unary scale (1.0 for Muse-Glimmer assistant)
  float final_logit_softcap = 0.0f;  // optional drafter-side softcap (0.0 = disabled for Muse-Glimmer assistant)
  int max_context = 0;

  constexpr int ConvGroups() const noexcept { return conv_group_size > 0 ? hidden / conv_group_size : 0; }
  constexpr int ConvProjOut() const noexcept { return 2 * conv_taps * ConvGroups(); }
  constexpr int QDim() const noexcept { return q_heads * head_dim; }
  constexpr int KvDim() const noexcept { return kv_heads * head_dim; }
  constexpr int GqaRatio() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
  constexpr int FeatureWidth() const noexcept { return num_taps * hidden; }
  constexpr int Proposals() const noexcept { return block_size - 1; }

  constexpr bool IsValid() const noexcept {
    if (hidden <= 0 || layers <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || intermediate <= 0) return false;
    if ((head_dim % 2) != 0 || (q_heads % kv_heads) != 0) return false;
    if (vocab <= 0 || block_size < 2 || block_size > kDFlashMaxBlock) return false;
    if (conv_taps < 1 || conv_taps > block_size) return false;
    if (conv_group_size <= 0 || (hidden % conv_group_size) != 0) return false;
    if (selector_rank <= 0 || selector_top_k <= 0 || selector_top_k > kDFlashMaxTopK) return false;
    if (selector_top_k > vocab) return false;
    if (mask_token_id < 0 || mask_token_id >= vocab) return false;
    if (sliding_window < block_size) return false;
    if (num_taps <= 0 || num_taps > kDFlashMaxTaps) return false;
    for (int i = 0; i < num_taps; ++i) {
      if (target_layer_ids[size_t(i)] < 0) return false;
      if (i > 0 && target_layer_ids[size_t(i)] <= target_layer_ids[size_t(i - 1)]) return false;
    }
    for (int i = num_taps; i < kDFlashMaxTaps; ++i) {
      if (target_layer_ids[size_t(i)] != 0) return false;
    }
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (!(rms_norm_eps > 0.0f && rms_norm_eps < kInf) || !(rope_theta > 0.0f && rope_theta < kInf)) return false;
    if (!(output_multiplier > 0.0f && output_multiplier < kInf)) return false;
    if (!(final_logit_softcap >= 0.0f && final_logit_softcap < kInf)) return false;
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(num_taps) * int64_t(hidden) > kMaxInt) return false;
    if (int64_t(2) * int64_t(conv_taps) * int64_t(hidden / conv_group_size) > kMaxInt) return false;
    return max_context > 0 && sliding_window <= max_context;
  }

  constexpr bool operator==(const MuseGlimmerDFlashGeometry&) const = default;
};

// Upstream meta-models/Muse-Glimmer-1.5-30B-assistant & Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-*.
inline constexpr MuseGlimmerDFlashGeometry kMuseGlimmer15DFlash = {
    .hidden = 6656,
    .layers = 5,
    .q_heads = 32,
    .kv_heads = 8,
    .head_dim = 128,
    .intermediate = 19968,
    .vocab = 202048,
    .block_size = 16,
    .conv_taps = 2,
    .conv_group_size = 16,
    .selector_rank = 256,
    .selector_top_k = 16,
    .mask_token_id = 201818,
    .sliding_window = 2048,
    .num_taps = 5,
    .target_layer_ids = {1, 13, 25, 37, 49, 0, 0, 0},
    .rms_norm_eps = 1e-5f,
    .rope_theta = 500000.0f,
    .output_multiplier = 1.0f,
    .final_logit_softcap = 0.0f,
    .max_context = 1048576,
};

// Synthetic oracle drafter geometry paired with kMuseGlimmerTiny (EXL3 128-aligned dims + head_dim=128).
inline constexpr MuseGlimmerDFlashGeometry kMuseGlimmerTinyDFlash = {
    .hidden = 128,
    .layers = 2,
    .q_heads = 2,
    .kv_heads = 1,
    .head_dim = 128,
    .intermediate = 256,
    .vocab = 250,
    .block_size = 8,
    .conv_taps = 2,
    .conv_group_size = 16,
    .selector_rank = 16,
    .selector_top_k = 4,
    .mask_token_id = 249,
    .sliding_window = 16,
    .num_taps = 3,
    .target_layer_ids = {1, 3, 6, 0, 0, 0, 0, 0},
    .rms_norm_eps = 1e-5f,
    .rope_theta = 500000.0f,
    .output_multiplier = 1.0f,
    .final_logit_softcap = 0.0f,
    .max_context = 64,
};

struct DFlashTapBuffer {
  const MuseGlimmerDFlashGeometry* geom = nullptr;
  float* rows = nullptr;
  int capacity = 0;
};

inline constexpr bool ValidateDFlashAgainstTarget(const MuseGlimmerDFlashGeometry& d,
                                                  const MuseGlimmerGeometry& t) noexcept {
  if (!d.IsValid() || !t.IsValid()) return false;
  if (d.hidden != t.hidden || d.vocab != t.vocab) return false;
  for (int i = 0; i < d.num_taps; ++i) {
    if (d.target_layer_ids[size_t(i)] < 0 || d.target_layer_ids[size_t(i)] >= t.layers) return false;
  }
  return d.max_context <= t.max_context;
}

// Tap slot index [0, num_taps) captured AFTER target layer l, or -1 if layer l is not tapped.
inline constexpr int DFlashTapAfterLayer(const MuseGlimmerDFlashGeometry& d, int layer) noexcept {
  for (int k = 0; k < d.num_taps; ++k) {
    if (d.target_layer_ids[size_t(k)] == layer) return k;
  }
  return -1;
}

// Fixed BF16 sliding-window K+V ring bytes per stream across all draft layers (40 MiB for Muse-Glimmer-1.5).
inline constexpr uint64_t DFlashRingKvBytes(const MuseGlimmerDFlashGeometry& d) noexcept {
  if (!d.IsValid()) return 0;
  const auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<uint64_t>::max() / b) return std::numeric_limits<uint64_t>::max();
    return a * b;
  };
  const uint64_t per_tok = sat_mul(sat_mul(2ULL, uint64_t(d.KvDim())), 2ULL);
  return sat_mul(sat_mul(uint64_t(d.layers), uint64_t(d.sliding_window)), per_tok);
}

inline size_t CheckedAddBytes(size_t a, size_t b) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    throw std::overflow_error("muse_glimmer: byte sum overflow");
  }
  return a + b;
}

inline size_t CheckedMulBytes(size_t a, size_t b) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error("muse_glimmer: byte size overflow");
  }
  return a * b;
}

inline size_t CheckedMul3(size_t a, size_t b, size_t c) { return CheckedMulBytes(CheckedMulBytes(a, b), c); }

inline size_t CheckedAlignUp(size_t n, size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) {
    throw std::invalid_argument("muse_glimmer: alignment must be a power of two");
  }
  return CheckedAddBytes(n, align - 1) & ~(align - 1);
}

inline size_t Align256(size_t n) { return CheckedAlignUp(n, 256u); }

inline int CheckedIntSize(size_t n) {
  if (n > size_t(std::numeric_limits<int>::max())) {
    throw std::overflow_error("muse_glimmer: dimension exceeds int32 range");
  }
  return int(n);
}

// ---- Host + device numeric helpers ----------------------------------------------------------------

MUSE_DFLASH_HD inline uint32_t DFlashF32Bits(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

MUSE_DFLASH_HD inline float DFlashBitsF32(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(u);
#else
  float y;
  std::memcpy(&y, &u, sizeof(u));
  return y;
#endif
}

MUSE_DFLASH_HD inline uint16_t DFlashF32ToBf16(float x) {
  uint32_t u = DFlashF32Bits(x);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return uint16_t((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

MUSE_DFLASH_HD inline float DFlashBf16ToF32(uint16_t b) { return DFlashBitsF32(uint32_t(b) << 16); }

MUSE_DFLASH_HD inline float DFlashRoundBf16(float x) { return DFlashBf16ToF32(DFlashF32ToBf16(x)); }

inline float DFlashRopeInvFreq(float theta, int i, int head_dim) {
  return 1.0f / std::pow(theta, float(2 * i) / float(head_dim));
}

// ---- config.json parser ---------------------------------------------------------------------------

inline int DFlashJsonInt(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!(v >= double(std::numeric_limits<int>::min()) && v <= double(std::numeric_limits<int>::max())) ||
      v != std::floor(v)) {
    throw std::runtime_error(std::string("muse_glimmer dflash: field ") + field + " is not a 32-bit integer");
  }
  return int(v);
}

inline bool DFlashJsonBool(st::Scanner& s) {
  const bool t = s.Peek('t');
  if (!t && !s.Peek('f')) throw std::runtime_error("muse_glimmer dflash: expected a JSON boolean");
  s.Skip();
  return t;
}

inline MuseGlimmerDFlashGeometry ParseDFlashConfigText(const std::string& text, const MuseGlimmerGeometry& target,
                                                       const std::string& origin = "config.json") {
  MuseGlimmerDFlashGeometry g;
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  std::set<std::string> seen;
  bool arch_ok = false, causal_false = false, swa_on = false, act_silu = false, no_bias = false, untied = false;
  bool saw_rope_params = false, saw_rope_type = false, rope_type_ok = false;
  bool saw_param_rope_theta = false, saw_top_rope_theta = false;
  float param_rope_theta = 0.0f, top_rope_theta = 0.0f;
  bool layer_types_ok = false;
  int num_target_layers = -1;
  int n_layer_types = 0;

  auto parse_dflash = [&](st::Scanner& sc) {
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("dflash." + key).second) throw std::runtime_error("muse_glimmer dflash: duplicate " + key);
      if (key == "block_size") g.block_size = DFlashJsonInt(sc, "block_size");
      else if (key == "conv_group_size") g.conv_group_size = DFlashJsonInt(sc, "conv_group_size");
      else if (key == "conv_kernel_size") g.conv_taps = DFlashJsonInt(sc, "conv_kernel_size");
      else if (key == "output_multiplier") g.output_multiplier = float(sc.Real());
      else if (key == "final_logit_softcapping") g.final_logit_softcap = float(sc.Real());
      else if (key == "mask_token_id") g.mask_token_id = DFlashJsonInt(sc, "mask_token_id");
      else if (key == "selector_rank") g.selector_rank = DFlashJsonInt(sc, "selector_rank");
      else if (key == "selector_top_k") g.selector_top_k = DFlashJsonInt(sc, "selector_top_k");
      else if (key == "target_layer_ids") {
        const auto arr = sc.IntArray();
        if (arr.empty() || arr.size() > size_t(kDFlashMaxTaps)) {
          throw std::runtime_error("muse_glimmer dflash: target_layer_ids count out of range");
        }
        g.num_taps = int(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
          if (arr[i] < 0 || arr[i] > int64_t(std::numeric_limits<int>::max())) {
            throw std::runtime_error("muse_glimmer dflash: target_layer_ids entry out of range");
          }
          g.target_layer_ids[i] = int(arr[i]);
        }
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  auto parse_rope = [&](st::Scanner& sc) {
    saw_rope_params = true;
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("rope_parameters." + key).second) {
        throw std::runtime_error("muse_glimmer dflash: duplicate " + key);
      }
      if (key == "rope_theta") {
        saw_param_rope_theta = true;
        param_rope_theta = float(sc.Real());
      } else if (key == "rope_type") {
        saw_rope_type = true;
        rope_type_ok = (sc.Str() == "default");
      } else {
        throw std::runtime_error("muse_glimmer dflash: unsupported rope_parameters field " + key);
      }
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  st::Scanner s(text, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!seen.insert(key).second) throw std::runtime_error("muse_glimmer dflash: duplicate field " + key);
    if (key == "architectures") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (s.Str() == "DFlash2DraftModel") arch_ok = true;
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "dflash_config") parse_dflash(s);
    else if (key == "rope_parameters") parse_rope(s);
    else if (key == "layer_types") {
      layer_types_ok = true;
      s.Expect('[');
      while (!s.Peek(']')) {
        if (s.Str() != "sliding_attention") layer_types_ok = false;
        ++n_layer_types;
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "hidden_size") g.hidden = DFlashJsonInt(s, "hidden_size");
    else if (key == "num_hidden_layers") g.layers = DFlashJsonInt(s, "num_hidden_layers");
    else if (key == "num_attention_heads") g.q_heads = DFlashJsonInt(s, "num_attention_heads");
    else if (key == "num_key_value_heads") g.kv_heads = DFlashJsonInt(s, "num_key_value_heads");
    else if (key == "head_dim") g.head_dim = DFlashJsonInt(s, "head_dim");
    else if (key == "intermediate_size") g.intermediate = DFlashJsonInt(s, "intermediate_size");
    else if (key == "vocab_size") g.vocab = DFlashJsonInt(s, "vocab_size");
    else if (key == "max_position_embeddings") g.max_context = DFlashJsonInt(s, "max_position_embeddings");
    else if (key == "rms_norm_eps") g.rms_norm_eps = float(s.Real());
    else if (key == "rope_theta") {
      saw_top_rope_theta = true;
      top_rope_theta = float(s.Real());
    } else if (key == "sliding_window") g.sliding_window = DFlashJsonInt(s, "sliding_window");
    else if (key == "num_target_layers") num_target_layers = DFlashJsonInt(s, "num_target_layers");
    else if (key == "is_causal") causal_false = !DFlashJsonBool(s);
    else if (key == "use_sliding_window") swa_on = DFlashJsonBool(s);
    else if (key == "attention_bias") no_bias = !DFlashJsonBool(s);
    else if (key == "tie_word_embeddings") untied = !DFlashJsonBool(s);
    else if (key == "hidden_act") act_silu = (s.Str() == "silu");
    else s.Skip();
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  auto require = [&](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer dflash: unsupported config: ") + what);
  };
  require(arch_ok, "architectures must list DFlash2DraftModel");
  require(causal_false, "is_causal must be false (bidirectional block attention)");
  require(swa_on && layer_types_ok && n_layer_types == g.layers, "every layer must be sliding_attention");
  require(act_silu, "hidden_act must be silu");
  require(no_bias, "attention_bias must be false");
  require(untied, "tie_word_embeddings must be false");
  require(saw_rope_params || saw_top_rope_theta, "rope_parameters or rope_theta is required");
  if (saw_rope_params) {
    require(saw_rope_type && rope_type_ok, "rope_parameters.rope_type must be default");
  }
  if (saw_param_rope_theta && saw_top_rope_theta) {
    require(param_rope_theta == top_rope_theta, "conflicting rope_theta values");
  }
  if (saw_param_rope_theta) {
    g.rope_theta = param_rope_theta;
  } else if (saw_top_rope_theta) {
    g.rope_theta = top_rope_theta;
  }
  require(num_target_layers == target.layers, "num_target_layers must match target layer count");
  require(g.IsValid(), "geometry failed validation");
  require(ValidateDFlashAgainstTarget(g, target), "geometry does not match target");
  return g;
}

inline MuseGlimmerDFlashGeometry ParseDFlashConfigJson(const std::string& path, const MuseGlimmerGeometry& target) {
  return ParseDFlashConfigText(ReadConfigFileBounded(path), target, path);
}

}  // namespace crucible::muse_glimmer
