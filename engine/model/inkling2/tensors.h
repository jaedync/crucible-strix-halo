// Canonical tensor naming, strict-FP32 rules, and load-time weight transforms for inkling2_loop.
// Supports both public ExLlamaV3 mul1 packs (turboderp, trjxter) and upstream NVFP4/MXFP8 checkpoints.
#pragma once

#include "geometry.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace crucible::inkling2 {

inline constexpr uint32_t kExl3Mul1Marker = 0x83DCD12Du;

enum class PackFormat {
  kExl3Mul1,
  kUpstreamBlockFp,
  kExl3WithBlockFpExperts,
  kDenseBf16,
};

// Upstream checkpoints omit layer 0's attention_input query, so attn_queries.<i> maps to layer i+1.
inline int AttnQueryIndexForLayer(int layer_idx) {
  if (layer_idx <= 0) {
    throw std::invalid_argument("inkling2: layer 0 has no attention_input query");
  }
  return layer_idx - 1;
}

// Matches Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict (modeling_inkling2_loop.py:1238-1250)
// using raw Thinking Machines checkpoint names.
inline bool IsStrictFp32Tensor(std::string_view name) noexcept {
  static constexpr std::string_view kNeedles[] = {
      "mlp.gate.bias",
      "mlp.gate.weight",
      "attn_sconv.weight",
      "mlp_sconv.weight",
      "k_sconv.weight",
      "v_sconv.weight",
      "attn_res.",
      "middle_cycle_cross_pass",
      ".gain_weight",
      ".forget_weight",
  };
  for (std::string_view needle : kNeedles) {
    if (name.find(needle) != std::string_view::npos) return true;
  }
  return false;
}

// De-interleaves w13_weight [E, 2*I, D] from alternating (gate_i, up_i) rows into contiguous [gate; up].
// Matches transformers/core_model_loading.py Interleave(dim=1).
inline void DeinterleaveGateUp(const float* src, int experts, int rows_2i, int cols_d, float* dst) {
  if (!src || !dst || experts <= 0 || rows_2i <= 0 || (rows_2i % 2) != 0 || cols_d <= 0) {
    throw std::invalid_argument("inkling2: invalid DeinterleaveGateUp dimensions");
  }
  const size_t total = size_t(experts) * size_t(rows_2i) * size_t(cols_d);
  std::less<const float*> ptr_lt;
  if (ptr_lt(src, dst + total) && ptr_lt(dst, src + total)) {
    throw std::invalid_argument("inkling2: DeinterleaveGateUp buffers must not overlap");
  }
  const int half = rows_2i / 2;
  const size_t expert_stride = size_t(rows_2i) * size_t(cols_d);
  for (int e = 0; e < experts; ++e) {
    const float* se = src + size_t(e) * expert_stride;
    float* de = dst + size_t(e) * expert_stride;
    for (int i = 0; i < half; ++i) {
      const float* gate_row = se + size_t(2 * i) * size_t(cols_d);
      const float* up_row = se + size_t(2 * i + 1) * size_t(cols_d);
      float* dst_gate = de + size_t(i) * size_t(cols_d);
      float* dst_up = de + size_t(half + i) * size_t(cols_d);
      for (int c = 0; c < cols_d; ++c) {
        dst_gate[c] = gate_row[c];
        dst_up[c] = up_row[c];
      }
    }
  }
}

// Merges middle_cycle_cross_pass_queries [2*L_loop, D] ([q, mlp]) and
// middle_cycle_cross_pass_kv_queries [2*L_loop, D] ([k, v]) into [L_loop, 4, D] ([q, k, v, mlp]).
// Matches transformers/core_model_loading.py Inkling2LoopMergeMessageQueries.
inline void MergeCrossPassQueries(const float* q_mlp, const float* kv, int n_loop, int hidden, float* out) {
  if (!q_mlp || !kv || !out || n_loop <= 0 || hidden <= 0) {
    throw std::invalid_argument("inkling2: invalid MergeCrossPassQueries dimensions");
  }
  const size_t d = size_t(hidden);
  for (int l = 0; l < n_loop; ++l) {
    const float* q = q_mlp + size_t(2 * l) * d;
    const float* m = q_mlp + size_t(2 * l + 1) * d;
    const float* k = kv + size_t(2 * l) * d;
    const float* v = kv + size_t(2 * l + 1) * d;
    float* dst = out + size_t(l) * 4 * d;
    for (size_t c = 0; c < d; ++c) {
      dst[0 * d + c] = q[c];
      dst[1 * d + c] = k[c];
      dst[2 * d + c] = v[c];
      dst[3 * d + c] = m[c];
    }
  }
}

// Decodes IEEE-style FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, no infinity).
inline float DecodeF8E4M3Fn(uint8_t b) noexcept {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0x0Fu;
  const int mant = b & 0x07u;
  if (exp == 0) return sign * std::ldexp(float(mant), -9);
  if (exp == 15 && mant == 7) return std::nanf("");
  return sign * std::ldexp(1.0f + float(mant) * 0.125f, exp - 7);
}

inline float Nvfp4OuterScale(float amax, float denom) {
  if (!std::isfinite(amax) || amax < 0 || !std::isfinite(denom) || denom <= 0) {
    throw std::invalid_argument("inkling2: invalid NVFP4 amax or denominator");
  }
  const float outer = amax / denom;
  if (!std::isfinite(outer)) throw std::invalid_argument("inkling2: NVFP4 outer scale overflow");
  return outer;
}

// Dequantizes one NVFP4 expert matrix [rows, cols] (packed U8 [rows, cols/2], F8_E4M3 scale [rows, cols/16],
// per-expert amax and outer_scale_denominator). Matches Inkling2LoopDequantizeExperts.
inline void DequantizeNvfp4Expert(const uint8_t* packed_u8, const uint8_t* scale_e4m3, float amax,
                                  float outer_scale_denom, int rows, int cols, float* out_f32) {
  static constexpr float kE2M1[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  if (!packed_u8 || !scale_e4m3 || !out_f32 || rows <= 0 || cols <= 0 || (cols % 16) != 0) {
    throw std::invalid_argument("inkling2: invalid NVFP4 dequantization arguments");
  }
  const float outer = Nvfp4OuterScale(amax, outer_scale_denom);
  const int blocks_per_row = cols / 16;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_p = packed_u8 + size_t(r) * size_t(cols / 2);
    const uint8_t* row_s = scale_e4m3 + size_t(r) * size_t(blocks_per_row);
    float* row_o = out_f32 + size_t(r) * size_t(cols);
    for (int blk = 0; blk < blocks_per_row; ++blk) {
      // Compute (e2m1 * e4m3) * outer to match Inkling2LoopDequantizeExperts (single rounding).
      const float e4m3 = DecodeF8E4M3Fn(row_s[blk]);
      for (int j = 0; j < 8; ++j) {
        const uint8_t byte = row_p[blk * 8 + j];
        row_o[blk * 16 + 2 * j] = (kE2M1[byte & 0x0Fu] * e4m3) * outer;
        row_o[blk * 16 + 2 * j + 1] = (kE2M1[(byte >> 4) & 0x0Fu] * e4m3) * outer;
      }
    }
  }
}

// Dequantizes one MXFP8 expert matrix [rows, cols] (F8_E4M3 [rows, cols], UE8M0 scale [rows, cols/32]).
inline void DequantizeMxfp8Expert(const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int rows, int cols,
                                  float* out_f32) {
  if (!w_e4m3 || !scale_ue8m0 || !out_f32 || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
    throw std::invalid_argument("inkling2: invalid MXFP8 dequantization arguments");
  }
  const int blocks_per_row = cols / 32;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_w = w_e4m3 + size_t(r) * size_t(cols);
    const uint8_t* row_s = scale_ue8m0 + size_t(r) * size_t(blocks_per_row);
    float* row_o = out_f32 + size_t(r) * size_t(cols);
    for (int blk = 0; blk < blocks_per_row; ++blk) {
      // OCP MXFP8 E8M0 defines 0xFF as NaN (not 2^128 = +inf).
      const float s = (row_s[blk] == 0xFFu) ? std::nanf("") : std::ldexp(1.0f, int(row_s[blk]) - 127);
      for (int j = 0; j < 32; ++j) {
        row_o[blk * 32 + j] = DecodeF8E4M3Fn(row_w[blk * 32 + j]) * s;
      }
    }
  }
}

}  // namespace crucible::inkling2
