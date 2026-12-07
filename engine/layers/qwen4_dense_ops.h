// Pure host-and-device arithmetic helpers for Qwen4-27B dense (qwen4 / qwen4_text):
// QSA indexer scoring at arbitrary idx_heads (including 16) and idx_dim (128 or 256),
// GDN output gate activation (sigmoid or silu), and dense SwiGLU FFN reference ops.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

#include "qwen4_math.h"

namespace crucible::qwen4 {

enum class OutputGateType {
  kSigmoid,
  kSilu,
};

Q4_HD float SigmoidF32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

Q4_HD float SiluF32(float x) { return x * SigmoidF32(x); }

// GDN RMSNormGated output gate: matches transformers Qwen4ExpTextRMSNormGated
// (sigmoid for Qwen4-35B-A3B, silu default when output_gate_type is omitted in Qwen4TextConfig).
Q4_HD float ApplyGdnOutputGate(float normed_y, float z, OutputGateType gate) {
  return gate == OutputGateType::kSigmoid ? normed_y * SigmoidF32(z) : normed_y * SiluF32(z);
}

// Exact serial dimension-order FMA QSA indexer score for one compressed key block:
// score = (sum_{h=0..idx_heads-1} max(0, dot(iq[h], ik_pool))) * (1 / sqrt(idx_dim)).
// Preserves serial dimension order across idx_dim (128 or 256), propagates NaN, and multiplies
// by 1/sqrt(idx_dim) so idx_dim=128 agrees bit-for-bit with GPU indexer kernels.
Q4_HD float QsaIndexScoreExact(const float* iq, const float* ik_pool, int idx_heads, int idx_dim) {
  if (idx_dim <= 0 || idx_heads <= 0) return std::numeric_limits<float>::quiet_NaN();
  float sum = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const float* qh = iq + static_cast<size_t>(h) * static_cast<size_t>(idx_dim);
    float dot = 0.0f;
    for (int d = 0; d < idx_dim; ++d) dot = std::fmaf(qh[d], ik_pool[d], dot);
    if (std::isnan(dot)) return dot;
    sum += dot > 0.0f ? dot : 0.0f;
  }
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(idx_dim));
  return sum * inv_sqrt;
}

// Score `num_blocks` compressed key blocks stored row-major as [num_blocks][idx_dim].
inline void QsaIndexScoreRowF32(const float* iq, const float* ik_pool_rows, int num_blocks, int idx_heads,
                                int idx_dim, float* scores_out) {
  for (int b = 0; b < num_blocks; ++b) {
    const float* kb = ik_pool_rows + static_cast<size_t>(b) * static_cast<size_t>(idx_dim);
    scores_out[b] = QsaIndexScoreExact(iq, kb, idx_heads, idx_dim);
  }
}

// Exact F32 dense SwiGLU FFN for one row: out = w_down @ (silu(w_gate @ x) * (w_up @ x)).
// Weights are row-major: w_gate[inter][in_dim], w_up[inter][in_dim], w_down[in_dim][inter].
inline void DenseSwiGluRowF32(const float* x, const float* w_gate, const float* w_up, const float* w_down,
                              int in_dim, int inter, float* out) {
  for (int i = 0; i < in_dim; ++i) out[i] = 0.0f;
  for (int o = 0; o < inter; ++o) {
    const float* g_row = w_gate + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    const float* u_row = w_up + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    float g = 0.0f;
    float u = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
      g = std::fmaf(g_row[i], x[i], g);
      u = std::fmaf(u_row[i], x[i], u);
    }
    const float mid = SiluF32(g) * u;
    for (int i = 0; i < in_dim; ++i) {
      out[i] = std::fmaf(w_down[static_cast<size_t>(i) * static_cast<size_t>(inter) + static_cast<size_t>(o)],
                         mid, out[i]);
    }
  }
}

}  // namespace crucible::qwen4
