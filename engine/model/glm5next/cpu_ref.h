// Pure-host FP32 CPU reference implementations for glm5_next (GLM-5.3-Flash):
//   - 4-stream mHC Sinkhorn-Knopp normalization and pre/post-residual mixing
//   - KDA linear attention (causal short conv4 + step-by-step recurrence + exact WY chunkwise recurrence)
//   - OCP FP8 E4M3FN latent KV quantize/dequantize
//   - NoPE MLA (decompressed prefill and absorbed latent decode)
//   - DSA pooled Lightning Indexer (kpool=4 compression, interleaved RoPE, always_select_tail, topk selection)
//   - MoE routing (sigmoid + noaux_tc + norm_topk_prob + routed_scaling_factor) + clamped SwiGLU + ungated shared expert
//   - Dense MLP and 1-layer NextN MTP predictor block
#pragma once

#include "geometry.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// ---------------------------------------------------------------------------
// 1. Scalar primitives, norms, and clamped SwiGLU
// ---------------------------------------------------------------------------

inline float Sigmoid(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

inline float Silu(float x) noexcept { return x * Sigmoid(x); }

inline float Softplus(float x) noexcept {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

// Clamped SwiGLU with swiglu_limit (10.0 in GLM-5.3-Flash):
// upper-clamps gate at +limit (SiLU is already bounded below by ~-0.2785) and symmetrically clamps up to [-limit, limit].
inline float ClampedSwiGlu(float gate, float up, float swiglu_limit) noexcept {
  const float g = (swiglu_limit > 0.0f) ? std::min(gate, swiglu_limit) : gate;
  const float u = (swiglu_limit > 0.0f) ? std::clamp(up, -swiglu_limit, swiglu_limit) : up;
  return Silu(g) * u;
}

inline void RmsNorm(const float* x, const float* weight, int dim, float eps, float* out) {
  double ss = 0.0;
  for (int i = 0; i < dim; ++i) ss += double(x[i]) * double(x[i]);
  const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
  for (int i = 0; i < dim; ++i) {
    out[i] = x[i] * inv * (weight ? weight[i] : 1.0f);
  }
}

inline void LayerNorm(const float* x, const float* weight, const float* bias, int dim, float eps, float* out) {
  double mean = 0.0;
  for (int i = 0; i < dim; ++i) mean += double(x[i]);
  mean /= double(dim);
  double var = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double d = double(x[i]) - mean;
    var += d * d;
  }
  var /= double(dim);
  const float inv = float(1.0 / std::sqrt(var + double(eps)));
  for (int i = 0; i < dim; ++i) {
    float v = float(double(x[i]) - mean) * inv;
    if (weight) v *= weight[i];
    if (bias) v += bias[i];
    out[i] = v;
  }
}

inline void L2Norm(const float* x, int dim, float eps, float* out) {
  double ss = 0.0;
  for (int i = 0; i < dim; ++i) ss += double(x[i]) * double(x[i]);
  const float inv = float(1.0 / std::sqrt(ss + double(eps)));
  for (int i = 0; i < dim; ++i) out[i] = x[i] * inv;
}

inline void MatVec(const float* w_o_x_i, const float* x_i, int out_dim, int in_dim, float* out_o) {
  for (int o = 0; o < out_dim; ++o) {
    const float* row = w_o_x_i + size_t(o) * size_t(in_dim);
    double acc = 0.0;
    for (int i = 0; i < in_dim; ++i) acc += double(row[i]) * double(x_i[i]);
    out_o[o] = float(acc);
  }
}

inline void MatVecBias(const float* w_o_x_i, const float* bias_o, const float* x_i, int out_dim, int in_dim,
                       float* out_o) {
  for (int o = 0; o < out_dim; ++o) {
    const float* row = w_o_x_i + size_t(o) * size_t(in_dim);
    double acc = bias_o ? double(bias_o[o]) : 0.0;
    for (int i = 0; i < in_dim; ++i) acc += double(row[i]) * double(x_i[i]);
    out_o[o] = float(acc);
  }
}

// ---------------------------------------------------------------------------
// 2. OCP FP8 E4M3FN codec and per-token dynamic latent KV quantizer
// ---------------------------------------------------------------------------

inline float E4m3FnToF32(uint8_t c) noexcept {
  const uint32_t s = uint32_t(c & 0x80u) << 24;
  const uint32_t em = c & 0x7fu;
  uint32_t bits = 0;
  if (em == 0x7fu) {
    bits = s | 0x7fc00000u;
  } else if (em < 8u) {
    const float sub = float(em) * 0.001953125f;  // em * 2^-9
    std::memcpy(&bits, &sub, sizeof(bits));
    bits |= s;
  } else {
    bits = s | ((em + (120u << 3)) << 20);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Exact round-to-nearest-even FP32 -> OCP FP8 E4M3FN (finite range [-448, +448], no infinities).
inline uint8_t F32ToE4m3Fn(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint8_t sign = uint8_t((u >> 24) & 0x80u);
  const uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u > 0x7f800000u) return uint8_t(sign | 0x7fu);  // NaN
  float ax = std::fabs(f);
  if (ax >= 448.0f) return uint8_t(sign | 0x7eu);  // saturate to max finite 448.0
  if (ax == 0.0f) return sign;

  // Subnormal range: < 2^-6 (= 0.015625), step = 2^-9 (= 1/512).
  if (ax < 0.015625f) {
    const float scaled = ax * 512.0f;
    const int q = int(std::nearbyint(scaled));
    if (q <= 0) return sign;
    if (q >= 8) return uint8_t(sign | 0x08u);  // rounded up into smallest normal (e=1, m=0)
    return uint8_t(sign | uint8_t(q));
  }

  // Normal range: extract unbiased exponent and round 23-bit mantissa to 3 bits (RNE).
  int exp = int((abs_u >> 23) & 0xffu) - 127;
  uint32_t mant = abs_u & 0x7fffffu;
  const uint32_t rem = mant & 0xfffffu;
  uint32_t qm = mant >> 20;
  if (rem > 0x80000u || (rem == 0x80000u && (qm & 1u))) {
    ++qm;
    if (qm == 8u) {
      qm = 0;
      ++exp;
    }
  }
  const int biased = exp + 7;
  if (biased >= 15 && qm >= 7u) return uint8_t(sign | 0x7eu);  // avoid NaN code 0x7F
  if (biased <= 0) return uint8_t(sign | 0x08u);
  return uint8_t(sign | (uint8_t(biased) << 3) | uint8_t(qm));
}

inline void QuantizeLatentKvFp8(const float* c_kv, int rank, uint8_t* out_codes, float* out_scale) {
  float amax = 0.0f;
  for (int i = 0; i < rank; ++i) amax = std::max(amax, std::fabs(c_kv[i]));
  const float scale = std::max(amax / 448.0f, 1e-12f);
  const float inv = 1.0f / scale;
  for (int i = 0; i < rank; ++i) {
    out_codes[i] = F32ToE4m3Fn(c_kv[i] * inv);
  }
  *out_scale = scale;
}

inline void DequantizeLatentKvFp8(const uint8_t* codes, float scale, int rank, float* out_c_kv) {
  for (int i = 0; i < rank; ++i) {
    out_c_kv[i] = E4m3FnToF32(codes[i]) * scale;
  }
}

// ---------------------------------------------------------------------------
// 3. 4-stream mHC (Manifold-Constrained Hyper-Connections)
// ---------------------------------------------------------------------------

// Projects an unconstrained [m, m] matrix onto the Birkhoff polytope (doubly stochastic) via Sinkhorn-Knopp
// matching HuggingFace Glm5NextTextHyperConnection (modeling_glm5_next.py:318-325):
//   comb = softmax(logits, dim=-1) + eps; comb /= (col_sum + eps); repeat (iters - 1): row_norm, col_norm.
inline void SinkhornKnopp(const float* logits_mxm, int m, int iters, float eps, float* out_mxm) {
  if (m <= 0 || iters <= 0) throw std::invalid_argument("glm5next: invalid Sinkhorn dimensions");
  std::vector<double> p(size_t(m * m));
  const double deps = double(eps);
  for (int r = 0; r < m; ++r) {
    double row_max = double(logits_mxm[r * m]);
    for (int c = 1; c < m; ++c) row_max = std::max(row_max, double(logits_mxm[r * m + c]));
    double row_sum = 0.0;
    for (int c = 0; c < m; ++c) {
      const double e = std::exp(double(logits_mxm[r * m + c]) - row_max);
      p[size_t(r * m + c)] = e;
      row_sum += e;
    }
    const double inv = 1.0 / row_sum;
    for (int c = 0; c < m; ++c) p[size_t(r * m + c)] = p[size_t(r * m + c)] * inv + deps;
  }
  // Initial column normalization after row softmax + eps.
  for (int c = 0; c < m; ++c) {
    double s = deps;
    for (int r = 0; r < m; ++r) s += p[size_t(r * m + c)];
    const double inv = 1.0 / s;
    for (int r = 0; r < m; ++r) p[size_t(r * m + c)] *= inv;
  }
  for (int it = 0; it < iters - 1; ++it) {
    // Row normalization
    for (int r = 0; r < m; ++r) {
      double s = deps;
      for (int c = 0; c < m; ++c) s += p[size_t(r * m + c)];
      const double inv = 1.0 / s;
      for (int c = 0; c < m; ++c) p[size_t(r * m + c)] *= inv;
    }
    // Column normalization
    for (int c = 0; c < m; ++c) {
      double s = deps;
      for (int r = 0; r < m; ++r) s += p[size_t(r * m + c)];
      const double inv = 1.0 / s;
      for (int r = 0; r < m; ++r) p[size_t(r * m + c)] *= inv;
    }
  }
  for (int i = 0; i < m * m; ++i) out_mxm[i] = float(p[size_t(i)]);
}

struct MhcCoeffs {
  std::vector<float> h_pre;   // [m] non-negative pre-mix weights
  std::vector<float> h_post;  // [m] non-negative post-branch weights
  std::vector<float> h_res;   // [m * m] doubly stochastic residual mixing matrix
};

// Dynamic mHC coefficient generation from [m, d] stream state:
//   x_norm = RMSNorm(flatten(streams))
//   raw = hc_fn @ x_norm   where raw layout is [h_pre(m), h_post(m), h_res(m*m)]
//   h_pre  = sigmoid(scale_pre * raw_pre + base_pre)
//   h_post = 2 * sigmoid(scale_post * raw_post + base_post)
//   h_res  = SinkhornKnopp(scale_res * raw_res + base_res, iters, hc_eps)
inline MhcCoeffs MhcComputeDynamicCoeffs(const float* streams_mxd, int m, int d,
                                         const float* hc_fn,       // [(2*m + m*m), m*d]
                                         const float* hc_scale,    // [3] = {scale_pre, scale_post, scale_res}
                                         const float* hc_base,     // [2*m + m*m]
                                         int sinkhorn_iters, float hc_eps, float rms_eps) {
  const int flat_d = m * d;
  const int out_d = 2 * m + m * m;
  std::vector<float> x_norm(static_cast<size_t>(flat_d));
  RmsNorm(streams_mxd, nullptr, flat_d, rms_eps, x_norm.data());

  std::vector<float> raw(static_cast<size_t>(out_d));
  MatVec(hc_fn, x_norm.data(), out_d, flat_d, raw.data());

  MhcCoeffs c;
  c.h_pre.resize(size_t(m));
  c.h_post.resize(size_t(m));
  c.h_res.resize(size_t(m * m));

  for (int i = 0; i < m; ++i) {
    c.h_pre[size_t(i)] = Sigmoid(hc_scale[0] * raw[size_t(i)] + hc_base[size_t(i)]) + hc_eps;
  }
  for (int i = 0; i < m; ++i) {
    c.h_post[size_t(i)] = 2.0f * Sigmoid(hc_scale[1] * raw[size_t(m + i)] + hc_base[size_t(m + i)]);
  }
  std::vector<float> res_logits(size_t(m * m));
  for (int i = 0; i < m * m; ++i) {
    res_logits[size_t(i)] = hc_scale[2] * raw[size_t(2 * m + i)] + hc_base[size_t(2 * m + i)];
  }
  SinkhornKnopp(res_logits.data(), m, sinkhorn_iters, hc_eps, c.h_res.data());
  return c;
}

inline void MhcPreMix(const float* streams_mxd, const float* h_pre_m, int m, int d, float* out_d) {
  std::fill(out_d, out_d + d, 0.0f);
  for (int s = 0; s < m; ++s) {
    const float w = h_pre_m[s];
    const float* src = streams_mxd + size_t(s) * size_t(d);
    for (int i = 0; i < d; ++i) out_d[i] += w * src[i];
  }
}

// Residual + branch update matching modeling_glm5_next.py:652-654:
//   out[r] = post[r] * sublayer + sum_c comb[c, r] * residual[c]  (comb.T @ residual).
inline void MhcPostResUpdate(const float* streams_mxd, const float* sublayer_d, const float* h_res_mxm,
                             const float* h_post_m, int m, int d, float* out_streams_mxd) {
  for (int r = 0; r < m; ++r) {
    float* dst = out_streams_mxd + size_t(r) * size_t(d);
    const float post_w = h_post_m[r];
    for (int i = 0; i < d; ++i) {
      double acc = double(post_w) * double(sublayer_d[i]);
      for (int c = 0; c < m; ++c) {
        acc += double(h_res_mxm[c * m + r]) * double(streams_mxd[size_t(c) * size_t(d) + size_t(i)]);
      }
      dst[i] = float(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. KDA (Kimi Delta Attention / linear_attention)
// ---------------------------------------------------------------------------

// Causal depthwise short conv1d step (conv4 + optional SiLU).
// conv_state stores the last (kernel_size - 1) inputs in chronological order [kernel_size - 1, channels].
// conv_weight has shape [channels, kernel_size] where weight[c, kernel_size - 1] multiplies the newest input.
inline void CausalShortConv1dStep(const float* x_c, const float* conv_weight_cxk, const float* conv_bias_c,
                                  int channels, int kernel_size, bool apply_silu,
                                  float* conv_state_k1xc, float* out_c) {
  const int hist = kernel_size - 1;
  for (int c = 0; c < channels; ++c) {
    const float* w = conv_weight_cxk + size_t(c) * size_t(kernel_size);
    double acc = conv_bias_c ? double(conv_bias_c[c]) : 0.0;
    for (int k = 0; k < hist; ++k) {
      acc += double(w[k]) * double(conv_state_k1xc[size_t(k) * size_t(channels) + size_t(c)]);
    }
    acc += double(w[hist]) * double(x_c[c]);
    float y = float(acc);
    out_c[c] = apply_silu ? Silu(y) : y;
  }
  // Shift state left by 1 and append x_c.
  if (hist > 0) {
    for (int k = 0; k + 1 < hist; ++k) {
      std::memcpy(conv_state_k1xc + size_t(k) * size_t(channels),
                  conv_state_k1xc + size_t(k + 1) * size_t(channels),
                  size_t(channels) * sizeof(float));
    }
    std::memcpy(conv_state_k1xc + size_t(hist - 1) * size_t(channels), x_c, size_t(channels) * sizeof(float));
  }
}

// KDA forget gate matching modeling_glm5_next.py:359-369:
//   when gate_lower_bound < 0 (GLM-5.3-Flash: -5.0): gate_lower_bound * sigmoid(exp(A_log) * (f + dt_bias))
//   otherwise: -exp(A_log) * softplus(f + dt_bias).
inline float KdaLogDecay(float f_val, float a_log, float dt_bias, float gate_lower_bound) noexcept {
  const float decay_rate = std::exp(a_log);
  const float g = f_val + dt_bias;
  if (gate_lower_bound < 0.0f) {
    return gate_lower_bound * Sigmoid(decay_rate * g);
  }
  return -decay_rate * Softplus(g);
}

// Single-head KDA recurrent step:
//   S[i, j] <- exp(log_decay[i]) * S[i, j] + beta * k[i] * (v[j] - sum_r k[r] * exp(log_decay[r]) * S[r, j])
//   out[j]  <- scale * sum_i q[i] * S[i, j]
inline void KdaRecurrentStep(const float* q_d, const float* k_d, const float* v_d, const float* log_decay_d,
                             float beta, int head_dim, float scale, float* state_dxd, float* out_d) {
  for (int i = 0; i < head_dim; ++i) {
    const double d = std::exp(double(log_decay_d[i]));
    for (int j = 0; j < head_dim; ++j) {
      state_dxd[size_t(i) * size_t(head_dim) + size_t(j)] =
          float(d * double(state_dxd[size_t(i) * size_t(head_dim) + size_t(j)]));
    }
  }
  std::vector<double> delta(size_t(head_dim), 0.0);
  for (int j = 0; j < head_dim; ++j) {
    double v_pred = 0.0;
    for (int i = 0; i < head_dim; ++i) {
      v_pred += double(k_d[i]) * double(state_dxd[size_t(i) * size_t(head_dim) + size_t(j)]);
    }
    delta[size_t(j)] = double(beta) * (double(v_d[j]) - v_pred);
  }
  for (int i = 0; i < head_dim; ++i) {
    const double ki = double(k_d[i]);
    for (int j = 0; j < head_dim; ++j) {
      state_dxd[size_t(i) * size_t(head_dim) + size_t(j)] =
          float(double(state_dxd[size_t(i) * size_t(head_dim) + size_t(j)]) + ki * delta[size_t(j)]);
    }
  }
  for (int j = 0; j < head_dim; ++j) {
    double acc = 0.0;
    for (int i = 0; i < head_dim; ++i) {
      acc += double(q_d[i]) * double(state_dxd[size_t(i) * size_t(head_dim) + size_t(j)]);
    }
    out_d[j] = float(double(scale) * acc);
  }
}

// Exact WY-representation chunkwise KDA recurrence for one head over T tokens (chunk_size >= 1).
// Algebraically identical to calling KdaRecurrentStep T times (both Out[T, D] and final state[D, D]).
inline void KdaChunkwiseForward(const float* Q_txd, const float* K_txd, const float* V_txd,
                                const float* LogDecay_txd, const float* Beta_t, int T, int head_dim, int chunk_size,
                                float scale, float* state_dxd, float* out_txd) {
  if (chunk_size <= 0) throw std::invalid_argument("glm5next: KDA chunk_size must be positive");
  std::vector<double> S(size_t(head_dim * head_dim));
  for (int idx = 0; idx < head_dim * head_dim; ++idx) S[size_t(idx)] = double(state_dxd[idx]);

  for (int t0 = 0; t0 < T; t0 += chunk_size) {
    const int C = std::min(chunk_size, T - t0);
    // 1. Cumulative log-decay inside chunk: lg[c, i] = sum_{s=0..c} LogDecay[t0+s, i] <= 0.
    std::vector<double> lg(size_t(C * head_dim), 0.0);
    for (int c = 0; c < C; ++c) {
      const float* ld = LogDecay_txd + size_t(t0 + c) * size_t(head_dim);
      for (int i = 0; i < head_dim; ++i) {
        lg[size_t(c * head_dim + i)] = (c > 0 ? lg[size_t((c - 1) * head_dim + i)] : 0.0) + double(ld[i]);
      }
    }

    // 2. Build unit lower-triangular system (I + L) U = W for the chunk delta vectors U[C, D].
    std::vector<double> W(size_t(C * head_dim), 0.0);
    std::vector<double> L(size_t(C * C), 0.0);
    for (int c = 0; c < C; ++c) {
      const float* kc = K_txd + size_t(t0 + c) * size_t(head_dim);
      const float* vc = V_txd + size_t(t0 + c) * size_t(head_dim);
      const double bc = double(Beta_t[t0 + c]);
      for (int j = 0; j < head_dim; ++j) {
        double pred0 = 0.0;
        for (int i = 0; i < head_dim; ++i) {
          pred0 += double(kc[i]) * std::exp(lg[size_t(c * head_dim + i)]) * S[size_t(i * head_dim + j)];
        }
        W[size_t(c * head_dim + j)] = bc * (double(vc[j]) - pred0);
      }
      for (int s = 0; s < c; ++s) {
        const float* ks = K_txd + size_t(t0 + s) * size_t(head_dim);
        double dot = 0.0;
        for (int i = 0; i < head_dim; ++i) {
          const double rel = std::exp(lg[size_t(c * head_dim + i)] - lg[size_t(s * head_dim + i)]);
          dot += double(kc[i]) * rel * double(ks[i]);
        }
        L[size_t(c * C + s)] = bc * dot;
      }
    }

    // Forward substitution: U[c] = W[c] - sum_{s < c} L[c, s] * U[s].
    std::vector<double> U(size_t(C * head_dim), 0.0);
    for (int c = 0; c < C; ++c) {
      for (int j = 0; j < head_dim; ++j) {
        double val = W[size_t(c * head_dim + j)];
        for (int s = 0; s < c; ++s) {
          val -= L[size_t(c * C + s)] * U[size_t(s * head_dim + j)];
        }
        U[size_t(c * head_dim + j)] = val;
      }
    }

    // 3. Causal intra-chunk attention + inter-chunk initial-state contribution.
    for (int c = 0; c < C; ++c) {
      const float* qc = Q_txd + size_t(t0 + c) * size_t(head_dim);
      std::vector<double> A_row(size_t(c + 1), 0.0);
      for (int s = 0; s <= c; ++s) {
        const float* ks = K_txd + size_t(t0 + s) * size_t(head_dim);
        double dot = 0.0;
        for (int i = 0; i < head_dim; ++i) {
          const double rel = std::exp(lg[size_t(c * head_dim + i)] - lg[size_t(s * head_dim + i)]);
          dot += double(qc[i]) * rel * double(ks[i]);
        }
        A_row[size_t(s)] = dot;
      }
      float* dst = out_txd + size_t(t0 + c) * size_t(head_dim);
      for (int j = 0; j < head_dim; ++j) {
        double acc = 0.0;
        for (int i = 0; i < head_dim; ++i) {
          acc += double(qc[i]) * std::exp(lg[size_t(c * head_dim + i)]) * S[size_t(i * head_dim + j)];
        }
        for (int s = 0; s <= c; ++s) {
          acc += A_row[size_t(s)] * U[size_t(s * head_dim + j)];
        }
        dst[j] = float(double(scale) * acc);
      }
    }

    // 4. Advance recurrent state to end of chunk.
    for (int i = 0; i < head_dim; ++i) {
      const double end_decay = std::exp(lg[size_t((C - 1) * head_dim + i)]);
      for (int j = 0; j < head_dim; ++j) {
        double s_new = end_decay * S[size_t(i * head_dim + j)];
        for (int s = 0; s < C; ++s) {
          const double rel = std::exp(lg[size_t((C - 1) * head_dim + i)] - lg[size_t(s * head_dim + i)]);
          s_new += rel * double(K_txd[size_t(t0 + s) * size_t(head_dim) + size_t(i)]) *
                   U[size_t(s * head_dim + j)];
        }
        S[size_t(i * head_dim + j)] = s_new;
      }
    }
  }

  for (int idx = 0; idx < head_dim * head_dim; ++idx) state_dxd[idx] = float(S[size_t(idx)]);
}

// ---------------------------------------------------------------------------
// 5. MLA (NoPE Multi-Head Latent Attention: Decompressed Prefill vs Absorbed Decode)
// ---------------------------------------------------------------------------

// Decompressed MLA attention for one query token across selected_indices (subset of [0..seq_len-1]).
// q_hxd:   [n_heads, qk_dim]
// c_kv:    [seq_len, kv_lora_rank]
// w_uk:    [n_heads, qk_dim, kv_lora_rank]
// w_uv:    [n_heads, v_dim, kv_lora_rank]
// out_hxv: [n_heads, v_dim]
inline void MlaDecompressedAttention(const float* q_hxd, const float* c_kv_lxR, const float* w_uk_hxDxR,
                                     const float* w_uv_hxVxR, int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
                                     const std::vector<int>& selected_indices, float* out_hxv) {
  const int n_sel = int(selected_indices.size());
  if (n_sel <= 0) throw std::invalid_argument("glm5next: MLA selected_indices must not be empty");
  const double scale = 1.0 / std::sqrt(double(qk_dim));

  std::vector<double> scores(static_cast<size_t>(n_sel));

  for (int h = 0; h < n_heads; ++h) {
    const float* qh = q_hxd + size_t(h) * size_t(qk_dim);
    const float* wuk = w_uk_hxDxR + size_t(h) * size_t(qk_dim) * size_t(kv_lora_rank);
    const float* wuv = w_uv_hxVxR + size_t(h) * size_t(v_dim) * size_t(kv_lora_rank);

    double max_s = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < n_sel; ++s) {
      const float* ct = c_kv_lxR + size_t(selected_indices[size_t(s)]) * size_t(kv_lora_rank);
      double dot = 0.0;
      for (int d = 0; d < qk_dim; ++d) {
        double kd = 0.0;
        const float* row = wuk + size_t(d) * size_t(kv_lora_rank);
        for (int r = 0; r < kv_lora_rank; ++r) kd += double(row[r]) * double(ct[r]);
        dot += double(qh[d]) * kd;
      }
      scores[size_t(s)] = dot * scale;
      max_s = std::max(max_s, scores[size_t(s)]);
    }
    double sum_e = 0.0;
    for (int s = 0; s < n_sel; ++s) {
      scores[size_t(s)] = std::exp(scores[size_t(s)] - max_s);
      sum_e += scores[size_t(s)];
    }
    const double inv_e = 1.0 / sum_e;
    std::vector<double> acc(size_t(v_dim), 0.0);
    for (int s = 0; s < n_sel; ++s) {
      const double p = scores[size_t(s)] * inv_e;
      const float* ct = c_kv_lxR + size_t(selected_indices[size_t(s)]) * size_t(kv_lora_rank);
      for (int dv = 0; dv < v_dim; ++dv) {
        double vd = 0.0;
        const float* row = wuv + size_t(dv) * size_t(kv_lora_rank);
        for (int r = 0; r < kv_lora_rank; ++r) vd += double(row[r]) * double(ct[r]);
        acc[size_t(dv)] += p * vd;
      }
    }
    float* oh = out_hxv + size_t(h) * size_t(v_dim);
    for (int dv = 0; dv < v_dim; ++dv) oh[dv] = float(acc[size_t(dv)]);
  }
}

// Absorbed NoPE MLA decode: absorbs W_uk into Q and W_uv after latent aggregation.
// Reads ONLY cached latent c_kv[selected_indices, kv_lora_rank] (never materializes [L, H, D] K or V).
// Algebraically identical to MlaDecompressedAttention when mla_use_nope=true (qk_rope_head_dim=0).
inline void MlaAbsorbedDecode(const float* q_hxd, const float* c_kv_lxR, const float* w_uk_hxDxR,
                              const float* w_uv_hxVxR, int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
                              const std::vector<int>& selected_indices, float* out_hxv) {
  const int n_sel = int(selected_indices.size());
  if (n_sel <= 0) throw std::invalid_argument("glm5next: MLA selected_indices must not be empty");
  const double scale = 1.0 / std::sqrt(double(qk_dim));

  std::vector<double> q_abs(static_cast<size_t>(kv_lora_rank));
  std::vector<double> scores(static_cast<size_t>(n_sel));
  std::vector<double> o_lat(static_cast<size_t>(kv_lora_rank));

  for (int h = 0; h < n_heads; ++h) {
    const float* qh = q_hxd + size_t(h) * size_t(qk_dim);
    const float* wuk = w_uk_hxDxR + size_t(h) * size_t(qk_dim) * size_t(kv_lora_rank);
    const float* wuv = w_uv_hxVxR + size_t(h) * size_t(v_dim) * size_t(kv_lora_rank);

    // Absorb W_uk: q_abs[r] = sum_d qh[d] * wuk[d, r].
    std::fill(q_abs.begin(), q_abs.end(), 0.0);
    for (int d = 0; d < qk_dim; ++d) {
      const double qd = double(qh[d]);
      const float* row = wuk + size_t(d) * size_t(kv_lora_rank);
      for (int r = 0; r < kv_lora_rank; ++r) q_abs[size_t(r)] += qd * double(row[r]);
    }

    double max_s = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < n_sel; ++s) {
      const float* ct = c_kv_lxR + size_t(selected_indices[size_t(s)]) * size_t(kv_lora_rank);
      double dot = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) dot += q_abs[size_t(r)] * double(ct[r]);
      scores[size_t(s)] = dot * scale;
      max_s = std::max(max_s, scores[size_t(s)]);
    }
    double sum_e = 0.0;
    for (int s = 0; s < n_sel; ++s) {
      scores[size_t(s)] = std::exp(scores[size_t(s)] - max_s);
      sum_e += scores[size_t(s)];
    }
    const double inv_e = 1.0 / sum_e;
    std::fill(o_lat.begin(), o_lat.end(), 0.0);
    for (int s = 0; s < n_sel; ++s) {
      const double p = scores[size_t(s)] * inv_e;
      const float* ct = c_kv_lxR + size_t(selected_indices[size_t(s)]) * size_t(kv_lora_rank);
      for (int r = 0; r < kv_lora_rank; ++r) o_lat[size_t(r)] += p * double(ct[r]);
    }

    // Absorb W_uv after latent reduction: out[dv] = sum_r o_lat[r] * wuv[dv, r].
    float* oh = out_hxv + size_t(h) * size_t(v_dim);
    for (int dv = 0; dv < v_dim; ++dv) {
      const float* row = wuv + size_t(dv) * size_t(kv_lora_rank);
      double acc = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) acc += o_lat[size_t(r)] * double(row[r]);
      oh[dv] = float(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. DSA Pooled Lightning Indexer (interleaved RoPE, kpool=4 compression, always_select_tail)
// ---------------------------------------------------------------------------

// Interleaved RoPE (indexer_rope_interleave=true): rotates adjacent even/odd pairs (2i, 2i+1).
inline void ApplyInterleavedRope(float* x, int dim, int pos, float theta) {
  if ((dim % 2) != 0) throw std::invalid_argument("glm5next: RoPE dim must be even");
  for (int i = 0; i < dim; i += 2) {
    const double freq = 1.0 / std::pow(double(theta), double(i) / double(dim));
    const double angle = double(pos) * freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double x0 = double(x[i]);
    const double x1 = double(x[i + 1]);
    x[i] = float(x0 * c - x1 * s);
    x[i + 1] = float(x0 * s + x1 * c);
  }
}

// Compresses a group of `count` (1..kpool) indexer key vectors k_block[count, dim] matching
// Glm5NextTextIndexer (modeling_glm5_next.py:388-389):
//   weights[:, d] = softmax(gate_scores[:, d] + ape[:, d], dim=p)
//   out[d]        = sum_p weights[p, d] * k_block[p, d]
inline void DsaIndexerCompressBlock(const float* k_block_cxd, const float* gate_scores_cxd, const float* ape_pxd,
                                    int count, int dim, float* out_d) {
  if (count <= 0 || dim <= 0) throw std::invalid_argument("glm5next: DsaIndexerCompressBlock invalid dims");
  for (int d = 0; d < dim; ++d) {
    double max_l = -std::numeric_limits<double>::infinity();
    for (int p = 0; p < count; ++p) {
      const double gv = gate_scores_cxd ? double(gate_scores_cxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
      const double av = ape_pxd ? double(ape_pxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
      const double lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const double gv = gate_scores_cxd ? double(gate_scores_cxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
      const double av = ape_pxd ? double(ape_pxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
      const double e = std::exp((gv + av) - max_l);
      if (std::isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && std::isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const double kv = double(k_block_cxd[size_t(p) * size_t(dim) + size_t(d)]);
        const double gv = gate_scores_cxd ? double(gate_scores_cxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
        const double av = ape_pxd ? double(ape_pxd[size_t(p) * size_t(dim) + size_t(d)]) : 0.0;
        const double prob = std::exp((gv + av) - max_l) * inv_sum;
        if (std::isfinite(prob)) acc += prob * kv;
      }
    }
    out_d[d] = float(acc);
  }
}

// Scores compressed kpool blocks and selects causal token indices in [0..query_pos].
// When always_select_tail is true, the tail block containing query_pos is unconditionally included.
inline std::vector<int> DsaIndexerSelectTopK(const float* q_idx_hxd, const float* weights_proj_h,
                                             const float* k_pool_bxd, int n_heads, int dim, int query_pos,
                                             int kpool, int index_topk, bool always_select_tail) {
  const int seq_len = query_pos + 1;
  if (seq_len <= 0 || kpool <= 0 || index_topk <= 0) {
    throw std::invalid_argument("glm5next: invalid DSA indexer parameters");
  }
  if (seq_len <= index_topk) {
    std::vector<int> all(static_cast<size_t>(seq_len));
    std::iota(all.begin(), all.end(), 0);
    return all;
  }

  const int n_blocks = (seq_len + kpool - 1) / kpool;
  const int tail_block = n_blocks - 1;
  const int k_blocks = std::min(n_blocks, (index_topk + kpool - 1) / kpool);

  struct BlockScore {
    int block;
    double score;
  };
  std::vector<BlockScore> scored;
  scored.reserve(size_t(n_blocks));
  const double inv_sqrt_d = 1.0 / std::sqrt(double(dim));
  const double inv_sqrt_h = 1.0 / std::sqrt(double(n_heads));
  for (int b = 0; b < n_blocks; ++b) {
    const float* kb = k_pool_bxd + size_t(b) * size_t(dim);
    double s = 0.0;
    for (int h = 0; h < n_heads; ++h) {
      const float* qh = q_idx_hxd + size_t(h) * size_t(dim);
      double dot = 0.0;
      for (int d = 0; d < dim; ++d) dot += double(qh[d]) * double(kb[d]);
      const double scaled = dot * inv_sqrt_d;
      if (scaled > 0.0) s += (double(weights_proj_h[h]) * inv_sqrt_h) * scaled;
    }
    scored.push_back({b, s});
  }

  std::vector<int> tokens;
  tokens.reserve(size_t(index_topk));
  auto append_block = [&](int b) {
    const int t0 = b * kpool;
    const int t1 = std::min(seq_len, t0 + kpool);
    for (int t = t0; t < t1 && int(tokens.size()) < index_topk; ++t) {
      tokens.push_back(t);
    }
  };
  if (always_select_tail) {
    // Always preserve the causal tail block first so non-multiple-of-kpool budgets never drop tail tokens.
    append_block(tail_block);
    scored.erase(scored.begin() + tail_block);
  }
  const int remain_blocks = std::max(0, k_blocks - (always_select_tail ? 1 : 0));
  if (remain_blocks > 0 && !scored.empty() && int(tokens.size()) < index_topk) {
    const int take = std::min(remain_blocks, int(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const BlockScore& a, const BlockScore& b) {
                        if (a.score != b.score) return a.score > b.score;
                        return a.block < b.block;
                      });
    for (int i = 0; i < take && int(tokens.size()) < index_topk; ++i) {
      append_block(scored[size_t(i)].block);
    }
  }
  std::sort(tokens.begin(), tokens.end());
  return tokens;
}

// ---------------------------------------------------------------------------
// 7. MoE Routing (sigmoid + noaux_tc + norm_topk_prob + routed_scaling_factor), Dense MLP, and MTP
// ---------------------------------------------------------------------------

struct MoeRouteResult {
  std::vector<int> expert_ids;
  std::vector<float> expert_weights;
};

// DeepSeek-V3 / GLM-5.3-Flash noaux_tc sigmoid router:
//   raw[e]  = sigmoid(logits[e])
//   bias[e] = raw[e] + e_score_correction_bias[e]
//   Select topk_group groups by sum of top-2 bias scores per group, then top_k experts by bias[e],
//   gather UNBIASED raw[id], optionally normalize by sum(raw) + 1e-20, and multiply by routed_scaling_factor.
inline MoeRouteResult RouteMoeSigmoidNoAuxTc(const float* logits, const float* correction_bias, int n_experts,
                                             int top_k, int n_group, int topk_group, bool norm_topk_prob,
                                             float routed_scaling_factor) {
  if (n_experts <= 0 || top_k <= 0 || top_k > n_experts || n_group <= 0 || topk_group <= 0 ||
      topk_group > n_group || (n_experts % n_group) != 0 || top_k > (n_experts / n_group) * topk_group) {
    throw std::invalid_argument("glm5next: invalid MoE router dimensions");
  }
  std::vector<double> raw(static_cast<size_t>(n_experts));
  std::vector<double> biased(static_cast<size_t>(n_experts));
  for (int e = 0; e < n_experts; ++e) {
    raw[size_t(e)] = double(Sigmoid(logits[e]));
    biased[size_t(e)] = raw[size_t(e)] + (correction_bias ? double(correction_bias[e]) : 0.0);
  }

  const int per_group = n_experts / n_group;
  std::vector<int> allowed_groups;
  if (topk_group == n_group) {
    allowed_groups.resize(size_t(n_group));
    std::iota(allowed_groups.begin(), allowed_groups.end(), 0);
  } else {
    struct GScore {
      int g;
      double s;
    };
    std::vector<GScore> gs;
    gs.reserve(size_t(n_group));
    for (int g = 0; g < n_group; ++g) {
      std::vector<double> vals(biased.begin() + g * per_group, biased.begin() + (g + 1) * per_group);
      const int k2 = std::min(2, per_group);
      std::partial_sort(vals.begin(), vals.begin() + k2, vals.end(), std::greater<double>());
      double sum2 = 0.0;
      for (int i = 0; i < k2; ++i) sum2 += vals[size_t(i)];
      gs.push_back({g, sum2});
    }
    std::partial_sort(gs.begin(), gs.begin() + topk_group, gs.end(),
                      [](const GScore& a, const GScore& b) {
                        if (a.s != b.s) return a.s > b.s;
                        return a.g < b.g;
                      });
    for (int i = 0; i < topk_group; ++i) allowed_groups.push_back(gs[size_t(i)].g);
  }

  struct EScore {
    int id;
    double s;
  };
  std::vector<EScore> cand;
  cand.reserve(size_t(allowed_groups.size() * size_t(per_group)));
  for (int g : allowed_groups) {
    for (int j = 0; j < per_group; ++j) {
      const int e = g * per_group + j;
      cand.push_back({e, biased[size_t(e)]});
    }
  }
  std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                    [](const EScore& a, const EScore& b) {
                      if (a.s != b.s) return a.s > b.s;
                      return a.id < b.id;
                    });

  MoeRouteResult res;
  res.expert_ids.resize(size_t(top_k));
  res.expert_weights.resize(size_t(top_k));
  double denom = 0.0;
  for (int k = 0; k < top_k; ++k) {
    const int id = cand[size_t(k)].id;
    res.expert_ids[size_t(k)] = id;
    denom += raw[size_t(id)];
  }
  for (int k = 0; k < top_k; ++k) {
    double w = raw[size_t(res.expert_ids[size_t(k)])];
    if (norm_topk_prob) w /= (denom + 1e-20);
    w *= double(routed_scaling_factor);
    res.expert_weights[size_t(k)] = float(w);
  }
  return res;
}

inline void DenseSwiGluMlp(const float* x_d, const float* w_gate_ixd, const float* w_up_ixd, const float* w_down_dxi,
                           int hidden, int inter, float swiglu_limit, float* out_d) {
  std::vector<float> g(static_cast<size_t>(inter));
  std::vector<float> u(static_cast<size_t>(inter));
  std::vector<float> mid(static_cast<size_t>(inter));
  MatVec(w_gate_ixd, x_d, inter, hidden, g.data());
  MatVec(w_up_ixd, x_d, inter, hidden, u.data());
  for (int i = 0; i < inter; ++i) mid[size_t(i)] = ClampedSwiGlu(g[size_t(i)], u[size_t(i)], swiglu_limit);
  MatVec(w_down_dxi, mid.data(), hidden, inter, out_d);
}

struct SparseMoeWeightsRef {
  const float* router_w = nullptr;         // [n_experts, hidden]
  const float* correction_bias = nullptr;  // [n_experts]
  // Routed experts laid out contiguously: expert e starts at e * inter * hidden.
  const float* experts_gate = nullptr;  // [n_experts, moe_inter, hidden]
  const float* experts_up = nullptr;    // [n_experts, moe_inter, hidden]
  const float* experts_down = nullptr;  // [n_experts, hidden, moe_inter]
  // Ungated shared expert (added directly without a sigmoid gate).
  const float* shared_gate = nullptr;  // [moe_inter, hidden] (optional if n_shared_experts == 0)
  const float* shared_up = nullptr;    // [moe_inter, hidden]
  const float* shared_down = nullptr;  // [hidden, moe_inter]
};

inline MoeRouteResult SparseMoeForward(const float* x_d, const SparseMoeWeightsRef& w, int hidden, int moe_inter,
                                       int n_experts, int top_k, int n_group, int topk_group, bool norm_topk_prob,
                                       float routed_scaling_factor, float swiglu_limit, float* out_d) {
  std::vector<float> router_logits(static_cast<size_t>(n_experts));
  MatVec(w.router_w, x_d, n_experts, hidden, router_logits.data());
  MoeRouteResult route = RouteMoeSigmoidNoAuxTc(router_logits.data(), w.correction_bias, n_experts, top_k, n_group,
                                                topk_group, norm_topk_prob, routed_scaling_factor);

  std::vector<double> acc(static_cast<size_t>(hidden), 0.0);
  std::vector<float> exp_out(static_cast<size_t>(hidden));
  const size_t mat_stride = size_t(moe_inter) * size_t(hidden);
  for (int k = 0; k < top_k; ++k) {
    const int e = route.expert_ids[size_t(k)];
    const double wt = double(route.expert_weights[size_t(k)]);
    DenseSwiGluMlp(x_d, w.experts_gate + size_t(e) * mat_stride, w.experts_up + size_t(e) * mat_stride,
                   w.experts_down + size_t(e) * mat_stride, hidden, moe_inter, swiglu_limit, exp_out.data());
    for (int i = 0; i < hidden; ++i) acc[size_t(i)] += wt * double(exp_out[size_t(i)]);
  }
  if (w.shared_gate && w.shared_up && w.shared_down) {
    DenseSwiGluMlp(x_d, w.shared_gate, w.shared_up, w.shared_down, hidden, moe_inter, swiglu_limit, exp_out.data());
    for (int i = 0; i < hidden; ++i) acc[size_t(i)] += double(exp_out[size_t(i)]);
  }
  for (int i = 0; i < hidden; ++i) out_d[i] = float(acc[size_t(i)]);
  return route;
}

// 1-layer NextN MTP fusion + projection step:
//   h_fused = eh_proj @ concat(RMSNorm(next_tok_embed, enorm_w), RMSNorm(prev_hidden, hnorm_w))
//   h_post  = h_fused + DenseSwiGluMlp(RMSNorm(h_fused, ffn_norm_w))
//   logits  = lm_head @ RMSNorm(h_post, final_norm_w)
struct MtpBlockWeightsRef {
  const float* enorm_w = nullptr;       // [hidden]
  const float* hnorm_w = nullptr;       // [hidden]
  const float* eh_proj = nullptr;       // [hidden, 2 * hidden]
  const float* ffn_norm_w = nullptr;    // [hidden]
  const float* ffn_gate = nullptr;      // [inter, hidden]
  const float* ffn_up = nullptr;        // [inter, hidden]
  const float* ffn_down = nullptr;      // [hidden, inter]
  const float* final_norm_w = nullptr;  // [hidden]
  const float* lm_head = nullptr;       // [vocab, hidden]
};

inline void MtpBlockForward(const float* next_tok_embed_d, const float* prev_hidden_d, const MtpBlockWeightsRef& w,
                            int hidden, int inter, int vocab, float rms_eps, float swiglu_limit,
                            float* out_hidden_d, float* out_logits_v) {
  std::vector<float> cat(size_t(2 * hidden));
  RmsNorm(next_tok_embed_d, w.enorm_w, hidden, rms_eps, cat.data());
  RmsNorm(prev_hidden_d, w.hnorm_w, hidden, rms_eps, cat.data() + hidden);

  std::vector<float> fused(static_cast<size_t>(hidden));
  MatVec(w.eh_proj, cat.data(), hidden, 2 * hidden, fused.data());

  std::vector<float> normed(static_cast<size_t>(hidden));
  RmsNorm(fused.data(), w.ffn_norm_w, hidden, rms_eps, normed.data());
  std::vector<float> mlp_out(static_cast<size_t>(hidden));
  DenseSwiGluMlp(normed.data(), w.ffn_gate, w.ffn_up, w.ffn_down, hidden, inter, swiglu_limit, mlp_out.data());
  for (int i = 0; i < hidden; ++i) out_hidden_d[i] = fused[size_t(i)] + mlp_out[size_t(i)];

  if (out_logits_v && w.lm_head) {
    RmsNorm(out_hidden_d, w.final_norm_w, hidden, rms_eps, normed.data());
    MatVec(w.lm_head, normed.data(), vocab, hidden, out_logits_v);
  }
}

}  // namespace crucible::glm5next
