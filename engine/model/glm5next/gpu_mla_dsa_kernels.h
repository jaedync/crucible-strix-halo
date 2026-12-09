// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash NoPE MLA + FP8 E4M3FN latent KV + DSA pooled Lightning Indexer.
// Engineered for SCRATCH=0: all latent accumulators and reductions live in LDS.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kMlaMaxLoraRank = 512;
inline constexpr int kMlaMaxHeadDim = 256;
inline constexpr int kDsaMaxKpool = 16;
inline constexpr int kDsaMaxSelectedBlocks = 512;  // 512 * kpool=4 => index_topk up to 2048

__device__ __forceinline__ double MlaWarpReduceSumD(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float MlaWarpReduceMaxF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float o = __shfl_xor(v, offset, 32);
    if (o > v) v = o;
  }
  return v;
}

// Exact IEEE-style FP8 E4M3FN decode matching cpu_ref.h::E4m3FnToF32.
__device__ __forceinline__ float DevE4m3FnToF32(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0x0Fu;
  const int mant = b & 0x07u;
  if (exp == 0) return sign * ldexpf(static_cast<float>(mant), -9);
  if (exp == 15 && mant == 7) return nanf("");
  return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

// Exact IEEE-style FP8 E4M3FN RNE encode matching cpu_ref.h::F32ToE4m3Fn.
__device__ __forceinline__ uint8_t DevF32ToE4m3Fn(float x) {
  if (isnan(x)) return 0x7Fu;
  const uint8_t sign = (signbit(x) ? 0x80u : 0x00u);
  float ax = fabsf(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax == 0.0f) return sign;
  const float min_normal = ldexpf(1.0f, -6);
  if (ax < min_normal) {
    const float scaled = ax * 512.0f;
    int q = static_cast<int>(nearbyintf(scaled));
    if (q < 0) q = 0;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  int exp = 0;
  float m = frexpf(ax, &exp);
  m *= 2.0f;
  exp -= 1;
  const float frac = (m - 1.0f) * 8.0f;
  int qm = static_cast<int>(nearbyintf(frac));
  if (qm >= 8) {
    qm = 0;
    ++exp;
    if (exp > 8) return static_cast<uint8_t>(sign | 0x7Eu);
  }
  const int biased = exp + 7;
  if (biased >= 15 && qm >= 7) return static_cast<uint8_t>(sign | 0x7Eu);
  if (biased <= 0) return static_cast<uint8_t>(sign | 0x08u);
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased) << 3) | static_cast<uint8_t>(qm));
}

// Quantizes [T, rank] FP32 latent KV vectors to FP8 E4M3FN codes + per-token FP32 scale.
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextFp8LatentQuantKernel(
    const float* __restrict__ c_kv_txr, int T, int rank,
    uint8_t* __restrict__ out_codes_txr, float* __restrict__ out_scales_t) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || rank <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = c_kv_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);

  __shared__ float s_max[8];
  float amax = 0.0f;
  for (int i = tid; i < rank; i += 256) {
    const float a = fabsf(row[i]);
    if (a > amax) amax = a;
  }
  amax = MlaWarpReduceMaxF(amax);
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_max[w] > m) m = s_max[w];
    }
    const float sc = fmaxf(m / 448.0f, 1e-12f);
    s_max[0] = sc;
    out_scales_t[t] = sc;
  }
  __syncthreads();
  const float inv = 1.0f / s_max[0];
  uint8_t* dst = out_codes_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);
  for (int i = tid; i < rank; i += 256) {
    dst[i] = DevF32ToE4m3Fn(row[i] * inv);
  }
}

// Dequantizes [T, rank] FP8 E4M3FN latent KV cache back to FP32.
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextFp8LatentDequantKernel(
    const uint8_t* __restrict__ codes_txr, const float* __restrict__ scales_t,
    int T, int rank, float* __restrict__ out_c_kv_txr) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || rank <= 0) return;
  const float sc = scales_t[t];
  const uint8_t* src = codes_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);
  float* dst = out_c_kv_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);
  for (int i = static_cast<int>(threadIdx.x); i < rank; i += 256) {
    dst[i] = DevE4m3FnToF32(src[i]) * sc;
  }
}

// Absorbed NoPE MLA decode kernel (SCRATCH=0):
//   q_abs[r] = sum_d q[h, d] * W_uk[h, d, r]
//   o_lat[r] = sum_{s in sel} softmax_s(dot(q_abs, c_kv[sel[s]]) / sqrt(qk_dim)) * c_kv[sel[s], r]
//   out[h, dv] = sum_r o_lat[r] * W_uv[h, dv, r]
// Supports either FP32 latent cache (c_kv_f32 != nullptr) or native FP8 E4M3FN latent cache (c_kv_fp8 != nullptr).
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeKernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const uint8_t* __restrict__ c_kv_fp8, const float* __restrict__ c_kv_scales,
    const float* __restrict__ w_uk_hxDxR, const float* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel_scalar,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv, const int* __restrict__ d_n_sel = nullptr) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = d_n_sel ? *d_n_sel : n_sel_scalar;
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || v_dim <= 0 || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const double scale = 1.0 / sqrt(static_cast<double>(qk_dim));

  __shared__ float s_qabs[kMlaMaxLoraRank];
  __shared__ float s_olat[kMlaMaxLoraRank];
  __shared__ double s_red[8];
  __shared__ double s_m_prev;
  __shared__ double s_l_prev;
  __shared__ double s_alpha;
  __shared__ double s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const float* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const float* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  // 1. Absorb W_uk into query: q_abs[r] = sum_d qh[d] * wuk[d, r].
  for (int r = tid; r < kv_lora_rank; r += 256) {
    double acc = 0.0;
    for (int d = 0; d < qk_dim; ++d) {
      acc += static_cast<double>(qh[d]) * static_cast<double>(wuk[static_cast<size_t>(d) * kv_lora_rank + r]);
    }
    s_qabs[r] = static_cast<float>(acc);
    s_olat[r] = 0.0f;
  }
  if (tid == 0) {
    s_m_prev = -1e300;
    s_l_prev = 0.0;
  }
  __syncthreads();

  // 2. Online numerically stable softmax over selected latent KV indices.
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const float sc = c_kv_f32 ? 1.0f : c_kv_scales[tok];

    double dot = 0.0;
    for (int r = tid; r < kv_lora_rank; r += 256) {
      const float cv = c_kv_f32 ? c_kv_f32[base + r] : (DevE4m3FnToF32(c_kv_fp8[base + r]) * sc);
      dot += static_cast<double>(s_qabs[r]) * static_cast<double>(cv);
    }
    dot = MlaWarpReduceSumD(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      double sum = 0.0;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const double score = sum * scale;
      const double m_new = (score > s_m_prev) ? score : s_m_prev;
      const double alpha = (s_l_prev > 0.0) ? exp(s_m_prev - m_new) : 0.0;
      const double p = exp(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = s_l_prev * alpha + p;
    }
    __syncthreads();

    const double alpha = s_alpha;
    const double p = s_prob;
    for (int r = tid; r < kv_lora_rank; r += 256) {
      const float cv = c_kv_f32 ? c_kv_f32[base + r] : (DevE4m3FnToF32(c_kv_fp8[base + r]) * sc);
      s_olat[r] = static_cast<float>(static_cast<double>(s_olat[r]) * alpha + p * static_cast<double>(cv));
    }
    __syncthreads();
  }

  const double inv_l = 1.0 / s_l_prev;
  for (int r = tid; r < kv_lora_rank; r += 256) {
    s_olat[r] = static_cast<float>(static_cast<double>(s_olat[r]) * inv_l);
  }
  __syncthreads();

  // 3. Project absorbed latent output through W_uv: out[h, dv] = sum_r o_lat[r] * wuv[dv, r].
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  for (int dv = tid; dv < v_dim; dv += 256) {
    const float* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
    double acc = 0.0;
    for (int r = 0; r < kv_lora_rank; ++r) {
      acc += static_cast<double>(s_olat[r]) * static_cast<double>(row[r]);
    }
    oh[dv] = static_cast<float>(acc);
  }
}

// Decompressed NoPE MLA attention kernel for prefill / absorbed parity verification (SCRATCH=0).
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaDecompressedKernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const float* __restrict__ w_uk_hxDxR, const float* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || v_dim <= 0 || kv_lora_rank <= 0 ||
      qk_dim > kMlaMaxHeadDim || v_dim > kMlaMaxHeadDim) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const double scale = 1.0 / sqrt(static_cast<double>(qk_dim));

  __shared__ float s_acc[kMlaMaxHeadDim];
  __shared__ double s_red[8];
  __shared__ double s_m_prev;
  __shared__ double s_l_prev;
  __shared__ double s_alpha;
  __shared__ double s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const float* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const float* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  for (int dv = tid; dv < v_dim; dv += 256) s_acc[dv] = 0.0f;
  if (tid == 0) {
    s_m_prev = -1e300;
    s_l_prev = 0.0;
  }
  __syncthreads();

  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const float* ct = c_kv_f32 + static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);

    double dot = 0.0;
    for (int d = tid; d < qk_dim; d += 256) {
      const float* row = wuk + static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      double kd = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) kd += static_cast<double>(row[r]) * static_cast<double>(ct[r]);
      dot += static_cast<double>(qh[d]) * kd;
    }
    dot = MlaWarpReduceSumD(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      double sum = 0.0;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const double score = sum * scale;
      const double m_new = (score > s_m_prev) ? score : s_m_prev;
      const double alpha = (s_l_prev > 0.0) ? exp(s_m_prev - m_new) : 0.0;
      const double p = exp(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = s_l_prev * alpha + p;
    }
    __syncthreads();

    const double alpha = s_alpha;
    const double p = s_prob;
    for (int dv = tid; dv < v_dim; dv += 256) {
      const float* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
      double vd = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) vd += static_cast<double>(row[r]) * static_cast<double>(ct[r]);
      s_acc[dv] = static_cast<float>(static_cast<double>(s_acc[dv]) * alpha + p * vd);
    }
    __syncthreads();
  }

  const double inv_l = 1.0 / s_l_prev;
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  for (int dv = tid; dv < v_dim; dv += 256) {
    oh[dv] = static_cast<float>(static_cast<double>(s_acc[dv]) * inv_l);
  }
}

// DSA interleaved RoPE (indexer_rope_interleave=true): rotates adjacent (2i, 2i+1) pairs for [B, dim].
// Grid: B blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaInterleavedRopeKernel(
    float* __restrict__ x_bxd, const int* __restrict__ positions_b,
    int B, int dim, float theta) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || (dim & 1) != 0) return;
  const int pos = positions_b[b];
  float* x = x_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);
  const int half = dim >> 1;
  for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += 128) {
    const int i = pair << 1;
    const double freq = 1.0 / pow(static_cast<double>(theta), static_cast<double>(i) / static_cast<double>(dim));
    const double angle = static_cast<double>(pos) * freq;
    const double c = cos(angle);
    const double s = sin(angle);
    const double x0 = static_cast<double>(x[i]);
    const double x1 = static_cast<double>(x[i + 1]);
    x[i] = static_cast<float>(x0 * c - x1 * s);
    x[i + 1] = static_cast<float>(x0 * s + x1 * c);
  }
}

// DSA kpool=4 block compression matching real sc_2.60bpw index_kpool_compress_gate [dim, hidden]
// (pre-projected to gate_scores[seq_len, dim] = hidden @ gate^T) and ape[kpool, dim]:
//   logits[p, d] = (k[t0+p, d] * gate_scores[t0+p, d] + ape[p, d]) * (dim ** -0.5)
//   probs[:, d]  = nan_to_num(softmax_over_p(logits[:, d]))
//   out_pool[b, d] = sum_p probs[p, d] * k[t0+p, d]
// Grid: n_blocks blocks, Block: 128 threads (zero register arrays, SCRATCH=0).
__global__ void __launch_bounds__(128) Glm5NextDsaCompressBlocksKernel(
    const float* __restrict__ k_lxd, const float* __restrict__ gate_scores_lxd,
    const float* __restrict__ ape_pxd, int seq_len, int kpool, int dim,
    float* __restrict__ out_pool_bxd) {
  if (seq_len <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int b = static_cast<int>(blockIdx.x);
  const int n_blocks = (seq_len + kpool - 1) / kpool;
  if (b >= n_blocks) return;

  const int t0 = b * kpool;
  const int count = ((t0 + kpool) <= seq_len) ? kpool : (seq_len - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(dim));
  float* dst = out_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);

  for (int d = tid; d < dim; d += 128) {
    double max_l = -1e300;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double kv = static_cast<double>(k_lxd[idx]);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 1.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double lg = (kv * gv + av) * inv_sqrt_d;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double kv = static_cast<double>(k_lxd[idx]);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 1.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double e = exp(((kv * gv + av) * inv_sqrt_d) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const double kv = static_cast<double>(k_lxd[idx]);
        const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 1.0;
        const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
        const double prob = exp(((kv * gv + av) * inv_sqrt_d) - max_l) * inv_sum;
        if (isfinite(prob)) acc += prob * kv;
      }
    }
    dst[d] = static_cast<float>(acc);
  }
}

// DSA Lightning Indexer block scoring:
//   score[b] = sum_h weights_proj[h] * ReLU(dot(q_idx[h], k_pool[b])).
// Grid: n_blocks blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksKernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const float* __restrict__ k_pool_bxd, int n_blocks, int n_heads, int dim,
    float* __restrict__ out_scores_b) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_blocks) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* kb = k_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);

  __shared__ double s_red[8];
  double total_s = 0.0;
  for (int h = 0; h < n_heads; ++h) {
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
    double dot = 0.0;
    for (int d = tid; d < dim; d += 256) {
      dot += static_cast<double>(qh[d]) * static_cast<double>(kb[d]);
    }
    dot = MlaWarpReduceSumD(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();
    if (tid == 0) {
      double hdot = 0.0;
      for (int w = 0; w < 8; ++w) hdot += s_red[w];
      if (hdot > 0.0) total_s += static_cast<double>(weights_proj_h[h]) * hdot;
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_scores_b[b] = static_cast<float>(total_s);
  }
}

__device__ __forceinline__ float DsaBf16ToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t DsaF32ToBf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

// Incremental single-block DSA kpool compression into BF16 (or optional FP32 override row for causal partial blocks).
// Compresses count (1..kpool) rows from k_cxd + gate_cxd -> out_bf16_d and/or out_f32_d.
// Grid: 1 block, Block: 128 threads (SCRATCH=0).
__global__ void __launch_bounds__(128) Glm5NextDsaCompressOneBlockBf16Kernel(
    const float* __restrict__ k_cxd, const float* __restrict__ gate_cxd,
    const float* __restrict__ ape_pxd, int count, int kpool, int dim,
    uint16_t* __restrict__ out_bf16_d, float* __restrict__ out_f32_d) {
  if (count <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool || count > kpool) return;
  const int tid = static_cast<int>(threadIdx.x);
  const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(dim));

  for (int d = tid; d < dim; d += 128) {
    double max_l = -1e300;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double kv = static_cast<double>(k_cxd[idx]);
      const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 1.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
      const double lg = (kv * gv + av) * inv_sqrt_d;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double kv = static_cast<double>(k_cxd[idx]);
      const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 1.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
      const double e = exp(((kv * gv + av) * inv_sqrt_d) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const double kv = static_cast<double>(k_cxd[idx]);
        const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 1.0;
        const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
        const double prob = exp(((kv * gv + av) * inv_sqrt_d) - max_l) * inv_sum;
        if (isfinite(prob)) acc += prob * kv;
      }
    }
    const float val = static_cast<float>(acc);
    if (out_bf16_d) out_bf16_d[d] = DsaF32ToBf16(val);
    if (out_f32_d) out_f32_d[d] = val;
  }
}

// BF16 DSA Lightning Indexer block scoring with optional causal partial-tail override row (SCRATCH=0).
// Grid: n_blocks blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBf16Kernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const uint16_t* __restrict__ k_pool_bf16_bxd, const float* __restrict__ tail_override_f32_d,
    int tail_block_idx, int n_blocks, int n_heads, int dim, float* __restrict__ out_scores_b) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_blocks) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const bool use_override = (tail_override_f32_d != nullptr && b == tail_block_idx);
  const uint16_t* kb = k_pool_bf16_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);

  __shared__ double s_red[8];
  double total_s = 0.0;
  for (int h = 0; h < n_heads; ++h) {
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
    double dot = 0.0;
    for (int d = tid; d < dim; d += 256) {
      const float kv = use_override ? tail_override_f32_d[d] : DsaBf16ToF32(kb[d]);
      dot += static_cast<double>(qh[d]) * static_cast<double>(kv);
    }
    dot = MlaWarpReduceSumD(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();
    if (tid == 0) {
      double hdot = 0.0;
      for (int w = 0; w < 8; ++w) hdot += s_red[w];
      if (hdot > 0.0) total_s += static_cast<double>(weights_proj_h[h]) * hdot;
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_scores_b[b] = static_cast<float>(total_s);
  }
}

// Device-side causal DSA top-K block selection (eliminates 11 D2H+H2D syncs/token; bit-exact with DsaIndexerSelectTopK).
// Writes sorted token indices into out_sel_indices[0..*out_n_sel-1].
// Grid: 1 block, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaTopKSelectKernel(
    const float* __restrict__ block_scores_b, int seq_len, int kpool, int index_topk,
    int always_select_tail, uint8_t* __restrict__ block_used_b,
    int* __restrict__ out_sel_indices, int* __restrict__ out_n_sel) {
  const int tid = static_cast<int>(threadIdx.x);
  if (seq_len <= 0 || kpool <= 0 || index_topk <= 0) {
    if (tid == 0 && out_n_sel) *out_n_sel = 0;
    return;
  }
  if (seq_len <= index_topk) {
    for (int i = tid; i < seq_len; i += 256) out_sel_indices[i] = i;
    if (tid == 0 && out_n_sel) *out_n_sel = seq_len;
    return;
  }

  const int n_blocks = (seq_len + kpool - 1) / kpool;
  int k_blocks = (index_topk + kpool - 1) / kpool;
  if (k_blocks > n_blocks) k_blocks = n_blocks;
  if (k_blocks > kDsaMaxSelectedBlocks) k_blocks = kDsaMaxSelectedBlocks;

  for (int b = tid; b < n_blocks; b += 256) block_used_b[b] = 0u;
  __syncthreads();

  __shared__ int s_chosen[kDsaMaxSelectedBlocks];
  __shared__ int s_sorted[kDsaMaxSelectedBlocks];
  __shared__ float s_wmax[8];
  __shared__ int s_widx[8];

  int chosen = 0;
  if (always_select_tail) {
    const int tail = n_blocks - 1;
    if (tid == 0) {
      s_chosen[0] = tail;
      block_used_b[tail] = 1u;
    }
    chosen = 1;
    __syncthreads();
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int step = chosen; step < k_blocks; ++step) {
    float best_s = -3.402823466e+38f;
    int best_b = -1;
    for (int b = tid; b < n_blocks; b += 256) {
      if (block_used_b[b] != 0u) continue;
      const float sc = block_scores_b[b];
      if (best_b < 0 || sc > best_s || (sc == best_s && b < best_b)) {
        best_s = sc;
        best_b = b;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float os = __shfl_xor(best_s, off, 32);
      const int ob = __shfl_xor(best_b, off, 32);
      if (ob >= 0 && (best_b < 0 || os > best_s || (os == best_s && ob < best_b))) {
        best_s = os;
        best_b = ob;
      }
    }
    if (lane == 0) {
      s_wmax[warp] = best_s;
      s_widx[warp] = best_b;
    }
    __syncthreads();
    if (tid == 0) {
      float gs = -3.402823466e+38f;
      int gb = -1;
      for (int w = 0; w < 8; ++w) {
        const int wb = s_widx[w];
        const float ws_v = s_wmax[w];
        if (wb >= 0 && (gb < 0 || ws_v > gs || (ws_v == gs && wb < gb))) {
          gs = ws_v;
          gb = wb;
        }
      }
      s_chosen[step] = gb;
      if (gb >= 0) block_used_b[gb] = 1u;
    }
    __syncthreads();
  }

  for (int i = tid; i < k_blocks; i += 256) {
    const int bi = s_chosen[i];
    int rank = 0;
    for (int j = 0; j < k_blocks; ++j) {
      const int bj = s_chosen[j];
      if (bj < bi || (bj == bi && j < i)) ++rank;
    }
    s_sorted[rank] = bi;
  }
  __syncthreads();

  if (tid == 0) {
    int n_out = 0;
    for (int i = 0; i < k_blocks && n_out < index_topk; ++i) {
      const int b = s_sorted[i];
      if (b < 0) continue;
      const int t0 = b * kpool;
      const int t1 = (t0 + kpool <= seq_len) ? (t0 + kpool) : seq_len;
      for (int idx = t0; idx < t1 && n_out < index_topk; ++idx) {
        out_sel_indices[n_out++] = idx;
      }
    }
    if (out_n_sel) *out_n_sel = n_out;
  }
}

}  // namespace crucible::glm5next
