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
  float* dst = out_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);

  // Exact Glm5NextTextIndexer (modeling_glm5_next.py:388-389): weights = softmax(gates + ape, dim=kpool).
  for (int d = tid; d < dim; d += 128) {
    double max_l = -1e300;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double e = exp((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const double kv = static_cast<double>(k_lxd[idx]);
        const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
        const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
        const double prob = exp((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc += prob * kv;
      }
    }
    dst[d] = static_cast<float>(acc);
  }
}

// DSA Lightning Indexer block scoring matching modeling_glm5_next.py:397-402:
//   score[b] = sum_h (weights_proj[h] * n_heads^-0.5) * ReLU(dot(q_idx[h], k_pool[b]) * dim^-0.5).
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
  const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(dim));
  const double inv_sqrt_h = 1.0 / sqrt(static_cast<double>(n_heads));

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
      const double scaled = hdot * inv_sqrt_d;
      if (scaled > 0.0) total_s += (static_cast<double>(weights_proj_h[h]) * inv_sqrt_h) * scaled;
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

  for (int d = tid; d < dim; d += 128) {
    double max_l = -1e300;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
      const double lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
      const double e = exp((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const double kv = static_cast<double>(k_cxd[idx]);
        const double gv = gate_cxd ? static_cast<double>(gate_cxd[idx]) : 0.0;
        const double av = ape_pxd ? static_cast<double>(ape_pxd[idx]) : 0.0;
        const double prob = exp((gv + av) - max_l) * inv_sum;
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
  const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(dim));
  const double inv_sqrt_h = 1.0 / sqrt(static_cast<double>(n_heads));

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
      const double scaled = hdot * inv_sqrt_d;
      if (scaled > 0.0) total_s += (static_cast<double>(weights_proj_h[h]) * inv_sqrt_h) * scaled;
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_scores_b[b] = static_cast<float>(total_s);
  }
}

// Order-preserving IEEE-754 float -> uint32_t radix key (handles -0.0 == +0.0 and maps NaN lowest).
__device__ __forceinline__ uint32_t DsaFloatToOrderKey(float f) {
  if (isnan(f)) return 0u;
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;  // canonicalize -0.0f to +0.0f
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Persistent device scratch for O(N) multi-CU 4-pass radix DSA top-K selection: 3,088 B (4 KiB reserved).
// Callers must zero-initialize scratch->hist[256] once before the first call; Glm5NextDsaRadixStepKernel
// clears hist[256] after every pass so subsequent calls need no host memset.
struct Glm5NextDsaRadixScratch {
  uint32_t hist[256];
  uint32_t prefix_key;
  int rem_k;
  int gt_count;
  int eq_needed;
  int cand_blocks[kDsaMaxSelectedBlocks];
};

// Multi-CU pass A: accumulates 8-bit radix histogram at bit shift `shift` over non-excluded blocks matching prefix.
// Grid: min(64, ceil(n_blocks / 256)) blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixHistKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int exclude_block, int shift, uint32_t prefix_mask,
    Glm5NextDsaRadixScratch* __restrict__ scratch) {
  __shared__ uint32_t s_hist[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_hist[tid] = 0u;
  __syncthreads();

  const uint32_t prefix = (prefix_mask == 0u) ? 0u : scratch->prefix_key;
  const int stride = static_cast<int>(gridDim.x) * 256;
  for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < n_blocks; b += stride) {
    if (b == exclude_block) continue;
    const uint32_t key = DsaFloatToOrderKey(block_scores_b[b]);
    if ((key & prefix_mask) == prefix) {
      atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  const uint32_t cnt = s_hist[tid];
  if (cnt > 0u) atomicAdd(&scratch->hist[tid], cnt);
}

// Single-block pass B: walks 256-bin histogram descending to narrow prefix_key and rem_k, then clears hist.
// Grid: 1 block, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixStepKernel(
    int shift, int init_rem_k, Glm5NextDsaRadixScratch* __restrict__ scratch) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    if (shift == 24) {
      scratch->prefix_key = 0u;
      scratch->rem_k = init_rem_k;
      scratch->gt_count = 0;
      scratch->eq_needed = 0;
    }
    int rem = scratch->rem_k;
    uint32_t chosen_bin = 0u;
    for (int bin = 255; bin >= 0; --bin) {
      const int c = static_cast<int>(scratch->hist[bin]);
      if (rem <= c) {
        chosen_bin = static_cast<uint32_t>(bin);
        break;
      }
      rem -= c;
    }
    scratch->prefix_key |= (chosen_bin << shift);
    scratch->rem_k = rem;
    if (shift == 0) scratch->eq_needed = rem;
  }
  __syncthreads();
  scratch->hist[tid] = 0u;
}

// Multi-CU pass C: gathers all blocks with key > threshold_key into scratch->cand_blocks (guaranteed <= rem_blocks).
// Grid: min(64, ceil(n_blocks / 256)) blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixGatherGtKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int exclude_block, int max_cand,
    Glm5NextDsaRadixScratch* __restrict__ scratch) {
  const uint32_t thresh = scratch->prefix_key;
  const int stride = static_cast<int>(gridDim.x) * 256;
  for (int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); b < n_blocks; b += stride) {
    if (b == exclude_block) continue;
    if (DsaFloatToOrderKey(block_scores_b[b]) > thresh) {
      const int pos = atomicAdd(&scratch->gt_count, 1);
      if (pos < max_cand) scratch->cand_blocks[pos] = b;
    }
  }
}

// Single-block pass D: handles seq_len <= index_topk fast path OR finishes equal-threshold smallest-ID tie-break,
// reserves causal tail tokens first (exact even when index_topk % kpool != 0), sorts blocks ascending, and expands
// token indices into out_sel_indices[0..*out_n_sel-1].
// Grid: 1 block, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixFinalizeKernel(
    const float* __restrict__ block_scores_b, int seq_len, int kpool, int index_topk, int always_select_tail,
    Glm5NextDsaRadixScratch* __restrict__ scratch, int* __restrict__ out_sel_indices, int* __restrict__ out_n_sel) {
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

  const int tail_block = n_blocks - 1;
  const int exclude_block = always_select_tail ? tail_block : -1;
  const int rem_blocks = k_blocks - (always_select_tail ? 1 : 0);

  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_keys[kDsaMaxSelectedBlocks];
  __shared__ int s_ord_b[kDsaMaxSelectedBlocks];
  __shared__ int s_ord_c[kDsaMaxSelectedBlocks];
  __shared__ int s_sorted_b[kDsaMaxSelectedBlocks];
  __shared__ int s_sorted_c[kDsaMaxSelectedBlocks];
  __shared__ int s_eq_hits[256];
  __shared__ int s_total_non_tail;

  const int gt_n = (scratch->gt_count < rem_blocks) ? scratch->gt_count : rem_blocks;
  for (int i = tid; i < gt_n; i += 256) s_blocks[i] = scratch->cand_blocks[i];
  if (tid == 0) s_total_non_tail = gt_n;
  __syncthreads();

  // Pick exact smallest-index equal-threshold blocks (all 256 threads observe synchronized s_total_non_tail < rem_blocks).
  const uint32_t thresh = scratch->prefix_key;
  for (int base = 0; base < n_blocks && s_total_non_tail < rem_blocks; base += 256) {
    const int b = base + tid;
    int hit = 0;
    if (b < n_blocks && b != exclude_block && DsaFloatToOrderKey(block_scores_b[b]) == thresh) hit = 1;
    s_eq_hits[tid] = hit;
    __syncthreads();
    if (tid == 0) {
      for (int i = 0; i < 256 && s_total_non_tail < rem_blocks; ++i) {
        if (s_eq_hits[i]) {
          const int cur = s_total_non_tail;
          s_blocks[cur] = base + i;
          s_total_non_tail = cur + 1;
        }
      }
    }
    __syncthreads();
  }

  // Exact per-block emitted token count in (score desc, block_id asc) order (100% bit-exact with DsaIndexerSelectTopK
  // for every seq_len, kpool, index_topk, partial tail block, and always_select_tail setting!).
  const int non_tail_n = s_total_non_tail;
  for (int i = tid; i < non_tail_n; i += 256) {
    s_keys[i] = DsaFloatToOrderKey(block_scores_b[s_blocks[i]]);
  }
  __syncthreads();

  for (int i = tid; i < non_tail_n; i += 256) {
    const uint32_t ki = s_keys[i];
    const int bi = s_blocks[i];
    int rank = 0;
    for (int j = 0; j < non_tail_n; ++j) {
      const uint32_t kj = s_keys[j];
      const int bj = s_blocks[j];
      if (kj > ki || (kj == ki && bj < bi)) ++rank;
    }
    s_ord_b[rank] = bi;
  }
  __syncthreads();

  const int total_sel = non_tail_n + (always_select_tail ? 1 : 0);
  if (tid == 0) {
    int budget = index_topk;
    if (always_select_tail) {
      const int tail_avail = seq_len - tail_block * kpool;
      const int tail_take = (tail_avail < budget) ? tail_avail : budget;
      s_ord_b[non_tail_n] = tail_block;
      s_ord_c[non_tail_n] = tail_take;
      budget -= tail_take;
    }
    for (int i = 0; i < non_tail_n; ++i) {
      const int b = s_ord_b[i];
      const int avail = ((b * kpool + kpool) <= seq_len) ? kpool : (seq_len - b * kpool);
      const int take = (avail < budget) ? avail : budget;
      s_ord_c[i] = take;
      budget -= take;
    }
  }
  __syncthreads();

  // Parallel rank sort of chosen blocks by ascending block_id.
  for (int i = tid; i < total_sel; i += 256) {
    const int bi = s_ord_b[i];
    int rank = 0;
    for (int j = 0; j < total_sel; ++j) {
      const int bj = s_ord_b[j];
      if (bj < bi || (bj == bi && j < i)) ++rank;
    }
    s_sorted_b[rank] = bi;
    s_sorted_c[rank] = s_ord_c[i];
  }
  __syncthreads();

  if (tid == 0) {
    int n_out = 0;
    for (int i = 0; i < total_sel && n_out < index_topk; ++i) {
      const int t0 = s_sorted_b[i] * kpool;
      const int cnt = s_sorted_c[i];
      for (int p = 0; p < cnt && n_out < index_topk; ++p) {
        out_sel_indices[n_out++] = t0 + p;
      }
    }
    if (out_n_sel) *out_n_sel = n_out;
  }
}

// Host helper launching the O(N) multi-CU radix DSA top-K pipeline (zero host syncs!).
inline void LaunchGlm5NextDsaTopKSelectImpl(const float* block_scores_b, int seq_len, int kpool, int index_topk,
                                            bool always_select_tail, Glm5NextDsaRadixScratch* scratch,
                                            int* out_sel_indices, int* out_n_sel, hipStream_t stream) {
  if (seq_len <= 0 || kpool <= 0 || index_topk <= 0) return;
  if (seq_len <= index_topk) {
    hipLaunchKernelGGL(Glm5NextDsaRadixFinalizeKernel, dim3(1), dim3(256), 0, stream, block_scores_b, seq_len, kpool,
                       index_topk, always_select_tail ? 1 : 0, scratch, out_sel_indices, out_n_sel);
    return;
  }
  const int n_blocks = (seq_len + kpool - 1) / kpool;
  int k_blocks = std::min(n_blocks, (index_topk + kpool - 1) / kpool);
  k_blocks = std::min(k_blocks, kDsaMaxSelectedBlocks);
  const int exclude = always_select_tail ? (n_blocks - 1) : -1;
  const int rem_blocks = k_blocks - (always_select_tail ? 1 : 0);
  const unsigned grid = static_cast<unsigned>(std::min(64, (n_blocks + 255) / 256));

  if (rem_blocks > 0) {
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      hipLaunchKernelGGL(Glm5NextDsaRadixHistKernel, dim3(grid), dim3(256), 0, stream, block_scores_b, n_blocks,
                         exclude, shifts[pass], masks[pass], scratch);
      hipLaunchKernelGGL(Glm5NextDsaRadixStepKernel, dim3(1), dim3(256), 0, stream, shifts[pass], rem_blocks, scratch);
    }
    hipLaunchKernelGGL(Glm5NextDsaRadixGatherGtKernel, dim3(grid), dim3(256), 0, stream, block_scores_b, n_blocks,
                       exclude, rem_blocks, scratch);
  } else {
    hipLaunchKernelGGL(Glm5NextDsaRadixStepKernel, dim3(1), dim3(256), 0, stream, 24, 0, scratch);
  }
  hipLaunchKernelGGL(Glm5NextDsaRadixFinalizeKernel, dim3(1), dim3(256), 0, stream, block_scores_b, seq_len, kpool,
                     index_topk, always_select_tail ? 1 : 0, scratch, out_sel_indices, out_n_sel);
}

}  // namespace crucible::glm5next
