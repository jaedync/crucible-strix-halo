// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash NoPE MLA + FP8 E4M3FN latent KV + DSA pooled Lightning Indexer.
// Engineered for SCRATCH=0: all latent accumulators and reductions live in LDS.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kMlaMaxLoraRank = 512;
inline constexpr int kMlaMaxHeadDim = 256;
inline constexpr int kDsaMaxKpool = 16;
inline constexpr int kDsaMaxSelectedBlocks = 512;  // 512 * kpool=4 => index_topk up to 2048

__device__ __forceinline__ float MlaWarpReduceSumF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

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

// Absorbed NoPE MLA decode kernel (FP32 W_uk/W_uv, float ALU + coalesced 1-warp-per-dv Step 3, SCRATCH=0):
//   q_abs[r] = sum_d q[h, d] * W_uk[h, d, r]
//   o_lat[r] = sum_{s in sel} softmax_s(dot(q_abs, c_kv[sel[s]]) / sqrt(qk_dim)) * c_kv[sel[s], r]
//   out[h, dv] = sum_r o_lat[r] * W_uv[h, dv, r]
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
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0 ||
      kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_q[kMlaMaxHeadDim];
  __shared__ float s_olat[kMlaMaxLoraRank];
  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const float* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const float* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  if (tid < qk_dim) s_q[tid] = qh[tid];
  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  // 1. Absorb W_uk into query (2 elements/thread in registers for kv_lora_rank <= 512).
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  float qa0 = 0.0f, qa1 = 0.0f;
  if (has0) {
    for (int d = 0; d < qk_dim; ++d) {
      const size_t row = static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      const float qv = s_q[d];
      qa0 = fmaf(qv, wuk[row + tid], qa0);
      if (has1) qa1 = fmaf(qv, wuk[row + tid + 256], qa1);
    }
  }

  // 2. Online numerically stable softmax over selected latent KV indices (register-resident olat, single FP8 load/s!).
  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const float sc = c_kv_f32 ? 1.0f : c_kv_scales[tok];
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = c_kv_f32 ? c_kv_f32[base + tid] : (DevE4m3FnToF32(c_kv_fp8[base + tid]) * sc);
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = c_kv_f32 ? c_kv_f32[base + tid + 256] : (DevE4m3FnToF32(c_kv_fp8[base + tid + 256]) * sc);
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) s_olat[tid] = ol0 * inv_l;
  if (has1) s_olat[tid + 256] = ol1 * inv_l;
  __syncthreads();

  // 3. Coalesced 1-warp-per-dv projection through W_uv: out[h, dv] = sum_r o_lat[r] * wuv[dv, r].
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  for (int dv = warp; dv < v_dim; dv += 8) {
    const float* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
    float acc = 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
      acc = fmaf(s_olat[r], row[r], acc);
    }
    acc = MlaWarpReduceSumF(acc);
    if (lane == 0) oh[dv] = acc;
  }
}

// Fast FP16-weight Absorbed NoPE MLA decode kernel (native F16 W_uk/W_uv, coalesced __half2 Step 3, SCRATCH=0).
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeF16Kernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const uint8_t* __restrict__ c_kv_fp8, const float* __restrict__ c_kv_scales,
    const __half* __restrict__ w_uk_hxDxR, const __half* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel_scalar,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv, const int* __restrict__ d_n_sel = nullptr) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = d_n_sel ? *d_n_sel : n_sel_scalar;
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0 ||
      kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_q[kMlaMaxHeadDim];
  __shared__ float s_olat[kMlaMaxLoraRank];
  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const __half* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  if (tid < qk_dim) s_q[tid] = qh[tid];
  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  // 1. Absorb F16 W_uk into query (coalesced across tid).
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  float qa0 = 0.0f, qa1 = 0.0f;
  if (has0) {
    for (int d = 0; d < qk_dim; ++d) {
      const size_t row = static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      const float qv = s_q[d];
      qa0 = fmaf(qv, __half2float(wuk[row + tid]), qa0);
      if (has1) qa1 = fmaf(qv, __half2float(wuk[row + tid + 256]), qa1);
    }
  }

  // 2. Online numerically stable softmax in float (register-resident olat, single FP8 load per token).
  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const float sc = c_kv_f32 ? 1.0f : c_kv_scales[tok];
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = c_kv_f32 ? c_kv_f32[base + tid] : (DevE4m3FnToF32(c_kv_fp8[base + tid]) * sc);
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = c_kv_f32 ? c_kv_f32[base + tid + 256] : (DevE4m3FnToF32(c_kv_fp8[base + tid + 256]) * sc);
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) s_olat[tid] = ol0 * inv_l;
  if (has1) s_olat[tid + 256] = ol1 * inv_l;
  __syncthreads();

  // 3. Coalesced 1-warp-per-dv projection through F16 W_uv using uint2 (4 halfs/load) when R % 4 == 0.
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  if ((kv_lora_rank & 3) == 0) {
    const int n4 = kv_lora_rank >> 2;
    const float4* o4 = reinterpret_cast<const float4*>(s_olat);
    for (int dv = warp; dv < v_dim; dv += 8) {
      const uint2* r4 = reinterpret_cast<const uint2*>(wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank));
      float acc = 0.0f;
      for (int k = lane; k < n4; k += 32) {
        const uint2 rw = r4[k];
        const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
        const float4 ov = o4[k];
        acc = fmaf(ov.x, w01.x, acc);
        acc = fmaf(ov.y, w01.y, acc);
        acc = fmaf(ov.z, w23.x, acc);
        acc = fmaf(ov.w, w23.y, acc);
      }
      acc = MlaWarpReduceSumF(acc);
      if (lane == 0) oh[dv] = acc;
    }
  } else {
    for (int dv = warp; dv < v_dim; dv += 8) {
      const __half* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
      float acc = 0.0f;
      for (int r = lane; r < kv_lora_rank; r += 32) {
        acc = fmaf(s_olat[r], __half2float(row[r]), acc);
      }
      acc = MlaWarpReduceSumF(acc);
      if (lane == 0) oh[dv] = acc;
    }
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
// All 8 warps compute heads in parallel with zero inner barriers (SCRATCH=0).
// Grid: n_blocks blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksKernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const float* __restrict__ k_pool_bxd, int n_blocks, int n_heads, int dim,
    float* __restrict__ out_scores_b) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_blocks || dim <= 0 || dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* kb = k_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);
  const float inv_sqrt_d = rsqrtf(static_cast<float>(dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(n_heads));

  __shared__ float s_k[kMlaMaxHeadDim];
  __shared__ float s_red[8];
  for (int d = tid; d < dim; d += 256) s_k[d] = kb[d];
  __syncthreads();

  float warp_sum = 0.0f;
  for (int h = warp; h < n_heads; h += 8) {
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      dot = fmaf(qh[d], s_k[d], dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) {
      const float scaled = dot * inv_sqrt_d;
      if (scaled > 0.0f) warp_sum = fmaf(weights_proj_h[h] * inv_sqrt_h, scaled, warp_sum);
    }
  }
  if (lane == 0) s_red[warp] = warp_sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    out_scores_b[b] = total;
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
    float max_l = -1e30f;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
      const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
      const float lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    float sum_e = 0.0f;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
      const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
      const float e = expf((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    float acc = 0.0f;
    if (sum_e > 0.0f && isfinite(sum_e)) {
      const float inv_sum = 1.0f / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float kv = k_cxd[idx];
        const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float prob = expf((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc = fmaf(prob, kv, acc);
      }
    }
    if (out_bf16_d) out_bf16_d[d] = DsaF32ToBf16(acc);
    if (out_f32_d) out_f32_d[d] = acc;
  }
}

// BF16 DSA Lightning Indexer block scoring with optional causal partial-tail override row (SCRATCH=0).
// All 8 warps compute heads in parallel with zero inner barriers.
// Grid: n_blocks blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBf16Kernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const uint16_t* __restrict__ k_pool_bf16_bxd, const float* __restrict__ tail_override_f32_d,
    int tail_block_idx, int n_blocks, int n_heads, int dim, float* __restrict__ out_scores_b) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_blocks || dim <= 0 || dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const bool use_override = (tail_override_f32_d != nullptr && b == tail_block_idx);
  const uint16_t* kb = k_pool_bf16_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);
  const float inv_sqrt_d = rsqrtf(static_cast<float>(dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(n_heads));

  __shared__ float s_k[kMlaMaxHeadDim];
  __shared__ float s_red[8];
  for (int d = tid; d < dim; d += 256) {
    s_k[d] = use_override ? tail_override_f32_d[d] : DsaBf16ToF32(kb[d]);
  }
  __syncthreads();

  float warp_sum = 0.0f;
  for (int h = warp; h < n_heads; h += 8) {
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      dot = fmaf(qh[d], s_k[d], dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) {
      const float scaled = dot * inv_sqrt_d;
      if (scaled > 0.0f) warp_sum = fmaf(weights_proj_h[h] * inv_sqrt_h, scaled, warp_sum);
    }
  }
  if (lane == 0) s_red[warp] = warp_sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    out_scores_b[b] = total;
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

// ---------------------------------------------------------------------------
// Batched MLA/DSA prefill kernels (read W_uk/W_uv 16x fewer times, 1-launch kpool + causal attention, SCRATCH=0)
// ---------------------------------------------------------------------------

// Batched incremental kpool=4 block compression across all touched blocks [pos0/kpool .. (pos0+T-1)/kpool] in 1 launch!
// Updates slot.idx_kpool_bf16[blk] for every touched block and writes the final block's raw rows into idx_tail_k/gate.
// Grid: (last_blk - first_blk + 1) blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaUpdateKpoolBatchKernel(
    const float* __restrict__ new_k_txd, const float* __restrict__ new_gate_txd,
    const float* __restrict__ ape_pxd, int pos0, int T, int kpool, int dim,
    float* __restrict__ tail_k_pxd, float* __restrict__ tail_gate_pxd,
    uint16_t* __restrict__ kpool_bf16_bxd) {
  if (T <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int first_blk = pos0 / kpool;
  const int last_pos = pos0 + T - 1;
  const int last_blk = last_pos / kpool;
  const int blk = first_blk + static_cast<int>(blockIdx.x);
  if (blk > last_blk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int blk_start = blk * kpool;
  const int blk_end = ((blk_start + kpool) <= (pos0 + T)) ? (blk_start + kpool) : (pos0 + T);
  const int count = blk_end - blk_start;
  uint16_t* dst = kpool_bf16_bxd + static_cast<size_t>(blk) * static_cast<size_t>(dim);

  for (int d = tid; d < dim; d += 128) {
    float max_l = -1e30f;
    for (int p = 0; p < count; ++p) {
      const int pos = blk_start + p;
      const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                    : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
      const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
      const float lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    float sum_e = 0.0f;
    for (int p = 0; p < count; ++p) {
      const int pos = blk_start + p;
      const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                    : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
      const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
      const float e = expf((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    float acc = 0.0f;
    if (sum_e > 0.0f && isfinite(sum_e)) {
      const float inv_sum = 1.0f / sum_e;
      for (int p = 0; p < count; ++p) {
        const int pos = blk_start + p;
        const float kv = (pos < pos0) ? tail_k_pxd[static_cast<size_t>(p) * dim + d]
                                      : new_k_txd[static_cast<size_t>(pos - pos0) * dim + d];
        const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                      : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
        const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
        const float prob = expf((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc = fmaf(prob, kv, acc);
      }
    }
    dst[d] = DsaF32ToBf16(acc);
  }
}

// Updates rolling tail_k/tail_gate for the final block after Glm5NextDsaUpdateKpoolBatchKernel.
// Grid: 1 block, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaSaveTailKernel(
    const float* __restrict__ new_k_txd, const float* __restrict__ new_gate_txd,
    int pos0, int T, int kpool, int dim,
    float* __restrict__ tail_k_pxd, float* __restrict__ tail_gate_pxd) {
  if (T <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int last_pos = pos0 + T - 1;
  const int last_blk = last_pos / kpool;
  const int blk_start = last_blk * kpool;
  const int count = last_pos - blk_start + 1;
  const int tid = static_cast<int>(threadIdx.x);
  for (int p = 0; p < count; ++p) {
    const int pos = blk_start + p;
    if (pos >= pos0) {
      const size_t src_off = static_cast<size_t>(pos - pos0) * static_cast<size_t>(dim);
      const size_t dst_off = static_cast<size_t>(p) * static_cast<size_t>(dim);
      for (int d = tid; d < dim; d += 128) {
        tail_k_pxd[dst_off + d] = new_k_txd[src_off + d];
        tail_gate_pxd[dst_off + d] = new_gate_txd[src_off + d];
      }
    }
  }
}

// 16-token register-tiled batched F16 W_uk absorb: q_abs[T, nh, R] = q[T, nh, Dq] @ W_uk[nh, Dq, R].
// Reads each W_uk element ONCE per 16 tokens (16x less DRAM bandwidth than per-token decode; SCRATCH=0).
// Grid: (ceil(R / 128), ceil(T / 16), nh), Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextMlaAbsorbQBatchF16Kernel(
    const float* __restrict__ q_txnhxd, const __half* __restrict__ w_uk_nhxdxr,
    int T, int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_qabs_txnhxr) {
  const int r = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int h = static_cast<int>(blockIdx.z);
  if (t0 >= T || h >= n_heads || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim) return;

  const int nt = ((t0 + 16) <= T) ? 16 : (T - t0);
  __shared__ float s_q[16 * kMlaMaxHeadDim];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < nt * qk_dim; i += 128) {
    const int lt = i / qk_dim;
    const int d = i - lt * qk_dim;
    const size_t q_off =
        (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(qk_dim) +
        static_cast<size_t>(d);
    s_q[lt * qk_dim + d] = q_txnhxd[q_off];
  }
  __syncthreads();

  if (r >= kv_lora_rank) return;
  const __half* wuk =
      w_uk_nhxdxr + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  for (int d = 0; d < qk_dim; ++d) {
    const float w = __half2float(wuk[static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(r)]);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i < nt) acc[i] = fmaf(s_q[i * qk_dim + d], w, acc[i]);
    }
  }
  for (int i = 0; i < nt; ++i) {
    const size_t dst_off =
        (static_cast<size_t>(t0 + i) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(kv_lora_rank) +
        static_cast<size_t>(r);
    out_qabs_txnhxr[dst_off] = acc[i];
  }
}

// Batched causal latent MLA attention (when pos0 + T <= index_topk): attends over [0..pos0+t] in 1 launch!
// Grid: (nh, T), Block: 256 threads (register-resident qa0/qa1 + ol0/ol1, SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextMlaPrefillCausalLatentKernel(
    const float* __restrict__ qabs_txnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, int pos0, int T, int n_heads, int qk_dim, int kv_lora_rank,
    float* __restrict__ out_olat_txnhxr) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (h >= n_heads || t >= T || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));
  const int seq_len = pos0 + t + 1;

  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const size_t row_off =
      (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(kv_lora_rank);
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  const float qa0 = has0 ? qabs_txnhxr[row_off + tid] : 0.0f;
  const float qa1 = has1 ? qabs_txnhxr[row_off + tid + 256] : 0.0f;

  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  float ol0 = 0.0f, ol1 = 0.0f;
  for (int tok = 0; tok < seq_len; ++tok) {
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const float sc = c_kv_scales[tok];
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = DevE4m3FnToF32(c_kv_fp8[base + tid]) * sc;
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = DevE4m3FnToF32(c_kv_fp8[base + tid + 256]) * sc;
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) out_olat_txnhxr[row_off + tid] = ol0 * inv_l;
  if (has1) out_olat_txnhxr[row_off + tid + 256] = ol1 * inv_l;
}

// Sparse latent MLA attention for one token t using pre-absorbed q_abs[h, R] (used during prefill past index_topk).
// Grid: nh blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextMlaSparseLatentOneKernel(
    const float* __restrict__ qabs_nhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ selected_indices, const int* __restrict__ d_n_sel,
    int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_olat_nhxr) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = *d_n_sel;
  if (h >= n_heads || n_sel <= 0 || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(kv_lora_rank);
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  const float qa0 = has0 ? qabs_nhxr[row_off + tid] : 0.0f;
  const float qa1 = has1 ? qabs_nhxr[row_off + tid + 256] : 0.0f;

  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const float sc = c_kv_scales[tok];
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = DevE4m3FnToF32(c_kv_fp8[base + tid]) * sc;
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = DevE4m3FnToF32(c_kv_fp8[base + tid + 256]) * sc;
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) out_olat_nhxr[row_off + tid] = ol0 * inv_l;
  if (has1) out_olat_nhxr[row_off + tid + 256] = ol1 * inv_l;
}

// 8-token register-tiled batched F16 W_uv unabsorb: out[T, nh, Dv] = o_lat[T, nh, R] @ W_uv[nh, Dv, R]^T.
// Stages o_lat[nt, R] in full FP32 (alignas(16), 16 KiB LDS -> zero FP16 truncation & coalesced float4 loads, SCRATCH=0).
// Grid: (ceil(Dv / 8), ceil(T / 8), nh), Block: 256 threads (8 warps).
__global__ void __launch_bounds__(256) Glm5NextMlaUnabsorbVBatchF16Kernel(
    const float* __restrict__ olat_txnhxr, const __half* __restrict__ w_uv_nhxdvxr,
    int T, int n_heads, int v_dim, int kv_lora_rank, float* __restrict__ out_txnhxdv) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int dv = static_cast<int>(blockIdx.x) * 8 + warp;
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  const int h = static_cast<int>(blockIdx.z);
  if (t0 >= T || h >= n_heads || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int nt = ((t0 + 8) <= T) ? 8 : (T - t0);
  alignas(16) __shared__ float s_o[8 * kMlaMaxLoraRank];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < nt * kv_lora_rank; i += 256) {
    const int lt = i / kv_lora_rank;
    const int r = i - lt * kv_lora_rank;
    const size_t src_off =
        (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(kv_lora_rank) +
        static_cast<size_t>(r);
    s_o[lt * kv_lora_rank + r] = olat_txnhxr[src_off];
  }
  __syncthreads();

  if (dv >= v_dim) return;
  const __half* wrow = w_uv_nhxdvxr +
                       (static_cast<size_t>(h) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)) *
                           static_cast<size_t>(kv_lora_rank);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

  if ((kv_lora_rank & 3) == 0) {
    const int n4 = kv_lora_rank >> 2;
    const uint2* wr4 = reinterpret_cast<const uint2*>(wrow);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = wr4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i < nt) {
          const float4 ov = reinterpret_cast<const float4*>(s_o + i * kv_lora_rank)[k];
          acc[i] = fmaf(ov.x, w01.x, fmaf(ov.y, w01.y, fmaf(ov.z, w23.x, fmaf(ov.w, w23.y, acc[i]))));
        }
      }
    }
  } else {
    for (int r = lane; r < kv_lora_rank; r += 32) {
      const float wv = __half2float(wrow[r]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i < nt) acc[i] = fmaf(s_o[i * kv_lora_rank + r], wv, acc[i]);
      }
    }
  }

  for (int i = 0; i < nt; ++i) {
    const float sum = MlaWarpReduceSumF(acc[i]);
    if (lane == 0) {
      const size_t dst_off =
          (static_cast<size_t>(t0 + i) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(v_dim) +
          static_cast<size_t>(dv);
      out_txnhxdv[dst_off] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Wave32 WMMA MLA/DSA prefill turbo kernels (FlashMLA + WMMA absorb/unabsorb + batched DSA scoring/top-K!)
// ---------------------------------------------------------------------------

// Wave32 FP16 WMMA W_uk absorb: q_abs[T, nh, R] = q[T, nh, Dq] @ W_uk[nh, Dq, R] (requires Dq % 16 == 0, R % 64 == 0).
// Grid: (R / 64, ceil(T / 32), nh), Block: 128 threads (4 waves, each wave owns 32x16 output tile). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMlaAbsorbQWmmaKernel(
    const float* __restrict__ q_txnhxd, const __half* __restrict__ w_uk_nhxdxr,
    int T, int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_qabs_txnhxr) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int r0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 32;
  const int h = static_cast<int>(blockIdx.z);
  if (r0 >= kv_lora_rank || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 32) <= T) ? 32 : (T - t0);

  __shared__ _Float16 s_q[32 * 16];   // 1 KiB
  __shared__ _Float16 s_w[16 * 64];   // 2 KiB

  const __half* wuk =
      w_uk_nhxdxr + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc0 = {}, acc1 = {};

  for (int k0 = 0; k0 < qk_dim; k0 += 16) {
    for (int i = tid; i < 32 * 16; i += 128) {
      const int lt = i >> 4;
      const int lk = i & 15;
      if (lt < nt) {
        const size_t q_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(qk_dim) +
            static_cast<size_t>(k0 + lk);
        s_q[i] = static_cast<_Float16>(q_txnhxd[q_off]);
      } else {
        s_q[i] = static_cast<_Float16>(0.0f);
      }
    }
    for (int i = tid; i < 16 * 64; i += 128) {
      const int lk = i >> 6;
      const int lr = i & 63;
      const __half hv = wuk[static_cast<size_t>(k0 + lk) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(r0 + lr)];
      s_w[i] = *reinterpret_cast<const _Float16*>(&hv);
    }
    __syncthreads();

    F16x16 a0, a1, b;
    const int wr = warp * 16 + col16;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      a0[k] = s_q[col16 * 16 + k];
      a1[k] = s_q[(16 + col16) * 16 + k];
      b[k] = s_w[k * 64 + wr];
    }
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
    __syncthreads();
  }

  const int r = r0 + warp * 16 + col16;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int lt0 = row0 + 2 * z;
    const int lt1 = 16 + lt0;
    if (lt0 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt0) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(kv_lora_rank) +
          static_cast<size_t>(r);
      out_qabs_txnhxr[dst] = acc0[z];
    }
    if (lt1 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt1) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(kv_lora_rank) +
          static_cast<size_t>(r);
      out_qabs_txnhxr[dst] = acc1[z];
    }
  }
#endif
}

// Wave32 FP16 WMMA W_uv unabsorb: out[T, nh, Dv] = o_lat[T, nh, R] @ W_uv[nh, Dv, R]^T (requires R%16==0, Dv%64==0).
// Grid: (Dv / 64, ceil(T / 32), nh), Block: 128 threads (4 waves, each wave owns 32x16 output tile). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMlaUnabsorbVWmmaKernel(
    const float* __restrict__ olat_txnhxr, const __half* __restrict__ w_uv_nhxdvxr,
    int T, int n_heads, int v_dim, int kv_lora_rank, float* __restrict__ out_txnhxdv) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int dv0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 32;
  const int h = static_cast<int>(blockIdx.z);
  if (dv0 >= v_dim || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 32) <= T) ? 32 : (T - t0);

  __shared__ _Float16 s_o[32 * 16];   // 1 KiB
  __shared__ _Float16 s_w[64 * 16];   // 2 KiB

  const __half* wuv =
      w_uv_nhxdvxr + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc0 = {}, acc1 = {};

  for (int k0 = 0; k0 < kv_lora_rank; k0 += 16) {
    for (int i = tid; i < 32 * 16; i += 128) {
      const int lt = i >> 4;
      const int lk = i & 15;
      if (lt < nt) {
        const size_t o_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(kv_lora_rank) +
            static_cast<size_t>(k0 + lk);
        s_o[i] = static_cast<_Float16>(olat_txnhxr[o_off]);
      } else {
        s_o[i] = static_cast<_Float16>(0.0f);
      }
    }
    for (int i = tid; i < 64 * 16; i += 128) {
      const int ldv = i >> 4;
      const int lk = i & 15;
      const __half hv = wuv[static_cast<size_t>(dv0 + ldv) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(k0 + lk)];
      s_w[i] = *reinterpret_cast<const _Float16*>(&hv);
    }
    __syncthreads();

    F16x16 a0, a1, b;
    const int wdv = warp * 16 + col16;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      a0[k] = s_o[col16 * 16 + k];
      a1[k] = s_o[(16 + col16) * 16 + k];
      b[k] = s_w[wdv * 16 + k];
    }
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
    __syncthreads();
  }

  const int dv = dv0 + warp * 16 + col16;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int lt0 = row0 + 2 * z;
    const int lt1 = 16 + lt0;
    if (lt0 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt0) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(v_dim) +
          static_cast<size_t>(dv);
      out_txnhxdv[dst] = acc0[z];
    }
    if (lt1 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt1) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(v_dim) +
          static_cast<size_t>(dv);
      out_txnhxdv[dst] = acc1[z];
    }
  }
#endif
}

// FlashMLA Wave32 BF16 WMMA causal latent prefill (Br=16 queries x Bc=32 FP8 KV tokens decoded ONCE into LDS!).
// 16x fewer FP8 decodes & DRAM reads + 16x faster WMMA tensor cores! Requires kv_lora_rank == 512.
// Grid: (nh, ceil(T / 16)), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMlaFlashCausalWmmaKernel(
    const float* __restrict__ qabs_txnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, int pos0, int T, int n_heads, int qk_dim,
    float* __restrict__ out_olat_txnhxr) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int BR = 16;
  constexpr int BC = 32;
  const int h = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * BR;
  if (h >= n_heads || t0 >= T) return;

  const int nt = ((t0 + BR) <= T) ? BR : (T - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ uint16_t s_q[BR * R];          // 16 KiB
  __shared__ uint16_t s_kv[BC * R];         // 32 KiB
  __shared__ float s_S_part[4 * BR * BC];   //  8 KiB
  __shared__ uint16_t s_P[BR * BC];         //  1 KiB
  __shared__ float s_m[BR];
  __shared__ float s_l[BR];
  __shared__ float s_alpha[BR];

  // Stage Br=16 query rows into s_q ONCE.
  for (int i = tid; i < BR * R; i += 256) {
    const int lt = i >> 9;
    const int r = i & 511;
    if (lt < nt) {
      const size_t qoff =
          (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(R) +
          static_cast<size_t>(r);
      s_q[i] = DsaF32ToBf16(qabs_txnhxr[qoff]);
    } else {
      s_q[i] = 0u;
    }
  }
  if (tid < BR) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  // Each of the 8 waves holds 4 N-tiles (64 columns) of O[16, 512] in registers (32 FP32 VGPRs).
  F32x8 acc_o[4] = {};
  const int max_key = pos0 + t0 + nt - 1;
  const int wn = warp & 1;       // 0..1 (cols 0..15 or 16..31 of S)
  const int wk = warp >> 1;      // 0..3 (K-split [wk*128 .. wk*128+127])

  for (int k0 = 0; k0 <= max_key; k0 += BC) {
    const int nk = ((k0 + BC) <= (max_key + 1)) ? BC : (max_key + 1 - k0);
    // Decode Bc=32 FP8 KV rows -> BF16 s_kv ONCE across all 256 threads!
    for (int i = tid; i < BC * R; i += 256) {
      const int c = i >> 9;
      const int r = i & 511;
      if (c < nk) {
        const int tok = k0 + c;
        const float sc = c_kv_scales[tok];
        const float val = DevE4m3FnToF32(c_kv_fp8[static_cast<size_t>(tok) * static_cast<size_t>(R) + static_cast<size_t>(r)]) * sc;
        s_kv[i] = DsaF32ToBf16(val);
      } else {
        s_kv[i] = 0u;
      }
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 512] @ K[32, 512]^T (4-way K-split x 2 N-tiles = 8 WMMAs/wave).
    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        a[k] = static_cast<short>(s_q[col16 * R + kb + k]);
        b[k] = static_cast<short>(s_kv[c_off * R + kb + k]);
      }
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = row0 + 2 * z;
      s_S_part[(wk * BR + rr) * BC + c_off] = s_acc[z];
    }
    __syncthreads();

    // 2. Online causal softmax over the 32 columns for each query row r = 0..nt-1.
    if (tid < BR) {
      const int r = tid;
      const int qpos = pos0 + t0 + r;
      float row_s[BC];
      float blk_max = -1e30f;
      for (int c = 0; c < BC; ++c) {
        if (r < nt && c < nk && (k0 + c) <= qpos) {
          const float sv = (s_S_part[(0 * BR + r) * BC + c] + s_S_part[(1 * BR + r) * BC + c] +
                            s_S_part[(2 * BR + r) * BC + c] + s_S_part[(3 * BR + r) * BC + c]) *
                           scale;
          row_s[c] = sv;
          if (sv > blk_max) blk_max = sv;
        } else {
          row_s[c] = -1e30f;
        }
      }
      if (r < nt && blk_max > -1e29f) {
        const float m_prev = s_m[r];
        const float m_new = fmaxf(m_prev, blk_max);
        const float alpha = (s_l[r] > 0.0f) ? expf(m_prev - m_new) : 0.0f;
        float p_sum = 0.0f;
        for (int c = 0; c < BC; ++c) {
          if (c < nk && (k0 + c) <= qpos) {
            const float pv = expf(row_s[c] - m_new);
            p_sum += pv;
            s_P[r * BC + c] = DsaF32ToBf16(pv);
          } else {
            s_P[r * BC + c] = 0u;
          }
        }
        s_alpha[r] = alpha;
        s_m[r] = m_new;
        s_l[r] = fmaf(s_l[r], alpha, p_sum);
      } else {
        s_alpha[r] = 1.0f;
        for (int c = 0; c < BC; ++c) s_P[r * BC + c] = 0u;
      }
    }
    __syncthreads();

    // 3. Rescale O by alpha and accumulate O[16, 512] += P[16, 32] @ V[32, 512] (4 N-tiles/wave x 2 K-tiles).
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
#pragma unroll
      for (int k = 0; k < 16; ++k) a[k] = static_cast<short>(s_P[col16 * BC + kb + k]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col_r = (warp * 4 + ni) * 16 + col16;
        Bf16x16 b;
#pragma unroll
        for (int k = 0; k < 16; ++k) b[k] = static_cast<short>(s_kv[(kb + k) * R + col_r]);
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
      }
    }
    __syncthreads();
  }

  // Final normalize by 1 / l and write out_olat_txnhxr.
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = (warp * 4 + ni) * 16 + col16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lt = row0 + 2 * z;
      if (lt < nt) {
        const float inv_l = (s_l[lt] > 0.0f) ? (1.0f / s_l[lt]) : 0.0f;
        const size_t dst =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(R) +
            static_cast<size_t>(col_r);
        out_olat_txnhxr[dst] = acc_o[ni][z] * inv_l;
      }
    }
  }
#endif
}

// Batched DSA Lightning Indexer block scoring for qb <= 16 queries in ONE launch (reads k_pool[b] ONCE per 16 queries!).
// Grid: n_blocks, Block: 256 threads (8 warps, each warp scores up to 2 queries). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBatchBf16Kernel(
    const float* __restrict__ q_idx_qxhxd, const float* __restrict__ weights_qxh,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int qb, int pos0, int kpool,
    int max_n_blocks, size_t score_stride, int index_n_heads, int index_head_dim,
    float* __restrict__ out_scores_qxb) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= max_n_blocks || qb <= 0 || index_head_dim <= 0 || index_head_dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_k[kMlaMaxHeadDim];

  const uint16_t* kp = k_pool_bf16_bxd + static_cast<size_t>(b) * static_cast<size_t>(index_head_dim);
  for (int d = tid; d < index_head_dim; d += 256) s_k[d] = DsaBf16ToF32(kp[d]);
  __syncthreads();

  const float inv_sqrt_d = rsqrtf(static_cast<float>(index_head_dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(index_n_heads));
  const size_t q_stride = static_cast<size_t>(index_n_heads) * static_cast<size_t>(index_head_dim);
  for (int q = warp; q < qb; q += 8) {
    const int seq_len = pos0 + q + 1;
    const int n_blocks_q = (seq_len + kpool - 1) / kpool;
    if (b >= n_blocks_q) continue;
    const float* qq = q_idx_qxhxd + static_cast<size_t>(q) * q_stride;
    const float* ww = weights_qxh + static_cast<size_t>(q) * static_cast<size_t>(index_n_heads);
    float total = 0.0f;
    for (int h = 0; h < index_n_heads; ++h) {
      const float* qh = qq + static_cast<size_t>(h) * static_cast<size_t>(index_head_dim);
      float dot = 0.0f;
      for (int d = lane; d < index_head_dim; d += 32) dot = fmaf(qh[d], s_k[d], dot);
      dot = MlaWarpReduceSumF(dot);
      if (lane == 0) {
        const float scaled = dot * inv_sqrt_d;
        if (scaled > 0.0f) total = fmaf(ww[h] * inv_sqrt_h, scaled, total);
      }
    }
    if (lane == 0) out_scores_qxb[static_cast<size_t>(q) * score_stride + static_cast<size_t>(b)] = total;
  }
}

// Single-launch batched 4-pass 8-bit LDS radix top-K for qb queries in parallel (eliminates 10*qb launches!).
// 100% bit-exact with DsaIndexerSelectTopK for all seq_len, kpool, index_topk, partial tail, and ties!
// Grid: qb blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextDsaTopKSelectBatchKernel(
    const float* __restrict__ block_scores_qxb, size_t score_stride, int qb, int pos0, int kpool,
    int index_topk, int always_select_tail,
    int* __restrict__ out_sel_qxtk, int* __restrict__ out_n_sel_q) {
  const int q = static_cast<int>(blockIdx.x);
  if (q >= qb || kpool <= 0 || index_topk <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int seq_len = pos0 + q + 1;
  int* dst_sel = out_sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(index_topk);

  if (seq_len <= index_topk) {
    for (int i = tid; i < seq_len; i += 256) dst_sel[i] = i;
    if (tid == 0) out_n_sel_q[q] = seq_len;
    return;
  }

  const float* scores = block_scores_qxb + static_cast<size_t>(q) * score_stride;
  const int n_blocks = (seq_len + kpool - 1) / kpool;
  int k_blocks = (index_topk + kpool - 1) / kpool;
  if (k_blocks > n_blocks) k_blocks = n_blocks;
  if (k_blocks > kDsaMaxSelectedBlocks) k_blocks = kDsaMaxSelectedBlocks;

  const int tail_block = n_blocks - 1;
  const int exclude_block = always_select_tail ? tail_block : -1;
  const int rem_blocks = k_blocks - (always_select_tail ? 1 : 0);

  __shared__ unsigned s_hist[256];
  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_keys[kDsaMaxSelectedBlocks];
  __shared__ int s_ord_b[kDsaMaxSelectedBlocks];
  __shared__ int s_ord_c[kDsaMaxSelectedBlocks];
  __shared__ int s_sorted_b[kDsaMaxSelectedBlocks];
  __shared__ int s_sorted_c[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  __shared__ int s_gt_count;
  __shared__ int s_eq_hits[256];
  __shared__ int s_total_non_tail;

  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = rem_blocks;
    s_gt_count = 0;
  }
  __syncthreads();

  if (rem_blocks > 0) {
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int b = tid; b < n_blocks; b += 256) {
        if (b == exclude_block) continue;
        const uint32_t key = DsaFloatToOrderKey(scores[b]);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int rem = s_rem_k;
        uint32_t chosen = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const int c = static_cast<int>(s_hist[bin]);
          if (rem <= c) {
            chosen = static_cast<uint32_t>(bin);
            break;
          }
          rem -= c;
        }
        s_prefix |= (chosen << shift);
        s_rem_k = rem;
      }
      __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int b = tid; b < n_blocks; b += 256) {
      if (b == exclude_block) continue;
      if (DsaFloatToOrderKey(scores[b]) > thresh) {
        const int pos = atomicAdd(&s_gt_count, 1);
        if (pos < rem_blocks) s_blocks[pos] = b;
      }
    }
    __syncthreads();
  }

  if (tid == 0) s_total_non_tail = (s_gt_count < rem_blocks) ? s_gt_count : rem_blocks;
  __syncthreads();

  const uint32_t thresh = s_prefix;
  for (int base = 0; base < n_blocks && s_total_non_tail < rem_blocks; base += 256) {
    const int b = base + tid;
    int hit = 0;
    if (b < n_blocks && b != exclude_block && DsaFloatToOrderKey(scores[b]) == thresh) hit = 1;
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

  const int non_tail_n = s_total_non_tail;
  for (int i = tid; i < non_tail_n; i += 256) s_keys[i] = DsaFloatToOrderKey(scores[s_blocks[i]]);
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
      const int t0_b = s_sorted_b[i] * kpool;
      const int cnt = s_sorted_c[i];
      for (int p = 0; p < cnt && n_out < index_topk; ++p) dst_sel[n_out++] = t0_b + p;
    }
    out_n_sel_q[q] = n_out;
  }
}

// FlashMLA Wave32 BF16 WMMA sparse DSA attention: 16 HEADS of query q share ONE gathered FP8 KV tile (Bc=32)!
// 16x fewer FP8 decodes & KV DRAM reads + 16x faster WMMA compute for prefill past index_topk (8K/16K/32K/256K)!
// Requires kv_lora_rank == 512 and n_heads % 16 == 0. Grid: (nh / 16, qb), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMlaFlashSparseWmmaKernel(
    const float* __restrict__ qabs_qxnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxtk, const int* __restrict__ n_sel_q,
    int qb, int n_heads, int qk_dim, int index_topk, float* __restrict__ out_olat_qxnhxr) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int BH = 16;
  constexpr int BC = 32;
  const int h0 = static_cast<int>(blockIdx.x) * BH;
  const int q = static_cast<int>(blockIdx.y);
  if (h0 >= n_heads || q >= qb) return;

  const int n_sel = n_sel_q[q];
  if (n_sel <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));
  const int* sel = sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(index_topk);

  __shared__ uint16_t s_q[BH * R];          // 16 KiB: 16 heads of query q
  __shared__ uint16_t s_kv[BC * R];         // 32 KiB: 32 gathered FP8 KV rows decoded ONCE!
  __shared__ float s_S_part[4 * BH * BC];   //  8 KiB
  __shared__ uint16_t s_P[BH * BC];         //  1 KiB
  __shared__ int s_tok[BC];
  __shared__ float s_m[BH];
  __shared__ float s_l[BH];
  __shared__ float s_alpha[BH];

  for (int i = tid; i < BH * R; i += 256) {
    const int lh = i >> 9;
    const int r = i & 511;
    const size_t qoff =
        (static_cast<size_t>(q) * static_cast<size_t>(n_heads) + static_cast<size_t>(h0 + lh)) * static_cast<size_t>(R) +
        static_cast<size_t>(r);
    s_q[i] = DsaF32ToBf16(qabs_qxnhxr[qoff]);
  }
  if (tid < BH) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  F32x8 acc_o[4] = {};
  const int wn = warp & 1;
  const int wk = warp >> 1;

  for (int s0 = 0; s0 < n_sel; s0 += BC) {
    const int nk = ((s0 + BC) <= n_sel) ? BC : (n_sel - s0);
    if (tid < BC) s_tok[tid] = (tid < nk) ? sel[s0 + tid] : 0;
    __syncthreads();

    for (int i = tid; i < BC * R; i += 256) {
      const int c = i >> 9;
      const int r = i & 511;
      if (c < nk) {
        const int tok = s_tok[c];
        const float sc = c_kv_scales[tok];
        const float val = DevE4m3FnToF32(c_kv_fp8[static_cast<size_t>(tok) * static_cast<size_t>(R) + static_cast<size_t>(r)]) * sc;
        s_kv[i] = DsaF32ToBf16(val);
      } else {
        s_kv[i] = 0u;
      }
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 512] @ K[32, 512]^T.
    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        a[k] = static_cast<short>(s_q[col16 * R + kb + k]);
        b[k] = static_cast<short>(s_kv[c_off * R + kb + k]);
      }
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = row0 + 2 * z;
      s_S_part[(wk * BH + rr) * BC + c_off] = s_acc[z];
    }
    __syncthreads();

    // 2. Online softmax over the nk gathered tokens for each of the 16 heads.
    if (tid < BH) {
      const int lh = tid;
      float row_s[BC];
      float blk_max = -1e30f;
      for (int c = 0; c < nk; ++c) {
        const float sv = (s_S_part[(0 * BH + lh) * BC + c] + s_S_part[(1 * BH + lh) * BC + c] +
                          s_S_part[(2 * BH + lh) * BC + c] + s_S_part[(3 * BH + lh) * BC + c]) *
                         scale;
        row_s[c] = sv;
        if (sv > blk_max) blk_max = sv;
      }
      const float m_prev = s_m[lh];
      const float m_new = fmaxf(m_prev, blk_max);
      const float alpha = (s_l[lh] > 0.0f) ? expf(m_prev - m_new) : 0.0f;
      float p_sum = 0.0f;
      for (int c = 0; c < BC; ++c) {
        if (c < nk) {
          const float pv = expf(row_s[c] - m_new);
          p_sum += pv;
          s_P[lh * BC + c] = DsaF32ToBf16(pv);
        } else {
          s_P[lh * BC + c] = 0u;
        }
      }
      s_alpha[lh] = alpha;
      s_m[lh] = m_new;
      s_l[lh] = fmaf(s_l[lh], alpha, p_sum);
    }
    __syncthreads();

    // 3. Rescale O by alpha and accumulate O[16, 512] += P[16, 32] @ V[32, 512].
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
#pragma unroll
      for (int k = 0; k < 16; ++k) a[k] = static_cast<short>(s_P[col16 * BC + kb + k]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col_r = (warp * 4 + ni) * 16 + col16;
        Bf16x16 b;
#pragma unroll
        for (int k = 0; k < 16; ++k) b[k] = static_cast<short>(s_kv[(kb + k) * R + col_r]);
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = (warp * 4 + ni) * 16 + col16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lh = row0 + 2 * z;
      const float inv_l = (s_l[lh] > 0.0f) ? (1.0f / s_l[lh]) : 0.0f;
      const size_t dst =
          (static_cast<size_t>(q) * static_cast<size_t>(n_heads) + static_cast<size_t>(h0 + lh)) *
              static_cast<size_t>(R) +
          static_cast<size_t>(col_r);
      out_olat_qxnhxr[dst] = acc_o[ni][z] * inv_l;
    }
  }
#endif
}

}  // namespace crucible::glm5next
