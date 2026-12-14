// Wave32 gfx1151 HIP kernels for DeepSeek-V4.1-Flash (deepseek_v41).
// Covers: Embed+HC expand, Dense linear, RMSNorm, shifted 4-stream Hyper-Connections (Sinkhorn + pre/post),
// adjacent-pair RoPE (fwd/inv), FP8/FP4 activation quantization, sliding-window KV ring + split-bank sparse attention
// with attn_sink, ratio-r Compressor pooling, two-level sparse Indexer, Engram gated injection,
// sqrtsoftplus + noaux_tc MoE gate, asymmetric clamped SwiGLU, EXL3 mul1 K in {15, 2, 25, 3, 35, 4..8} GEMV/WMMA,
// channel-staggered K=1.5/K=2.0 MoE decode GEMV + grouped WMMA prefill, and DSpark MTP kernels.
// Compiled with SCRATCH=0, VSPILL=0, SSPILL=0 on ROCm 10.2 gfx1151.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "gpu_state.h"
#include "gpu_weights.h"

namespace crucible::deepseekv41 {

template <class T>
__device__ __forceinline__ const T* Dsv41UniformPtr(const T* p) {
  const uint64_t u = reinterpret_cast<uint64_t>(p);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<const T*>((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo));
}

__device__ __forceinline__ float Dsv41RoundBf16(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return __uint_as_float((bits | 0x00400000u) & 0xFFFF0000u);
  }
  const uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return __uint_as_float((bits + bias) & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t Dsv41F32ToBf16Bits(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>(((bits | 0x00400000u) >> 16) & 0xFFFFu);
  }
  const uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16);
}

__device__ __forceinline__ float Dsv41Bf16BitsToF32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256)
Dsv41F32ToBf16CopyKernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x); i < n; i += stride) {
    dst[i] = Dsv41F32ToBf16Bits(src[i]);
  }
}

__device__ __forceinline__ float Dsv41WaveSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

__device__ __forceinline__ float Dsv41WaveMax(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

__device__ __forceinline__ float Dsv41BlockSum256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  v = Dsv41WaveSum(v);
  // Barrier before writing shared reduction scratch prevents WAR races with any prior reduction.
  __syncthreads();
  if (lane == 0) smem[wave] = v;
  __syncthreads();
  float total = 0.0f;
  if (wave == 0) {
    total = (lane < 8) ? smem[lane] : 0.0f;
    total = Dsv41WaveSum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

// Exact device IEEE-754 RNE FP8 E4M3FN and FP4 E2M1FN helpers matching engram_reader.h bit-for-bit.
__device__ __forceinline__ float Dsv41F8E4M3FnToF32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  uint32_t bits = 0;
  if (exp == 0x0Fu && man == 0x07u) {
    bits = sign | 0x7FC00000u;
  } else if (exp == 0u) {
    if (man == 0u) {
      bits = sign;
    } else {
      const float val = static_cast<float>(man) * 0.001953125f;  // 2^-9
      bits = sign | __float_as_uint(val);
    }
  } else {
    bits = sign | ((exp + 120u) << 23) | (man << 20);
  }
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t Dsv41F32ToF8E4M3Fn(float x) {
  if (isnan(x)) return 0x7Fu;
  const uint8_t sign = signbit(x) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {  // < 2^-6: subnormal range
    const int q = static_cast<int>(rintf(ax * 512.0f));
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  const uint32_t bits = __float_as_uint(ax);
  uint32_t f_exp = (bits >> 23) & 0xFFu;
  const uint32_t f_man = bits & 0x007FFFFFu;
  uint32_t m = f_man >> 20;
  const uint32_t rem = f_man & 0x000FFFFFu;
  if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) != 0u)) {
    ++m;
    if (m == 8u) {
      m = 0u;
      ++f_exp;
    }
  }
  const uint32_t e4 = f_exp - 120u;
  if (e4 > 15u || (e4 == 15u && m >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (e4 << 3) | m);
}

__device__ __forceinline__ float Dsv41FastRoundPow2Scale(float val) {
  const uint32_t bits = __float_as_uint(val);
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  if ((bits & 0x007FFFFFu) != 0u) ++exp;
  exp = max(-126, min(127, exp));
  return __uint_as_float(static_cast<uint32_t>(exp + 127) << 23);
}

__device__ __forceinline__ float Dsv41QuantDequantFp4(float x) {
  const float s = signbit(x) ? -1.0f : 1.0f;
  const float ax = fabsf(x);
  const float q = (ax <= 0.25f) ? 0.0f
                  : (ax < 0.75f)  ? 0.5f
                  : (ax <= 1.25f) ? 1.0f
                  : (ax < 1.75f)  ? 1.5f
                  : (ax <= 2.5f)  ? 2.0f
                  : (ax < 3.5f)   ? 3.0f
                  : (ax <= 5.0f)  ? 4.0f
                                  : 6.0f;
  return s * q;
}

// ---------------------------------------------------------------------------
// 0. Embedding Expand, Dense Linear, Activation Quantization (FP8/FP4)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41EmbedExpandKernel(const uint16_t* __restrict__ embed_bf16, const int* __restrict__ token_ids, int rows, int hc,
                       int dim, float* __restrict__ out_streams, float* __restrict__ out_pre_mix) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tok = token_ids[row];
  const uint16_t* emb = embed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
  float* dst = out_streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float v = crucible::Bf16(emb[d]);
    for (int c = 0; c < hc; ++c) dst[c * dim + d] = v;
  }
  if (out_pre_mix != nullptr && static_cast<int>(threadIdx.x) < hc) {
    out_pre_mix[static_cast<size_t>(row) * static_cast<size_t>(hc) + threadIdx.x] =
        (threadIdx.x == 0) ? 1.0f : 0.0f;
  }
}

// Wave32 dense linear y = x @ W^T (8 outputs per block, 1 wave per output col, SCRATCH=0).
__global__ void __launch_bounds__(256)
Dsv41DenseLinearKernel(const float* __restrict__ x, const float* __restrict__ w, int rows, int in_dim, int out_dim,
                       int round_bf16, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = static_cast<int>(blockIdx.y);
  const int o = static_cast<int>(blockIdx.x) * 8 + wave;
  if (row >= rows || o >= out_dim) return;
  const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
  const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) {
    acc = fmaf(xr[i], wr[i], acc);
  }
  acc = Dsv41WaveSum(acc);
  if (lane == 0) {
    out[static_cast<size_t>(row) * static_cast<size_t>(out_dim) + o] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// In-place block-32 FP8 E4M3FN + UE8M0 activation quant+dequant (matches ActQuantFp8Ue8m0Inplace).
__global__ void __launch_bounds__(256)
Dsv41ActQuantFp8Ue8m0Kernel(float* __restrict__ x, int total_blocks) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int blk = static_cast<int>(blockIdx.x) * 8 + wave;
  if (blk >= total_blocks) return;
  float* p = x + static_cast<size_t>(blk) * 32u;
  const float v = p[lane];
  const float amax = fmaxf(1e-4f, Dsv41WaveMax(fabsf(v)));
  const float scale = Dsv41FastRoundPow2Scale(amax * (1.0f / 448.0f));
  const float clamped = fminf(fmaxf(v / scale, -448.0f), 448.0f);
  const float q = Dsv41F8E4M3FnToF32(Dsv41F32ToF8E4M3Fn(clamped));
  p[lane] = Dsv41RoundBf16(q * scale);
}

// In-place block-16 (scale_e4m3=1) or block-32 (scale_e4m3=0) FP4 E2M1FN quant+dequant (matches Fp4ActQuantInplace).
__global__ void __launch_bounds__(256)
Dsv41Fp4ActQuantKernel(float* __restrict__ x, int total_elems, int block_size, int scale_e4m3) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int base = (static_cast<int>(blockIdx.x) * 8 + wave) * 32;
  if (base >= total_elems) return;
  const int idx = base + lane;
  const float v = (idx < total_elems) ? x[idx] : 0.0f;
  const float min_amax = scale_e4m3 ? (6.0f * 0.001953125f) : (6.0f * 1.17549435e-38f);
  float amax = fmaxf(min_amax, fabsf(v));
  if (block_size == 16) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
  } else {
    amax = fmaxf(min_amax, Dsv41WaveMax(fabsf(v)));
  }
  const float scale = scale_e4m3 ? Dsv41F8E4M3FnToF32(Dsv41F32ToF8E4M3Fn(amax * (1.0f / 6.0f)))
                                 : Dsv41FastRoundPow2Scale(amax * (1.0f / 6.0f));
  if (idx < total_elems) {
    const float clamped = fminf(fmaxf(v / scale, -6.0f), 6.0f);
    const float q = Dsv41QuantDequantFp4(clamped);
    x[idx] = Dsv41RoundBf16(q * scale);
  }
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (rms_norm_eps = 1e-20)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41RmsNormKernel(const float* x, const float* __restrict__ w, int rows, int dim, float eps,
                   int round_bf16, float* out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float s_red[8];
  const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float* yr = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float mean_sq = Dsv41BlockSum256(sq, s_red) / static_cast<float>(dim);
  const float rstd = rsqrtf(mean_sq + eps);
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    const float v = xr[i] * rstd * w[i];
    yr[i] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

// ---------------------------------------------------------------------------
// 2. Shifted 4-Stream Hyper-Connections (Mixes + Sinkhorn, Pre, Post)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41HcMixesSinkhornKernel(const float* __restrict__ streams, const float* __restrict__ hc_fn,
                           const float* __restrict__ hc_scale, const float* __restrict__ hc_base, int rows, int hc,
                           int dim, int sinkhorn_iters, float hc_eps, float norm_eps, float* __restrict__ out_pre,
                           float* __restrict__ out_post, float* __restrict__ out_comb) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || hc <= 0 || hc > 4) return;
  const int flat = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const float* xr = streams + static_cast<size_t>(row) * static_cast<size_t>(flat);

  __shared__ float s_red[8];
  __shared__ float s_mix[32];  // hc <= 4 => mix_hc <= 24
  __shared__ float s_comb[16];

  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(flat) + norm_eps);

  for (int m = 0; m < mix_hc; ++m) {
    const float* fn_row = hc_fn + static_cast<size_t>(m) * static_cast<size_t>(flat);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
      acc = fmaf(xr[i], fn_row[i], acc);
    }
    const float dot = Dsv41BlockSum256(acc, s_red) * rstd;
    if (threadIdx.x == 0) s_mix[m] = dot;
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    float* pre = out_pre + static_cast<size_t>(row) * static_cast<size_t>(hc);
    float* post = out_post + static_cast<size_t>(row) * static_cast<size_t>(hc);
    for (int j = 0; j < hc; ++j) {
      pre[j] = 1.0f / (1.0f + __expf(-(s_mix[j] * sc0 + hc_base[j]))) + hc_eps;
      post[j] = 2.0f / (1.0f + __expf(-(s_mix[j + hc] * sc1 + hc_base[j + hc])));
    }
    for (int j = 0; j < hc; ++j) {
      float rmax = -INFINITY;
      for (int k = 0; k < hc; ++k) {
        const int idx = j * hc + k;
        const float v = s_mix[2 * hc + idx] * sc2 + hc_base[2 * hc + idx];
        s_comb[idx] = v;
        rmax = fmaxf(rmax, v);
      }
      float rsum = 0.0f;
      for (int k = 0; k < hc; ++k) {
        const float e = __expf(s_comb[j * hc + k] - rmax);
        s_comb[j * hc + k] = e;
        rsum += e;
      }
      const float inv_r = 1.0f / rsum;
      for (int k = 0; k < hc; ++k) s_comb[j * hc + k] = s_comb[j * hc + k] * inv_r + hc_eps;
    }
    for (int k = 0; k < hc; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
      const float inv_c = 1.0f / (csum + hc_eps);
      for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int j = 0; j < hc; ++j) {
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) rsum += s_comb[j * hc + k];
        const float inv_r = 1.0f / (rsum + hc_eps);
        for (int k = 0; k < hc; ++k) s_comb[j * hc + k] *= inv_r;
      }
      for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
        const float inv_c = 1.0f / (csum + hc_eps);
        for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
      }
    }
    float* comb = out_comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
    for (int i = 0; i < hc * hc; ++i) comb[i] = s_comb[i];
  }
}

__global__ void __launch_bounds__(256)
Dsv41HcPreMixKernel(const float* __restrict__ streams, const float* __restrict__ pre_mix, int rows, int hc, int dim,
                    int round_bf16, float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float* pm = pre_mix + static_cast<size_t>(row) * static_cast<size_t>(hc);
  float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc = fmaf(pm[c], sr[c * dim + d], acc);
    dst[d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// Matches model.py line 967: y[k, d] = post[k] * sub[d] + sum_j comb[j, k] * residual[j, d].
__global__ void __launch_bounds__(256)
Dsv41HcPostResKernel(const float* __restrict__ sublayer, const float* __restrict__ residual,
                     const float* __restrict__ post, const float* __restrict__ comb, int rows, int hc, int dim,
                     int round_bf16, float* __restrict__ out_streams) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int k = idx - row * hc;
  if (row >= rows) return;
  const float* sub = sublayer + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* res = residual + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float pk = post[static_cast<size_t>(row) * static_cast<size_t>(hc) + k];
  const float* cm = comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
  float* dst = out_streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + k) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = pk * sub[d];
    for (int j = 0; j < hc; ++j) acc = fmaf(cm[j * hc + k], res[j * dim + d], acc);
    dst[d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 3. Adjacent-Pair Complex RoPE (Forward and Inverse) on Trailing rope_dim
// ---------------------------------------------------------------------------

// On-the-fly FP64-phase-reduced adjacent-pair RoPE (uses 256 B inv_freq instead of 512 MiB cos/sin tables).
__global__ void __launch_bounds__(128)
Dsv41RopeAdjacentKernel(float* __restrict__ x, const double* __restrict__ freqs, const int* __restrict__ positions,
                        int rows, int n_heads, int head_dim, int rope_dim, int inverse, int round_bf16) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = b / n_heads;
  const int h = b - row * n_heads;
  if (row >= rows) return;
  const int half = rope_dim >> 1;
  const double pos = static_cast<double>(positions[row]);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  float* vec = x + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim) +
               (head_dim - rope_dim);
  for (int i = static_cast<int>(threadIdx.x); i < half; i += 128) {
    const double raw = pos * freqs[i];
    const double red = raw - rint(raw * kInvTwoPi) * kTwoPi;
    float sv = 0.0f;
    float cv = 1.0f;
    sincosf(static_cast<float>(red), &sv, &cv);
    if (inverse) sv = -sv;
    const float xr = vec[2 * i];
    const float xi = vec[2 * i + 1];
    const float yr = xr * cv - xi * sv;
    const float yi = xr * sv + xi * cv;
    vec[2 * i] = round_bf16 ? Dsv41RoundBf16(yr) : yr;
    vec[2 * i + 1] = round_bf16 ? Dsv41RoundBf16(yi) : yi;
  }
}

// ---------------------------------------------------------------------------
// 4. Ratio-r Compressor Softmax Pooling + RMSNorm & Window Ring Helpers
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41CompressorPoolKernel(const float* __restrict__ kv_in, const float* __restrict__ score_in,
                          const float* __restrict__ norm_w, int n_groups, int ratio, int head_dim, float eps,
                          int round_bf16, float* __restrict__ out) {
  const int grp = static_cast<int>(blockIdx.x);
  if (grp >= n_groups) return;
  __shared__ float s_red[8];
  const float* kv_g = kv_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  const float* sc_g = score_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  float* dst = out + static_cast<size_t>(grp) * static_cast<size_t>(head_dim);

  float sq = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    float smax = sc_g[d];
    for (int r = 1; r < ratio; ++r) smax = fmaxf(smax, sc_g[r * head_dim + d]);
    float ssum = 0.0f;
    float pooled = 0.0f;
    for (int r = 0; r < ratio; ++r) {
      const float ew = __expf(sc_g[r * head_dim + d] - smax);
      ssum += ew;
      pooled = fmaf(ew, kv_g[r * head_dim + d], pooled);
    }
    const float v = round_bf16 ? Dsv41RoundBf16(pooled / ssum) : (pooled / ssum);
    dst[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(head_dim) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    const float v = dst[d] * rstd * norm_w[d];
    dst[d] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

// Writes `rows` window KV entries into ring buffer at `(start_pos + t) % W`, optionally snapping prior rows
// into chronological `out_bank` before overwriting (for chunked prefill start_pos > 0, rows > 1).
__global__ void __launch_bounds__(256)
Dsv41WindowRingCopyKernel(const float* __restrict__ ring, int start_pos, int prev_len, int window_size, int head_dim,
                          float* __restrict__ out_bank) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= prev_len) return;
  const int prev_first = start_pos - prev_len;
  const int slot = (prev_first + i) % window_size;
  const float* src = ring + static_cast<size_t>(slot) * static_cast<size_t>(head_dim);
  float* dst = out_bank + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) dst[d] = src[d];
}

// Race-free ring write: when rows > window_size, only the trailing `keep = min(rows, window_size)` rows
// belong in the ring buffer so every ring slot is written by at most one block.
__global__ void __launch_bounds__(256)
Dsv41WindowRingWriteKernel(const float* __restrict__ cur_kv, int start_pos, int rows, int window_size, int head_dim,
                           float* __restrict__ ring) {
  const int keep = (rows < window_size) ? rows : window_size;
  const int i = static_cast<int>(blockIdx.x);
  if (i >= keep) return;
  const int t = (rows - keep) + i;
  const int slot = (start_pos + t) % window_size;
  const float* src = cur_kv + static_cast<size_t>(t) * static_cast<size_t>(head_dim);
  float* dst = ring + static_cast<size_t>(slot) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) dst[d] = src[d];
}

// ---------------------------------------------------------------------------
// 5. Sparse Multi-Head Attention with attn_sink (Single-Bank & Split-Bank)
// ---------------------------------------------------------------------------

// One block (256 threads = 8 waves) per (token, head) pair; head_dim <= 512.
__global__ void __launch_bounds__(256)
Dsv41SparseAttnKernel(const float* __restrict__ q, const float* __restrict__ kv_bank,
                      const float* __restrict__ attn_sink, const int* __restrict__ topk_idxs, int rows, int n_heads,
                      int head_dim, int n_topk, float scale, float* __restrict__ out) {
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  __shared__ float s_red[8];
  __shared__ float s_q[512];
  __shared__ float s_acc[512];

  const float* qh = q + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(n_topk);

  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    s_q[d] = qh[d];
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float max_s = attn_sink[h];
  float sum_exp = 1.0f;

  for (int t = 0; t < n_topk; ++t) {
    const int kv_idx = idxs[t];
    if (kv_idx < 0) continue;
    const float* kv = kv_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(head_dim);
    float part = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      part = fmaf(s_q[d], kv[d], part);
    }
    const float score = Dsv41BlockSum256(part, s_red) * scale;
    const float new_max = fmaxf(max_s, score);
    const float corr = __expf(max_s - new_max);
    const float w = __expf(score - new_max);
    sum_exp = sum_exp * corr + w;
    max_s = new_max;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      s_acc[d] = fmaf(w, kv[d], s_acc[d] * corr);
    }
    __syncthreads();
  }

  const float inv_sum = 1.0f / sum_exp;
  float* oh = out + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    oh[d] = s_acc[d] * inv_sum;
  }
}

// Zero-copy split-bank sparse attention: kv_idx < win_bank_len reads FP32 win_bank,
// else reads compact BF16 comp_bank[kv_idx - win_bank_len].
__global__ void __launch_bounds__(256)
Dsv41SparseAttnSplitKernel(const float* __restrict__ q, const float* __restrict__ win_bank, int win_bank_len,
                           const uint16_t* __restrict__ comp_bank, const float* __restrict__ attn_sink,
                           const int* __restrict__ topk_idxs, int rows, int n_heads, int head_dim, int n_topk,
                           float scale, int round_bf16, float* __restrict__ out) {
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  __shared__ float s_red[8];
  __shared__ float s_q[512];
  __shared__ float s_acc[512];

  const float* qh = q + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(n_topk);

  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    s_q[d] = qh[d];
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float max_s = attn_sink[h];
  float sum_exp = 1.0f;
  for (int t = 0; t < n_topk; ++t) {
    const int kv_idx = idxs[t];
    if (kv_idx < 0) continue;
    const bool from_win = (kv_idx < win_bank_len);
    const float* kv_f32 = from_win ? (win_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(head_dim)) : nullptr;
    const uint16_t* kv_bf =
        from_win ? nullptr : (comp_bank + static_cast<size_t>(kv_idx - win_bank_len) * static_cast<size_t>(head_dim));
    float part = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      const float kv_val = from_win ? kv_f32[d] : Dsv41Bf16BitsToF32(kv_bf[d]);
      part = fmaf(s_q[d], kv_val, part);
    }
    const float score = Dsv41BlockSum256(part, s_red) * scale;
    const float new_max = fmaxf(max_s, score);
    const float corr = __expf(max_s - new_max);
    const float w = __expf(score - new_max);
    sum_exp = sum_exp * corr + w;
    max_s = new_max;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      const float kv_val = from_win ? kv_f32[d] : Dsv41Bf16BitsToF32(kv_bf[d]);
      s_acc[d] = fmaf(w, kv_val, s_acc[d] * corr);
    }
    __syncthreads();
  }

  const float inv_sum = 1.0f / sum_exp;
  float* oh = out + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    const float v = s_acc[d] * inv_sum;
    oh[d] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

// ---------------------------------------------------------------------------
// 6. Two-Level Sparse Indexer: Multi-Head ReLU Scoring + Level-1 Candidate Mask
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41IndexerScoreKernel(const float* __restrict__ q_idx, const float* __restrict__ head_w,
                        const uint16_t* __restrict__ k_cache, const int* __restrict__ comp_lens,
                        const uint8_t* __restrict__ cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                        float w_scale, float* __restrict__ out_scores) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x);
  if (row >= rows || c >= end_comp) return;
  const int clen = comp_lens[row];
  const uint8_t allowed =
      (cand_mask == nullptr) ? 1u : cand_mask[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c];
  if (c >= clen || allowed == 0u) {
    if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c] = -INFINITY;
    return;
  }
  __shared__ float s_red[8];
  const float* qr = q_idx + static_cast<size_t>(row) * static_cast<size_t>(n_heads * head_dim);
  const float* wr = head_w + static_cast<size_t>(row) * static_cast<size_t>(n_heads);
  const uint16_t* kc = k_cache + static_cast<size_t>(c) * static_cast<size_t>(head_dim);

  float acc = 0.0f;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  for (int h = wave; h < n_heads; h += 8) {
    const float* qh = qr + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], Dsv41Bf16BitsToF32(kc[d]), dot);
    dot = Dsv41WaveSum(dot);
    if (lane == 0 && dot > 0.0f) acc = fmaf(dot, wr[h] * w_scale, acc);
  }
  const float total = Dsv41BlockSum256(acc, s_red);
  if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c] = total;
}

// Level-1 block amax + newest-block +inf pinning.
__global__ void __launch_bounds__(256)
Dsv41CandidateBlockMaxKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens, int rows,
                             int end_comp, int block_size, float* __restrict__ out_bscores) {
  const int num_blocks = (end_comp + block_size - 1) / block_size;
  const int row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= rows || b >= num_blocks) return;
  const int clen = comp_lens[row];
  const int last = (clen > 0) ? ((clen - 1) / block_size) : -1;
  if (b == last) {
    out_bscores[static_cast<size_t>(row) * static_cast<size_t>(num_blocks) + b] = INFINITY;
    return;
  }
  const float* sr = scores + static_cast<size_t>(row) * static_cast<size_t>(end_comp);
  const int p0 = b * block_size;
  const int p1 = (p0 + block_size < end_comp) ? (p0 + block_size) : end_comp;
  float best = -INFINITY;
  for (int p = p0; p < p1; ++p) best = fmaxf(best, sr[p]);
  out_bscores[static_cast<size_t>(row) * static_cast<size_t>(num_blocks) + b] = best;
}

// ---------------------------------------------------------------------------
// 7. Engram Per-HC-Copy Gated Injection
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41EngramGateKernel(float* __restrict__ streams, const float* __restrict__ key, const float* __restrict__ value,
                      const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                      const uint8_t* __restrict__ token_mask, int rows, int hc, int dim, float eps, int round_bf16) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int c = idx - row * hc;
  if (row >= rows) return;
  if (token_mask != nullptr && token_mask[row] == 0u) return;

  __shared__ float s_red[8];
  // key/value packed inside engram_kv [row, (hc+1)*dim] when key/value point into strided buffer:
  // callers pass key = engram_kv (stride (hc+1)*dim) or compact key [rows, hc*dim] and value [rows, dim].
  // Here key has stride (hc * dim) and value has stride dim.
  float* hc_ptr = streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* kc_ptr = key + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* val_ptr = value + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* qw = q_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* kw = k_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);

  float h_sq = 0.0f;
  float k_sq = 0.0f;
  float dot = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float hv = hc_ptr[d];
    const float kv = kc_ptr[d];
    h_sq = fmaf(hv, hv, h_sq);
    k_sq = fmaf(kv, kv, k_sq);
    dot = fmaf(hv * (qw[d] * kw[d]), kv, dot);
  }
  const float sum_h = Dsv41BlockSum256(h_sq, s_red);
  const float sum_k = Dsv41BlockSum256(k_sq, s_red);
  const float sum_d = Dsv41BlockSum256(dot, s_red);
  const float rstd = rsqrtf(sum_h / static_cast<float>(dim) + eps) * rsqrtf(sum_k / static_cast<float>(dim) + eps);
  const float ndot = sum_d * rstd * rsqrtf(static_cast<float>(dim));
  const float mag = sqrtf(fmaxf(fabsf(ndot), 1e-6f));
  const float signed_sq = copysignf(mag, ndot);
  const float gate = 1.0f / (1.0f + __expf(-signed_sq));

  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float out_v = fmaf(gate, val_ptr[d], hc_ptr[d]);
    hc_ptr[d] = round_bf16 ? Dsv41RoundBf16(out_v) : out_v;
  }
}

// Same Engram gate directly on interleaved engram_kv[row, (hc+1), dim] (key = 0..hc-1, value = hc).
__global__ void __launch_bounds__(256)
Dsv41EngramGatePackedKernel(float* __restrict__ streams, const float* __restrict__ engram_kv,
                            const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                            const uint8_t* __restrict__ token_mask, int rows, int hc, int dim, float eps,
                            int round_bf16) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int c = idx - row * hc;
  if (row >= rows) return;
  if (token_mask != nullptr && token_mask[row] == 0u) return;

  __shared__ float s_red[8];
  float* hc_ptr = streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* row_kv = engram_kv + static_cast<size_t>(row) * static_cast<size_t>((hc + 1) * dim);
  const float* kc_ptr = row_kv + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* val_ptr = row_kv + static_cast<size_t>(hc) * static_cast<size_t>(dim);
  const float* qw = q_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* kw = k_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);

  float h_sq = 0.0f;
  float k_sq = 0.0f;
  float dot = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float hv = hc_ptr[d];
    const float kv = kc_ptr[d];
    h_sq = fmaf(hv, hv, h_sq);
    k_sq = fmaf(kv, kv, k_sq);
    dot = fmaf(hv * (qw[d] * kw[d]), kv, dot);
  }
  const float sum_h = Dsv41BlockSum256(h_sq, s_red);
  const float sum_k = Dsv41BlockSum256(k_sq, s_red);
  const float sum_d = Dsv41BlockSum256(dot, s_red);
  const float rstd = rsqrtf(sum_h / static_cast<float>(dim) + eps) * rsqrtf(sum_k / static_cast<float>(dim) + eps);
  const float ndot = sum_d * rstd * rsqrtf(static_cast<float>(dim));
  const float mag = sqrtf(fmaxf(fabsf(ndot), 1e-6f));
  const float signed_sq = copysignf(mag, ndot);
  const float gate = 1.0f / (1.0f + __expf(-signed_sq));

  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float out_v = fmaf(gate, val_ptr[d], hc_ptr[d]);
    hc_ptr[d] = round_bf16 ? Dsv41RoundBf16(out_v) : out_v;
  }
}

// ---------------------------------------------------------------------------
// 8. MoE Routing (sqrtsoftplus + noaux_tc), Clamped SwiGLU, Reduce-Add
// ---------------------------------------------------------------------------

// Scoring + top-k selection for up to 512 experts per row (384 for V4.1 backbone, 128 for DSpark).
// scoring_mode: 0 = sqrtsoftplus, 1 = sigmoid, 2 = softmax.
__global__ void __launch_bounds__(256)
Dsv41MoeGateKernel(const float* __restrict__ logits, const float* __restrict__ bias,
                   const float* __restrict__ bias_vl, const uint8_t* __restrict__ image_mask, int rows, int n_experts,
                   int topk, float gate_temp, float route_scale, int norm_topk_prob, int scoring_mode,
                   int* __restrict__ out_indices, float* __restrict__ out_weights) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || n_experts <= 0 || n_experts > 512 || topk <= 0 || topk > n_experts || !(gate_temp > 0.0f)) return;
  __shared__ float s_scores[512];
  __shared__ float s_sel[512];
  __shared__ uint8_t s_used[512];
  __shared__ int s_best_idx[8];
  __shared__ float s_best_val[8];

  const float* lr = logits + static_cast<size_t>(row) * static_cast<size_t>(n_experts);
  const bool use_vl = (image_mask != nullptr && image_mask[row] != 0u && bias_vl != nullptr);
  const float* br = use_vl ? bias_vl : bias;
  const float inv_temp = 1.0f / gate_temp;

  if (scoring_mode == 2) {
    float lmax = -INFINITY;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      if (!isnan(z)) lmax = fmaxf(lmax, z);
    }
    const int lane0 = threadIdx.x & 31;
    const int wave0 = threadIdx.x >> 5;
    lmax = Dsv41WaveMax(lmax);
    if (lane0 == 0) s_best_val[wave0] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
      float gm = -INFINITY;
      for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_best_val[w]);
      s_best_val[0] = gm;
    }
    __syncthreads();
    const float gmax = s_best_val[0];
    float lsum = 0.0f;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      const float ex = isnan(z) ? 0.0f : __expf(z - gmax);
      s_scores[e] = ex;
      lsum += ex;
    }
    const float inv_s = 1.0f / (Dsv41BlockSum256(lsum, s_best_val) + 1e-20f);
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float sc = s_scores[e] * inv_s;
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  } else {
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      float sc = 0.0f;
      if (scoring_mode == 1) {
        sc = 1.0f / (1.0f + __expf(-z));
      } else {
        const float sp = (z > 20.0f) ? z : log1pf(__expf(z));
        sc = sqrtf(fmaxf(sp, 0.0f));
      }
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  int* dst_idx = out_indices + static_cast<size_t>(row) * static_cast<size_t>(topk);
  float* dst_w = out_weights + static_cast<size_t>(row) * static_cast<size_t>(topk);

  float wsum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -INFINITY;
    int best_e = n_experts;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      if (s_used[e] != 0u) continue;
      const float v = s_sel[e];
      if (isnan(v)) continue;
      if (best_e >= n_experts || v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int oe = __shfl_xor(best_e, off);
      if (oe < n_experts && (best_e >= n_experts || ov > best_v || (ov == best_v && oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_best_val[wave] = best_v;
      s_best_idx[wave] = best_e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = -INFINITY;
      int ge = n_experts;
      for (int w = 0; w < 8; ++w) {
        if (s_best_idx[w] < n_experts &&
            (ge >= n_experts || s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < ge))) {
          gv = s_best_val[w];
          ge = s_best_idx[w];
        }
      }
      if (ge < n_experts) {
        dst_idx[k] = ge;
        const float raw_w = s_scores[ge];
        dst_w[k] = raw_w;
        wsum += raw_w;
        s_used[ge] = 1u;
      } else {
        dst_idx[k] = -1;
        dst_w[k] = 0.0f;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float inv = (norm_topk_prob && topk > 1) ? (route_scale / (wsum + 1e-20f)) : route_scale;
    for (int k = 0; k < topk; ++k) dst_w[k] *= inv;
  }
}

__global__ void __launch_bounds__(256)
Dsv41SwigluClampedKernel(const float* __restrict__ gate, const float* __restrict__ up,
                         const float* __restrict__ route_w, int rows, int inter_dim, float limit, int round_bf16,
                         float* __restrict__ out) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(inter_dim) + i;
    float gv = gate[idx];
    float uv = up[idx];
    if (limit > 0.0f) {
      uv = fminf(fmaxf(uv, -limit), limit);
      gv = fminf(gv, limit);
    }
    const float silu = gv / (1.0f + __expf(-gv));
    const float rw = (route_w != nullptr) ? route_w[row] : 1.0f;
    const float v = rw * silu * uv;
    out[idx] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

__global__ void __launch_bounds__(256)
Dsv41MoeReduceAddKernel(const float* __restrict__ exp_out, const float* __restrict__ shared_out, int rows, int topk,
                        int dim, int round_bf16, float* __restrict__ out) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
      acc += exp_out[(static_cast<size_t>(row) * static_cast<size_t>(topk) + k) * static_cast<size_t>(dim) + d];
    }
    if (shared_out != nullptr) acc += shared_out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d];
    out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 9. EXL3 mul1 Input/Output Transforms, Decode GEMV (K=1.5..8), Prefill WMMA,
//    Channel-Staggered Fused K=1.5/K=2.0 MoE GEMV, and Grouped MoE WMMA
//    (reuses engine/exl3/ with ZERO format-seam violations!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41Exl3InTransformKernel(const float* __restrict__ src, const __half* __restrict__ in_scale, int rows, int in_dim,
                           __half* __restrict__ xh) {
  const int blk_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};
  __half sc[4];
  crucible::LinScaleLane(in_scale, c0, sc);
  float v[4];
  crucible::LinInLane<false, true>(s, sc, v);
  __half* dst = xh + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
}

__global__ void __launch_bounds__(256)
Dsv41Exl3OutTransformKernel(const float* __restrict__ partial, const __half* __restrict__ out_scale, int rows,
                            int out_dim, int splits, int round_bf16, float* __restrict__ dst) {
  const int blk_per_row = out_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int sp = 0; sp < splits; ++sp) {
    const float* p =
        partial + (static_cast<size_t>(sp) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * out_dim + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += p[i];
  }
  __half sc[4];
  crucible::LinScaleLane(out_scale, c0, sc);
  float v[4];
  crucible::LinOutLane<true>(acc, sc, v);
  float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
}

// Per-slot MoE EXL3 input transform reading in_scale from experts[ids[slot]] directly on device.
// is_down == 0: transforms src[slot / topk] with w1.in_scale -> xh_a[slot] and w3.in_scale -> xh_b[slot].
// is_down == 1: transforms src[slot] with w2.in_scale -> xh_a[slot].
__global__ void __launch_bounds__(256)
Dsv41MoeExl3InTransformKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                              const float* __restrict__ src, int total_slots, int topk, int in_dim, int is_down,
                              __half* __restrict__ xh_a, __half* __restrict__ xh_b) {
  const size_t blk_per_row = static_cast<size_t>(in_dim >> 7);
  const size_t w = static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(threadIdx.x >> 5);
  if (w >= static_cast<size_t>(total_slots) * blk_per_row) return;
  const int slot = static_cast<int>(w / blk_per_row);
  const int blk = static_cast<int>(w - static_cast<size_t>(slot) * blk_per_row);
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) return;
  const int src_row = is_down ? slot : (slot / topk);
  const float* sr = src + static_cast<size_t>(src_row) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};

  if (is_down) {
    const Dsv41DeviceLinear lin = experts[e].w2;
    if (!lin.IsExl3()) return;
    __half sc[4];
    crucible::LinScaleLane(Dsv41UniformPtr(lin.in_scale), c0, sc);
    float v[4];
    crucible::LinInLane<false, true>(s, sc, v);
    __half* dst = xh_a + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
  } else {
    const Dsv41DeviceLinear l1 = experts[e].w1;
    const Dsv41DeviceLinear l3 = experts[e].w3;
    if (l1.IsExl3()) {
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l1.in_scale), c0, sc);
      float v[4];
      crucible::LinInLane<false, true>(s, sc, v);
      __half* dst = xh_a + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
    }
    if (l3.IsExl3()) {
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l3.in_scale), c0, sc);
      float v[4];
      crucible::LinInLane<false, true>(s, sc, v);
      __half* dst = xh_b + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
    }
  }
}

// Per-slot MoE EXL3 output transform (WHT128 + out_scale + optional BF16 rounding).
__global__ void __launch_bounds__(256)
Dsv41MoeExl3OutTransformKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                               const float* __restrict__ part_a, const float* __restrict__ part_b, int total_slots,
                               int out_dim, int is_down, int round_bf16, float* __restrict__ dst_a,
                               float* __restrict__ dst_b) {
  const size_t blk_per_row = static_cast<size_t>(out_dim >> 7);
  const size_t w = static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(threadIdx.x >> 5);
  if (w >= static_cast<size_t>(total_slots) * blk_per_row) return;
  const int slot = static_cast<int>(w / blk_per_row);
  const int blk = static_cast<int>(w - static_cast<size_t>(slot) * blk_per_row);
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) {
    float* out_a = dst_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) out_a[i] = 0.0f;
    if (!is_down && dst_b != nullptr) {
      float* out_b = dst_b + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out_b[i] = 0.0f;
    }
    return;
  }

  if (is_down) {
    const Dsv41DeviceLinear lin = experts[e].w2;
    if (!lin.IsExl3()) return;
    const float* p = part_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
    float acc[4] = {p[0], p[1], p[2], p[3]};
    __half sc[4];
    crucible::LinScaleLane(Dsv41UniformPtr(lin.out_scale), c0, sc);
    float v[4];
    crucible::LinOutLane<true>(acc, sc, v);
    float* out = dst_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
  } else {
    const Dsv41DeviceLinear l1 = experts[e].w1;
    const Dsv41DeviceLinear l3 = experts[e].w3;
    if (l1.IsExl3()) {
      const float* p = part_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
      float acc[4] = {p[0], p[1], p[2], p[3]};
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l1.out_scale), c0, sc);
      float v[4];
      crucible::LinOutLane<true>(acc, sc, v);
      float* out = dst_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
    }
    if (l3.IsExl3()) {
      const float* p = part_b + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
      float acc[4] = {p[0], p[1], p[2], p[3]};
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l3.out_scale), c0, sc);
      float v[4];
      crucible::LinOutLane<true>(acc, sc, v);
      float* out = dst_b + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
    }
  }
}

// Multi-row exact EXL3 mul1 GEMV supporting K=15 (1.5 bpw), 2, 25, 3, 35, 4, 5, 6, 7, 8.
// Processes a = 0..A-1 in strict ascending order for 0-ULP parity across rows == 1 and verify batches (exact mode).
// Grid: (out_dim / 128, rows), Block: 256 (8 waves, 16 output cols per wave).
template <int K>
__global__ void __launch_bounds__(256)
Dsv41Exl3GemvKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                    float* __restrict__ partial) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x) * 8 + wave;
  if (b * 16 >= out_dim) return;
  const int A = in_dim >> 4;
  constexpr int T = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K >= 5 && K != 15 && K != 25);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(tiles + static_cast<size_t>(b) * static_cast<size_t>(A) * T,
                           static_cast<uint32_t>(static_cast<size_t>(A) * T * 4));
  const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row) * static_cast<size_t>(in_dim));

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int a = 0; a < A; ++a) {
    const int so = a * T * 4;
    const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
    const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
    __half2 P[4];
    crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
    const uint32_t xa = xg[a * 8 + q];
    const uint32_t xb = xg[a * 8 + 4 + q];
    const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
    const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
    acc0 = crucible::Dot2(P[0], ha, acc0);
    acc0 = crucible::Dot2(P[1], hb, acc0);
    acc1 = crucible::Dot2(P[2], ha, acc1);
    acc1 = crucible::Dot2(P[3], hb, acc1);
  }

  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);
  if (q == 0) {
    const int c0 = lane >> 2;
    float* dst = partial + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
    dst[b * 16 + c0] = acc0;
    dst[b * 16 + c0 + 8] = acc1;
  }
}

// Multi-row EXL3 mul1 WMMA prefill GEMM (RM=2, 32 rows x 64 cols per block, K=15, 2, 25, 3, 35, 4..8).
template <int K>
__global__ void __launch_bounds__(128)
Dsv41Exl3PrefillGemmKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                           int rows, float* __restrict__ partial) {
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  crucible::Exl3GemmJob j{};
  j.tiles = tiles;
  j.x = xh;
  j.partial = partial;
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = rows;
  j.S = 1;
  j.K = K;
  j.Xrows = rows;
  j.front_s = 0;

  crucible::Exl3GemmItem it{};
  it.job = 0;
  it.s = 0;
  it.m0 = static_cast<int>(blockIdx.y) * 32;
  it.b0 = static_cast<int>(blockIdx.x) * 4;

  crucible::Exl3GemmBody<K, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

// Exact MoE EXL3 GEMV over device-resident experts[ids[slot]] for K in {15, 2, 25, 3, 35, 4..8}.
// Strict ascending a = 0..A-1 accumulation order: 0-ULP contract under exact mode!
// Grid: (out_dim / 128, min(total_slots * (is_down ? 1 : 2), 65535)), Block: 256 (grid-strided over y).
template <int K>
__global__ void __launch_bounds__(256)
Dsv41MoeExactGemvKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids, int total_slots,
                        const __half* __restrict__ xh_a, const __half* __restrict__ xh_b, int in_dim, int out_dim,
                        int is_down, float* __restrict__ part_a, float* __restrict__ part_b) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = static_cast<int>(blockIdx.x) * 8 + wave;
  if (b * 16 >= out_dim) return;

  const int A = in_dim >> 4;
  constexpr int T = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K >= 5 && K != 15 && K != 25);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const size_t total_y = static_cast<size_t>(total_slots) * (is_down ? 1u : 2u);
  for (size_t y_idx = static_cast<size_t>(blockIdx.y); y_idx < total_y; y_idx += static_cast<size_t>(gridDim.y)) {
    const int slot = static_cast<int>(is_down ? y_idx : (y_idx >> 1));
    const int z = is_down ? 0 : static_cast<int>(y_idx & 1u);
    if (slot >= total_slots) continue;

    const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
    if (e < 0) continue;
    const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
    if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) continue;

    const __amdgpu_buffer_rsrc_t rs =
        crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * T,
                             static_cast<uint32_t>(static_cast<size_t>(A) * T * 4));
    const __half* xh_ptr = Dsv41UniformPtr((z == 0) ? xh_a : xh_b);
    const uint32_t* xg =
        reinterpret_cast<const uint32_t*>(xh_ptr + static_cast<size_t>(slot) * static_cast<size_t>(in_dim));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int a = 0; a < A; ++a) {
      const int so = a * T * 4;
      const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
      const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
      const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
      const uint32_t xa = xg[a * 8 + q];
      const uint32_t xb = xg[a * 8 + 4 + q];
      const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
      const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
      acc0 = crucible::Dot2(P[0], ha, acc0);
      acc0 = crucible::Dot2(P[1], hb, acc0);
      acc1 = crucible::Dot2(P[2], ha, acc1);
      acc1 = crucible::Dot2(P[3], hb, acc1);
    }
    acc0 += __shfl_xor(acc0, 1);
    acc0 += __shfl_xor(acc0, 2);
    acc1 += __shfl_xor(acc1, 1);
    acc1 += __shfl_xor(acc1, 2);
    if (q == 0) {
      const int c0 = lane >> 2;
      float* dst = ((z == 0) ? part_a : part_b) + static_cast<size_t>(slot) * static_cast<size_t>(out_dim);
      dst[b * 16 + c0] = acc0;
      dst[b * 16 + c0 + 8] = acc1;
    }
  }
}

// Channel-staggered persistent zero-barrier fused K=1.5 (15) and K=2.0 (2) top-k MoE decode GEMV.
// Disabled in exact mode! Breaks power-of-two column-stride LPDDR5X channel camping via physical
// (wave, grp, z, expert) chunk staggering over 8-tile (128-element) LDS-staged chunks with zero w2 loads. SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(256)
Dsv41MoeStaggeredGemvKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids, int total_slots,
                            const __half* __restrict__ xh_a, const __half* __restrict__ xh_b, int in_dim, int out_dim,
                            int is_down, float* __restrict__ part_a, float* __restrict__ part_b) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K == 15 || K == 2);
  constexpr int kT = crucible::TileDwords(K);  // 12 for K=1.5, 16 for K=2.0
  constexpr int kChunk = 8;                    // 8 tiles = 128 elements (exact EXL3 Hadamard block)
  constexpr int kChunkDwords = kChunk * kT;    // 96 (K=1.5) or 128 (K=2.0) dwords/wave
  constexpr int kChunkBytes = kChunkDwords * 4;
  constexpr int kXChunkDwords = kChunk * 8;    // 64 dwords = 32 * uint2
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];   // 3 KiB (K=1.5) or 4 KiB (K=2.0)
  alignas(16) __shared__ uint32_t s_xs[8 * kXChunkDwords];  // 2 KiB

  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int total_tasks = total_slots * n_mat * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 3;
  if (n_chunks <= 0 || (A & 7) != 0) return;

  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;

  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  uint32_t* xs_wave = s_xs + wave * kXChunkDwords;
  B64u2* xs_dst = reinterpret_cast<B64u2*>(xs_wave);

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int mat_grp = n_mat * n_groups;
    const int slot = task / mat_grp;
    const int rem_t = task - slot * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;

    const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
    if (e < 0) continue;
    const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
    if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) continue;

    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Dsv41UniformPtr((z == 0) ? xh_a : xh_b));
    const uint32_t* xp0 = xh_u32 + static_cast<size_t>(slot) * static_cast<size_t>(A) * 8u;
    float* part_base = (z == 0) ? part_a : part_b;
    const int b = grp * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        Dsv41UniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));

    const int off_c = __builtin_amdgcn_readfirstlane((wave * 3 + grp * 5 + z * 7 + e * 3) % n_chunks);
    auto c_at = [&](int ci) -> int {
      int v = ci + off_c;
      if (v >= n_chunks) v -= n_chunks;
      return v;
    };

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
      const int cc = c_at(c);
      const int so = cc * kChunkBytes;
      if constexpr (K == 2) {
        reinterpret_cast<B128u4*>(wt_wave)[lane] = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, so, 4);
      } else {
        // K=1.5: 96 dwords = 3 coalesced b32 loads per lane.
        wt_wave[lane] = __builtin_amdgcn_raw_buffer_load_b32(rs, lane * 4, so, 4);
        wt_wave[32 + lane] = __builtin_amdgcn_raw_buffer_load_b32(rs, (32 + lane) * 4, so, 4);
        wt_wave[64 + lane] = __builtin_amdgcn_raw_buffer_load_b32(rs, (64 + lane) * 4, so, 4);
      }
      xs_dst[lane] = reinterpret_cast<const B64u2*>(xp0 + cc * kXChunkDwords)[lane];
      crucible::GemmWaveSync();
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tp[d0], tp[d1], 0u, win.shift, P);
        const uint32_t* xr = xs_wave + f * 8;
        const uint32_t xa = xr[q];
        const uint32_t xb_v = xr[4 + q];
        a0 = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0);
        a0 = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb_v), a0);
        a1 = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1);
        a1 = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb_v), a1);
      }
      crucible::GemmWaveSync();
    }

    a0 += __shfl_xor(a0, 1);
    a0 += __shfl_xor(a0, 2);
    a1 += __shfl_xor(a1, 1);
    a1 += __shfl_xor(a1, 2);
    if (q == 0) {
      const int col = 16 * b + (lane >> 2);
      float* dst = part_base + static_cast<size_t>(slot) * static_cast<size_t>(out_dim);
      dst[col] = a0;
      dst[col + 8] = a1;
    }
  }
#endif
}

// Grouped MoE EXL3 WMMA prefill GEMM over active expert buckets (K in {15, 2, 25, 3, 35, 4..8}).
// Grid: ((out_dim + 63)/64, (max_bucket_rows + 31)/32, n_buckets), Block: 128.
template <int K>
__global__ void __launch_bounds__(128)
Dsv41MoeGroupedWmmaKernel(const Dsv41DeviceExpert* __restrict__ experts,
                          const Dsv41MoeWmmaBucket* __restrict__ buckets, int n_buckets,
                          const __half* __restrict__ xh_packed, int in_dim, int out_dim, int mat_kind,
                          float* __restrict__ part_packed) {
  const int bi = static_cast<int>(blockIdx.z);
  if (bi >= n_buckets) return;
  const Dsv41MoeWmmaBucket bk = buckets[bi];
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (bk.expert_id < 0 || bk.count <= 0 || m0 >= bk.count) return;
  const Dsv41DeviceLinear lin = (mat_kind == 0) ? experts[bk.expert_id].w1
                                : (mat_kind == 1) ? experts[bk.expert_id].w3
                                                  : experts[bk.expert_id].w2;
  if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) return;

  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  crucible::Exl3GemmJob j{};
  j.tiles = Dsv41UniformPtr(lin.tiles);
  j.x = xh_packed + static_cast<size_t>(bk.start) * static_cast<size_t>(in_dim);
  j.partial = part_packed + static_cast<size_t>(bk.start) * static_cast<size_t>(out_dim);
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = bk.count;
  j.S = 1;
  j.K = K;
  j.Xrows = bk.count;
  j.front_s = 0;

  crucible::Exl3GemmItem it{};
  it.job = 0;
  it.s = 0;
  it.m0 = m0;
  it.b0 = static_cast<int>(blockIdx.x) * 4;

  crucible::Exl3GemmBody<K, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

// Dense MoE expert fallback kernel (for synthetic dense checkpoints): processes all slots in 1 grid-strided launch.
__global__ void __launch_bounds__(256)
Dsv41MoeDenseLinearKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                          const float* __restrict__ src, int total_slots, int topk, int in_dim, int out_dim,
                          int mat_kind, int round_bf16, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int o = static_cast<int>(blockIdx.x) * 8 + wave;
  if (o >= out_dim) return;
  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots; slot += static_cast<int>(gridDim.y)) {
    const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
    if (e < 0) {
      if (lane == 0) out[static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + o] = 0.0f;
      continue;
    }
    const Dsv41DeviceLinear lin =
        (mat_kind == 0) ? experts[e].w1 : ((mat_kind == 1) ? experts[e].w3 : experts[e].w2);
    if (lin.IsExl3() || lin.weight_f32 == nullptr) continue;
    const int src_row = (mat_kind == 2) ? slot : (slot / topk);
    const float* xr = src + static_cast<size_t>(src_row) * static_cast<size_t>(in_dim);
    const float* wr = Dsv41UniformPtr(lin.weight_f32) + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) acc = fmaf(xr[i], wr[i], acc);
    acc = Dsv41WaveSum(acc);
    if (lane == 0) {
      out[static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + o] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
    }
  }
}

// ---------------------------------------------------------------------------
// 10. DSpark 3-Layer Speculative Drafter Kernels
// ---------------------------------------------------------------------------

// Captures h.mean(dim=2) before target layer `tap_idx` into taps[row, tap_idx, dim].
__global__ void __launch_bounds__(256)
Dsv41CaptureStreamMeanKernel(const float* __restrict__ streams, int rows, int hc, int dim, int n_taps, int tap_idx,
                             float* __restrict__ out_taps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  float* dst = out_taps + (static_cast<size_t>(row) * static_cast<size_t>(n_taps) + tap_idx) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc += sr[c * dim + d];
    dst[d] = Dsv41RoundBf16(acc * inv_hc);
  }
}

// Adds markov bias to logits[vocab_size] and finds deterministic argmax (lowest index on exact tie).
__global__ void __launch_bounds__(256)
Dsv41AddBiasArgmaxKernel(float* __restrict__ logits, const float* __restrict__ bias, int vocab_size,
                         int* __restrict__ out_tok) {
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  float best_v = -INFINITY;
  int best_i = vocab_size;
  for (int v = static_cast<int>(threadIdx.x); v < vocab_size; v += 256) {
    const float val = (bias != nullptr) ? (logits[v] + bias[v]) : logits[v];
    logits[v] = val;
    if (val > best_v || (val == best_v && v < best_i)) {
      best_v = val;
      best_i = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[wave] = best_v;
    s_idx[wave] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = -INFINITY;
    int gi = vocab_size;
    for (int w = 0; w < 8; ++w) {
      if (s_idx[w] < vocab_size && (gi >= vocab_size || s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi))) {
        gv = s_val[w];
        gi = s_idx[w];
      }
    }
    *out_tok = (gi < vocab_size) ? gi : 0;
  }
}

// Gather/scatter helpers for grouped WMMA MoE prefill packing and device-resident Markov lookup.
__global__ void __launch_bounds__(256)
Dsv41GatherHalfRowsKernel(const __half* __restrict__ src, const int* __restrict__ slot_order, int total_slots,
                          int dim, __half* __restrict__ dst) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < total_slots; row += static_cast<int>(gridDim.y)) {
    const int src_slot = slot_order[row];
    dst[static_cast<size_t>(row) * static_cast<size_t>(dim) + d] =
        src[static_cast<size_t>(src_slot) * static_cast<size_t>(dim) + d];
  }
}

__global__ void __launch_bounds__(256)
Dsv41ScatterF32RowsKernel(const float* __restrict__ src, const int* __restrict__ slot_order, int total_slots,
                          int dim, float* __restrict__ dst) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < total_slots; row += static_cast<int>(gridDim.y)) {
    const int dst_slot = slot_order[row];
    dst[static_cast<size_t>(dst_slot) * static_cast<size_t>(dim) + d] =
        src[static_cast<size_t>(row) * static_cast<size_t>(dim) + d];
  }
}

__global__ void __launch_bounds__(256)
Dsv41GatherRowF32Kernel(const float* __restrict__ table, const int* __restrict__ tok_ptr, int dim,
                        float* __restrict__ out) {
  const int tok = *tok_ptr;
  const float* row = table + static_cast<size_t>(tok) * static_cast<size_t>(dim);
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) out[i] = row[i];
}

// Concatenates pre_norm[dim] + markov_w1[*tok_ptr, rank] into conf_in[dim + rank].
__global__ void __launch_bounds__(256)
Dsv41ConcatMarkovConfKernel(const float* __restrict__ pre_norm, const float* __restrict__ markov_w1,
                            const int* __restrict__ tok_ptr, int dim, int rank, float* __restrict__ out_conf_in) {
  const int total = dim + rank;
  const int tok = (tok_ptr != nullptr) ? *tok_ptr : 0;
  const float* mrow =
      (markov_w1 != nullptr && rank > 0) ? (markov_w1 + static_cast<size_t>(tok) * static_cast<size_t>(rank)) : nullptr;
  for (int i = static_cast<int>(threadIdx.x); i < total; i += 256) {
    if (i < dim) out_conf_in[i] = pre_norm[i];
    else out_conf_in[i] = (mrow != nullptr) ? mrow[i - dim] : 0.0f;
  }
}

__global__ void __launch_bounds__(64)
Dsv41SigmoidInplaceKernel(float* __restrict__ x, int n) {
  const int i = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (i < n) x[i] = 1.0f / (1.0f + __expf(-x[i]));
}

}  // namespace crucible::deepseekv41
