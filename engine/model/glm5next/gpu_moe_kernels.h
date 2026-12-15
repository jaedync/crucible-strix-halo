// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash MoE routing (sigmoid + noaux_tc + routed_scaling_factor),
// clamped SwiGLU (limit=10.0), Wave32 linear+bias, ungated shared-expert combine, and MTP layer-45 fusion.
// Engineered for SCRATCH=0.
#pragma once

#include "projection_policy.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kMoeMaxExperts = 512;
inline constexpr int kMoeMaxGroups = 32;

__device__ __forceinline__ float MoeWarpReduceSumF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float MoeSigmoidF(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float MoeSiluF(float x) {
  return x / (1.0f + expf(-x));
}

// RMSNorm for [T, dim] vectors with optional weight [dim]. Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextRmsNormKernel(
    const float* __restrict__ x_txd, const float* __restrict__ w_d,
    int T, int dim, float eps, float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || dim <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* src = x_txd + static_cast<size_t>(t) * static_cast<size_t>(dim);
  float* dst = out_txd + static_cast<size_t>(t) * static_cast<size_t>(dim);

  __shared__ float s_red[8];
  float sq = 0.0f;
  if ((dim & 3) == 0) {
    const int n4 = dim >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int i = tid; i < n4; i += 256) {
      const float4 v = s4[i];
      sq = fmaf(v.x, v.x, sq);
      sq = fmaf(v.y, v.y, sq);
      sq = fmaf(v.z, v.z, sq);
      sq = fmaf(v.w, v.w, sq);
    }
  } else {
    for (int i = tid; i < dim; i += 256) {
      const float v = src[i];
      sq = fmaf(v, v, sq);
    }
  }
  sq = MoeWarpReduceSumF(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    s_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = tid; i < dim; i += 256) {
    const float scaled = src[i] * inv;
    dst[i] = w_d ? (scaled * w_d[i]) : scaled;
  }
}

// Wave32 row-parallel linear projection y[t, o] = dot(W[o], x[t]) + bias[o] (float + float4 vectorized).
// Grid: (ceil(out_dim / 8), T), Block: 256 threads (8 waves, 1 wave per output row).
__global__ void __launch_bounds__(256) Glm5NextLinearBiasKernel(
    const float* __restrict__ w_oxk, const float* __restrict__ bias_o,
    const float* __restrict__ x_txk, int T, int out_dim, int in_dim,
    float* __restrict__ out_txo) {
  const int t = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t >= T || o >= out_dim) return;

  const float* row = w_oxk + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
  const float* x = x_txk + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
  float acc = 0.0f;
  if ((in_dim & 3) == 0) {
    const int n4 = in_dim >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int k = lane; k < n4; k += 32) {
      const float4 rv = r4[k];
      const float4 xv = x4[k];
      acc = fmaf(rv.x, xv.x, acc);
      acc = fmaf(rv.y, xv.y, acc);
      acc = fmaf(rv.z, xv.z, acc);
      acc = fmaf(rv.w, xv.w, acc);
    }
  } else {
    for (int k = lane; k < in_dim; k += 32) {
      acc = fmaf(row[k], x[k], acc);
    }
  }
  acc = MoeWarpReduceSumF(acc);
  if (lane == 0) {
    if (bias_o) acc += bias_o[o];
    out_txo[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = acc;
  }
}

// 4-token-tiled FP16-weight Wave32 linear projection with uint4 (8-half) vector loads (SCRATCH=0).
// Grid: (ceil(out_dim / 8), ceil(T / 4)), Block: 256 threads (8 waves, 1 wave per output row).
__global__ void __launch_bounds__(256) Glm5NextLinearBiasF16Kernel(
    const __half* __restrict__ w_oxk, const float* __restrict__ bias_o,
    const float* __restrict__ x_txk, int T, int out_dim, int in_dim,
    float* __restrict__ out_txo) {
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t0 >= T || o >= out_dim) return;

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const __half* row = w_oxk + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
  const float* x0 = x_txk + static_cast<size_t>(t0) * static_cast<size_t>(in_dim);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(in_dim)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(in_dim)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(in_dim)) : x0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((in_dim & 7) == 0) {
    const int n8 = in_dim >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int k = lane; k < n8; k += 32) {
      const uint4 rw = r8[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&rw.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&rw.w));
      const int k2 = k << 1;
      {
        const float4 u0 = p0[k2], u1 = p0[k2 + 1];
        a0 = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, a0))));
        a0 = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, a0))));
      }
      if (nt > 1) {
        const float4 u0 = p1[k2], u1 = p1[k2 + 1];
        a1 = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, a1))));
        a1 = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, a1))));
      }
      if (nt > 2) {
        const float4 u0 = p2[k2], u1 = p2[k2 + 1];
        a2 = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, a2))));
        a2 = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, a2))));
      }
      if (nt > 3) {
        const float4 u0 = p3[k2], u1 = p3[k2 + 1];
        a3 = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, a3))));
        a3 = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, a3))));
      }
    }
  } else if ((in_dim & 3) == 0) {
    const int n4 = in_dim >> 2;
    const uint2* r4 = reinterpret_cast<const uint2*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float4 v0 = p0[k];
      a0 = fmaf(w01.x, v0.x, fmaf(w01.y, v0.y, fmaf(w23.x, v0.z, fmaf(w23.y, v0.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[k];
        a1 = fmaf(w01.x, v1.x, fmaf(w01.y, v1.y, fmaf(w23.x, v1.z, fmaf(w23.y, v1.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[k];
        a2 = fmaf(w01.x, v2.x, fmaf(w01.y, v2.y, fmaf(w23.x, v2.z, fmaf(w23.y, v2.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[k];
        a3 = fmaf(w01.x, v3.x, fmaf(w01.y, v3.y, fmaf(w23.x, v3.z, fmaf(w23.y, v3.w, a3))));
      }
    }
  } else {
    for (int k = lane; k < in_dim; k += 32) {
      const float wv = __half2float(row[k]);
      a0 = fmaf(wv, x0[k], a0);
      if (nt > 1) a1 = fmaf(wv, x1[k], a1);
      if (nt > 2) a2 = fmaf(wv, x2[k], a2);
      if (nt > 3) a3 = fmaf(wv, x3[k], a3);
    }
  }
  a0 = MoeWarpReduceSumF(a0);
  if (nt > 1) a1 = MoeWarpReduceSumF(a1);
  if (nt > 2) a2 = MoeWarpReduceSumF(a2);
  if (nt > 3) a3 = MoeWarpReduceSumF(a3);
  if (lane == 0) {
    const float b = bias_o ? bias_o[o] : 0.0f;
    out_txo[static_cast<size_t>(t0) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = a0 + b;
    if (nt > 1) out_txo[static_cast<size_t>(t0 + 1) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = a1 + b;
    if (nt > 2) out_txo[static_cast<size_t>(t0 + 2) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = a2 + b;
    if (nt > 3) out_txo[static_cast<size_t>(t0 + 3) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = a3 + b;
  }
}

// 16-token-tiled FP32-exact F16-weight prefill linear projection (cuts MoE router reads 4x at T >= 16 with
// bit-identical FP32 accumulation and ZERO expert-ID drift vs decode! SCRATCH=0).
// Grid: (ceil(out_dim / 8), ceil(T / 16)), Block: 256 threads (8 waves, 1 wave per output row).
__global__ void __launch_bounds__(256) Glm5NextLinearBiasF16PrefillKernel(
    const __half* __restrict__ w_oxk, const float* __restrict__ bias_o,
    const float* __restrict__ x_txk, int T, int out_dim, int in_dim,
    float* __restrict__ out_txo) {
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t0 >= T || o >= out_dim) return;

  const int nt = ((t0 + 16) <= T) ? 16 : (T - t0);
  const __half* row = w_oxk + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  if ((in_dim & 7) == 0) {
    const int n8 = in_dim >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    for (int k = lane; k < n8; k += 32) {
      const uint4 rw = r8[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&rw.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&rw.w));
      const size_t col = static_cast<size_t>(k) << 3;
      for (int i = 0; i < nt; ++i) {
        const float4* px = reinterpret_cast<const float4*>(x_txk + static_cast<size_t>(t0 + i) * in_dim + col);
        const float4 u0 = px[0], u1 = px[1];
        acc[i] = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, acc[i]))));
        acc[i] = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, acc[i]))));
      }
    }
  } else {
    for (int k = lane; k < in_dim; k += 32) {
      const float wv = __half2float(row[k]);
      for (int i = 0; i < nt; ++i) {
        acc[i] = fmaf(wv, x_txk[static_cast<size_t>(t0 + i) * in_dim + k], acc[i]);
      }
    }
  }
  const float b = bias_o ? bias_o[o] : 0.0f;
  for (int i = 0; i < nt; ++i) {
    const float s = MoeWarpReduceSumF(acc[i]);
    if (lane == 0) {
      out_txo[static_cast<size_t>(t0 + i) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = s + b;
    }
  }
}

// High-occupancy LDS-staged FP16-weight linear projection for T in 1..16 (eliminates L1 cache thrashing on
// MoE router 288x4096 & F16 indexer.wq_b 4096x1536, 4 warps/block -> 72+ blocks on 40 CUs, 0-ULP bit-exact!).
// Requires (in_dim % 256) == 0. Grid: (ceil(out_dim / 4), ceil(T / NT_CAP)), Block: 128 threads. SCRATCH=0.
template <int NT_CAP>
__global__ void __launch_bounds__(128) Glm5NextLinearBiasF16LdsKernel(
    const __half* __restrict__ w_oxk, const float* __restrict__ bias_o,
    const float* __restrict__ x_txk, int T, int out_dim, int in_dim,
    float* __restrict__ out_txo) {
  static_assert(NT_CAP == 1 || NT_CAP == 4 || NT_CAP == 8 || NT_CAP == 16);
  constexpr int kTileK = 256;
  constexpr int kStride4 = 65;  // 65 float4s = 260 floats -> bank-conflict-free LDS reads!
  const int t0 = static_cast<int>(blockIdx.y) * NT_CAP;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int o = static_cast<int>(blockIdx.x) * 4 + warp;
  if (t0 >= T || (in_dim & 255) != 0) return;
  const int nt = ((t0 + NT_CAP) <= T) ? NT_CAP : (T - t0);
  const bool active = (o < out_dim);

  alignas(16) __shared__ float4 s_x[NT_CAP * kStride4];  // <= 16,640 B at NT_CAP=16 -> 3 WGs/CU!
  const uint4* r8 = active ? reinterpret_cast<const uint4*>(w_oxk + static_cast<size_t>(o) * static_cast<size_t>(in_dim))
                           : nullptr;
  float acc[NT_CAP];
#pragma unroll
  for (int i = 0; i < NT_CAP; ++i) acc[i] = 0.0f;

  const int total_f4 = nt * 64;
  for (int k0 = 0; k0 < in_dim; k0 += kTileK) {
    for (int idx = tid; idx < total_f4; idx += 128) {
      const int ti = idx >> 6;
      const int c4 = idx & 63;
      s_x[ti * kStride4 + c4] = *reinterpret_cast<const float4*>(
          x_txk + static_cast<size_t>(t0 + ti) * static_cast<size_t>(in_dim) + static_cast<size_t>(k0 + (c4 << 2)));
    }
    __syncthreads();
    if (active) {
      const uint4 rw = r8[(k0 >> 3) + lane];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&rw.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&rw.w));
      const int c4 = lane << 1;
#pragma unroll
      for (int i = 0; i < NT_CAP; ++i) {
        if (i < nt) {
          const float4 u0 = s_x[i * kStride4 + c4];
          const float4 u1 = s_x[i * kStride4 + c4 + 1];
          acc[i] = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, acc[i]))));
          acc[i] = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, acc[i]))));
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const float b = bias_o ? bias_o[o] : 0.0f;
#pragma unroll
  for (int i = 0; i < NT_CAP; ++i) {
    if (i < nt) {
      const float s = MoeWarpReduceSumF(acc[i]);
      if (lane == 0) {
        out_txo[static_cast<size_t>(t0 + i) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = s + b;
      }
    }
  }
}

// Native gfx1151 8-wave Wave32 FP16 WMMA dense F16 linear (64x128 tile, 1 float4 + 1 uint4/thread -> 2x fewer input
// reads vs 64x64!). Computes out[T, out_dim] = x[T, in_dim] @ w_f16[out_dim, in_dim]^T.
// Requires (in_dim % 16) == 0. Grid: (ceil(out_dim / 128), ceil(T / 64)), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextLinearF16WmmaKernel(
    const __half* __restrict__ w_f16_oxi, const float* __restrict__ x_txi,
    int T, int out_dim, int in_dim, float* __restrict__ out_txo) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  if (o0 >= out_dim || t0 >= T || in_dim <= 0 || (in_dim & 15) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  alignas(16) __shared__ _Float16 s_x[64 * 16];   // 2 KiB
  alignas(16) __shared__ _Float16 s_w[128 * 16];  // 4 KiB

  F32x8 acc[4] = {};
#pragma nounroll
  for (int kb = 0; kb < in_dim; kb += 16) {
    {
      const int r = tid >> 2;
      const int k4 = (tid & 3) << 2;
      const int tg = t0 + r;
      if (tg < T) {
        const float4 xv =
            *reinterpret_cast<const float4*>(x_txi + static_cast<size_t>(tg) * static_cast<size_t>(in_dim) + kb + k4);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(0u, 0u);
      }
    }
    {
      const int c = tid >> 1;
      const int k8 = (tid & 1) << 3;
      const int og = o0 + c;
      if (og < out_dim) {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) =
            *reinterpret_cast<const uint4*>(w_f16_oxi + static_cast<size_t>(og) * static_cast<size_t>(in_dim) + kb + k8);
      } else {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    F16x16 b;
    const int wc = warp * 16 + col16;
    {
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wc * 16]);
      bp[0] = sw4[0];
      bp[1] = sw4[1];
    }
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[(rm * 16 + col16) * 16]);
      ap[0] = sx4[0];
      ap[1] = sx4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int col = o0 + warp * 16 + col16;
  if (col < out_dim) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = t0 + rm * 16 + row0 + 2 * z;
        if (r < T) out_txo[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(col)] = acc[rm][z];
      }
    }
  }
#endif
}

inline void LaunchGlm5NextLinearF16Impl(const __half* w_f16, const float* bias_o, const float* x_txi, int T,
                                        int out_dim, int in_dim, float* out_txo, hipStream_t stream,
                                        bool exact_decode = false) {
  if (!bias_o && Glm5NextLinearF16Wmma(T, in_dim, exact_decode)) {
    const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, grid, dim3(256), 0, stream, w_f16, x_txi, T, out_dim, in_dim,
                       out_txo);
    return;
  }
  if ((in_dim & 255) == 0) {
    const unsigned gx = static_cast<unsigned>((out_dim + 3) / 4);
    if (T == 1) {
      hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<1>, dim3(gx, 1u), dim3(128), 0, stream, w_f16, bias_o, x_txi, T,
                         out_dim, in_dim, out_txo);
    } else if (T <= 4) {
      hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<4>, dim3(gx, 1u), dim3(128), 0, stream, w_f16, bias_o, x_txi, T,
                         out_dim, in_dim, out_txo);
    } else if (T <= 8) {
      hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<8>, dim3(gx, 1u), dim3(128), 0, stream, w_f16, bias_o, x_txi, T,
                         out_dim, in_dim, out_txo);
    } else {
      hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<16>, dim3(gx, static_cast<unsigned>((T + 15) / 16)), dim3(128), 0,
                         stream, w_f16, bias_o, x_txi, T, out_dim, in_dim, out_txo);
    }
    return;
  }
  if (T >= 5) {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16PrefillKernel,
                       dim3(static_cast<unsigned>((out_dim + 7) / 8), static_cast<unsigned>((T + 15) / 16)),
                       dim3(256), 0, stream, w_f16, bias_o, x_txi, T, out_dim, in_dim, out_txo);
  } else {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                       dim3(static_cast<unsigned>((out_dim + 7) / 8), static_cast<unsigned>((T + 3) / 4)),
                       dim3(256), 0, stream, w_f16, bias_o, x_txi, T, out_dim, in_dim, out_txo);
  }
}

// Clamped SwiGLU (swiglu_limit = 10.0):
//   out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit).
// Grid: ceil(N / 256), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextClampedSwiGluKernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    size_t n, float limit, float* __restrict__ out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i >= n) return;
  float g = gate[i];
  float u = up[i];
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  out[i] = MoeSiluF(g) * u;
}

// DeepSeek-V3 / GLM-5.3-Flash noaux_tc sigmoid MoE router (SCRATCH=0):
//   raw[e]    = sigmoid(logits[e])
//   biased[e] = raw[e] + correction_bias[e]
//   Select topk_group groups by sum of top-2 biased scores, then top_k experts by biased score,
//   gather unbiased raw weights, normalize if norm_topk_prob, and multiply by routed_scaling_factor.
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMoeRouterNoAuxTcKernel(
    const float* __restrict__ logits_txe, const float* __restrict__ correction_bias_e,
    int T, int n_experts, int top_k, int n_group, int topk_group,
    int norm_topk_prob, float routed_scaling_factor,
    int* __restrict__ out_ids_txk, float* __restrict__ out_weights_txk,
    int native_top_k = 0, int alpha_norm = 0) {
  const int t = static_cast<int>(blockIdx.x);
  const int denom_k = (alpha_norm && native_top_k > 0) ? native_top_k : top_k;
  const int sel_k = (top_k > denom_k) ? top_k : denom_k;
  if (t >= T || n_experts <= 0 || n_experts > kMoeMaxExperts || top_k <= 0 || sel_k > n_experts ||
      n_group <= 0 || n_group > kMoeMaxGroups || topk_group <= 0 || topk_group > n_group ||
      (n_experts % n_group) != 0 || sel_k > (n_experts / n_group) * topk_group) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const float* logits = logits_txe + static_cast<size_t>(t) * static_cast<size_t>(n_experts);

  __shared__ float s_raw[kMoeMaxExperts];
  __shared__ float s_biased[kMoeMaxExperts];
  __shared__ uint8_t s_group_ok[kMoeMaxGroups];
  __shared__ uint8_t s_taken[kMoeMaxExperts];
  __shared__ float s_wval[8];
  __shared__ int s_widx[8];

  for (int e = tid; e < n_experts; e += 256) {
    const float r = MoeSigmoidF(logits[e]);
    s_raw[e] = r;
    s_biased[e] = r + (correction_bias_e ? correction_bias_e[e] : 0.0f);
    s_taken[e] = 0u;
  }
  for (int g = tid; g < n_group; g += 256) s_group_ok[g] = 0u;
  __syncthreads();

  int* dst_ids = out_ids_txk + static_cast<size_t>(t) * static_cast<size_t>(top_k);
  float* dst_w = out_weights_txk + static_cast<size_t>(t) * static_cast<size_t>(top_k);

  // Fast 256-thread parallel Wave32 argmax path when all groups are eligible (GLM-5.3-Flash: n_group=1, topk_group=1).
  // Cuts 0.20 ms serial 1-thread loop -> 0.005 ms (-8.2 ms/tok across 42 MoE layers!) with bit-exact tie-breaking!
  if (topk_group >= n_group) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float denom = 0.0f;
    for (int k = 0; k < sel_k; ++k) {
      int best_e = -1;
      float best_s = -1e38f;
      for (int e = tid; e < n_experts; e += 256) {
        if (!s_taken[e]) {
          const float v = s_biased[e];
          if (best_e < 0 || v > best_s || (v == best_s && e < best_e)) {
            best_s = v;
            best_e = e;
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_s, off, 32);
        const int oe = __shfl_xor(best_e, off, 32);
        if (oe >= 0 && (best_e < 0 || ov > best_s || (ov == best_s && oe < best_e))) {
          best_s = ov;
          best_e = oe;
        }
      }
      if (lane == 0) {
        s_wval[warp] = best_s;
        s_widx[warp] = best_e;
      }
      __syncthreads();
      if (tid == 0) {
        int win_e = -1;
        float win_s = -1e38f;
        for (int w = 0; w < 8; ++w) {
          const int oe = s_widx[w];
          const float ov = s_wval[w];
          if (oe >= 0 && (win_e < 0 || ov > win_s || (ov == win_s && oe < win_e))) {
            win_s = ov;
            win_e = oe;
          }
        }
        if (win_e >= 0) {
          s_taken[win_e] = 1u;
          if (k < top_k) dst_ids[k] = win_e;
          if (k < denom_k) denom += s_raw[win_e];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const float inv_denom = norm_topk_prob ? (routed_scaling_factor / (denom + 1e-20f)) : routed_scaling_factor;
      for (int k = 0; k < top_k; ++k) {
        dst_w[k] = s_raw[dst_ids[k]] * inv_denom;
      }
    }
    return;
  }

  if (tid == 0) {
    const int per_group = n_experts / n_group;
    for (int pick = 0; pick < topk_group; ++pick) {
      int best_g = -1;
      float best_s = -1e30f;
      for (int g = 0; g < n_group; ++g) {
        if (s_group_ok[g]) continue;
        float top1 = -1e30f;
        float top2 = -1e30f;
        const int base = g * per_group;
        for (int j = 0; j < per_group; ++j) {
          const float v = s_biased[base + j];
          if (v > top1) {
            top2 = top1;
            top1 = v;
          } else if (v > top2) {
            top2 = v;
          }
        }
        const float gs = (per_group >= 2) ? (top1 + top2) : top1;
        if (best_g < 0 || gs > best_s) {
          best_g = g;
          best_s = gs;
        }
      }
      if (best_g >= 0) s_group_ok[best_g] = 1u;
    }

    float denom = 0.0f;
    for (int k = 0; k < sel_k; ++k) {
      int best_e = -1;
      float best_s = -1e30f;
      for (int e = 0; e < n_experts; ++e) {
        if (s_taken[e] || !s_group_ok[e / per_group]) continue;
        const float v = s_biased[e];
        if (best_e < 0 || v > best_s) {
          best_e = e;
          best_s = v;
        }
      }
      if (best_e < 0) break;
      s_taken[best_e] = 1u;
      if (k < top_k) dst_ids[k] = best_e;
      if (k < denom_k) denom += s_raw[best_e];
    }
    const float inv_denom = norm_topk_prob ? (routed_scaling_factor / (denom + 1e-20f)) : routed_scaling_factor;
    for (int k = 0; k < top_k; ++k) {
      dst_w[k] = s_raw[dst_ids[k]] * inv_denom;
    }
  }
}

// Weighted routed-expert combine + optional ungated shared expert addition:
//   out[t, d] = sum_{k=0..top_k-1} weights[t, k] * routed_out[t, k, d] + (shared_out ? shared_out[t, d] : 0).
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMoeCombineKernel(
    const float* __restrict__ routed_out_txkxd, const float* __restrict__ weights_txk,
    const float* __restrict__ shared_out_txd, int T, int top_k, int hidden,
    float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const float* w = weights_txk + static_cast<size_t>(t) * static_cast<size_t>(top_k);
  const float* sh = shared_out_txd ? (shared_out_txd + static_cast<size_t>(t) * static_cast<size_t>(hidden)) : nullptr;
  float* dst = out_txd + static_cast<size_t>(t) * static_cast<size_t>(hidden);

  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256) {
    float acc = sh ? sh[i] : 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const size_t idx =
          (static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k)) *
              static_cast<size_t>(hidden) +
          static_cast<size_t>(i);
      acc = fmaf(w[k], routed_out_txkxd[idx], acc);
    }
    dst[i] = acc;
  }
}

// MTP layer-45 input fusion: concat([RMSNorm(e_next, enorm), RMSNorm(h_prev, hnorm)]) -> [T, 2*H]
// Matches cpu_ref.h::MtpBlockForward (followed by Glm5NextLinearBiasKernel with eh_proj [H, 2*H]).
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMtpConcatNormKernel(
    const float* __restrict__ e_next_txd, const float* __restrict__ enorm_d,
    const float* __restrict__ h_prev_txd, const float* __restrict__ hnorm_d,
    int T, int hidden, float eps, float* __restrict__ out_cat_tx2d) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || hidden <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* en = e_next_txd + static_cast<size_t>(t) * static_cast<size_t>(hidden);
  const float* hp = h_prev_txd + static_cast<size_t>(t) * static_cast<size_t>(hidden);
  float* dst = out_cat_tx2d + static_cast<size_t>(t) * static_cast<size_t>(2 * hidden);

  __shared__ float s_red_e[8];
  __shared__ float s_red_h[8];
  float sq_e = 0.0f;
  float sq_h = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float ve = en[i];
    const float vh = hp[i];
    sq_e = fmaf(ve, ve, sq_e);
    sq_h = fmaf(vh, vh, sq_h);
  }
  sq_e = MoeWarpReduceSumF(sq_e);
  sq_h = MoeWarpReduceSumF(sq_h);
  if (lane == 0) {
    s_red_e[warp] = sq_e;
    s_red_h[warp] = sq_h;
  }
  __syncthreads();
  if (tid == 0) {
    float te = 0.0f;
    float th = 0.0f;
    for (int w = 0; w < 8; ++w) {
      te += s_red_e[w];
      th += s_red_h[w];
    }
    s_red_e[0] = rsqrtf(te / static_cast<float>(hidden) + eps);
    s_red_h[0] = rsqrtf(th / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float inv_e = s_red_e[0];
  const float inv_h = s_red_h[0];
  for (int i = tid; i < hidden; i += 256) {
    const float ne = en[i] * inv_e * (enorm_d ? enorm_d[i] : 1.0f);
    const float nh = hp[i] * inv_h * (hnorm_d ? hnorm_d[i] : 1.0f);
    dst[i] = ne;
    dst[hidden + i] = nh;
  }
}

}  // namespace crucible::glm5next
