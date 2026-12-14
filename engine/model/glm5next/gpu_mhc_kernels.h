// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash 4-stream manifold-constrained hyper-connections (mHC).
// Engineered for zero scratch spills (SCRATCH=0): per-row double max-stabilized Sinkhorn-Knopp runs in LDS.
#pragma once

#include "../../gfx1151/fp16_clamp.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kMhcMaxMult = 16;
inline constexpr int kMhcMaxOut = 2 * kMhcMaxMult + kMhcMaxMult * kMhcMaxMult;  // 288

__device__ __forceinline__ float MhcWarpReduceSumF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float MhcSigmoidF(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// Dynamic mHC coefficient generation for T tokens:
//   x_norm = RMSNorm(flatten(streams[t]))          [m * d]
//   raw = hc_fn @ x_norm                           [2*m + m*m]
//   h_pre[i]  = sigmoid(scale[0] * raw[i] + base[i])
//   h_post[i] = 2 * sigmoid(scale[1] * raw[m + i] + base[m + i])
//   h_res     = SinkhornKnopp(scale[2] * raw[2*m..] + base[2*m..], sinkhorn_iters, hc_eps)
// Grid: T blocks, Block: 256 threads (8 waves).
__global__ void __launch_bounds__(256) Glm5NextMhcDynamicCoeffsKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    int T, int m, int d, int sinkhorn_iters, float hc_eps, float rms_eps,
    float* __restrict__ out_h_pre_txm, float* __restrict__ out_h_post_txm,
    float* __restrict__ out_h_res_txmxm) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || m > kMhcMaxMult || d <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int flat_d = m * d;
  const int out_d = 2 * m + m * m;
  const float* x = streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(flat_d);

  __shared__ float s_red[8];
  __shared__ float s_raw[kMhcMaxOut];
  __shared__ double s_p[kMhcMaxMult * kMhcMaxMult];

  // 1. Compute inverse RMS of flattened [m * d] stream vector in float with float4 vectorized loads.
  float sq = 0.0f;
  if ((flat_d & 3) == 0) {
    const int n4 = flat_d >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < n4; i += 256) {
      const float4 v = x4[i];
      sq = fmaf(v.x, v.x, sq);
      sq = fmaf(v.y, v.y, sq);
      sq = fmaf(v.z, v.z, sq);
      sq = fmaf(v.w, v.w, sq);
    }
  } else {
    for (int i = tid; i < flat_d; i += 256) {
      const float v = x[i];
      sq = fmaf(v, v, sq);
    }
  }
  sq = MhcWarpReduceSumF(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    s_red[0] = rsqrtf(total / static_cast<float>(flat_d) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_red[0];

  // 2. Project raw[o] = dot(hc_fn[o], x) * inv_rms with all 8 warps computing rows in parallel (0 inner syncs!).
  if ((flat_d & 3) == 0) {
    const int n4 = flat_d >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int o = warp; o < out_d; o += 8) {
      const float4* r4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(o) * static_cast<size_t>(flat_d));
      float acc = 0.0f;
      for (int i = lane; i < n4; i += 32) {
        const float4 rv = r4[i];
        const float4 xv = x4[i];
        acc = fmaf(rv.x, xv.x, acc);
        acc = fmaf(rv.y, xv.y, acc);
        acc = fmaf(rv.z, xv.z, acc);
        acc = fmaf(rv.w, xv.w, acc);
      }
      acc = MhcWarpReduceSumF(acc);
      if (lane == 0) s_raw[o] = acc * inv_rms;
    }
  } else {
    for (int o = warp; o < out_d; o += 8) {
      const float* row = hc_fn + static_cast<size_t>(o) * static_cast<size_t>(flat_d);
      float acc = 0.0f;
      for (int i = lane; i < flat_d; i += 32) {
        acc = fmaf(row[i], x[i], acc);
      }
      acc = MhcWarpReduceSumF(acc);
      if (lane == 0) s_raw[o] = acc * inv_rms;
    }
  }
  __syncthreads();

  // 3. Emit h_pre, h_post, and run per-row double max-stabilized Sinkhorn-Knopp in LDS.
  if (tid == 0) {
    float* dst_pre = out_h_pre_txm + static_cast<size_t>(t) * static_cast<size_t>(m);
    float* dst_post = out_h_post_txm + static_cast<size_t>(t) * static_cast<size_t>(m);
    float* dst_res = out_h_res_txmxm + static_cast<size_t>(t) * static_cast<size_t>(m * m);

    const float sc_pre = hc_scale[0];
    const float sc_post = hc_scale[1];
    const float sc_res = hc_scale[2];
    const double deps = static_cast<double>(hc_eps);
    for (int i = 0; i < m; ++i) {
      dst_pre[i] = MhcSigmoidF(sc_pre * s_raw[i] + hc_base[i]) + hc_eps;
      dst_post[i] = 2.0f * MhcSigmoidF(sc_post * s_raw[m + i] + hc_base[m + i]);
    }

    // Exact modeling_glm5_next.py:318-325: row softmax + hc_eps -> col norm -> (iters-1) x (row norm, col norm).
    for (int r = 0; r < m; ++r) {
      double row_max = static_cast<double>(sc_res * s_raw[2 * m + r * m] + hc_base[2 * m + r * m]);
      for (int c = 1; c < m; ++c) {
        const double v = static_cast<double>(sc_res * s_raw[2 * m + r * m + c] + hc_base[2 * m + r * m + c]);
        if (v > row_max) row_max = v;
      }
      double row_sum = 0.0;
      for (int c = 0; c < m; ++c) {
        const double v = static_cast<double>(sc_res * s_raw[2 * m + r * m + c] + hc_base[2 * m + r * m + c]);
        const double e = exp(v - row_max);
        s_p[r * m + c] = e;
        row_sum += e;
      }
      const double inv_r = 1.0 / row_sum;
      for (int c = 0; c < m; ++c) s_p[r * m + c] = s_p[r * m + c] * inv_r + deps;
    }

    for (int c = 0; c < m; ++c) {
      double s = deps;
      for (int r = 0; r < m; ++r) s += s_p[r * m + c];
      const double inv = 1.0 / s;
      for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int r = 0; r < m; ++r) {
        double s = deps;
        for (int c = 0; c < m; ++c) s += s_p[r * m + c];
        const double inv = 1.0 / s;
        for (int c = 0; c < m; ++c) s_p[r * m + c] *= inv;
      }
      for (int c = 0; c < m; ++c) {
        double s = deps;
        for (int r = 0; r < m; ++r) s += s_p[r * m + c];
        const double inv = 1.0 / s;
        for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
      }
    }

    for (int i = 0; i < m * m; ++i) {
      dst_res[i] = static_cast<float>(s_p[i]);
    }
  }
}

// Standalone Sinkhorn-Knopp kernel for [B, m, m] unconstrained logits -> doubly-stochastic matrices.
// Grid: B blocks, Block: 32 threads (1 wave).
__global__ void __launch_bounds__(32) Glm5NextSinkhornKernel(
    const float* __restrict__ logits_bxmxm, int B, int m, int iters, float eps,
    float* __restrict__ out_bxmxm) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || m <= 0 || m > kMhcMaxMult || threadIdx.x != 0) return;

  __shared__ double s_p[kMhcMaxMult * kMhcMaxMult];
  const float* src = logits_bxmxm + static_cast<size_t>(b) * static_cast<size_t>(m * m);
  float* dst = out_bxmxm + static_cast<size_t>(b) * static_cast<size_t>(m * m);

  const double deps = static_cast<double>(eps);
  for (int r = 0; r < m; ++r) {
    double row_max = static_cast<double>(src[r * m]);
    for (int c = 1; c < m; ++c) {
      const double v = static_cast<double>(src[r * m + c]);
      if (v > row_max) row_max = v;
    }
    double row_sum = 0.0;
    for (int c = 0; c < m; ++c) {
      const double e = exp(static_cast<double>(src[r * m + c]) - row_max);
      s_p[r * m + c] = e;
      row_sum += e;
    }
    const double inv_r = 1.0 / row_sum;
    for (int c = 0; c < m; ++c) s_p[r * m + c] = s_p[r * m + c] * inv_r + deps;
  }
  for (int c = 0; c < m; ++c) {
    double s = deps;
    for (int r = 0; r < m; ++r) s += s_p[r * m + c];
    const double inv = 1.0 / s;
    for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
  }
  for (int it = 0; it < iters - 1; ++it) {
    for (int r = 0; r < m; ++r) {
      double s = deps;
      for (int c = 0; c < m; ++c) s += s_p[r * m + c];
      const double inv = 1.0 / s;
      for (int c = 0; c < m; ++c) s_p[r * m + c] *= inv;
    }
    for (int c = 0; c < m; ++c) {
      double s = deps;
      for (int r = 0; r < m; ++r) s += s_p[r * m + c];
      const double inv = 1.0 / s;
      for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
    }
  }
  for (int i = 0; i < m * m; ++i) dst[i] = static_cast<float>(s_p[i]);
}

// Collapses m parallel streams into 1 sublayer input vector: out[t, i] = sum_s h_pre[t, s] * streams[t, s, i].
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMhcPreMixKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ h_pre_txm,
    int T, int m, int d, float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const float* st = streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m * d);
  const float* hp = h_pre_txm + static_cast<size_t>(t) * static_cast<size_t>(m);
  float* dst = out_txd + static_cast<size_t>(t) * static_cast<size_t>(d);

  for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
    float acc = 0.0f;
    for (int s = 0; s < m; ++s) {
      acc += hp[s] * st[static_cast<size_t>(s) * static_cast<size_t>(d) + static_cast<size_t>(i)];
    }
    dst[i] = acc;
  }
}

// Multi-CU F16-weight 4-token-tiled mHC projection + RMS kernel (2-way K-split for T<=4 keeps T=1,2,3,4
// 100% bit-identical FP32 reduction order; halves hc_fn DRAM bandwidth vs FP32; SCRATCH=0):
//   - blockIdx.x < out_d: computes dot(hc_fn_f16[o], x[t]) for split s = blockIdx.z in {0..S-1} -> out_part[(s*T + t)*out_d + o]
//   - blockIdx.x == out_d && blockIdx.z == 0: computes inv_rms[t] = rsqrt(mean(x[t]^2) + rms_eps) -> out_inv_rms[t]
// Grid: (out_d + 1, ceil(T / 4), S), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMhcProjectDotF16Kernel(
    const float* __restrict__ streams_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int m, int d, int S, float rms_eps,
    float* __restrict__ out_part_sxtxo, float* __restrict__ out_inv_rms_t) {
  const int out_d = 2 * m + m * m;
  const int o = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int s = static_cast<int>(blockIdx.z);
  if (t0 >= T || o > out_d || s >= S || m <= 0 || m > kMhcMaxMult || d <= 0) return;

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const int flat_d = m * d;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_red[4][8];

  const float* x0 = streams_txmxd + static_cast<size_t>(t0) * static_cast<size_t>(flat_d);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(flat_d)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(flat_d)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(flat_d)) : x0;

  if (o == out_d) {
    if (s != 0) return;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if ((flat_d & 3) == 0) {
      const int n4 = flat_d >> 2;
      const float4* p0 = reinterpret_cast<const float4*>(x0);
      const float4* p1 = reinterpret_cast<const float4*>(x1);
      const float4* p2 = reinterpret_cast<const float4*>(x2);
      const float4* p3 = reinterpret_cast<const float4*>(x3);
      for (int i = tid; i < n4; i += 256) {
        const float4 v0 = p0[i];
        q0 = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, q0))));
        if (nt > 1) {
          const float4 v1 = p1[i];
          q1 = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, q1))));
        }
        if (nt > 2) {
          const float4 v2 = p2[i];
          q2 = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, q2))));
        }
        if (nt > 3) {
          const float4 v3 = p3[i];
          q3 = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, q3))));
        }
      }
    } else {
      for (int i = tid; i < flat_d; i += 256) {
        q0 = fmaf(x0[i], x0[i], q0);
        if (nt > 1) q1 = fmaf(x1[i], x1[i], q1);
        if (nt > 2) q2 = fmaf(x2[i], x2[i], q2);
        if (nt > 3) q3 = fmaf(x3[i], x3[i], q3);
      }
    }
    q0 = MhcWarpReduceSumF(q0);
    if (nt > 1) q1 = MhcWarpReduceSumF(q1);
    if (nt > 2) q2 = MhcWarpReduceSumF(q2);
    if (nt > 3) q3 = MhcWarpReduceSumF(q3);
    if (lane == 0) {
      s_red[0][warp] = q0;
      s_red[1][warp] = q1;
      s_red[2][warp] = q2;
      s_red[3][warp] = q3;
    }
    __syncthreads();
    if (tid < nt) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
      out_inv_rms_t[t0 + tid] = rsqrtf(tot / static_cast<float>(flat_d) + rms_eps);
    }
    return;
  }

  const __half* row = hc_fn_f16 + static_cast<size_t>(o) * static_cast<size_t>(flat_d);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((flat_d & 3) == 0) {
    const int n4 = flat_d >> 2;
    const int begin4 = (n4 * s) / S;
    const int end4 = (n4 * (s + 1)) / S;
    const uint2* r4 = reinterpret_cast<const uint2*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int i = begin4 + tid; i < end4; i += 256) {
      const uint2 rw = r4[i];
      const float2 r01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 r23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float4 v0 = p0[i];
      a0 = fmaf(r01.x, v0.x, fmaf(r01.y, v0.y, fmaf(r23.x, v0.z, fmaf(r23.y, v0.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[i];
        a1 = fmaf(r01.x, v1.x, fmaf(r01.y, v1.y, fmaf(r23.x, v1.z, fmaf(r23.y, v1.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[i];
        a2 = fmaf(r01.x, v2.x, fmaf(r01.y, v2.y, fmaf(r23.x, v2.z, fmaf(r23.y, v2.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[i];
        a3 = fmaf(r01.x, v3.x, fmaf(r01.y, v3.y, fmaf(r23.x, v3.z, fmaf(r23.y, v3.w, a3))));
      }
    }
  } else {
    const int begin = (flat_d * s) / S;
    const int end = (flat_d * (s + 1)) / S;
    for (int i = begin + tid; i < end; i += 256) {
      const float rv = __half2float(row[i]);
      a0 = fmaf(rv, x0[i], a0);
      if (nt > 1) a1 = fmaf(rv, x1[i], a1);
      if (nt > 2) a2 = fmaf(rv, x2[i], a2);
      if (nt > 3) a3 = fmaf(rv, x3[i], a3);
    }
  }
  a0 = MhcWarpReduceSumF(a0);
  if (nt > 1) a1 = MhcWarpReduceSumF(a1);
  if (nt > 2) a2 = MhcWarpReduceSumF(a2);
  if (nt > 3) a3 = MhcWarpReduceSumF(a3);
  if (lane == 0) {
    s_red[0][warp] = a0;
    s_red[1][warp] = a1;
    s_red[2][warp] = a2;
    s_red[3][warp] = a3;
  }
  __syncthreads();
  if (tid < nt) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    out_part_sxtxo[(static_cast<size_t>(s) * static_cast<size_t>(T) + static_cast<size_t>(t0 + tid)) *
                       static_cast<size_t>(out_d) +
                   static_cast<size_t>(o)] = tot;
  }
}

// High-bandwidth 4-row-per-block LDS-staged F16 mHC projection for m == 4 (out_d == 24, flat_d % 256 == 0, T <= 16).
// Reads streams 6x instead of 25x (4x less L2/DRAM activation traffic!), uses uint4 8-half loads, fuses inv_rms
// partial sums into group 0 (o == 0), and keeps fixed K-split S across T=1..16 (0-ULP bit-exact AR == MTP!).
// Grid: (6, S, ceil(T / NT_CAP)), Block: 128 threads (4 warps = 4 output rows/block). SCRATCH=0.
template <int NT_CAP>
__global__ void __launch_bounds__(128) Glm5NextMhcProjectDotF16FastKernel(
    const float* __restrict__ streams_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int flat_d, int S, float* __restrict__ out_part_sxtx24, float* __restrict__ out_sq_part_sxt) {
  static_assert(NT_CAP == 1 || NT_CAP == 4 || NT_CAP == 8 || NT_CAP == 16);
  constexpr int kOutD = 24;
  constexpr int kTileK = 256;
  constexpr int kStride4 = 65;
  const int grp = static_cast<int>(blockIdx.x);   // 0..5
  const int s = static_cast<int>(blockIdx.y);     // 0..S-1
  const int t0 = static_cast<int>(blockIdx.z) * NT_CAP;
  if (grp >= 6 || s >= S || t0 >= T || (flat_d & 255) != 0) return;

  const int nt = ((t0 + NT_CAP) <= T) ? NT_CAP : (T - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int o = grp * 4 + warp;

  const int n_tiles = flat_d >> 8;
  const int tile_begin = (n_tiles * s) / S;
  const int tile_end = (n_tiles * (s + 1)) / S;

  alignas(16) __shared__ float4 s_x[NT_CAP * kStride4];
  const uint4* r8 = reinterpret_cast<const uint4*>(hc_fn_f16 + static_cast<size_t>(o) * static_cast<size_t>(flat_d));

  float acc[NT_CAP];
  float sq[NT_CAP];
#pragma unroll
  for (int i = 0; i < NT_CAP; ++i) {
    acc[i] = 0.0f;
    sq[i] = 0.0f;
  }

  const bool track_sq = (grp == 0 && warp == 0);
  const int total_f4 = nt * 64;
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int k0 = tile << 8;
    for (int idx = tid; idx < total_f4; idx += 128) {
      const int ti = idx >> 6;
      const int c4 = idx & 63;
      s_x[ti * kStride4 + c4] = *reinterpret_cast<const float4*>(
          streams_txmxd + static_cast<size_t>(t0 + ti) * static_cast<size_t>(flat_d) + static_cast<size_t>(k0 + (c4 << 2)));
    }
    __syncthreads();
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
        if (track_sq) {
          sq[i] = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u0.z, u0.z, fmaf(u0.w, u0.w, sq[i]))));
          sq[i] = fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, fmaf(u1.z, u1.z, fmaf(u1.w, u1.w, sq[i]))));
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < NT_CAP; ++i) {
    if (i < nt) {
      const float tot = MhcWarpReduceSumF(acc[i]);
      if (lane == 0) {
        out_part_sxtx24[(static_cast<size_t>(s) * static_cast<size_t>(T) + static_cast<size_t>(t0 + i)) * kOutD +
                        static_cast<size_t>(o)] = tot;
      }
      if (track_sq) {
        const float sq_tot = MhcWarpReduceSumF(sq[i]);
        if (lane == 0) {
          out_sq_part_sxt[static_cast<size_t>(s) * static_cast<size_t>(T) + static_cast<size_t>(t0 + i)] = sq_tot;
        }
      }
    }
  }
}

// 16-token-tiled F16 mHC prefill projection + RMS kernel (reads hc_fn_f16 8x fewer times than FP32 4-tok kernel!).
// Grid: (out_d + 1, ceil(T / 16)), Block: 256 threads (8 warps, each warp handles 2 tokens). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcProjectDotF16PrefillKernel(
    const float* __restrict__ streams_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int m, int d, float rms_eps,
    float* __restrict__ out_part_txo, float* __restrict__ out_inv_rms_t) {
  const int out_d = 2 * m + m * m;
  const int o = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  if (t0 >= T || o > out_d || m <= 0 || m > kMhcMaxMult || d <= 0) return;

  const int nt = ((t0 + 16) <= T) ? 16 : (T - t0);
  const int flat_d = m * d;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ta = warp * 2;
  const int tb = warp * 2 + 1;

  if (o == out_d) {
    if (ta < nt) {
      const float* xa = streams_txmxd + static_cast<size_t>(t0 + ta) * static_cast<size_t>(flat_d);
      const float* xb = (tb < nt) ? (xa + static_cast<size_t>(flat_d)) : xa;
      float qa = 0.0f, qb = 0.0f;
      if ((flat_d & 3) == 0) {
        const int n4 = flat_d >> 2;
        const float4* pa = reinterpret_cast<const float4*>(xa);
        const float4* pb = reinterpret_cast<const float4*>(xb);
        for (int i = lane; i < n4; i += 32) {
          const float4 va = pa[i];
          qa = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, qa))));
          if (tb < nt) {
            const float4 vb = pb[i];
            qb = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, qb))));
          }
        }
      } else {
        for (int i = lane; i < flat_d; i += 32) {
          qa = fmaf(xa[i], xa[i], qa);
          if (tb < nt) qb = fmaf(xb[i], xb[i], qb);
        }
      }
      qa = MhcWarpReduceSumF(qa);
      if (tb < nt) qb = MhcWarpReduceSumF(qb);
      if (lane == 0) {
        out_inv_rms_t[t0 + ta] = rsqrtf(qa / static_cast<float>(flat_d) + rms_eps);
        if (tb < nt) out_inv_rms_t[t0 + tb] = rsqrtf(qb / static_cast<float>(flat_d) + rms_eps);
      }
    }
    return;
  }

  // Tile hc_fn_f16 row in chunks of 1024 halves (2 KiB LDS) shared across all 16 tokens in the block!
  alignas(8) __shared__ __half s_w[1024];
  const __half* row = hc_fn_f16 + static_cast<size_t>(o) * static_cast<size_t>(flat_d);
  const float* xa = (ta < nt) ? (streams_txmxd + static_cast<size_t>(t0 + ta) * static_cast<size_t>(flat_d)) : nullptr;
  const float* xb = (tb < nt) ? (streams_txmxd + static_cast<size_t>(t0 + tb) * static_cast<size_t>(flat_d)) : nullptr;
  float aa = 0.0f, ab = 0.0f;

  for (int base = 0; base < flat_d; base += 1024) {
    const int chunk = ((base + 1024) <= flat_d) ? 1024 : (flat_d - base);
    for (int i = tid; i < chunk; i += 256) s_w[i] = row[base + i];
    __syncthreads();
    if (xa) {
      if ((flat_d & 3) == 0 && (chunk & 3) == 0 && (base & 3) == 0) {
        const int c4 = chunk >> 2;
        const uint2* sw4 = reinterpret_cast<const uint2*>(s_w);
        const float4* pa = reinterpret_cast<const float4*>(xa + base);
        const float4* pb = xb ? reinterpret_cast<const float4*>(xb + base) : pa;
        for (int i = lane; i < c4; i += 32) {
          const uint2 rw = sw4[i];
          const float2 r01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
          const float2 r23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
          const float4 va = pa[i];
          aa = fmaf(r01.x, va.x, fmaf(r01.y, va.y, fmaf(r23.x, va.z, fmaf(r23.y, va.w, aa))));
          if (xb) {
            const float4 vb = pb[i];
            ab = fmaf(r01.x, vb.x, fmaf(r01.y, vb.y, fmaf(r23.x, vb.z, fmaf(r23.y, vb.w, ab))));
          }
        }
      } else {
        for (int i = lane; i < chunk; i += 32) {
          const float rv = __half2float(s_w[i]);
          aa = fmaf(rv, xa[base + i], aa);
          if (xb) ab = fmaf(rv, xb[base + i], ab);
        }
      }
    }
    __syncthreads();
  }

  if (xa) {
    aa = MhcWarpReduceSumF(aa);
    if (xb) ab = MhcWarpReduceSumF(ab);
    if (lane == 0) {
      out_part_txo[static_cast<size_t>(t0 + ta) * static_cast<size_t>(out_d) + static_cast<size_t>(o)] = aa;
      if (xb) {
        out_part_txo[static_cast<size_t>(t0 + tb) * static_cast<size_t>(out_d) + static_cast<size_t>(o)] = ab;
      }
    }
  }
}

// 8-token-tiled single-pass prefill F16 mHC dynamic-coeff kernel (T >= 16, out_d <= 24):
// Loads s_w[out_d][128] (6 KiB LDS) cooperatively ONCE per 8 tokens while each warp processes 1 token and reads
// streams[t, flat_d] ONCE! Cuts DRAM traffic from 301 GB to 12.2 GB at T=2048 (~65 ms vs 329-450 ms!).
// Grid: ceil(T / 8), Block: 256 (8 warps = 8 tokens). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcDynamicCoeffsF16SinglePassKernel(
    const float* __restrict__ streams_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int m, int d, float rms_eps, float* __restrict__ out_part_txo, float* __restrict__ out_inv_rms_t) {
  const int flat_d = m * d;
  const int out_d = 2 * m + m * m;
  const int t0 = static_cast<int>(blockIdx.x) * 8;
  if (t0 >= T || flat_d <= 0 || out_d <= 0 || out_d > 24) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t = t0 + warp;
  const bool active = (t < T);
  const float* x = active ? (streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(flat_d)) : nullptr;

  alignas(16) __shared__ __half s_w[24 * 128];

  float acc[24];
#pragma unroll
  for (int o = 0; o < 24; ++o) acc[o] = 0.0f;
  float sq = 0.0f;

  const bool vec4_d = ((flat_d & 3) == 0);
  const int n_w4 = out_d * 32;  // 32 uint2 (= 128 halves) per row
  uint2* sw4 = reinterpret_cast<uint2*>(s_w);

  for (int base = 0; base < flat_d; base += 128) {
    const int chunk = ((base + 128) <= flat_d) ? 128 : (flat_d - base);
    if (vec4_d && chunk == 128) {
      const int base4 = base >> 2;
      const int fd4 = flat_d >> 2;
      const uint2* fn4 = reinterpret_cast<const uint2*>(hc_fn_f16);
      for (int idx = tid; idx < n_w4; idx += 256) {
        const int o = idx >> 5;
        const int c4 = idx & 31;
        sw4[idx] = fn4[static_cast<size_t>(o) * static_cast<size_t>(fd4) + static_cast<size_t>(base4 + c4)];
      }
      __syncthreads();
      if (active) {
        const float4 xv = reinterpret_cast<const float4*>(x + base)[lane];
        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
#pragma unroll
        for (int o = 0; o < 24; ++o) {
          if (o < out_d) {
            const uint2 rw = sw4[o * 32 + lane];
            const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
            const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
            acc[o] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[o]))));
          }
        }
      }
    } else {
      const int tot_h = out_d * chunk;
      for (int idx = tid; idx < tot_h; idx += 256) {
        const int o = idx / chunk;
        const int c = idx - o * chunk;
        s_w[o * 128 + c] = hc_fn_f16[static_cast<size_t>(o) * static_cast<size_t>(flat_d) + static_cast<size_t>(base + c)];
      }
      __syncthreads();
      if (active) {
        for (int c = lane; c < chunk; c += 32) {
          const float xv = x[base + c];
          sq = fmaf(xv, xv, sq);
#pragma unroll
          for (int o = 0; o < 24; ++o) {
            if (o < out_d) acc[o] = fmaf(__half2float(s_w[o * 128 + c]), xv, acc[o]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    sq = MhcWarpReduceSumF(sq);
    if (lane == 0) out_inv_rms_t[t] = rsqrtf(sq / static_cast<float>(flat_d) + rms_eps);
#pragma unroll
    for (int o = 0; o < 24; ++o) {
      if (o < out_d) {
        const float v = MhcWarpReduceSumF(acc[o]);
        if (lane == 0) out_part_txo[static_cast<size_t>(t) * static_cast<size_t>(out_d) + static_cast<size_t>(o)] = v;
      }
    }
  }
}

// Fused Stage 2 of multi-CU mHC: Sinkhorn-Knopp + MhcPreMix + RmsNorm in ONE kernel launch!
// Eliminates 2 launches + sub_in DRAM round-trip per mHC sublayer (180 launches saved/token). SCRATCH=0.
// Grid: T blocks, Block: 256 threads (8 waves).
__global__ void __launch_bounds__(256) Glm5NextMhcSinkhornPreMixNormKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ part_sxtxo,
    const float* __restrict__ inv_rms_t, const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    const float* __restrict__ norm_w_d, int T, int m, int d, int S, int sinkhorn_iters, float hc_eps, float rms_eps,
    float* __restrict__ out_h_pre_txm, float* __restrict__ out_h_post_txm, float* __restrict__ out_h_res_txmxm,
    float* __restrict__ out_sub_norm_txd, const float* __restrict__ sq_part_sxt = nullptr) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || m > kMhcMaxMult || d <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int out_d = 2 * m + m * m;
  __shared__ float s_raw[kMhcMaxOut];
  __shared__ float s_hpre[kMhcMaxMult];
  __shared__ float s_red[8];
  __shared__ double s_p[kMhcMaxMult * kMhcMaxMult];

  // Fast 16-lane Wave32 FP32 in-register 4x4 Sinkhorn-Knopp for m == 4 (GLM-5.3-Flash):
  // Eliminates 160 serial software-emulated FP64 divisions on thread 0 (~75 us -> ~0.3 us, saving ~6.8 ms/token!).
  if (m == 4) {
    if (warp == 0) {
      float inv_rms = 0.0f;
      if (sq_part_sxt != nullptr) {
        float sq_tot = 0.0f;
        for (int s = 0; s < S; ++s) sq_tot += sq_part_sxt[static_cast<size_t>(s) * static_cast<size_t>(T) + t];
        inv_rms = rsqrtf(sq_tot / static_cast<float>(4 * d) + rms_eps);
      } else {
        inv_rms = inv_rms_t[t];
      }
      const float sc_pre = hc_scale[0];
      const float sc_post = hc_scale[1];
      const float sc_res = hc_scale[2];
      float* dst_pre = out_h_pre_txm + static_cast<size_t>(t) * 4u;
      float* dst_post = out_h_post_txm + static_cast<size_t>(t) * 4u;
      float* dst_res = out_h_res_txmxm + static_cast<size_t>(t) * 16u;

      float raw_val = 0.0f;
      if (lane < 24) {
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) {
          sum += part_sxtxo[(static_cast<size_t>(s) * static_cast<size_t>(T) + static_cast<size_t>(t)) * 24u +
                            static_cast<size_t>(lane)];
        }
        raw_val = sum * inv_rms;
      }
      // Exchange lane-owned raw_val strictly via Wave32 VGPR shuffles (zero unsynchronized cross-lane LDS reads!).
      const float raw_post = __shfl(raw_val, 4 + (lane & 3), 32);
      const int idx16 = lane & 15;
      const float raw_res = __shfl(raw_val, 8 + idx16, 32);
      if (lane < 4) {
        const float hp = MhcSigmoidF(sc_pre * raw_val + hc_base[lane]) + hc_eps;
        dst_pre[lane] = hp;
        s_hpre[lane] = hp;
        dst_post[lane] = 2.0f * MhcSigmoidF(sc_post * raw_post + hc_base[4 + lane]);
      }

      // Lanes 0..15 hold matrix element (r = lane >> 2, c = lane & 3); warp shuffles cover all 32 lanes safely.
      float v = sc_res * raw_res + hc_base[8 + idx16];
      float rmax = fmaxf(v, __shfl_xor(v, 1, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
      float p = expf(v - rmax);
      float rsum = p + __shfl_xor(p, 1, 32);
      rsum = rsum + __shfl_xor(rsum, 2, 32);
      p = p * (1.0f / rsum) + hc_eps;

      // Initial col norm.
      float csum = p + __shfl_xor(p, 4, 32);
      csum = csum + __shfl_xor(csum, 8, 32);
      p *= 1.0f / (csum + hc_eps);

      // (sinkhorn_iters - 1) x (row norm, col norm) in registers across 16 parallel lanes!
      for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        float rs = p + __shfl_xor(p, 1, 32);
        rs = rs + __shfl_xor(rs, 2, 32);
        p *= 1.0f / (rs + hc_eps);
        float cs = p + __shfl_xor(p, 4, 32);
        cs = cs + __shfl_xor(cs, 8, 32);
        p *= 1.0f / (cs + hc_eps);
      }
      if (lane < 16) dst_res[lane] = p;
    }
  } else if (tid == 0) {
    const float inv_rms = inv_rms_t[t];
    for (int o = 0; o < out_d; ++o) {
      float sum = 0.0f;
      for (int s = 0; s < S; ++s) {
        sum += part_sxtxo[(static_cast<size_t>(s) * static_cast<size_t>(T) + static_cast<size_t>(t)) *
                              static_cast<size_t>(out_d) +
                          static_cast<size_t>(o)];
      }
      s_raw[o] = sum * inv_rms;
    }

    float* dst_pre = out_h_pre_txm + static_cast<size_t>(t) * static_cast<size_t>(m);
    float* dst_post = out_h_post_txm + static_cast<size_t>(t) * static_cast<size_t>(m);
    float* dst_res = out_h_res_txmxm + static_cast<size_t>(t) * static_cast<size_t>(m * m);

    const float sc_pre = hc_scale[0];
    const float sc_post = hc_scale[1];
    const float sc_res = hc_scale[2];
    const double deps = static_cast<double>(hc_eps);
    for (int i = 0; i < m; ++i) {
      const float hp = MhcSigmoidF(sc_pre * s_raw[i] + hc_base[i]) + hc_eps;
      dst_pre[i] = hp;
      s_hpre[i] = hp;
      dst_post[i] = 2.0f * MhcSigmoidF(sc_post * s_raw[m + i] + hc_base[m + i]);
    }

    for (int r = 0; r < m; ++r) {
      double row_max = static_cast<double>(sc_res * s_raw[2 * m + r * m] + hc_base[2 * m + r * m]);
      for (int c = 1; c < m; ++c) {
        const double v = static_cast<double>(sc_res * s_raw[2 * m + r * m + c] + hc_base[2 * m + r * m + c]);
        if (v > row_max) row_max = v;
      }
      double row_sum = 0.0;
      for (int c = 0; c < m; ++c) {
        const double v = static_cast<double>(sc_res * s_raw[2 * m + r * m + c] + hc_base[2 * m + r * m + c]);
        const double e = exp(v - row_max);
        s_p[r * m + c] = e;
        row_sum += e;
      }
      const double inv_r = 1.0 / row_sum;
      for (int c = 0; c < m; ++c) s_p[r * m + c] = s_p[r * m + c] * inv_r + deps;
    }

    for (int c = 0; c < m; ++c) {
      double s = deps;
      for (int r = 0; r < m; ++r) s += s_p[r * m + c];
      const double inv = 1.0 / s;
      for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int r = 0; r < m; ++r) {
        double s = deps;
        for (int c = 0; c < m; ++c) s += s_p[r * m + c];
        const double inv = 1.0 / s;
        for (int c = 0; c < m; ++c) s_p[r * m + c] *= inv;
      }
      for (int c = 0; c < m; ++c) {
        double s = deps;
        for (int r = 0; r < m; ++r) s += s_p[r * m + c];
        const double inv = 1.0 / s;
        for (int r = 0; r < m; ++r) s_p[r * m + c] *= inv;
      }
    }
    for (int i = 0; i < m * m; ++i) dst_res[i] = static_cast<float>(s_p[i]);
  }
  __syncthreads();

  const float* st = streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m * d);
  float* dst = out_sub_norm_txd + static_cast<size_t>(t) * static_cast<size_t>(d);

  // Fast single-pass register-held PreMix + RmsNorm for m == 4 && d <= 4096 (0 Pass-1 store, 0 Pass-2 reload!).
  if ((d & 3) == 0 && m == 4 && d <= 4096) {
    const int n4 = d >> 2;
    const float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    const float4* s0 = reinterpret_cast<const float4*>(st);
    const float4* s1 = reinterpret_cast<const float4*>(st + static_cast<size_t>(d));
    const float4* s2 = reinterpret_cast<const float4*>(st + 2u * static_cast<size_t>(d));
    const float4* s3 = reinterpret_cast<const float4*>(st + 3u * static_cast<size_t>(d));
    float4* d4 = reinterpret_cast<float4*>(dst);
    float4 reg[4];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = tid + k * 256;
      if (i < n4) {
        const float4 v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
        float4 acc;
        acc.x = h0 * v0.x + h1 * v1.x + h2 * v2.x + h3 * v3.x;
        acc.y = h0 * v0.y + h1 * v1.y + h2 * v2.y + h3 * v3.y;
        acc.z = h0 * v0.z + h1 * v1.z + h2 * v2.z + h3 * v3.z;
        acc.w = h0 * v0.w + h1 * v1.w + h2 * v2.w + h3 * v3.w;
        reg[k] = acc;
        sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
      }
    }
    sq = MhcWarpReduceSumF(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
      for (int w = 0; w < 8; ++w) total += s_red[w];
      s_red[0] = rsqrtf(total / static_cast<float>(d) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const float4* w4 = norm_w_d ? reinterpret_cast<const float4*>(norm_w_d) : nullptr;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = tid + k * 256;
      if (i < n4) {
        float4 v = reg[k];
        if (w4) {
          const float4 w = w4[i];
          v.x = (v.x * inv) * w.x;
          v.y = (v.y * inv) * w.y;
          v.z = (v.z * inv) * w.z;
          v.w = (v.w * inv) * w.w;
        } else {
          v.x *= inv;
          v.y *= inv;
          v.z *= inv;
          v.w *= inv;
        }
        d4[i] = v;
      }
    }
    return;
  }

  // Pass 1: PreMix into dst and accumulate sum of squares in one pass (float4 vectorized when d % 4 == 0).
  float sq = 0.0f;
  if ((d & 3) == 0 && m == 4) {
    const int n4 = d >> 2;
    const float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    const float4* s0 = reinterpret_cast<const float4*>(st);
    const float4* s1 = reinterpret_cast<const float4*>(st + static_cast<size_t>(d));
    const float4* s2 = reinterpret_cast<const float4*>(st + 2u * static_cast<size_t>(d));
    const float4* s3 = reinterpret_cast<const float4*>(st + 3u * static_cast<size_t>(d));
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < n4; i += 256) {
      const float4 v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
      float4 acc;
      acc.x = h0 * v0.x + h1 * v1.x + h2 * v2.x + h3 * v3.x;
      acc.y = h0 * v0.y + h1 * v1.y + h2 * v2.y + h3 * v3.y;
      acc.z = h0 * v0.z + h1 * v1.z + h2 * v2.z + h3 * v3.z;
      acc.w = h0 * v0.w + h1 * v1.w + h2 * v2.w + h3 * v3.w;
      d4[i] = acc;
      sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
    }
  } else {
    for (int i = tid; i < d; i += 256) {
      float acc = 0.0f;
      for (int s = 0; s < m; ++s) {
        acc += s_hpre[s] * st[static_cast<size_t>(s) * static_cast<size_t>(d) + static_cast<size_t>(i)];
      }
      dst[i] = acc;
      sq = fmaf(acc, acc, sq);
    }
  }
  sq = MhcWarpReduceSumF(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    s_red[0] = rsqrtf(total / static_cast<float>(d) + rms_eps);
  }
  __syncthreads();
  const float inv = s_red[0];

  // Pass 2: Scale by inv_rms * norm_w in-place (dst stays hot in L1!).
  if ((d & 3) == 0) {
    const int n4 = d >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* w4 = norm_w_d ? reinterpret_cast<const float4*>(norm_w_d) : nullptr;
    for (int i = tid; i < n4; i += 256) {
      float4 v = d4[i];
      if (w4) {
        const float4 w = w4[i];
        v.x = (v.x * inv) * w.x;
        v.y = (v.y * inv) * w.y;
        v.z = (v.z * inv) * w.z;
        v.w = (v.w * inv) * w.w;
      } else {
        v.x *= inv;
        v.y *= inv;
        v.z *= inv;
        v.w *= inv;
      }
      d4[i] = v;
    }
  } else {
    for (int i = tid; i < d; i += 256) {
      const float scaled = dst[i] * inv;
      dst[i] = norm_w_d ? (scaled * norm_w_d[i]) : scaled;
    }
  }
}

// Residual + branch update across m streams (matching modeling_glm5_next.py:652-654 comb.T @ residual):
//   out_streams[t, r, i] = h_post[t, r] * sublayer[t, i] + sum_c h_res[t, c, r] * streams[t, c, i].
// Grid: (T * m) blocks, Block: 256 threads (float4 vectorized for m == 4 && d % 4 == 0).
__global__ void __launch_bounds__(256) Glm5NextMhcPostResUpdateKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ sublayer_txd,
    const float* __restrict__ h_res_txmxm, const float* __restrict__ h_post_txm,
    int T, int m, int d, float* __restrict__ out_streams_txmxd) {
  const int blk = static_cast<int>(blockIdx.x);
  const int t = blk / m;
  const int r = blk % m;
  if (t >= T) return;

  const float* st = streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m * d);
  const float* sub = sublayer_txd + static_cast<size_t>(t) * static_cast<size_t>(d);
  const float* hr_mat = h_res_txmxm + static_cast<size_t>(t) * static_cast<size_t>(m * m);
  const float post_w = h_post_txm[static_cast<size_t>(t) * static_cast<size_t>(m) + r];
  float* dst = out_streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m * d) +
               static_cast<size_t>(r) * static_cast<size_t>(d);

  if ((d & 3) == 0 && m == 4) {
    const int n4 = d >> 2;
    const float r0 = hr_mat[0 * 4 + r], r1 = hr_mat[1 * 4 + r], r2 = hr_mat[2 * 4 + r], r3 = hr_mat[3 * 4 + r];
    const float4* s0 = reinterpret_cast<const float4*>(st);
    const float4* s1 = reinterpret_cast<const float4*>(st + static_cast<size_t>(d));
    const float4* s2 = reinterpret_cast<const float4*>(st + 2u * static_cast<size_t>(d));
    const float4* s3 = reinterpret_cast<const float4*>(st + 3u * static_cast<size_t>(d));
    const float4* sb = reinterpret_cast<const float4*>(sub);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
      const float4 u = sb[i], v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
      float4 acc;
      acc.x = fmaf(r3, v3.x, fmaf(r2, v2.x, fmaf(r1, v1.x, fmaf(r0, v0.x, post_w * u.x))));
      acc.y = fmaf(r3, v3.y, fmaf(r2, v2.y, fmaf(r1, v1.y, fmaf(r0, v0.y, post_w * u.y))));
      acc.z = fmaf(r3, v3.z, fmaf(r2, v2.z, fmaf(r1, v1.z, fmaf(r0, v0.z, post_w * u.z))));
      acc.w = fmaf(r3, v3.w, fmaf(r2, v2.w, fmaf(r1, v1.w, fmaf(r0, v0.w, post_w * u.w))));
      d4[i] = acc;
    }
    return;
  }

  for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
    float acc = post_w * sub[i];
    for (int c = 0; c < m; ++c) {
      acc = fmaf(hr_mat[c * m + r], st[static_cast<size_t>(c) * static_cast<size_t>(d) + static_cast<size_t>(i)], acc);
    }
    dst[i] = acc;
  }
}

// 1-block-per-token fused mHC residual + branch update across all m == 4 streams (reads cur_streams & sublayer
// ONCE instead of 4x! 100% bit-exact with Glm5NextMhcPostResUpdateKernel). Grid: T blocks, Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcPostResUpdateFusedKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ sublayer_txd,
    const float* __restrict__ h_res_txmxm, const float* __restrict__ h_post_txm,
    int T, int d, float* __restrict__ out_streams_txmxd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || (d & 3) != 0) return;

  const size_t du = static_cast<size_t>(d);
  const float* st = streams_txmxd + static_cast<size_t>(t) * (4u * du);
  const float* sub = sublayer_txd + static_cast<size_t>(t) * du;
  const float* hr = h_res_txmxm + static_cast<size_t>(t) * 16u;
  const float* hp = h_post_txm + static_cast<size_t>(t) * 4u;
  float* dst = out_streams_txmxd + static_cast<size_t>(t) * (4u * du);

  const float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
  const float r00 = hr[0], r10 = hr[4], r20 = hr[8], r30 = hr[12];
  const float r01 = hr[1], r11 = hr[5], r21 = hr[9], r31 = hr[13];
  const float r02 = hr[2], r12 = hr[6], r22 = hr[10], r32 = hr[14];
  const float r03 = hr[3], r13 = hr[7], r23 = hr[11], r33 = hr[15];

  const int n4 = d >> 2;
  const float4* s0 = reinterpret_cast<const float4*>(st);
  const float4* s1 = reinterpret_cast<const float4*>(st + du);
  const float4* s2 = reinterpret_cast<const float4*>(st + 2u * du);
  const float4* s3 = reinterpret_cast<const float4*>(st + 3u * du);
  const float4* sb = reinterpret_cast<const float4*>(sub);
  float4* d0 = reinterpret_cast<float4*>(dst);
  float4* d1 = reinterpret_cast<float4*>(dst + du);
  float4* d2 = reinterpret_cast<float4*>(dst + 2u * du);
  float4* d3 = reinterpret_cast<float4*>(dst + 3u * du);

  for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
    const float4 u = sb[i], v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
    d0[i] = make_float4(fmaf(r30, v3.x, fmaf(r20, v2.x, fmaf(r10, v1.x, fmaf(r00, v0.x, p0 * u.x)))),
                        fmaf(r30, v3.y, fmaf(r20, v2.y, fmaf(r10, v1.y, fmaf(r00, v0.y, p0 * u.y)))),
                        fmaf(r30, v3.z, fmaf(r20, v2.z, fmaf(r10, v1.z, fmaf(r00, v0.z, p0 * u.z)))),
                        fmaf(r30, v3.w, fmaf(r20, v2.w, fmaf(r10, v1.w, fmaf(r00, v0.w, p0 * u.w)))));
    d1[i] = make_float4(fmaf(r31, v3.x, fmaf(r21, v2.x, fmaf(r11, v1.x, fmaf(r01, v0.x, p1 * u.x)))),
                        fmaf(r31, v3.y, fmaf(r21, v2.y, fmaf(r11, v1.y, fmaf(r01, v0.y, p1 * u.y)))),
                        fmaf(r31, v3.z, fmaf(r21, v2.z, fmaf(r11, v1.z, fmaf(r01, v0.z, p1 * u.z)))),
                        fmaf(r31, v3.w, fmaf(r21, v2.w, fmaf(r11, v1.w, fmaf(r01, v0.w, p1 * u.w)))));
    d2[i] = make_float4(fmaf(r32, v3.x, fmaf(r22, v2.x, fmaf(r12, v1.x, fmaf(r02, v0.x, p2 * u.x)))),
                        fmaf(r32, v3.y, fmaf(r22, v2.y, fmaf(r12, v1.y, fmaf(r02, v0.y, p2 * u.y)))),
                        fmaf(r32, v3.z, fmaf(r22, v2.z, fmaf(r12, v1.z, fmaf(r02, v0.z, p2 * u.z)))),
                        fmaf(r32, v3.w, fmaf(r22, v2.w, fmaf(r12, v1.w, fmaf(r02, v0.w, p2 * u.w)))));
    d3[i] = make_float4(fmaf(r33, v3.x, fmaf(r23, v2.x, fmaf(r13, v1.x, fmaf(r03, v0.x, p3 * u.x)))),
                        fmaf(r33, v3.y, fmaf(r23, v2.y, fmaf(r13, v1.y, fmaf(r03, v0.y, p3 * u.y)))),
                        fmaf(r33, v3.z, fmaf(r23, v2.z, fmaf(r13, v1.z, fmaf(r03, v0.z, p3 * u.z)))),
                        fmaf(r33, v3.w, fmaf(r23, v2.w, fmaf(r13, v1.w, fmaf(r03, v0.w, p3 * u.w)))));
  }
}

// Multi-CU split-H variant of Glm5NextMhcPostResUpdateFusedKernel for small T (T <= 8, 8 CUs at T=1, 32 CUs at T=4!).
// 100% 0-ULP bit-exact with Glm5NextMhcPostResUpdateFusedKernel. Grid: (ceil(d/512), T), Block: 128 threads. SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMhcPostResUpdateFusedSplitKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ sublayer_txd,
    const float* __restrict__ h_res_txmxm, const float* __restrict__ h_post_txm,
    int T, int d, float* __restrict__ out_streams_txmxd) {
  const int t = static_cast<int>(blockIdx.y);
  const int n4 = d >> 2;
  const int i = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (t >= T || (d & 3) != 0 || i >= n4) return;

  const size_t du = static_cast<size_t>(d);
  const float* st = streams_txmxd + static_cast<size_t>(t) * (4u * du);
  const float* sub = sublayer_txd + static_cast<size_t>(t) * du;
  const float* hr = h_res_txmxm + static_cast<size_t>(t) * 16u;
  const float* hp = h_post_txm + static_cast<size_t>(t) * 4u;
  float* dst = out_streams_txmxd + static_cast<size_t>(t) * (4u * du);

  const float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
  const float r00 = hr[0], r10 = hr[4], r20 = hr[8], r30 = hr[12];
  const float r01 = hr[1], r11 = hr[5], r21 = hr[9], r31 = hr[13];
  const float r02 = hr[2], r12 = hr[6], r22 = hr[10], r32 = hr[14];
  const float r03 = hr[3], r13 = hr[7], r23 = hr[11], r33 = hr[15];

  const float4 u = reinterpret_cast<const float4*>(sub)[i];
  const float4 v0 = reinterpret_cast<const float4*>(st)[i];
  const float4 v1 = reinterpret_cast<const float4*>(st + du)[i];
  const float4 v2 = reinterpret_cast<const float4*>(st + 2u * du)[i];
  const float4 v3 = reinterpret_cast<const float4*>(st + 3u * du)[i];

  reinterpret_cast<float4*>(dst)[i] =
      make_float4(fmaf(r30, v3.x, fmaf(r20, v2.x, fmaf(r10, v1.x, fmaf(r00, v0.x, p0 * u.x)))),
                  fmaf(r30, v3.y, fmaf(r20, v2.y, fmaf(r10, v1.y, fmaf(r00, v0.y, p0 * u.y)))),
                  fmaf(r30, v3.z, fmaf(r20, v2.z, fmaf(r10, v1.z, fmaf(r00, v0.z, p0 * u.z)))),
                  fmaf(r30, v3.w, fmaf(r20, v2.w, fmaf(r10, v1.w, fmaf(r00, v0.w, p0 * u.w)))));
  reinterpret_cast<float4*>(dst + du)[i] =
      make_float4(fmaf(r31, v3.x, fmaf(r21, v2.x, fmaf(r11, v1.x, fmaf(r01, v0.x, p1 * u.x)))),
                  fmaf(r31, v3.y, fmaf(r21, v2.y, fmaf(r11, v1.y, fmaf(r01, v0.y, p1 * u.y)))),
                  fmaf(r31, v3.z, fmaf(r21, v2.z, fmaf(r11, v1.z, fmaf(r01, v0.z, p1 * u.z)))),
                  fmaf(r31, v3.w, fmaf(r21, v2.w, fmaf(r11, v1.w, fmaf(r01, v0.w, p1 * u.w)))));
  reinterpret_cast<float4*>(dst + 2u * du)[i] =
      make_float4(fmaf(r32, v3.x, fmaf(r22, v2.x, fmaf(r12, v1.x, fmaf(r02, v0.x, p2 * u.x)))),
                  fmaf(r32, v3.y, fmaf(r22, v2.y, fmaf(r12, v1.y, fmaf(r02, v0.y, p2 * u.y)))),
                  fmaf(r32, v3.z, fmaf(r22, v2.z, fmaf(r12, v1.z, fmaf(r02, v0.z, p2 * u.z)))),
                  fmaf(r32, v3.w, fmaf(r22, v2.w, fmaf(r12, v1.w, fmaf(r02, v0.w, p2 * u.w)))));
  reinterpret_cast<float4*>(dst + 3u * du)[i] =
      make_float4(fmaf(r33, v3.x, fmaf(r23, v2.x, fmaf(r13, v1.x, fmaf(r03, v0.x, p3 * u.x)))),
                  fmaf(r33, v3.y, fmaf(r23, v2.y, fmaf(r13, v1.y, fmaf(r03, v0.y, p3 * u.y)))),
                  fmaf(r33, v3.z, fmaf(r23, v2.z, fmaf(r13, v1.z, fmaf(r03, v0.z, p3 * u.z)))),
                  fmaf(r33, v3.w, fmaf(r23, v2.w, fmaf(r13, v1.w, fmaf(r03, v0.w, p3 * u.w)))));
}

// Clamped IEEE-754 RNE FP16-stream prefill mHC dynamic-coeff kernel via Wave32 FP16 WMMA (off under CRUCIBLE_EXACT=1!):
// 16 tokens/block (128 blocks at 2K -> eliminates 40+24 CU tail wave!), 6 KiB LDS -> 4 WGs/CU, exact FP32 inv_rms.
// Grid: ceil(T / 16), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcDynamicCoeffsF16SinglePassStreamsF16Kernel(
    const __half* __restrict__ streams_f16_txmxd, const __half* __restrict__ hc_fn_f16,
    int T, int m, int d, float rms_eps, float* __restrict__ out_part_txo, float* __restrict__ out_inv_rms_t) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int flat_d = m * d;
  const int out_d = 2 * m + m * m;
  const int t0 = static_cast<int>(blockIdx.x) * 16;
  if (t0 >= T || flat_d <= 0 || out_d <= 0 || out_d > 24 || (flat_d & 3) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  union SharedMhcDynBuf {
    struct {
      _Float16 s_x[16 * 64];  // 2 KiB
      _Float16 s_w[32 * 64];  // 4 KiB
    } tiles;
    float s_red[3 * 16 * 32]; // 6 KiB (wk=1,2,3 partials; total 6 KiB LDS -> 4 WGs/CU!)
  };
  alignas(16) __shared__ SharedMhcDynBuf smem;
  _Float16* s_x = smem.tiles.s_x;
  _Float16* s_w = smem.tiles.s_w;

  const int r_ld = tid >> 3;         // 0..15 for s_x (tid < 128), 0..31 for s_w
  const int k8 = (tid & 7) << 3;     // 0, 8, 16, ..., 56
  const int tg_ld = t0 + r_ld;
  const bool x_tok_valid = (tid < 128 && tg_ld < T);
  const bool w_row_valid = (r_ld < out_d);
  const __half* x_row_ptr = x_tok_valid ? (streams_f16_txmxd + static_cast<size_t>(tg_ld) * static_cast<size_t>(flat_d)) : nullptr;
  const __half* w_row_ptr = w_row_valid ? (hc_fn_f16 + static_cast<size_t>(r_ld) * static_cast<size_t>(flat_d)) : nullptr;

  const int wn = (warp >> 2) & 1;    // 0..1 (output tile 0 or 16)
  const int wk = warp & 3;           // 0..3 (K-split 0, 16, 32, 48)
  const int w_wn_row = wn * 16 + col16;
  const int k_base = wk * 16;

  F32x8 acc = {};
  float my_sq = 0.0f;

#pragma nounroll
  for (int kb = 0; kb < flat_d; kb += 64) {
    const int k_off = kb + k8;
    if (tid < 128) {
      if (x_tok_valid && k_off + 8 <= flat_d) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row_ptr + k_off);
        *reinterpret_cast<uint4*>(&s_x[r_ld * 64 + k8]) = xv;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        my_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, my_sq))));
        my_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, my_sq))));
      } else if (x_tok_valid && k_off < flat_d) {
        const int rem = flat_d - k_off;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j < rem) {
            const __half hv = x_row_ptr[k_off + j];
            const float fv = __half2float(hv);
            my_sq = fmaf(fv, fv, my_sq);
            s_x[r_ld * 64 + k8 + j] = static_cast<_Float16>(hv);
          } else {
            s_x[r_ld * 64 + k8 + j] = static_cast<_Float16>(0.0f);
          }
        }
      } else {
        *reinterpret_cast<uint4*>(&s_x[r_ld * 64 + k8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    if (w_row_valid && k_off + 8 <= flat_d) {
      *reinterpret_cast<uint4*>(&s_w[r_ld * 64 + k8]) = *reinterpret_cast<const uint4*>(w_row_ptr + k_off);
    } else if (w_row_valid && k_off < flat_d) {
      const int rem = flat_d - k_off;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_w[r_ld * 64 + k8 + j] = (j < rem) ? static_cast<_Float16>(w_row_ptr[k_off + j]) : static_cast<_Float16>(0.0f);
      }
    } else {
      *reinterpret_cast<uint4*>(&s_w[r_ld * 64 + k8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    F16x16 a, b;
    uint4* ap = reinterpret_cast<uint4*>(&a);
    uint4* bp = reinterpret_cast<uint4*>(&b);
    const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[col16 * 64 + k_base]);
    const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[w_wn_row * 64 + k_base]);
    ap[0] = sx4[0];
    ap[1] = sx4[1];
    bp[0] = sw4[0];
    bp[1] = sw4[1];
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    __syncthreads();
  }

  // Exact 8-lane reduction for per-token inv_rms_t[t] (threads 8*r .. 8*r+7 all belong to token r for r=0..15!).
  if (tid < 128) {
    my_sq += __shfl_xor(my_sq, 1, 32);
    my_sq += __shfl_xor(my_sq, 2, 32);
    my_sq += __shfl_xor(my_sq, 4, 32);
    if ((tid & 7) == 0 && x_tok_valid) {
      out_inv_rms_t[tg_ld] = rsqrtf(my_sq / static_cast<float>(flat_d) + rms_eps);
    }
  }

  // Combine wk=1,2,3 partials into wk=0 via reused s_red[3, 16, 32] and store out_part_txo[t, o].
  const int oc = wn * 16 + col16;
  if (wk >= 1) {
    const int base_r = (wk - 1) * (16 * 32);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      smem.s_red[base_r + (row0 + 2 * z) * 32 + oc] = acc[z];
    }
  }
  __syncthreads();
  if (wk == 0 && oc < out_d) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lr = row0 + 2 * z;
      const int tg = t0 + lr;
      if (tg < T) {
        const float s01 = acc[z] + smem.s_red[lr * 32 + oc];
        const float s23 = smem.s_red[(16 * 32) + lr * 32 + oc] + smem.s_red[(32 * 32) + lr * 32 + oc];
        out_part_txo[static_cast<size_t>(tg) * static_cast<size_t>(out_d) + static_cast<size_t>(oc)] = s01 + s23;
      }
    }
  }
#endif
}

// Clamped FP16-stream Sinkhorn + PreMix + RmsNorm (m == 4, d % 4 == 0, off under CRUCIBLE_EXACT=1!).
// Reads FP16 streams_f16 (halving DRAM reads), emits FP32 out_sub_norm_txd. Grid: T blocks, Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcSinkhornPreMixNormStreamsF16Kernel(
    const __half* __restrict__ streams_f16_txmxd, const float* __restrict__ part_txo,
    const float* __restrict__ inv_rms_t, const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    const float* __restrict__ norm_w_d, int T, int d, int sinkhorn_iters, float hc_eps, float rms_eps,
    float* __restrict__ out_h_pre_txm, float* __restrict__ out_h_post_txm, float* __restrict__ out_h_res_txmxm,
    float* __restrict__ out_sub_norm_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || d <= 0 || (d & 3) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_hpre[4];
  __shared__ float s_red[8];

  if (warp == 0) {
    const float inv_rms = inv_rms_t[t];
    const float sc_pre = hc_scale[0];
    const float sc_post = hc_scale[1];
    const float sc_res = hc_scale[2];
    float* dst_pre = out_h_pre_txm + static_cast<size_t>(t) * 4u;
    float* dst_post = out_h_post_txm + static_cast<size_t>(t) * 4u;
    float* dst_res = out_h_res_txmxm + static_cast<size_t>(t) * 16u;

    float raw_val = 0.0f;
    if (lane < 24) raw_val = part_txo[static_cast<size_t>(t) * 24u + static_cast<size_t>(lane)] * inv_rms;
    const float raw_post = __shfl(raw_val, 4 + (lane & 3), 32);
    const int idx16 = lane & 15;
    const float raw_res = __shfl(raw_val, 8 + idx16, 32);
    if (lane < 4) {
      const float hp = MhcSigmoidF(sc_pre * raw_val + hc_base[lane]) + hc_eps;
      dst_pre[lane] = hp;
      s_hpre[lane] = hp;
      dst_post[lane] = 2.0f * MhcSigmoidF(sc_post * raw_post + hc_base[4 + lane]);
    }
    float v = sc_res * raw_res + hc_base[8 + idx16];
    float rmax = fmaxf(v, __shfl_xor(v, 1, 32));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
    float p = expf(v - rmax);
    float rsum = p + __shfl_xor(p, 1, 32);
    rsum = rsum + __shfl_xor(rsum, 2, 32);
    p = p * (1.0f / rsum) + hc_eps;
    float csum = p + __shfl_xor(p, 4, 32);
    csum = csum + __shfl_xor(csum, 8, 32);
    p *= 1.0f / (csum + hc_eps);
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      float rs = p + __shfl_xor(p, 1, 32);
      rs = rs + __shfl_xor(rs, 2, 32);
      p *= 1.0f / (rs + hc_eps);
      float cs = p + __shfl_xor(p, 4, 32);
      cs = cs + __shfl_xor(cs, 8, 32);
      p *= 1.0f / (cs + hc_eps);
    }
    if (lane < 16) dst_res[lane] = p;
  }
  __syncthreads();

  const size_t du = static_cast<size_t>(d);
  const __half* st = streams_f16_txmxd + static_cast<size_t>(t) * (4u * du);
  float* dst = out_sub_norm_txd + static_cast<size_t>(t) * du;
  const int n4 = d >> 2;
  const float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
  const uint2* s0 = reinterpret_cast<const uint2*>(st);
  const uint2* s1 = reinterpret_cast<const uint2*>(st + du);
  const uint2* s2 = reinterpret_cast<const uint2*>(st + 2u * du);
  const uint2* s3 = reinterpret_cast<const uint2*>(st + 3u * du);
  float4* d4 = reinterpret_cast<float4*>(dst);

  float sq = 0.0f;
  for (int i = tid; i < n4; i += 256) {
    const uint2 w0 = s0[i], w1 = s1[i], w2 = s2[i], w3 = s3[i];
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.x));
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.y));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.x));
    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.y));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.x));
    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.y));
    float4 acc;
    acc.x = h0 * a0.x + h1 * a1.x + h2 * a2.x + h3 * a3.x;
    acc.y = h0 * a0.y + h1 * a1.y + h2 * a2.y + h3 * a3.y;
    acc.z = h0 * b0.x + h1 * b1.x + h2 * b2.x + h3 * b3.x;
    acc.w = h0 * b0.y + h1 * b1.y + h2 * b2.y + h3 * b3.y;
    d4[i] = acc;
    sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
  }
  sq = MhcWarpReduceSumF(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    s_red[0] = rsqrtf(total / static_cast<float>(d) + rms_eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  const float4* w4 = norm_w_d ? reinterpret_cast<const float4*>(norm_w_d) : nullptr;
  for (int i = tid; i < n4; i += 256) {
    float4 v = d4[i];
    if (w4) {
      const float4 w = w4[i];
      v.x = (v.x * inv) * w.x;
      v.y = (v.y * inv) * w.y;
      v.z = (v.z * inv) * w.z;
      v.w = (v.w * inv) * w.w;
    } else {
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
    }
    d4[i] = v;
  }
}

// Keep the same FP32 FMA order and the same final FP16 clamp for both sources of the branch value.
template <class LoadBranch>
__device__ __forceinline__ void Glm5NextMhcPostResUpdateF16Body(
    const __half* __restrict__ streams_f16_txmxd, LoadBranch load_branch,
    const float* __restrict__ h_res_txmxm, const float* __restrict__ h_post_txm,
    int T, int d, __half* __restrict__ out_streams_f16_txmxd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || (d & 3) != 0) return;

  const size_t du = static_cast<size_t>(d);
  const __half* st = streams_f16_txmxd + static_cast<size_t>(t) * (4u * du);
  const float* hr = h_res_txmxm + static_cast<size_t>(t) * 16u;
  const float* hp = h_post_txm + static_cast<size_t>(t) * 4u;
  __half* dst = out_streams_f16_txmxd + static_cast<size_t>(t) * (4u * du);

  const float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
  const float r00 = hr[0], r10 = hr[4], r20 = hr[8], r30 = hr[12];
  const float r01 = hr[1], r11 = hr[5], r21 = hr[9], r31 = hr[13];
  const float r02 = hr[2], r12 = hr[6], r22 = hr[10], r32 = hr[14];
  const float r03 = hr[3], r13 = hr[7], r23 = hr[11], r33 = hr[15];

  const int n4 = d >> 2;
  const uint2* s0 = reinterpret_cast<const uint2*>(st);
  const uint2* s1 = reinterpret_cast<const uint2*>(st + du);
  const uint2* s2 = reinterpret_cast<const uint2*>(st + 2u * du);
  const uint2* s3 = reinterpret_cast<const uint2*>(st + 3u * du);
  uint2* d0 = reinterpret_cast<uint2*>(dst);
  uint2* d1 = reinterpret_cast<uint2*>(dst + du);
  uint2* d2 = reinterpret_cast<uint2*>(dst + 2u * du);
  uint2* d3 = reinterpret_cast<uint2*>(dst + 3u * du);

  auto pack4 = [](float x, float y, float z, float w) -> uint2 {
    const __half2 h01 = __floats2half2_rn(crucible::ClampFp16Range(x), crucible::ClampFp16Range(y));
    const __half2 h23 = __floats2half2_rn(crucible::ClampFp16Range(z), crucible::ClampFp16Range(w));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
  };

  for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
    const float4 u = load_branch(t, i);
    const uint2 w0 = s0[i], w1 = s1[i], w2 = s2[i], w3 = s3[i];
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.x));
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.y));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.x));
    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.y));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.x));
    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.y));

    d0[i] = pack4(fmaf(r30, a3.x, fmaf(r20, a2.x, fmaf(r10, a1.x, fmaf(r00, a0.x, p0 * u.x)))),
                  fmaf(r30, a3.y, fmaf(r20, a2.y, fmaf(r10, a1.y, fmaf(r00, a0.y, p0 * u.y)))),
                  fmaf(r30, b3.x, fmaf(r20, b2.x, fmaf(r10, b1.x, fmaf(r00, b0.x, p0 * u.z)))),
                  fmaf(r30, b3.y, fmaf(r20, b2.y, fmaf(r10, b1.y, fmaf(r00, b0.y, p0 * u.w)))));
    d1[i] = pack4(fmaf(r31, a3.x, fmaf(r21, a2.x, fmaf(r11, a1.x, fmaf(r01, a0.x, p1 * u.x)))),
                  fmaf(r31, a3.y, fmaf(r21, a2.y, fmaf(r11, a1.y, fmaf(r01, a0.y, p1 * u.y)))),
                  fmaf(r31, b3.x, fmaf(r21, b2.x, fmaf(r11, b1.x, fmaf(r01, b0.x, p1 * u.z)))),
                  fmaf(r31, b3.y, fmaf(r21, b2.y, fmaf(r11, b1.y, fmaf(r01, b0.y, p1 * u.w)))));
    d2[i] = pack4(fmaf(r32, a3.x, fmaf(r22, a2.x, fmaf(r12, a1.x, fmaf(r02, a0.x, p2 * u.x)))),
                  fmaf(r32, a3.y, fmaf(r22, a2.y, fmaf(r12, a1.y, fmaf(r02, a0.y, p2 * u.y)))),
                  fmaf(r32, b3.x, fmaf(r22, b2.x, fmaf(r12, b1.x, fmaf(r02, b0.x, p2 * u.z)))),
                  fmaf(r32, b3.y, fmaf(r22, b2.y, fmaf(r12, b1.y, fmaf(r02, b0.y, p2 * u.w)))));
    d3[i] = pack4(fmaf(r33, a3.x, fmaf(r23, a2.x, fmaf(r13, a1.x, fmaf(r03, a0.x, p3 * u.x)))),
                  fmaf(r33, a3.y, fmaf(r23, a2.y, fmaf(r13, a1.y, fmaf(r03, a0.y, p3 * u.y)))),
                  fmaf(r33, b3.x, fmaf(r23, b2.x, fmaf(r13, b1.x, fmaf(r03, b0.x, p3 * u.z)))),
                  fmaf(r33, b3.y, fmaf(r23, b2.y, fmaf(r13, b1.y, fmaf(r03, b0.y, p3 * u.w)))));
  }
}

// Clamped IEEE-754 RNE FP16-stream 1-block-per-token fused mHC residual + branch update (m == 4, d % 4 == 0).
// Cuts PostResUpdate DRAM traffic ~4.8x vs T*4 FP32 blocks (off under CRUCIBLE_EXACT=1!). Grid: T, Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcPostResUpdateFusedStreamsF16Kernel(
    const __half* __restrict__ streams_f16_txmxd, const float* __restrict__ sublayer_txd,
    const float* __restrict__ h_res_txmxm, const float* __restrict__ h_post_txm,
    int T, int d, __half* __restrict__ out_streams_f16_txmxd) {
  auto load = [=](int t, int i) {
    return reinterpret_cast<const float4*>(sublayer_txd + static_cast<size_t>(t) * d)[i];
  };
  Glm5NextMhcPostResUpdateF16Body(streams_f16_txmxd, load, h_res_txmxm, h_post_txm, T, d, out_streams_f16_txmxd);
}

// Clamped FP16-stream mHC collapse mean (1/4 across streams -> FP32 out[T, d]). Grid: T, Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcCollapseMeanStreamsF16Kernel(
    const __half* __restrict__ streams_f16_txmxd, int T, int d, float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || d <= 0 || (d & 3) != 0) return;
  const size_t du = static_cast<size_t>(d);
  const __half* st = streams_f16_txmxd + static_cast<size_t>(t) * (4u * du);
  float4* d4 = reinterpret_cast<float4*>(out_txd + static_cast<size_t>(t) * du);
  const uint2* s0 = reinterpret_cast<const uint2*>(st);
  const uint2* s1 = reinterpret_cast<const uint2*>(st + du);
  const uint2* s2 = reinterpret_cast<const uint2*>(st + 2u * du);
  const uint2* s3 = reinterpret_cast<const uint2*>(st + 3u * du);
  const int n4 = d >> 2;
  for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
    const uint2 w0 = s0[i], w1 = s1[i], w2 = s2[i], w3 = s3[i];
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.x));
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&w0.y));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&w1.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.x));
    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&w2.y));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.x));
    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&w3.y));
    d4[i] = make_float4((a0.x + a1.x + a2.x + a3.x) * 0.25f, (a0.y + a1.y + a2.y + a3.y) * 0.25f,
                        (b0.x + b1.x + b2.x + b3.x) * 0.25f, (b0.y + b1.y + b2.y + b3.y) * 0.25f);
  }
}

// Direct mHC stream collapse (1/m mean across streams -> out[T, d]) in ONE launch (eliminates T tiny memcpys!).
// Grid: T blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMhcCollapseMeanKernel(
    const float* __restrict__ streams_txmxd, int T, int m, int d, float* __restrict__ out_txd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || d <= 0) return;
  const float w = 1.0f / static_cast<float>(m);
  const float* st = streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m * d);
  float* dst = out_txd + static_cast<size_t>(t) * static_cast<size_t>(d);
  if (m == 4 && (d & 3) == 0) {
    const int n4 = d >> 2;
    const size_t du = static_cast<size_t>(d);
    const float4* s0 = reinterpret_cast<const float4*>(st);
    const float4* s1 = reinterpret_cast<const float4*>(st + du);
    const float4* s2 = reinterpret_cast<const float4*>(st + 2u * du);
    const float4* s3 = reinterpret_cast<const float4*>(st + 3u * du);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
      const float4 v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
      d4[i] = make_float4((v0.x + v1.x + v2.x + v3.x) * w, (v0.y + v1.y + v2.y + v3.y) * w,
                          (v0.z + v1.z + v2.z + v3.z) * w, (v0.w + v1.w + v2.w + v3.w) * w);
    }
    return;
  }
  for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
    float acc = 0.0f;
    for (int s = 0; s < m; ++s) {
      acc += w * st[static_cast<size_t>(s) * static_cast<size_t>(d) + static_cast<size_t>(i)];
    }
    dst[i] = acc;
  }
}

// Glm5NextLinearF16WmmaKernel is defined in gpu_moe_kernels.h so gpu_exl3_kernels.h can dispatch dense F16 WMMA directly.
// Clamped FP16-output variant of Glm5NextLinearF16WmmaKernel (halves KDA g_b DRAM write+read bandwidth!).
// Grid: (ceil(out_dim / 128), ceil(T / 64)), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextLinearF16WmmaOutF16Kernel(
    const __half* __restrict__ w_f16_oxi, const float* __restrict__ x_txi,
    int T, int out_dim, int in_dim, __half* __restrict__ out_f16_txo) {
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

  alignas(16) __shared__ _Float16 s_x[64 * 16];
  alignas(16) __shared__ _Float16 s_w[128 * 16];

  F32x8 acc[4] = {};
#pragma nounroll
  for (int kb = 0; kb < in_dim; kb += 16) {
    {
      const int r = tid >> 2;
      const int k4 = (tid & 3) << 2;
      const int tg = t0 + r;
      if (tg < T) {
        const float4 xv = *reinterpret_cast<const float4*>(x_txi + static_cast<size_t>(tg) * static_cast<size_t>(in_dim) + kb + k4);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                  *reinterpret_cast<const uint32_t*>(&h23));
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
        if (r < T) {
          out_f16_txo[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(col)] =
              __float2half_rn(crucible::ClampFp16Range(acc[rm][z]));
        }
      }
    }
  }
#endif
}

// Fused KDA f_b 8-wave FP16 WMMA (64x128 tile) + log_decay epilogue for T >= 32 prefill: eliminates 34 KdaLogDecay
// launches AND 4.56 GB of ws.kda_f DRAM traffic! Grid: (ceil(kw/128), ceil(T/64)), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaFbLogDecayWmmaKernel(
    const __half* __restrict__ f_b_w_f16, const float* __restrict__ fa_txr,
    const float* __restrict__ a_log_nh, const float* __restrict__ dt_bias,
    int T, int f_rank, int n_heads, int head_dim, int dt_bias_per_head, float lower_bound,
    float* __restrict__ out_log_decay_txkw) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int kw = n_heads * head_dim;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  if (o0 >= kw || t0 >= T || f_rank <= 0 || (f_rank & 15) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  alignas(16) __shared__ _Float16 s_x[64 * 16];
  alignas(16) __shared__ _Float16 s_w[128 * 16];

  F32x8 acc[4] = {};
#pragma nounroll
  for (int kb = 0; kb < f_rank; kb += 16) {
    {
      const int r = tid >> 2;
      const int k4 = (tid & 3) << 2;
      const int tg = t0 + r;
      if (tg < T) {
        const float4 xv = *reinterpret_cast<const float4*>(fa_txr + static_cast<size_t>(tg) * static_cast<size_t>(f_rank) + kb + k4);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                  *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(0u, 0u);
      }
    }
    {
      const int c = tid >> 1;
      const int k8 = (tid & 1) << 3;
      const int og = o0 + c;
      if (og < kw) {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) =
            *reinterpret_cast<const uint4*>(f_b_w_f16 + static_cast<size_t>(og) * static_cast<size_t>(f_rank) + kb + k8);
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
  if (col < kw) {
    const int h = col / head_dim;
    const float a = expf(a_log_nh[h]);
    const float bias_v = dt_bias ? (dt_bias_per_head ? dt_bias[h] : dt_bias[col]) : 0.0f;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = t0 + rm * 16 + row0 + 2 * z;
        if (r < T) {
          const float g = acc[rm][z] + bias_v;
          float lg;
          if (lower_bound < 0.0f) {
            lg = lower_bound / (1.0f + expf(-(a * g)));
          } else {
            const float sp = (g > 20.0f) ? g : ((g < -20.0f) ? expf(g) : log1pf(expf(g)));
            lg = -a * sp;
          }
          out_log_decay_txkw[static_cast<size_t>(r) * static_cast<size_t>(kw) + static_cast<size_t>(col)] = lg;
        }
      }
    }
  }
#endif
}

}  // namespace crucible::glm5next
