// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash 4-stream manifold-constrained hyper-connections (mHC).
// Engineered for zero scratch spills (SCRATCH=0): per-row double max-stabilized Sinkhorn-Knopp runs in LDS.
#pragma once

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

// Multi-CU 4-token-tiled mHC projection + RMS kernel (saturates all 40 CUs on T=1 via 2-way K-split and
// reads hc_fn 4x fewer times during prefill; SCRATCH=0):
//   - blockIdx.x < out_d: computes dot(hc_fn[o], x[t]) for split s = blockIdx.z in {0..S-1} -> out_part[(s*T + t)*out_d + o]
//   - blockIdx.x == out_d && blockIdx.z == 0: computes inv_rms[t] = rsqrt(mean(x[t]^2) + rms_eps) -> out_inv_rms[t]
// Grid: (out_d + 1, ceil(T / 4), S), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMhcProjectDotKernel(
    const float* __restrict__ streams_txmxd, const float* __restrict__ hc_fn,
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

  const float* row = hc_fn + static_cast<size_t>(o) * static_cast<size_t>(flat_d);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((flat_d & 3) == 0) {
    const int n4 = flat_d >> 2;
    const int begin4 = (n4 * s) / S;
    const int end4 = (n4 * (s + 1)) / S;
    const float4* r4 = reinterpret_cast<const float4*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int i = begin4 + tid; i < end4; i += 256) {
      const float4 rv = r4[i];
      const float4 v0 = p0[i];
      a0 = fmaf(rv.x, v0.x, fmaf(rv.y, v0.y, fmaf(rv.z, v0.z, fmaf(rv.w, v0.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[i];
        a1 = fmaf(rv.x, v1.x, fmaf(rv.y, v1.y, fmaf(rv.z, v1.z, fmaf(rv.w, v1.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[i];
        a2 = fmaf(rv.x, v2.x, fmaf(rv.y, v2.y, fmaf(rv.z, v2.z, fmaf(rv.w, v2.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[i];
        a3 = fmaf(rv.x, v3.x, fmaf(rv.y, v3.y, fmaf(rv.z, v3.z, fmaf(rv.w, v3.w, a3))));
      }
    }
  } else {
    const int begin = (flat_d * s) / S;
    const int end = (flat_d * (s + 1)) / S;
    for (int i = begin + tid; i < end; i += 256) {
      const float rv = row[i];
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

// Stage 2 of multi-CU mHC: sums K-split dot partials, scales by inv_rms, and runs double 4x4 Sinkhorn-Knopp.
// Grid: T blocks, Block: 32 threads (1 wave, SCRATCH=0).
__global__ void __launch_bounds__(32) Glm5NextMhcSinkhornEmitKernel(
    const float* __restrict__ part_sxtxo, const float* __restrict__ inv_rms_t,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    int T, int m, int S, int sinkhorn_iters, float hc_eps,
    float* __restrict__ out_h_pre_txm, float* __restrict__ out_h_post_txm,
    float* __restrict__ out_h_res_txmxm) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || m > kMhcMaxMult || threadIdx.x != 0) return;

  const int out_d = 2 * m + m * m;
  const float inv_rms = inv_rms_t[t];
  __shared__ float s_raw[kMhcMaxOut];
  __shared__ double s_p[kMhcMaxMult * kMhcMaxMult];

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
    dst_pre[i] = MhcSigmoidF(sc_pre * s_raw[i] + hc_base[i]) + hc_eps;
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

// Residual + branch update across m streams (matching modeling_glm5_next.py:652-654 comb.T @ residual):
//   out_streams[t, r, i] = h_post[t, r] * sublayer[t, i] + sum_c h_res[t, c, r] * streams[t, c, i].
// Grid: (T * m) blocks, Block: 256 threads.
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

  for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
    float acc = post_w * sub[i];
    for (int c = 0; c < m; ++c) {
      acc = fmaf(hr_mat[c * m + r], st[static_cast<size_t>(c) * static_cast<size_t>(d) + static_cast<size_t>(i)], acc);
    }
    dst[i] = acc;
  }
}

}  // namespace crucible::glm5next
