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
