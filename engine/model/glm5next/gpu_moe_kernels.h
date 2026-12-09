// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash MoE routing (sigmoid + noaux_tc + routed_scaling_factor),
// clamped SwiGLU (limit=10.0), Wave32 linear+bias, ungated shared-expert combine, and MTP layer-45 fusion.
// Engineered for SCRATCH=0.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kMoeMaxExperts = 512;
inline constexpr int kMoeMaxGroups = 32;

__device__ __forceinline__ double MoeWarpReduceSumD(double v) {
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

  __shared__ double s_red[8];
  double sq = 0.0;
  for (int i = tid; i < dim; i += 256) {
    const double v = static_cast<double>(src[i]);
    sq += v * v;
  }
  sq = MoeWarpReduceSumD(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    double total = 0.0;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    s_red[0] = 1.0 / sqrt(total / static_cast<double>(dim) + static_cast<double>(eps));
  }
  __syncthreads();
  const double inv = s_red[0];
  for (int i = tid; i < dim; i += 256) {
    const double scaled = static_cast<double>(src[i]) * inv;
    dst[i] = static_cast<float>(w_d ? (scaled * static_cast<double>(w_d[i])) : scaled);
  }
}

// Wave32 row-parallel linear projection y[t, o] = dot(W[o], x[t]) + bias[o].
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
  double acc = 0.0;
  for (int k = lane; k < in_dim; k += 32) {
    acc += static_cast<double>(row[k]) * static_cast<double>(x[k]);
  }
  acc = MoeWarpReduceSumD(acc);
  if (lane == 0) {
    if (bias_o) acc += static_cast<double>(bias_o[o]);
    out_txo[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = static_cast<float>(acc);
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
    int* __restrict__ out_ids_txk, float* __restrict__ out_weights_txk) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || n_experts <= 0 || n_experts > kMoeMaxExperts || top_k <= 0 || top_k > n_experts ||
      n_group <= 0 || n_group > kMoeMaxGroups || topk_group <= 0 || topk_group > n_group ||
      (n_experts % n_group) != 0 || top_k > (n_experts / n_group) * topk_group) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const float* logits = logits_txe + static_cast<size_t>(t) * static_cast<size_t>(n_experts);

  __shared__ double s_raw[kMoeMaxExperts];
  __shared__ double s_biased[kMoeMaxExperts];
  __shared__ uint8_t s_group_ok[kMoeMaxGroups];
  __shared__ uint8_t s_taken[kMoeMaxExperts];

  for (int e = tid; e < n_experts; e += 256) {
    const double r = static_cast<double>(MoeSigmoidF(logits[e]));
    s_raw[e] = r;
    s_biased[e] = r + (correction_bias_e ? static_cast<double>(correction_bias_e[e]) : 0.0);
    s_taken[e] = 0u;
  }
  for (int g = tid; g < n_group; g += 256) s_group_ok[g] = 0u;
  __syncthreads();

  if (tid == 0) {
    const int per_group = n_experts / n_group;
    if (topk_group >= n_group) {
      for (int g = 0; g < n_group; ++g) s_group_ok[g] = 1u;
    } else {
      for (int pick = 0; pick < topk_group; ++pick) {
        int best_g = -1;
        double best_s = -1e300;
        for (int g = 0; g < n_group; ++g) {
          if (s_group_ok[g]) continue;
          double top1 = -1e300;
          double top2 = -1e300;
          const int base = g * per_group;
          for (int j = 0; j < per_group; ++j) {
            const double v = s_biased[base + j];
            if (v > top1) {
              top2 = top1;
              top1 = v;
            } else if (v > top2) {
              top2 = v;
            }
          }
          const double gs = (per_group >= 2) ? (top1 + top2) : top1;
          if (best_g < 0 || gs > best_s) {
            best_g = g;
            best_s = gs;
          }
        }
        if (best_g >= 0) s_group_ok[best_g] = 1u;
      }
    }

    int* dst_ids = out_ids_txk + static_cast<size_t>(t) * static_cast<size_t>(top_k);
    float* dst_w = out_weights_txk + static_cast<size_t>(t) * static_cast<size_t>(top_k);
    double denom = 0.0;
    for (int k = 0; k < top_k; ++k) {
      int best_e = -1;
      double best_s = -1e300;
      for (int e = 0; e < n_experts; ++e) {
        if (s_taken[e] || !s_group_ok[e / per_group]) continue;
        const double v = s_biased[e];
        if (best_e < 0 || v > best_s) {
          best_e = e;
          best_s = v;
        }
      }
      if (best_e < 0) break;
      s_taken[best_e] = 1u;
      dst_ids[k] = best_e;
      denom += s_raw[best_e];
    }
    for (int k = 0; k < top_k; ++k) {
      double w = s_raw[dst_ids[k]];
      if (norm_topk_prob) w /= (denom + 1e-20);
      w *= static_cast<double>(routed_scaling_factor);
      dst_w[k] = static_cast<float>(w);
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
    double acc = sh ? static_cast<double>(sh[i]) : 0.0;
    for (int k = 0; k < top_k; ++k) {
      const size_t idx =
          (static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k)) *
              static_cast<size_t>(hidden) +
          static_cast<size_t>(i);
      acc += static_cast<double>(w[k]) * static_cast<double>(routed_out_txkxd[idx]);
    }
    dst[i] = static_cast<float>(acc);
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

  __shared__ double s_red_e[8];
  __shared__ double s_red_h[8];
  double sq_e = 0.0;
  double sq_h = 0.0;
  for (int i = tid; i < hidden; i += 256) {
    const double ve = static_cast<double>(en[i]);
    const double vh = static_cast<double>(hp[i]);
    sq_e += ve * ve;
    sq_h += vh * vh;
  }
  sq_e = MoeWarpReduceSumD(sq_e);
  sq_h = MoeWarpReduceSumD(sq_h);
  if (lane == 0) {
    s_red_e[warp] = sq_e;
    s_red_h[warp] = sq_h;
  }
  __syncthreads();
  if (tid == 0) {
    double te = 0.0;
    double th = 0.0;
    for (int w = 0; w < 8; ++w) {
      te += s_red_e[w];
      th += s_red_h[w];
    }
    s_red_e[0] = 1.0 / sqrt(te / static_cast<double>(hidden) + static_cast<double>(eps));
    s_red_h[0] = 1.0 / sqrt(th / static_cast<double>(hidden) + static_cast<double>(eps));
  }
  __syncthreads();
  const double inv_e = s_red_e[0];
  const double inv_h = s_red_h[0];
  for (int i = tid; i < hidden; i += 256) {
    const double ne = static_cast<double>(en[i]) * inv_e * (enorm_d ? static_cast<double>(enorm_d[i]) : 1.0);
    const double nh = static_cast<double>(hp[i]) * inv_h * (hnorm_d ? static_cast<double>(hnorm_d[i]) : 1.0);
    dst[i] = static_cast<float>(ne);
    dst[hidden + i] = static_cast<float>(nh);
  }
}

}  // namespace crucible::glm5next
