// Post-attention, MoE, final-head, dense-linear, and EXL3 mul1 K=2..8 reuse kernels for inkling2_loop.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "gpu_kernels.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

// ---------------------------------------------------------------------------
// Kernel 6: InklingPostAttnConvResidualKernel (Post-Attn ShortConv + Boundary Residual)
// ---------------------------------------------------------------------------
// Grid: ((D + 255) / 256, R), Block: 256.
__global__ void __launch_bounds__(256) InklingPostAttnConvResidualKernel(
    const float* __restrict__ o_lin, const float* __restrict__ post_attn_conv,
    float* __restrict__ conv_attn_ring, const float* __restrict__ block_residual,
    int n_tokens, int hidden, int sconv_k, bool is_boundary,
    float* __restrict__ residual_out) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;

  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_attn_conv + size_t(c) * size_t(sconv_k);
  const float x0 = o_lin[size_t(t) * size_t(hidden) + size_t(c)];
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = (t >= lag)
                         ? o_lin[size_t(t - lag) * size_t(hidden) + size_t(c)]
                         : conv_attn_ring[size_t(hist_len - (lag - t)) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  residual_out[idx] = is_boundary ? y : (block_residual[idx] + y);

  if (n_tokens == 1 && hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_attn_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_attn_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_attn_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

// ---------------------------------------------------------------------------
// Kernel 7: InklingMlpPrepRouterKernel (MLP AttnRes + ctrl_mlp + mlp_norm + FP32 Top-K Router)
// ---------------------------------------------------------------------------
// Grid: R, Block: 256. Dynamic shared memory: (2 * hidden + rank) * sizeof(float).
__global__ void __launch_bounds__(256) InklingMlpPrepRouterKernel(
    const float* __restrict__ residual, const float* __restrict__ blocks, int n_blocks,
    const float* __restrict__ mlp_query, const float* __restrict__ msg_mlp,
    DeviceMessageGate ctrl_mlp, const float* __restrict__ mlp_norm,
    const float* __restrict__ router_w, const float* __restrict__ router_bias,
    int n_tokens, int hidden, int rank, int n_experts, int top_k,
    bool has_msg, float route_scale, float eps, bool bf16_act,
    float* __restrict__ mlp_in_out, int* __restrict__ top_k_idx_out, float* __restrict__ top_k_w_out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ float smem[];
  float* s_h = smem;
  float* s_m = smem + hidden;
  float* s_z = smem + 2 * hidden;
  __shared__ float s_red[8];
  __shared__ float s_inv[kMaxAttnResBlocks];
  __shared__ float s_p[kMaxAttnResBlocks];
  __shared__ float s_score[kMaxMoeExperts];
  __shared__ float s_biased[kMaxMoeExperts];
  __shared__ uint8_t s_used[kMaxMoeExperts];

  DevComputeSrcInvRms(blocks, n_blocks, residual, t, n_tokens, hidden, eps, s_inv, s_red);
  DevAttnResMixSingle(blocks, n_blocks, residual, s_inv, mlp_query, t, n_tokens, hidden, s_p, s_red, s_h);

  if (has_msg) {
    const float* mm = msg_mlp + size_t(t) * size_t(hidden);
    for (int i = tid; i < hidden; i += 256) s_m[i] = mm[i];
    __syncthreads();
    DevApplyMessageGateInPlace(s_h, s_m, ctrl_mlp, hidden, rank, eps, s_z, s_red);
  }

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float v = s_h[i];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  float* dst_in = mlp_in_out + size_t(t) * size_t(hidden);
  for (int i = tid; i < hidden; i += 256) {
    const float v = DevMaybeBf16(s_h[i] * inv_rms * mlp_norm[i], bf16_act);
    s_h[i] = v;
    dst_in[i] = v;
  }
  __syncthreads();

  // FP32 sigmoid_score_bias_topk_scaled router (n_shared_experts = 0).
  for (int e = wave; e < n_experts; e += 8) {
    const float* rw = router_w + size_t(e) * size_t(hidden);
    float acc = 0.0f;
    for (int i = lane; i < hidden; i += 32) acc += s_h[i] * rw[i];
    const float logit = crucible::WaveSum(acc);
    if (lane == 0) {
      const float sc = DevSigmoid(logit);
      s_score[e] = sc;
      s_biased[e] = sc + router_bias[e];
    }
  }
  __syncthreads();

  if (tid < n_experts) s_used[tid] = 0;
  __syncthreads();

  if (tid == 0) {
    int* idx_dst = top_k_idx_out + size_t(t) * size_t(top_k);
    float* w_dst = top_k_w_out + size_t(t) * size_t(top_k);
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = -1;
      float best_b = -INFINITY;
      for (int e = 0; e < n_experts; ++e) {
        if (s_used[e]) continue;
        const float bv = s_biased[e];
        if (best_e < 0 || bv > best_b) {
          best_e = e;
          best_b = bv;
        }
      }
      s_used[best_e] = 1;
      idx_dst[k] = best_e;
      w_dst[k] = s_score[best_e];
      w_sum += s_score[best_e];
    }
    const float inv_sum = route_scale / (w_sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) w_dst[k] *= inv_sum;
  }
}

// ---------------------------------------------------------------------------
// Kernel 8a: InklingMoeSoftcapActKernel (Softcapped SwiGLU activation)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMoeSoftcapActKernel(
    const float* __restrict__ expert_gu, int n_tokens, int top_k, int moe_inter,
    float gate_softcap, float up_softcap, bool bf16_act, float* __restrict__ expert_act) {
  const int total = n_tokens * top_k * moe_inter;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  const int slot = idx / moe_inter;
  const int i = idx - slot * moe_inter;
  const float* gu = expert_gu + size_t(slot) * size_t(2 * moe_inter);
  const float gv = gu[i];
  const float uv = gu[moe_inter + i];
  const float act = DevSoftcap(gv, gate_softcap) * DevSigmoid(gv) * DevSoftcap(uv, up_softcap);
  expert_act[idx] = DevMaybeBf16(act, bf16_act);
}

// ---------------------------------------------------------------------------
// Kernel 8b: FP32 Expert Sum + Post-MLP ShortConv + Residual Add
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMoeWeightedSumKernel(
    const float* __restrict__ expert_out, const float* __restrict__ top_k_w,
    int n_tokens, int top_k, int hidden, bool bf16_act, float* __restrict__ mlp_accum) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const float w = top_k_w[size_t(t) * size_t(top_k) + size_t(k)];
    const float v = expert_out[(size_t(t) * size_t(top_k) + size_t(k)) * size_t(hidden) + size_t(c)];
    acc += w * v;
  }
  mlp_accum[size_t(t) * size_t(hidden) + size_t(c)] = DevMaybeBf16(acc, bf16_act);
}

__global__ void __launch_bounds__(256) InklingPostMlpConvResidualKernel(
    const float* __restrict__ mlp_accum, const float* __restrict__ post_mlp_conv,
    float* __restrict__ conv_mlp_ring, const float* __restrict__ residual,
    int n_tokens, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  const float x0 = mlp_accum[size_t(t) * size_t(hidden) + size_t(c)];
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = (t >= lag)
                         ? mlp_accum[size_t(t - lag) * size_t(hidden) + size_t(c)]
                         : conv_mlp_ring[size_t(hist_len - (lag - t)) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  h_out[idx] = DevMaybeBf16(residual[idx] + y, bf16_act);

  if (n_tokens == 1 && hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_mlp_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_mlp_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_mlp_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

// ---------------------------------------------------------------------------
// Kernel 9: InklingFinalAttnResNormKernel + InklingLogitSoftcapKernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingFinalAttnResNormKernel(
    const float* __restrict__ h_cur, const float* __restrict__ blocks, int n_blocks,
    const float* __restrict__ output_query, const float* __restrict__ final_norm,
    int n_tokens, int hidden, float eps, bool bf16_act, float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;

  extern __shared__ float s_h[];
  __shared__ float s_red[8];
  __shared__ float s_inv[kMaxAttnResBlocks];
  __shared__ float s_p[kMaxAttnResBlocks];

  DevComputeSrcInvRms(blocks, n_blocks, h_cur, t, n_tokens, hidden, eps, s_inv, s_red);
  DevAttnResMixSingle(blocks, n_blocks, h_cur, s_inv, output_query, t, n_tokens, hidden, s_p, s_red, s_h);

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float v = s_h[i];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  float* dst = out + size_t(t) * size_t(hidden);
  for (int i = tid; i < hidden; i += 256) {
    dst[i] = DevMaybeBf16(s_h[i] * inv_rms * final_norm[i], bf16_act);
  }
}

__global__ void __launch_bounds__(256) InklingLogitSoftcapKernel(
    float* __restrict__ logits, int n_tokens, int unpadded_vocab, int logit_stride, float softcap) {
  const int v = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (v >= unpadded_vocab || t >= n_tokens) return;
  const size_t idx = size_t(t) * size_t(logit_stride) + size_t(v);
  logits[idx] = DevSoftcap(logits[idx], softcap);
}

// ---------------------------------------------------------------------------
// Dense FP32 linear + MoE kernels (synthetic parity and dense fallback)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingDenseLinearKernel(
    const float* __restrict__ x, const float* __restrict__ w,
    int n_tokens, int in_dim, int out_dim, int out_stride, float* __restrict__ y) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const int t = blockIdx.y;
  if (o >= out_dim || t >= n_tokens) return;
  const float* xt = x + size_t(t) * size_t(in_dim);
  const float* wo = w + size_t(o) * size_t(in_dim);
  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) acc += xt[i] * wo[i];
  const float sum = crucible::WaveSum(acc);
  if (lane == 0) y[size_t(t) * size_t(out_stride) + size_t(o)] = sum;
}

__global__ void __launch_bounds__(256) InklingDenseMoeLinearKernel(
    const float* __restrict__ x, const float* __restrict__ w_experts,
    const int* __restrict__ top_k_idx, int n_tokens, int top_k, int in_dim, int out_dim,
    bool input_per_slot, float* __restrict__ y) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const int slot = blockIdx.y;
  if (o >= out_dim || slot >= n_tokens * top_k) return;
  const int t = slot / top_k;
  const int e = top_k_idx[slot];
  const float* xs = x + size_t(input_per_slot ? slot : t) * size_t(in_dim);
  const float* we = w_experts + (size_t(e) * size_t(out_dim) + size_t(o)) * size_t(in_dim);
  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) acc += xs[i] * we[i];
  const float sum = crucible::WaveSum(acc);
  if (lane == 0) y[size_t(slot) * size_t(out_dim) + size_t(o)] = sum;
}

// ---------------------------------------------------------------------------
// Crucible EXL3 mul1 K = 2..8 linear reuse launcher (engine/exl3/exl3.h)
// ---------------------------------------------------------------------------
inline void LaunchInkling2Exl3Linear(
    const Inkling2LinearRef& lin, const float* d_src, int n_tokens, int out_stride,
    float* d_dst, Inkling2DeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (!lin.IsExl3() || (lin.in_dim % 128) != 0 || (lin.out_dim % 128) != 0) {
    throw std::invalid_argument("inkling2: EXL3 linear requires mul1 K=2..8 and I,O multiples of 128");
  }
  const int a_blocks = lin.in_dim / 16;
  const int b_blocks = lin.out_dim / 16;
  const int n_out_groups = b_blocks / 8;

  for (int r0 = 0; r0 < n_tokens;) {
    const int rem = n_tokens - r0;
    const int chunk = (rem >= 4 && size_t(4) * size_t(lin.in_dim) * 2 <= 49152) ? 4 : 1;

    crucible::LinJob job{};
    job.tiles = lin.tiles;
    job.suh = lin.suh;
    job.svh = lin.svh;
    job.src = d_src + size_t(r0) * size_t(lin.in_dim);
    job.xh = ws.exl3_xh;
    job.partial = ws.exl3_partial;
    job.dst = d_dst + size_t(r0) * size_t(out_stride);
    job.aux = nullptr;
    job.done = ws.exl3_done;
    job.cache_policy = 0;
    job.I = lin.in_dim;
    job.O = lin.out_dim;
    job.K = lin.k;
    job.S = 1;
    job.R = chunk;
    job.lds = lin.in_dim;
    job.ldd = out_stride;
    job.epi = crucible::kEpiStore;

    std::vector<crucible::XfItem> in_items;
    in_items.reserve(size_t(chunk * (lin.in_dim / 128)));
    for (int r = 0; r < chunk; ++r) {
      for (int blk = 0; blk < lin.in_dim / 128; ++blk) in_items.push_back({0, r, blk});
    }
    std::vector<crucible::GemvItem> g_items;
    g_items.reserve(size_t(n_out_groups));
    for (int g = 0; g < n_out_groups; ++g) g_items.push_back({0, 0, g * 8, 8});
    std::vector<crucible::XfItem> out_items;
    out_items.reserve(size_t(chunk * n_out_groups));
    for (int r = 0; r < chunk; ++r) {
      for (int blk = 0; blk < n_out_groups; ++blk) out_items.push_back({0, r, blk});
    }

    HIP_OK(hipMemcpyAsync(ws.exl3_jobs, &job, sizeof(job), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.exl3_in_xf, in_items.data(), in_items.size() * sizeof(crucible::XfItem),
                          hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.exl3_items, g_items.data(), g_items.size() * sizeof(crucible::GemvItem),
                          hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.exl3_out_xf, out_items.data(), out_items.size() * sizeof(crucible::XfItem),
                          hipMemcpyHostToDevice, stream));

    crucible::LinInKernel<<<(int(in_items.size()) + 7) / 8, 256, 0, stream>>>(
        ws.exl3_jobs, ws.exl3_in_xf, int(in_items.size()));

    const size_t lds_bytes = size_t(chunk) * size_t(a_blocks) * 8 * sizeof(uint32_t);
    if (chunk == 4) {
      crucible::LinGemvKernel<4, crucible::kMaxWideDecodeK><<<n_out_groups, 256, lds_bytes, stream>>>(
          ws.exl3_jobs, ws.exl3_items, n_out_groups);
    } else {
      crucible::LinGemvKernel<1, crucible::kMaxWideDecodeK><<<n_out_groups, 256, lds_bytes, stream>>>(
          ws.exl3_jobs, ws.exl3_items, n_out_groups);
    }

    crucible::LinOutKernel<<<(int(out_items.size()) + 7) / 8, 256, 0, stream>>>(
        ws.exl3_jobs, ws.exl3_out_xf, int(out_items.size()));
    // Synchronize stream before freeing stack descriptor vectors and before reusing ws.exl3_* buffers.
    HIP_OK(hipStreamSynchronize(stream));

    r0 += chunk;
  }
}

}  // namespace crucible::inkling2
