// Post-attention, MoE, final-head, dense-linear, and EXL3 mul1 K=2..8 reuse kernels for inkling2_loop.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "gpu_kernels.h"
#include "gpu_packed_experts.h"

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
  const size_t total = size_t(n_tokens) * size_t(top_k) * size_t(moe_inter);
  const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (idx >= total) return;
  const size_t slot = idx / size_t(moe_inter);
  const size_t i = idx - slot * size_t(moe_inter);
  const float* gu = expert_gu + slot * size_t(2 * moe_inter);
  const float gv = gu[i];
  const float uv = gu[size_t(moe_inter) + i];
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
    int n_tokens, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out,
    float* __restrict__ tap, int num_taps) {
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
  const float value = DevMaybeBf16(residual[idx] + y, bf16_act);
  h_out[idx] = value;
  if (tap) tap[size_t(t) * num_taps * hidden + c] = value;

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
    int n_tokens, int hidden, float eps, bool bf16_act, float* __restrict__ out,
    int row_offset = 0) {
  const int local_t = blockIdx.x;
  const int t = row_offset + local_t;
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
  float* dst = out + size_t(local_t) * size_t(hidden);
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
// Share weight loads across independent rows. Retain the R=1 FMA chain
// and WaveSum tree, including when a prefill ends in a partial tile.
template <int R, class Weight>
__global__ void __launch_bounds__(256) InklingDenseLinearKernel(
    const float* __restrict__ x, const Weight* __restrict__ w,
    int in, int out, int stride, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int t = blockIdx.y * R;
  float acc[R]{};
#pragma unroll 4
  for (int i = lane; i < in; i += 32) {
    const Weight raw = w[size_t(o) * in + i];
    float v;
    if constexpr (sizeof(Weight) == 2) v = crucible::Bf16(raw);
    else v = raw;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] += x[size_t(t + r) * in + i] * v;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float sum = crucible::WaveSum(acc[r]);
    if (!lane) y[size_t(t + r) * stride + o] = sum;
  }
}

inline void LaunchInklingDense(const Inkling2LinearRef& lin, const float* x, int rows,
                               int stride, float* y, hipStream_t stream) {
  const int cols = (lin.out_dim + 7) / 8;
  const int full = rows - rows % 4;
  auto launch = [&](const auto* w) {
    if (full) {
      InklingDenseLinearKernel<4><<<dim3(cols, full / 4), 256, 0, stream>>>(
          x, w, lin.in_dim, lin.out_dim, stride, y);
      HIP_OK(hipGetLastError());
    }
    if (rows != full) {
      InklingDenseLinearKernel<1><<<dim3(cols, rows - full), 256, 0, stream>>>(
          x + size_t(full) * lin.in_dim, w, lin.in_dim, lin.out_dim, stride, y + size_t(full) * stride);
      HIP_OK(hipGetLastError());
    }
  };
  if (lin.bf16_w) launch(lin.bf16_w);
  else if (lin.dense_w) launch(lin.dense_w);
  else throw std::invalid_argument("inkling2: missing dense linear weights");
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
// Crucible EXL3 mul1 K = 2..8 linear reuse kernels and launcher (engine/exl3/exl3.h)
// ---------------------------------------------------------------------------
// Namespaced wrappers reuse the header-only __device__ helpers (LinScaleLane, LinInLane,
// DispatchLinBaseline, LinWriteBlock) so this header works both standalone and under MODULAR_SKIP_SHARED_GLOBALS.
// The launch grid encodes all items for this one matrix. By-value arguments
// avoid pageable descriptor copies and lifetime barriers between projections.
__global__ void __launch_bounds__(256) InklingExl3InKernel(crucible::LinJob j) {
  const int c0 = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (c0 >= j.I) return;
  const int r = blockIdx.y;
  __half scale_in[4];
  crucible::LinScaleLane(j.suh, c0, scale_in);
  float v[4];
  crucible::LinInLane(j.src + size_t(r) * j.lds + c0, scale_in, v);
  __half* d = j.xh + size_t(r) * j.I + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
}

template <int R>
__global__ void __launch_bounds__(256) InklingExl3GemvKernel(crucible::LinJob job) {
  extern __shared__ uint32_t xs[];
  const int blk = blockIdx.x;
  const crucible::GemvItem item{0, 0, blk * 8, 8};
  crucible::DispatchLinBaseline<R, 0, crucible::kMaxWideDecodeK>(job.K, job, item, xs);
  __syncthreads();
  const int wave = threadIdx.x >> 5;
  if (wave < R) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchInkling2Exl3Linear(
    const Inkling2LinearRef& lin, const float* d_src, int n_tokens, int out_stride,
    float* d_dst, Inkling2DeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (!lin.IsExl3() || !crucible::LoadableDecodeK(lin.k) || !lin.suh || !lin.svh) {
    throw std::invalid_argument("inkling2: EXL3 linear requires mul1 K in [2, 8] and non-null tiles/suh/svh");
  }
  if (!d_src || !d_dst || n_tokens <= 0) {
    throw std::invalid_argument("inkling2: invalid EXL3 linear runtime pointers or token count");
  }
  if (lin.in_dim <= 0 || lin.out_dim <= 0 || (lin.in_dim % 128) != 0 || (lin.out_dim % 128) != 0) {
    throw std::invalid_argument("inkling2: EXL3 linear requires positive I and O multiples of 128");
  }
  if (out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2: EXL3 linear out_stride smaller than out_dim");
  }
  if (size_t(lin.in_dim) > ws.max_io || size_t(lin.out_dim) > ws.max_io) {
    throw std::invalid_argument("inkling2: EXL3 linear dimensions exceed workspace max_io");
  }
  if (ws.exl3_r < 1) {
    throw std::invalid_argument("inkling2: workspace exl3_r capacity is zero");
  }

  const int a_blocks = lin.in_dim / 16;
  const int b_blocks = lin.out_dim / 16;
  const int n_out_groups = b_blocks / 8;

  for (int r0 = 0; r0 < n_tokens;) {
    const int rem = n_tokens - r0;
    const size_t lds_4 = CheckedMulBytes(size_t(4) * size_t(lin.in_dim), sizeof(__half));
    const int chunk = (rem >= 4 && ws.exl3_r >= 4 && lds_4 <= 49152) ? 4 : 1;
    const size_t lds_bytes = CheckedMulBytes(size_t(chunk) * size_t(a_blocks) * 8, sizeof(uint32_t));
    if (lds_bytes > 65536) {
      throw std::invalid_argument("inkling2: EXL3 GEMV input LDS exceeds 64 KiB");
    }

    crucible::LinJob job{};
    job.tiles = lin.tiles;
    job.suh = lin.suh;
    job.svh = lin.svh;
    job.src = d_src + size_t(r0) * size_t(lin.in_dim);
    job.xh = ws.exl3_xh;
    job.partial = ws.exl3_partial;
    job.dst = d_dst + size_t(r0) * size_t(out_stride);
    job.aux = nullptr;
    job.done = nullptr;
    job.cache_policy = 0;
    job.I = lin.in_dim;
    job.O = lin.out_dim;
    job.K = lin.k;
    job.S = 1;
    job.R = chunk;
    job.lds = lin.in_dim;
    job.ldd = out_stride;
    job.epi = crucible::kEpiStore;

    InklingExl3InKernel<<<dim3((lin.in_dim + 1023) / 1024, chunk), 256, 0, stream>>>(job);
    HIP_OK(hipGetLastError());
    if (chunk == 4) {
      InklingExl3GemvKernel<4><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    } else {
      InklingExl3GemvKernel<1><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    }
    HIP_OK(hipGetLastError());
    r0 += chunk;
  }
}

}  // namespace crucible::inkling2
