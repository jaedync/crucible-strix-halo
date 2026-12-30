// Fused gfx1151 (wave32) HIP kernels, device weight uploader, KV state, workspace, and orchestrators
// for the Inkling 2 Mini DSpark MTP drafter (3-layer bidirectional GQA + SwiGLU + sequential Markov RNN head).
// Matches the verified Phase 3A host FP32 oracle (engine/model/inkling2/mtp_cpu_forward.h).
//
// R2-L3 contract note (local-layer SWA): local layers (e.g. [0, 2]) keep a fixed sliding_window context KV ring
// holding [max(0, anchor_pos - sliding_window), anchor_pos - 1]. In bidirectional cross+self block attention
// (is_causal = false) over [K_ctx, K_self], every draft query attends to all ctx_len = min(anchor_pos, sliding_window)
// valid ring entries plus all block_size self-block entries, matching mtp_cpu_forward.h identically.
#pragma once

#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "arena_plan.h"
#include "gpu_arena.h"
#include "gpu_moe_kernels.h"
#include "gpu_mtp_state.h"
#include "gpu_state.h"
#include "mtp_cpu_forward.h"
#include "mtp_geometry.h"
#include "mtp_pack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

// ---------------------------------------------------------------------------
// Kernel M1: Softmax tap fusion + RMSNorm (dflare_norm / markov_dflare_norm)
// ---------------------------------------------------------------------------
// Grid: n_tokens, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpFuseRmsNormKernel(
    const float* __restrict__ taps, const float* __restrict__ fuse_logits,
    const float* __restrict__ norm_w, int n_tokens, int num_taps, int hidden, float eps,
    float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;

  __shared__ float s_probs[kMaxMtpTaps];
  __shared__ float s_red[8];

  if (tid == 0) {
    float max_v = -INFINITY;
    for (int k = 0; k < num_taps; ++k) max_v = fmaxf(max_v, fuse_logits[k]);
    float sum_e = 0.0f;
    for (int k = 0; k < num_taps; ++k) {
      s_probs[k] = expf(fuse_logits[k] - max_v);
      sum_e += s_probs[k];
    }
    const float inv = 1.0f / sum_e;
    for (int k = 0; k < num_taps; ++k) s_probs[k] *= inv;
  }
  __syncthreads();

  const float* tok_taps = taps + size_t(t) * size_t(num_taps) * size_t(hidden);
  float* dst = out + size_t(t) * size_t(hidden);

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    float acc = 0.0f;
    for (int k = 0; k < num_taps; ++k) {
      acc += s_probs[k] * tok_taps[size_t(k) * size_t(hidden) + size_t(i)];
    }
    dst[i] = acc;
    sq += acc * acc;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) {
    dst[i] = dst[i] * inv_rms * norm_w[i];
  }
}

// ---------------------------------------------------------------------------
// Kernel M2: Per-head RMSNorm + half-split NeoX RoPE (pairs (i, i + head_dim/2))
// ---------------------------------------------------------------------------
// Grid: (heads, n_tokens), Block: 256. Supports head_dim <= 128 (kMaxMtpHeadDim), even.
__global__ void __launch_bounds__(256) InklingMtpHeadRmsNormNeoXRoPEKernel(
    float* __restrict__ x, const float* __restrict__ norm_w,
    int n_tokens, int heads, int head_dim, int pos0, float eps, float rope_theta) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= heads || t >= n_tokens) return;
  const int tid = threadIdx.x;

  __shared__ float s_x[kMaxMtpHeadDim];
  __shared__ float s_red[8];

  float* xh = x + (size_t(t) * size_t(heads) + size_t(h)) * size_t(head_dim);
  float v = 0.0f;
  if (tid < head_dim) {
    v = xh[tid];
    s_x[tid] = v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(tid < head_dim ? v * v : 0.0f, s_red) / float(head_dim) + eps);
  if (tid < head_dim) {
    s_x[tid] = s_x[tid] * inv_rms * norm_w[tid];
  }
  __syncthreads();

  const int half = head_dim >> 1;
  if (tid < half) {
    const double log_theta = log(double(rope_theta));
    const double inv_freq = exp(-double(tid) * 2.0 * log_theta / double(head_dim));
    const double angle = double(pos0 + t) * inv_freq;
    const float c = float(cos(angle));
    const float s = float(sin(angle));
    const float x0 = s_x[tid];
    const float x1 = s_x[tid + half];
    xh[tid] = x0 * c - x1 * s;
    xh[tid + half] = x1 * c + x0 * s;
  }
}

// ---------------------------------------------------------------------------
// Kernel M3: Race-free context KV cache write (sliding ring or full linear)
// ---------------------------------------------------------------------------
// Grid: ((kv_dim + 255) / 256, keep), Block: 256. For sliding layers keep <= kv_cap.
__global__ void __launch_bounds__(256) InklingMtpKvWriteKernel(
    const float* __restrict__ k_src, const float* __restrict__ v_src,
    float* __restrict__ kv_k_dst, float* __restrict__ kv_v_dst,
    int pos0, int start_t, int keep, int kv_dim, int kv_cap, bool is_sliding) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int off = blockIdx.y;
  if (c >= kv_dim || off >= keep) return;
  const int t = start_t + off;
  const int pos = pos0 + t;
  const int dst_row = is_sliding ? (pos % kv_cap) : pos;
  const size_t src = size_t(t) * size_t(kv_dim) + size_t(c);
  const size_t dst = size_t(dst_row) * size_t(kv_dim) + size_t(c);
  kv_k_dst[dst] = k_src[src];
  kv_v_dst[dst] = v_src[src];
}

// ---------------------------------------------------------------------------
// Kernel M4: Build initial draft block [anchor_embed, mask_embed, ..., mask_embed]
// ---------------------------------------------------------------------------
// Grid: block_size, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpBuildBlockKernel(
    const float* __restrict__ anchor_embed, const float* __restrict__ mask_embed,
    int block_size, int hidden, float* __restrict__ x_out) {
  const int j = blockIdx.x;
  if (j >= block_size) return;
  const float* src = (j == 0) ? anchor_embed : mask_embed;
  float* dst = x_out + size_t(j) * size_t(hidden);
  for (int i = threadIdx.x; i < hidden; i += 256) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// Kernel M5: Per-row RMSNorm (input_layernorm, post_attention_layernorm, final_norm)
// ---------------------------------------------------------------------------
// Grid: n_tokens, Block: 256.
__global__ void __launch_bounds__(256) InklingMtpRmsNormKernel(
    const float* __restrict__ in, const float* __restrict__ weight,
    int n_tokens, int hidden, float eps, float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const float* src = in + size_t(t) * size_t(hidden);
  float* dst = out + size_t(t) * size_t(hidden);
  __shared__ float s_red[8];

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float v = src[i];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) {
    dst[i] = src[i] * inv_rms * weight[i];
  }
}

// ---------------------------------------------------------------------------
// Kernel M6: Bidirectional GQA attention over [context KV, self_kv[0..block_size-1]]
// ---------------------------------------------------------------------------
// Grid: (q_heads, block_size), Block: 256 (8 waves x 32 lanes). Supports head_dim <= 128.
__global__ void __launch_bounds__(256) InklingMtpBidirGqaKernel(
    const float* __restrict__ q_blk, const float* __restrict__ kv_k, const float* __restrict__ kv_v,
    const float* __restrict__ k_self, const float* __restrict__ v_self,
    int block_size, int anchor_pos, int q_heads, int kv_heads, int head_dim,
    int sliding_window, int kv_cap, bool is_local, float* __restrict__ attn_out) {
  const int h = blockIdx.x;
  const int j = blockIdx.y;
  if (h >= q_heads || j >= block_size) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * head_dim;
  const int ctx_start = is_local ? (anchor_pos > sliding_window ? anchor_pos - sliding_window : 0) : 0;
  const int ctx_len = anchor_pos - ctx_start;
  const int total_keys = ctx_len + block_size;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMaxHeadDim];

  const float* qh = q_blk + (size_t(j) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  if (tid < head_dim) s_q[tid] = qh[tid];
  __syncthreads();

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int ki = wave; ki < total_keys; ki += 8) {
    const float* kh = nullptr;
    const float* vh = nullptr;
    if (ki < ctx_len) {
      const int pk = ctx_start + ki;
      const size_t k_idx = size_t(is_local ? (pk % kv_cap) : pk);
      kh = kv_k + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
      vh = kv_v + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
    } else {
      const size_t sj = size_t(ki - ctx_len);
      kh = k_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
      vh = v_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
    }

    float dot = 0.0f;
    if (lane < head_dim) dot += s_q[lane] * kh[lane];
    if (lane + 32 < head_dim) dot += s_q[lane + 32] * kh[lane + 32];
    if (lane + 64 < head_dim) dot += s_q[lane + 64] * kh[lane + 64];
    if (lane + 96 < head_dim) dot += s_q[lane + 96] * kh[lane + 96];
    const float sc = crucible::WaveSum(dot) * inv_sqrt_hd;

    const float m_new = fmaxf(m_w, sc);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float beta = expf(sc - m_new);
    l_w = l_w * alpha + beta;
    m_w = m_new;
    if (lane < head_dim) acc0 = acc0 * alpha + beta * vh[lane];
    if (lane + 32 < head_dim) acc1 = acc1 * alpha + beta * vh[lane + 32];
    if (lane + 64 < head_dim) acc2 = acc2 * alpha + beta * vh[lane + 64];
    if (lane + 96 < head_dim) acc3 = acc3 * alpha + beta * vh[lane + 96];
  }

  if (lane == 0) {
    s_m[wave] = m_w;
    s_l[wave] = l_w;
  }
  if (lane < head_dim) s_o[wave][lane] = acc0;
  if (lane + 32 < head_dim) s_o[wave][lane + 32] = acc1;
  if (lane + 64 < head_dim) s_o[wave][lane + 64] = acc2;
  if (lane + 96 < head_dim) s_o[wave][lane + 96] = acc3;
  __syncthreads();

  if (tid < head_dim) {
    float m_global = -INFINITY;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }
    float sum_e = 0.0f;
    float out_v = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float ws = expf(s_m[w] - m_global);
        sum_e += s_l[w] * ws;
        out_v += s_o[w][tid] * ws;
      }
    }
    attn_out[(size_t(j) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid)] = out_v / sum_e;
  }
}

// Cooperative 8-split KV-shared bidirectional GQA attention for MTP drafting (W5-19).
// Grid: (kv_heads, kMtpAttnSplits=8), Block: 256 (8 waves x 32 lanes).
// Wave j owns draft row j and all Gqa query heads of kvh, sharing each 8-key LDS tile across
// all block_size rows and Gqa heads while matching InklingMtpBidirGqaKernel bit-for-bit.
template <int Gqa>
__global__ void __launch_bounds__(256) InklingMtpBidirGqaSharedKernel(
    const float* __restrict__ q_blk, const float* __restrict__ kv_k, const float* __restrict__ kv_v,
    const float* __restrict__ k_self, const float* __restrict__ v_self,
    int block_size, int anchor_pos, int q_heads, int kv_heads, int head_dim,
    int sliding_window, int kv_cap, bool is_local, float* __restrict__ partials) {
  const int kvh = int(blockIdx.x);
  const int split = int(blockIdx.y);
  if (kvh >= kv_heads || split >= kMtpAttnSplits) return;

  const int tid = int(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int kv_dim = kv_heads * head_dim;
  const int ctx_start = is_local ? (anchor_pos > sliding_window ? anchor_pos - sliding_window : 0) : 0;
  const int ctx_len = anchor_pos - ctx_start;
  const int total_keys = ctx_len + block_size;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  const bool row_live = wave < block_size;
  float q0[Gqa]{}, q1[Gqa]{}, q2[Gqa]{}, q3[Gqa]{};
  if (row_live) {
#pragma unroll
    for (int g = 0; g < Gqa; ++g) {
      const float* qh = q_blk + (size_t(wave) * size_t(q_heads) + size_t(kvh * Gqa + g)) * size_t(head_dim);
      if (lane < head_dim) q0[g] = qh[lane];
      if (lane + 32 < head_dim) q1[g] = qh[lane + 32];
      if (lane + 64 < head_dim) q2[g] = qh[lane + 64];
      if (lane + 96 < head_dim) q3[g] = qh[lane + 96];
    }
  }

  float m_w[Gqa], l_w[Gqa], acc0[Gqa]{}, acc1[Gqa]{}, acc2[Gqa]{}, acc3[Gqa]{};
#pragma unroll
  for (int g = 0; g < Gqa; ++g) {
    m_w[g] = -INFINITY;
    l_w[g] = 0.0f;
  }

  __shared__ float s_k[8][kMaxHeadDim];
  __shared__ float s_v[8][kMaxHeadDim];

  for (int base_ki = split; base_ki < total_keys; base_ki += 64) {
    const int load_ki = base_ki + wave * 8;
    if (load_ki < total_keys) {
      const float* kh = nullptr;
      const float* vh = nullptr;
      if (load_ki < ctx_len) {
        const int pk = ctx_start + load_ki;
        const size_t k_idx = size_t(is_local ? (pk % kv_cap) : pk);
        kh = kv_k + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
        vh = kv_v + k_idx * size_t(kv_dim) + size_t(kvh * head_dim);
      } else {
        const size_t sj = size_t(load_ki - ctx_len);
        kh = k_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
        vh = v_self + sj * size_t(kv_dim) + size_t(kvh * head_dim);
      }
      if (lane < head_dim) { s_k[wave][lane] = kh[lane]; s_v[wave][lane] = vh[lane]; }
      if (lane + 32 < head_dim) { s_k[wave][lane + 32] = kh[lane + 32]; s_v[wave][lane + 32] = vh[lane + 32]; }
      if (lane + 64 < head_dim) { s_k[wave][lane + 64] = kh[lane + 64]; s_v[wave][lane + 64] = vh[lane + 64]; }
      if (lane + 96 < head_dim) { s_k[wave][lane + 96] = kh[lane + 96]; s_v[wave][lane + 96] = vh[lane + 96]; }
    }
    __syncthreads();

    if (row_live) {
      const int tile_keys = min(8, (total_keys - base_ki + 7) / 8);
      for (int t = 0; t < tile_keys; ++t) {
        const float k0 = (lane < head_dim) ? s_k[t][lane] : 0.0f;
        const float k1 = (lane + 32 < head_dim) ? s_k[t][lane + 32] : 0.0f;
        const float k2 = (lane + 64 < head_dim) ? s_k[t][lane + 64] : 0.0f;
        const float k3 = (lane + 96 < head_dim) ? s_k[t][lane + 96] : 0.0f;
        const float v0 = (lane < head_dim) ? s_v[t][lane] : 0.0f;
        const float v1 = (lane + 32 < head_dim) ? s_v[t][lane + 32] : 0.0f;
        const float v2 = (lane + 64 < head_dim) ? s_v[t][lane + 64] : 0.0f;
        const float v3 = (lane + 96 < head_dim) ? s_v[t][lane + 96] : 0.0f;
#pragma unroll
        for (int g = 0; g < Gqa; ++g) {
          float dot = 0.0f;
          if (lane < head_dim) dot += q0[g] * k0;
          if (lane + 32 < head_dim) dot += q1[g] * k1;
          if (lane + 64 < head_dim) dot += q2[g] * k2;
          if (lane + 96 < head_dim) dot += q3[g] * k3;
          const float sc = crucible::WaveSum(dot) * inv_sqrt_hd;
          const float m_new = fmaxf(m_w[g], sc);
          const float alpha = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
          const float beta = expf(sc - m_new);
          l_w[g] = l_w[g] * alpha + beta;
          m_w[g] = m_new;
          if (lane < head_dim) acc0[g] = fmaf(acc0[g], alpha, beta * v0);
          if (lane + 32 < head_dim) acc1[g] = fmaf(acc1[g], alpha, beta * v1);
          if (lane + 64 < head_dim) acc2[g] = fmaf(acc2[g], alpha, beta * v2);
          if (lane + 96 < head_dim) acc3[g] = fmaf(acc3[g], alpha, beta * v3);
        }
      }
    }
    __syncthreads();
  }

  if (row_live) {
    const size_t part_stride = size_t(head_dim + 2);
#pragma unroll
    for (int g = 0; g < Gqa; ++g) {
      const size_t h = size_t(kvh * Gqa + g);
      float* dst = partials + ((size_t(wave) * size_t(q_heads) + h) * size_t(kMtpAttnSplits) + size_t(split)) * part_stride;
      if (lane == 0) {
        dst[0] = m_w[g];
        dst[1] = l_w[g];
      }
      if (lane < head_dim) dst[2 + lane] = acc0[g];
      if (lane + 32 < head_dim) dst[2 + lane + 32] = acc1[g];
      if (lane + 64 < head_dim) dst[2 + lane + 64] = acc2[g];
      if (lane + 96 < head_dim) dst[2 + lane + 96] = acc3[g];
    }
  }
}

// Grid: (q_heads, block_size), Block: 128. Merges the 8 stripes in exact ascending order.
__global__ void __launch_bounds__(128) InklingMtpBidirGqaMergeKernel(
    const float* __restrict__ partials, int block_size, int q_heads, int head_dim, float* __restrict__ attn_out) {
  const int h = int(blockIdx.x);
  const int j = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  if (h >= q_heads || j >= block_size || tid >= head_dim) return;

  const size_t part_stride = size_t(head_dim + 2);
  const float* base = partials + (size_t(j) * size_t(q_heads) + size_t(h)) * size_t(kMtpAttnSplits) * part_stride;
  float m_global = -INFINITY;
#pragma unroll
  for (int w = 0; w < kMtpAttnSplits; ++w) {
    const float lw = base[size_t(w) * part_stride + 1];
    if (lw > 0.0f) m_global = fmaxf(m_global, base[size_t(w) * part_stride]);
  }
  float sum_e = 0.0f;
  float out_v = 0.0f;
#pragma unroll
  for (int w = 0; w < kMtpAttnSplits; ++w) {
    const float lw = base[size_t(w) * part_stride + 1];
    if (lw > 0.0f) {
      const float ws = expf(base[size_t(w) * part_stride] - m_global);
      sum_e += lw * ws;
      out_v += base[size_t(w) * part_stride + 2 + size_t(tid)] * ws;
    }
  }
  attn_out[(size_t(j) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid)] = out_v / sum_e;
}

inline void LaunchInklingMtpBidirGqa(
    const float* q_blk, const float* kv_k, const float* kv_v, const float* k_self, const float* v_self,
    int b, int anchor_pos, int q_heads, int kv_heads, int head_dim, int sliding_window, int kv_cap,
    bool is_local, float* attn_partials, float* attn_out, hipStream_t stream) {
  const int gqa = q_heads / kv_heads;
  if (attn_partials && b <= 8 && head_dim <= kMaxHeadDim && (gqa == 2 || gqa == 3)) {
    if (gqa == 3) {
      InklingMtpBidirGqaSharedKernel<3><<<dim3(kv_heads, kMtpAttnSplits), 256, 0, stream>>>(
          q_blk, kv_k, kv_v, k_self, v_self, b, anchor_pos, q_heads, kv_heads, head_dim,
          sliding_window, kv_cap, is_local, attn_partials);
    } else {
      InklingMtpBidirGqaSharedKernel<2><<<dim3(kv_heads, kMtpAttnSplits), 256, 0, stream>>>(
          q_blk, kv_k, kv_v, k_self, v_self, b, anchor_pos, q_heads, kv_heads, head_dim,
          sliding_window, kv_cap, is_local, attn_partials);
    }
    HIP_OK(hipGetLastError());
    InklingMtpBidirGqaMergeKernel<<<dim3(q_heads, b), 128, 0, stream>>>(attn_partials, b, q_heads, head_dim, attn_out);
    return;
  }
  InklingMtpBidirGqaKernel<<<dim3(q_heads, b), 256, 0, stream>>>(
      q_blk, kv_k, kv_v, k_self, v_self, b, anchor_pos, q_heads, kv_heads, head_dim,
      sliding_window, kv_cap, is_local, attn_out);
}

// ---------------------------------------------------------------------------
// Kernel M7: In-place residual add + standard SiLU SwiGLU (no softcap)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMtpResidualAddKernel(
    float* __restrict__ x, const float* __restrict__ delta, int n_tokens, int hidden) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  x[idx] += delta[idx];
}

__global__ void __launch_bounds__(256) InklingMtpSwigluKernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    size_t total, float* __restrict__ act_out) {
  const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (idx >= total) return;
  const float g = gate[idx];
  act_out[idx] = (g * DevSigmoid(g)) * up[idx];
}

// ---------------------------------------------------------------------------
// Kernel M8: Sequential Markov RNN head kernels (build input, gate update, hidden out, argmax)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMtpBuildRnnInputKernel(
    const float* __restrict__ rnn_state, const float* __restrict__ markov_w1,
    const int* __restrict__ prev_tok_ptr, const float* __restrict__ h_blk_step,
    const float* __restrict__ f_rnn, int markov_rank, int hidden, int vocab,
    float* __restrict__ rnn_in) {
  const int total = 2 * markov_rank + 2 * hidden;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  if (i < markov_rank) {
    rnn_in[i] = rnn_state[i];
  } else if (i < 2 * markov_rank) {
    int tok = *prev_tok_ptr;
    if (tok < 0 || tok >= vocab) tok = 0;
    rnn_in[i] = markov_w1[size_t(tok) * size_t(markov_rank) + size_t(i - markov_rank)];
  } else if (i < 2 * markov_rank + hidden) {
    rnn_in[i] = h_blk_step[i - 2 * markov_rank];
  } else {
    rnn_in[i] = f_rnn[i - (2 * markov_rank + hidden)];
  }
}

__global__ void __launch_bounds__(256) InklingMtpMarkovGateUpdateKernel(
    const float* __restrict__ joint, const float* __restrict__ rnn_proj_b,
    int markov_rank, float* __restrict__ rnn_state, float* __restrict__ latent_out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= markov_rank) return;
  const float j0 = joint[i] + rnn_proj_b[i];
  const float j1 = joint[markov_rank + i] + rnn_proj_b[markov_rank + i];
  const float j2 = joint[2 * markov_rank + i] + rnn_proj_b[2 * markov_rank + i];
  const float g_val = DevSigmoid(j0);
  const float cand = tanhf(j1);
  latent_out[i] = tanhf(j2);
  rnn_state[i] = g_val * rnn_state[i] + (1.0f - g_val) * cand;
}

__global__ void __launch_bounds__(256) InklingMtpHiddenOutAddKernel(
    const float* __restrict__ h_blk_step, const float* __restrict__ h_delta,
    const float* __restrict__ hidden_out_b, int hidden, float* __restrict__ h_eff_out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= hidden) return;
  h_eff_out[i] = h_blk_step[i] + h_delta[i] + hidden_out_b[i];
}

__global__ void __launch_bounds__(256) InklingMtpArgmaxKernel(
    const float* __restrict__ logits, int unpadded_vocab, int* __restrict__ out_tok) {
  const int tid = threadIdx.x;
  __shared__ float s_val[256];
  __shared__ int s_idx[256];

  float best_v = -INFINITY;
  int best_i = 0;
  for (int i = tid; i < unpadded_vocab; i += 256) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = s_val[tid + stride];
      const int oi = s_idx[tid + stride];
      if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_tok = s_idx[0];
}

// ---------------------------------------------------------------------------
// Linear dispatcher helper for MTP (dense FP32 or EXL3 via target_ws)
// ---------------------------------------------------------------------------
inline void RunInkling2MtpLinear(const Inkling2LinearRef& lin, const float* x, int n_tokens, int out_stride,
                                 float* y, Inkling2DeviceWorkspace* exl3_ws, hipStream_t stream) {
  if (lin.in_dim <= 0 || lin.out_dim <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2 mtp gpu: invalid linear dimensions or out_stride < out_dim");
  }
  if (lin.IsExl3()) {
    if (!exl3_ws) throw std::invalid_argument("inkling2 mtp gpu: EXL3 linear requires target workspace");
    LaunchInkling2Exl3Linear(lin, x, n_tokens, out_stride, y, *exl3_ws, stream);
  } else {
    LaunchInklingDense(lin, x, n_tokens, out_stride, y, stream);
  }
}

// ---------------------------------------------------------------------------
// Host Orchestrator 1: WarmMtpContextGpu (matches WarmMtpContext in mtp_cpu_forward.h)
// ---------------------------------------------------------------------------
inline void WarmMtpContextGpu(const Inkling2MtpDeviceWeights& dw, const float* h_target_taps, int n_tokens,
                              Inkling2MtpDeviceState& st, Inkling2MtpDeviceWorkspace& ws,
                              Inkling2DeviceWorkspace* exl3_ws = nullptr, hipStream_t stream = nullptr) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu: invalid weights geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxHeadDim) {
    throw std::invalid_argument("inkling2 mtp gpu: num_taps or head_dim exceeds GPU kernel limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 mtp gpu: geometry mismatch");
  if (n_tokens < 0) throw std::invalid_argument("inkling2 mtp gpu: negative token count");
  if (n_tokens == 0) return;
  if (!h_target_taps) throw std::invalid_argument("inkling2 mtp gpu: null target_taps pointer");
  const bool resident = h_target_taps == ws.taps;
  if (resident && n_tokens > ws.max_warm_tokens) {
    throw std::out_of_range("inkling2 mtp gpu: resident tap count exceeds workspace");
  }
  if (st.pos < 0 || st.pos > st.max_ctx || n_tokens > st.max_ctx - st.pos) {
    throw std::out_of_range("inkling2 mtp gpu: WarmMtpContextGpu exceeds state max_ctx");
  }
  if (!dw.arena.base || dw.layers.size() != size_t(g.layers) || st.kv.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2 mtp gpu: uninitialized device weights or state");
  }

  const int d = g.hidden;
  const int kv_dim = g.kv_heads * g.head_dim;
  const size_t tap_stride = CheckedMulBytes(size_t(g.num_taps), size_t(d));

  int pos = st.pos;
  int offset = 0;
  while (offset < n_tokens) {
    const int chunk = std::min(ws.max_warm_tokens, n_tokens - offset);
    if (!resident) {
      const size_t chunk_bytes = CheckedMul3(size_t(chunk), tap_stride, sizeof(float));
      HIP_OK(hipMemcpyAsync(ws.taps, h_target_taps + size_t(offset) * tap_stride, chunk_bytes,
                            hipMemcpyHostToDevice, stream));
    }

    for (int l = 0; l < g.layers; ++l) {
      const auto& lw = dw.layers[size_t(l)];
      const auto& kv_slot = st.kv[size_t(l)];
      InklingMtpFuseRmsNormKernel<<<chunk, 256, 0, stream>>>(
          ws.taps, dw.fuse_weight + size_t(l) * size_t(g.num_taps), lw.dflare_norm,
          chunk, g.num_taps, d, g.rms_norm_eps, ws.warm_c);
      HIP_OK(hipGetLastError());

      RunInkling2MtpLinear(lw.k_proj_ctx, ws.warm_c, chunk, kv_dim, ws.warm_k, exl3_ws, stream);
      InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.kv_heads, chunk), 256, 0, stream>>>(
          ws.warm_k, lw.k_norm_ctx, chunk, g.kv_heads, g.head_dim, pos, g.rms_norm_eps, g.rope_theta);
      HIP_OK(hipGetLastError());

      RunInkling2MtpLinear(lw.v_proj_ctx, ws.warm_c, chunk, kv_dim, ws.warm_v, exl3_ws, stream);

      const int keep = kv_slot.is_sliding ? std::min(chunk, kv_slot.capacity) : chunk;
      const int start_t = chunk - keep;
      InklingMtpKvWriteKernel<<<dim3((kv_dim + 255) / 256, keep), 256, 0, stream>>>(
          ws.warm_k, ws.warm_v, kv_slot.k, kv_slot.v, pos, start_t, keep, kv_dim, kv_slot.capacity, kv_slot.is_sliding);
      HIP_OK(hipGetLastError());
    }

    if (offset + chunk == n_tokens) {
      const float* last_tap = ws.taps + size_t(chunk - 1) * tap_stride;
      InklingMtpFuseRmsNormKernel<<<1, 256, 0, stream>>>(
          last_tap, dw.fuse_weight + size_t(g.layers) * size_t(g.num_taps), dw.markov_dflare_norm,
          1, g.num_taps, d, g.rms_norm_eps, st.f_rnn);
      HIP_OK(hipGetLastError());
    }
    pos += chunk;
    offset += chunk;
  }
  HIP_OK(hipStreamSynchronize(stream));
  st.pos = pos;
}

// ---------------------------------------------------------------------------
// h_eff is free until the Markov head starts. The block builder reads it
// first on the same stream, so no extra allocation or wait is necessary.
inline const float* DraftAnchor(const Inkling2DeviceWeights& target, int token,
                                Inkling2MtpDeviceWorkspace& ws, hipStream_t stream) {
  const auto& g = target.geom;
  if (token < 0 || token >= g.unpadded_vocab || ws.geom.hidden != g.hidden) {
    throw std::invalid_argument("inkling2: invalid draft anchor");
  }
  if (!target.quant_embed) return target.dense_embed + size_t(token) * g.hidden;
  InklingQuantEmbedNormKernel<<<1, 256, 0, stream>>>(target.embed_trellis, target.embed_signs, nullptr,
      nullptr, 1, g.hidden, target.embed_groups, target.embed_k, g.rms_norm_eps, false, ws.h_eff, token);
  HIP_OK(hipGetLastError());
  return ws.h_eff;
}

// Host Orchestrator 2: ProposeMtpBlockGpu (matches ProposeMtpBlock in mtp_cpu_forward.h)
// ---------------------------------------------------------------------------
// Does NOT mutate `st`. Uses device anchor embedding `d_anchor_embed [hidden]` and `unembed_ref`
// (with optional `final_logit_softcap > 0`).
inline MtpProposal ProposeMtpBlockGpu(
    const Inkling2MtpDeviceWeights& dw, const Inkling2MtpDeviceState& st, int anchor_token_id,
    const float* d_anchor_embed, const Inkling2LinearRef& unembed_ref, float final_logit_softcap,
    Inkling2MtpDeviceWorkspace& ws, Inkling2DeviceWorkspace* exl3_ws = nullptr,
    bool capture_step_logits = true, hipStream_t stream = nullptr, int max_drafts = kMtpMaxBlockSize) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2 mtp gpu: invalid weights geometry");
  if (g.num_taps > kMaxMtpTaps || g.head_dim > kMaxHeadDim) {
    throw std::invalid_argument("inkling2 mtp gpu: num_taps or head_dim exceeds GPU kernel limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 mtp gpu: geometry mismatch");
  if (!dw.arena.base || dw.layers.size() != size_t(g.layers) || st.kv.size() != size_t(g.layers)) {
    throw std::invalid_argument("inkling2 mtp gpu: uninitialized device weights or state");
  }
  if (!d_anchor_embed) throw std::invalid_argument("inkling2 mtp gpu: null anchor embedding pointer");
  if (anchor_token_id < 0 || anchor_token_id >= g.vocab) {
    throw std::out_of_range("inkling2 mtp gpu: anchor_token_id out of vocab");
  }
  if (st.pos < 0 || st.pos > st.max_ctx || g.block_size > st.max_ctx - st.pos) {
    throw std::out_of_range("inkling2 mtp gpu: draft block exceeds state max_ctx");
  }
  const int unembed_stride = unembed_ref.out_dim;
  if (unembed_stride > ws.max_unembed_stride || unembed_ref.in_dim != g.hidden ||
      unembed_ref.out_dim < g.unpadded_vocab) {
    throw std::invalid_argument("inkling2 mtp gpu: unembed dimensions incompatible with workspace or geometry");
  }

  if (max_drafts < 1) throw std::invalid_argument("inkling2 mtp gpu: expected positive draft limit");
  const int b = g.block_size;
  // All positions contribute to bidirectional attention. Only the requested
  // prefix needs the recurrent head and its per-step vocabulary scan.
  const int steps = std::min(max_drafts, b - 1);
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int inter = g.intermediate;
  const int r = g.markov_rank;
  const int anchor_pos = st.pos;

  // Step 1: initial draft block [anchor_embed, mask_embed, ..., mask_embed].
  InklingMtpBuildBlockKernel<<<b, 256, 0, stream>>>(d_anchor_embed, dw.mask_embed, b, d, ws.x_cur);
  HIP_OK(hipGetLastError());

  // Step 2: 3 bidirectional GQA + SwiGLU transformer layers.
  const int d_blocks = (d + 255) / 256;
  const size_t total_inter = CheckedMulBytes(size_t(b), size_t(inter));
  const unsigned swiglu_blocks = static_cast<unsigned>((total_inter + 255u) / 256u);

  for (int l = 0; l < g.layers; ++l) {
    const auto& lw = dw.layers[size_t(l)];
    const auto& kv_slot = st.kv[size_t(l)];

    InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(ws.x_cur, lw.input_layernorm, b, d, g.rms_norm_eps, ws.h_norm);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.q_proj, ws.h_norm, b, q_dim, ws.q_blk, exl3_ws, stream);
    InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.q_heads, b), 256, 0, stream>>>(
        ws.q_blk, lw.q_norm, b, g.q_heads, g.head_dim, anchor_pos, g.rms_norm_eps, g.rope_theta);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.k_proj, ws.h_norm, b, kv_dim, ws.k_self, exl3_ws, stream);
    InklingMtpHeadRmsNormNeoXRoPEKernel<<<dim3(g.kv_heads, b), 256, 0, stream>>>(
        ws.k_self, lw.k_norm, b, g.kv_heads, g.head_dim, anchor_pos, g.rms_norm_eps, g.rope_theta);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.v_proj, ws.h_norm, b, kv_dim, ws.v_self, exl3_ws, stream);

    LaunchInklingMtpBidirGqa(
        ws.q_blk, kv_slot.k, kv_slot.v, ws.k_self, ws.v_self, b, anchor_pos,
        g.q_heads, g.kv_heads, g.head_dim, g.sliding_window, kv_slot.capacity, lw.is_local,
        ws.attn_partials, ws.attn_out, stream);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.o_proj, ws.attn_out, b, d, ws.o_proj, exl3_ws, stream);
    InklingMtpResidualAddKernel<<<dim3(d_blocks, b), 256, 0, stream>>>(ws.x_cur, ws.o_proj, b, d);
    HIP_OK(hipGetLastError());

    InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(
        ws.x_cur, lw.post_attention_layernorm, b, d, g.rms_norm_eps, ws.h_norm);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.gate_proj, ws.h_norm, b, inter, ws.gate, exl3_ws, stream);
    RunInkling2MtpLinear(lw.up_proj, ws.h_norm, b, inter, ws.up, exl3_ws, stream);
    InklingMtpSwigluKernel<<<swiglu_blocks, 256, 0, stream>>>(ws.gate, ws.up, total_inter, ws.act);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(lw.down_proj, ws.act, b, d, ws.o_proj, exl3_ws, stream);
    InklingMtpResidualAddKernel<<<dim3(d_blocks, b), 256, 0, stream>>>(ws.x_cur, ws.o_proj, b, d);
    HIP_OK(hipGetLastError());
  }

  // Step 3: final norm over block positions.
  InklingMtpRmsNormKernel<<<b, 256, 0, stream>>>(ws.x_cur, dw.final_norm, b, d, g.rms_norm_eps, ws.h_blk);
  HIP_OK(hipGetLastError());

  // Step 4: sequential Markov RNN head producing block_size - 1 draft tokens.
  HIP_OK(hipMemsetAsync(ws.rnn_state, 0, size_t(r) * sizeof(float), stream));
  HIP_OK(hipMemcpyAsync(ws.draft_tok, &anchor_token_id, sizeof(int), hipMemcpyHostToDevice, stream));

  Inkling2LinearRef rnn_proj_ref;
  rnn_proj_ref.in_dim = g.RnnProjInDim();
  rnn_proj_ref.out_dim = g.RnnProjOutDim();
  rnn_proj_ref.dense_w = dw.rnn_proj_w;

  Inkling2LinearRef hidden_out_ref;
  hidden_out_ref.in_dim = r;
  hidden_out_ref.out_dim = d;
  hidden_out_ref.dense_w = dw.hidden_out_w;

  const int rnn_in_blocks = (g.RnnProjInDim() + 255) / 256;
  const int rank_blocks = (r + 255) / 256;

  MtpProposal out;
  out.draft_tokens.resize(size_t(steps));
  out.final_rnn_state.resize(size_t(r));
  if (capture_step_logits) out.step_logits.assign(size_t(steps), std::vector<float>(size_t(g.unpadded_vocab)));
  // Keep token feedback on device. Drain outstanding downloads before freeing
  // the result buffers, including on a later HIP error.
  struct DownloadGuard {
    hipStream_t stream;
    bool pending = false;
    ~DownloadGuard() { if (pending) HIP_OK_CLEANUP(hipStreamSynchronize(stream)); }
  } guard{stream};
  // Reuse the target Q2 head screen for draft argmax when full step logits are not requested (W5-22).
  const bool use_head_screen =
      !capture_step_logits && !NumericsExact() && exl3_ws && exl3_ws->screen && unembed_ref.IsExl3() &&
      unembed_ref.in_dim == exl3_ws->screen->weights.I() &&
      unembed_ref.out_dim == exl3_ws->screen->weights.O() &&
      unembed_ref.k == exl3_ws->screen->weights.K() &&
      g.unpadded_vocab == kHeadScreenInkling2Tokens;
  for (int step = 1; step <= steps; ++step) {
    const float* h_blk_step = ws.h_blk + size_t(step) * size_t(d);
    InklingMtpBuildRnnInputKernel<<<rnn_in_blocks, 256, 0, stream>>>(
        ws.rnn_state, dw.markov_w1, ws.draft_tok + step - 1, h_blk_step, st.f_rnn, r, d, g.vocab, ws.rnn_in);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(rnn_proj_ref, ws.rnn_in, 1, g.RnnProjOutDim(), ws.rnn_joint, nullptr, stream);
    InklingMtpMarkovGateUpdateKernel<<<rank_blocks, 256, 0, stream>>>(
        ws.rnn_joint, dw.rnn_proj_b, r, ws.rnn_state, ws.rnn_latent);
    HIP_OK(hipGetLastError());

    RunInkling2MtpLinear(hidden_out_ref, ws.rnn_latent, 1, d, ws.h_delta, nullptr, stream);
    InklingMtpHiddenOutAddKernel<<<d_blocks, 256, 0, stream>>>(
        h_blk_step, ws.h_delta, dw.hidden_out_b, d, ws.h_eff);
    HIP_OK(hipGetLastError());

    if (use_head_screen) {
      auto& screen = *exl3_ws->screen;
      screen.weights.Score(ws.h_eff, exl3_ws->exl3_xh, 1, kHeadScreenTopBGreedy,
                           ws.draft_tok + step, screen.scratch, stream);
    } else {
      RunInkling2MtpLinear(unembed_ref, ws.h_eff, 1, unembed_stride, ws.logits, exl3_ws, stream);
      if (final_logit_softcap > 0.0f) {
        InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, 1), 256, 0, stream>>>(
            ws.logits, 1, g.unpadded_vocab, unembed_stride, final_logit_softcap);
        HIP_OK(hipGetLastError());
      }

      InklingMtpArgmaxKernel<<<1, 256, 0, stream>>>(ws.logits, g.unpadded_vocab, ws.draft_tok + step);
      HIP_OK(hipGetLastError());
    }
    if (capture_step_logits) {
      HIP_OK(hipMemcpyAsync(out.step_logits[size_t(step - 1)].data(), ws.logits,
                            size_t(g.unpadded_vocab) * sizeof(float), hipMemcpyDeviceToHost, stream));
      guard.pending = true;
    }
  }
  HIP_OK(hipMemcpyAsync(out.draft_tokens.data(), ws.draft_tok + 1, size_t(steps) * sizeof(int),
                        hipMemcpyDeviceToHost, stream));
  guard.pending = true;
  HIP_OK(hipMemcpyAsync(out.final_rnn_state.data(), ws.rnn_state, size_t(r) * sizeof(float),
                        hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  guard.pending = false;
  return out;
}

}  // namespace crucible::inkling2
