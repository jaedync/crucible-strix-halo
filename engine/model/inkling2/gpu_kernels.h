// Fused gfx1151 (wave32) HIP kernels for inkling2_loop (Inkling 2 Mini / Tiny).
// Reuses Crucible's mul1 EXL3 K=2..8 kernels (engine/exl3/exl3.h) for quantized linears
// and fuses all Inkling 2 primitives with zero register spills and zero scratch bytes.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "../../runtime/dflash_tree.h"
#include "gpu_arena.h"
#include "gpu_attention_wave.h"
#include "gpu_message_gate.h"
#include "gpu_sink_proj.h"
#include "gpu_state.h"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kMaxAttnResBlocks = 5;  // MaxBlockStates(4) + 1 current hidden
inline constexpr int kMaxMoeExperts = 128;
inline constexpr int kMaxHeadDim = 128;
inline constexpr int kMaxSconvK = 8;

// Separate instantiations keep tree lookups out of serial and graph launches.
struct SerialRows {
  __device__ int Depth(int t) const { return t; }
  __device__ int History(int t, int lag) const { return t - lag; }
};
struct BranchRows {
  const dflash::TreePaths* paths;
  __device__ int Depth(int t) const { return paths->depth[t]; }
  __device__ int History(int t, int lag) const { return paths->History(t, lag); }
};

__device__ __forceinline__ float DevRoundBf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
    return __uint_as_float((u | 0x00400000u) & 0xFFFF0000u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  return __uint_as_float((u + 0x7FFFu + lsb) & 0xFFFF0000u);
}

__device__ __forceinline__ float DevMaybeBf16(float f, bool enabled) {
  return enabled ? DevRoundBf16(f) : f;
}

// Every KV writer stores through these. The BF16 form keeps the high half of the rounded word and needs rounding on.
__device__ __forceinline__ void StoreKv(float* p, float x, bool bf16_act) { *p = DevMaybeBf16(x, bf16_act); }
__device__ __forceinline__ void StoreKv(uint16_t* p, float x, bool) {
  *p = uint16_t(__float_as_uint(DevRoundBf16(x)) >> 16);
}

// A replayed HIP graph keeps its kernel arguments. Graph launches pass the
// sequence position through device memory; eager launches pass it by value.
__device__ __forceinline__ int DevicePosition(int pos_arg, const int* pos_dev) {
  return pos_dev ? *pos_dev : pos_arg;
}

__device__ __forceinline__ float DevSoftcap(float x, float cap) {
  return cap > 0.0f ? tanhf(x / cap) * cap : x;
}

__device__ __forceinline__ float DevSigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// Kernel 1a: ExLlamaV3 1D trellis QuantEmbedding decode + embed_norm RMSNorm
// ---------------------------------------------------------------------------
// 1 workgroup (256 threads) per token. Decodes each 256-element group in LDS
// using exact mul1 codebook + 256-point orthonormal FWHT * signs, then applies
// embed_norm RMSNorm (+ optional BF16 RNE rounding).
__global__ void __launch_bounds__(256) InklingQuantEmbedNormKernel(
    const uint16_t* __restrict__ trellis, const float* __restrict__ signs,
    const float* __restrict__ embed_norm, const int* __restrict__ tokens,
    int n_tokens, int hidden, int groups, int k, float eps, bool bf16_act,
    float* __restrict__ out, int anchor = -1) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const int tok = anchor >= 0 ? anchor : tokens[t];
  const int gwords = 1 + 16 * k;
  const int row_words = groups * gwords;
  const uint16_t* row_ptr = trellis + size_t(tok) * size_t(row_words);
  float* dst = out + size_t(t) * size_t(hidden);

  __shared__ uint16_t s_ring[1 + 16 * 8];
  __shared__ uint16_t s_sym[256];
  __shared__ float s_buf[256];
  __shared__ float s_red[8];

  const int words = 16 * k;
  const uint32_t mask = (1u << k) - 1u;
  const int steps = (15 + k) / k;

  float sq_acc = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const uint16_t* gptr = row_ptr + size_t(g) * size_t(gwords);
    if (tid < gwords) s_ring[tid] = gptr[tid];
    __syncthreads();

    const float scale = __half2float(__ushort_as_half(s_ring[0]));
    const int bit = tid * k;
    const int w = bit >> 4;
    const int sh = bit & 15;
    const int w_next = (w + 1 == words) ? 0 : (w + 1);
    const uint32_t win = uint32_t(s_ring[1 + w]) | (uint32_t(s_ring[1 + w_next]) << 16);
    s_sym[tid] = uint16_t((win >> sh) & mask);
    __syncthreads();

    uint32_t state = 0;
    for (int j = 0; j < steps; ++j) {
      state |= uint32_t(s_sym[(tid - j) & 255]) << (j * k);
    }
    const uint32_t prod = crucible::Mul1Product<crucible::kMulTrue16>(state & 0xFFFFu);
    const __half2 pair = crucible::Mul1Pair(prod, 0u);
    s_buf[tid] = __half2float(__low2half(pair)) * scale;
    __syncthreads();

    for (int h = 1; h < 256; h <<= 1) {
      const int partner = tid ^ h;
      const float self = s_buf[tid];
      const float other = s_buf[partner];
      __syncthreads();
      s_buf[tid] = (tid < partner) ? (self + other) : (other - self);
      __syncthreads();
    }

    const int col = g * 256 + tid;
    if (col < hidden) {
      const float val = s_buf[tid] * 0.0625f * signs[size_t(g) * 256 + size_t(tid)];
      dst[col] = val;
      sq_acc += val * val;
    }
    __syncthreads();
  }

  if (anchor >= 0) return;  // DSpark consumes the raw embedding before RMSNorm.
  const float total_sq = crucible::BlockSum<256>(sq_acc, s_red);
  const float inv_rms = rsqrtf(total_sq / float(hidden) + eps);
  for (int c = tid; c < hidden; c += 256) {
    dst[c] = DevMaybeBf16(dst[c] * inv_rms * embed_norm[c], bf16_act);
  }
}

// ---------------------------------------------------------------------------
// Kernel 1b: Dense embedding lookup + embed_norm RMSNorm
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingDenseEmbedNormKernel(
    const float* __restrict__ embed, const float* __restrict__ embed_norm,
    const int* __restrict__ tokens, int n_tokens, int hidden, float eps, bool bf16_act,
    float* __restrict__ out) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const float* src = embed + size_t(tokens[t]) * size_t(hidden);
  float* dst = out + size_t(t) * size_t(hidden);
  __shared__ float s_red[8];

  float sq = 0.0f;
  for (int c = tid; c < hidden; c += 256) {
    const float v = src[c];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  for (int c = tid; c < hidden; c += 256) {
    dst[c] = DevMaybeBf16(src[c] * inv_rms * embed_norm[c], bf16_act);
  }
}

// ---------------------------------------------------------------------------
// Device helpers for AttnRes and FP32 MessageGate (shared by Kernels 2, 7, 9)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void DevComputeSrcInvRms(
    const float* blocks, int n_blocks, const float* cur, int t, int n_tokens, int hidden,
    float eps, float* s_inv, float* s_red) {
  const int tid = threadIdx.x;
  for (int s = 0; s <= n_blocks; ++s) {
    const float* sp = (s < n_blocks)
                          ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                          : (cur + size_t(t) * size_t(hidden));
    float sq = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
      const float v = sp[i];
      sq += v * v;
    }
    const float total_sq = crucible::BlockSum<256>(sq, s_red);
    if (tid == 0) s_inv[s] = rsqrtf(total_sq / float(hidden) + eps);
    __syncthreads();
  }
}

// Fuses DevComputeSrcInvRms + DevAttnResMixSingle dot loops in one pass over blocks/cur
// (exact same per-lane FP32 accumulation order, half the reads and half the barriers).
__device__ __forceinline__ void DevAttnResMixFused(
    const float* blocks, int n_blocks, const float* cur, const float* query, int t, int n_tokens,
    int hidden, float eps, float* s_inv, float* s_p, float* s_red, float* dst) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int n_src = n_blocks + 1;
  const float scale = rsqrtf(float(hidden));
  // Cache query[i] in registers for hidden <= 3072 (avoids re-reading query up to 16x; exact same FP32 order).
  constexpr int kMaxRegElems = 12;  // 12 * 256 = 3072
  float q_reg[kMaxRegElems];
  const bool use_q_reg = (hidden <= kMaxRegElems * 256);
  if (use_q_reg) {
#pragma unroll
    for (int k = 0; k < kMaxRegElems; ++k) {
      const int idx = k * 256 + tid;
      q_reg[k] = (idx < hidden) ? query[idx] : 0.0f;
    }
  }
  // Accumulate all n_src wave sums before a single barrier (exact same FP32 lane/wave order).
  for (int s = 0; s < n_src; ++s) {
    const float* sp = (s < n_blocks)
                          ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                          : (cur + size_t(t) * size_t(hidden));
    float sq = 0.0f, dot = 0.0f;
    if (use_q_reg) {
#pragma unroll
      for (int k = 0; k < kMaxRegElems; ++k) {
        const int idx = k * 256 + tid;
        if (idx < hidden) {
          const float v = sp[idx];
          sq += v * v;
          dot += q_reg[k] * v;
        }
      }
    } else {
      for (int i = tid; i < hidden; i += 256) {
        const float v = sp[i];
        sq += v * v;
        dot += query[i] * v;
      }
    }
    const float w_sq = crucible::WaveSum(sq);
    const float w_dot = crucible::WaveSum(dot);
    if (lane == 0) {
      s_red[s * 16 + wave] = w_sq;
      s_red[s * 16 + 8 + wave] = w_dot;
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int s = 0; s < n_src; ++s) {
      float t_sq = 0.0f, t_dot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        t_sq += s_red[s * 16 + w];
        t_dot += s_red[s * 16 + 8 + w];
      }
      const float iv = rsqrtf(t_sq / float(hidden) + eps);
      s_inv[s] = iv;
      s_p[s] = t_dot * iv * scale;
    }
    float max_s = s_p[0];
    for (int s = 1; s < n_src; ++s) max_s = fmaxf(max_s, s_p[s]);
    float sum_e = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      s_p[s] = expf(s_p[s] - max_s);
      sum_e += s_p[s];
    }
    const float inv_sum = 1.0f / sum_e;
    for (int s = 0; s < n_src; ++s) s_p[s] = (s_p[s] * inv_sum) * s_inv[s];
  }
  __syncthreads();
  if ((hidden & 3) == 0) {
    const int n4 = hidden >> 2;
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < n4; i += 256) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < n_src; ++s) {
        const float4* sp4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                           : (cur + size_t(t) * size_t(hidden)));
        const float w = s_p[s];
        const float4 v = sp4[i];
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
      }
      dst4[i] = acc;
    }
  } else {
    for (int i = tid; i < hidden; i += 256) {
      float acc = 0.0f;
      for (int s = 0; s < n_src; ++s) {
        const float* sp = (s < n_blocks)
                              ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                              : (cur + size_t(t) * size_t(hidden));
        acc += s_p[s] * sp[i];
      }
      dst[i] = acc;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void DevAttnResMixSingle(
    const float* blocks, int n_blocks, const float* cur, const float* s_inv,
    const float* query, int t, int n_tokens, int hidden,
    float* s_p, float* s_red, float* dst) {
  const int tid = threadIdx.x;
  const int n_src = n_blocks + 1;
  const float scale = rsqrtf(float(hidden));
  for (int s = 0; s < n_src; ++s) {
    const float* sp = (s < n_blocks)
                          ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                          : (cur + size_t(t) * size_t(hidden));
    float dot = 0.0f;
    for (int i = tid; i < hidden; i += 256) dot += query[i] * sp[i];
    const float total_dot = crucible::BlockSum<256>(dot, s_red);
    if (tid == 0) s_p[s] = total_dot * s_inv[s] * scale;
    __syncthreads();
  }
  if (tid == 0) {
    float max_s = s_p[0];
    for (int s = 1; s < n_src; ++s) max_s = fmaxf(max_s, s_p[s]);
    float sum_e = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      s_p[s] = expf(s_p[s] - max_s);
      sum_e += s_p[s];
    }
    const float inv_sum = 1.0f / sum_e;
    for (int s = 0; s < n_src; ++s) s_p[s] = (s_p[s] * inv_sum) * s_inv[s];
  }
  __syncthreads();
  for (int i = tid; i < hidden; i += 256) {
    float acc = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      const float* sp = (s < n_blocks)
                            ? (blocks + (size_t(s) * size_t(n_tokens) + size_t(t)) * size_t(hidden))
                            : (cur + size_t(t) * size_t(hidden));
      acc += s_p[s] * sp[i];
    }
    dst[i] = acc;
  }
  __syncthreads();
}

__device__ __forceinline__ void NormalizePrep(const InklingAttnPrepParams& p, int b, int t,
                                              const float* h, float* red) {
  const int d = p.hidden;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < d; i += 256) sq += h[i] * h[i];
  const float inv = rsqrtf(crucible::BlockSum<256>(sq, red) / float(d) + p.eps);
  for (int i = threadIdx.x; i < d; i += 256) {
    const size_t j = size_t(t) * d + i;
    const float v = DevMaybeBf16(h[i] * inv * p.norm[b][i], p.bf16_act);
    p.out[b][j] = v;
    if (!p.mlp && !p.has_msg && !p.is_full) {
      p.out[1][j] = v;
      p.out[2][j] = v;
    }
  }
}

__global__ void __launch_bounds__(256) InklingGateNormKernel(InklingAttnPrepParams p) {
  __shared__ float red[8];
  NormalizePrep(p, blockIdx.y, blockIdx.x, p.out[blockIdx.y] + size_t(blockIdx.x) * p.hidden, red);
}

// ---------------------------------------------------------------------------
// Kernel 2: InklingAttnPrepKernel (AttnRes + MessageGates + Input RMSNorm)
// ---------------------------------------------------------------------------
// Dynamic shared memory: hidden floats, plus a second vector for attention messages.
// Q, K, V and the MLP message read the same immutable inputs. Give each
// branch its own workgroup, with one writer for the boundary snapshot.
__global__ void __launch_bounds__(256) InklingAttnPrepKernel(const InklingAttnPrepParams params) {
  const auto* p = &params;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int n_tokens = p->n_tokens;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;
  const int hidden = p->hidden;
  const float eps = p->eps;

  extern __shared__ float smem[];
  float* s_h = smem;
  float* s_m = smem + hidden;

  __shared__ float s_red[kMaxAttnResBlocks * 16];
  __shared__ float s_inv[kMaxAttnResBlocks];
  __shared__ float s_p[kMaxAttnResBlocks];

  const float* h_in = p->h_in;
  const float* h_tok = h_in + size_t(t) * size_t(hidden);
  if (b == 0 && p->is_boundary && p->block_write_dst) {
    float* bdst = p->block_write_dst + size_t(t) * size_t(hidden);
    for (int i = tid; i < hidden; i += 256) bdst[i] = h_tok[i];
  }

  const bool has_msg = p->has_msg != 0;
  if (has_msg && !p->mlp && b == 3) {
    DevAttnResMixFused(p->prev_blocks, p->n_prev_blocks, p->prev_h,
                       p->msg_queries + size_t(3) * size_t(hidden), t, n_tokens, hidden, eps,
                       s_inv, s_p, s_red, p->msg_mlp_out + size_t(t) * size_t(hidden));
    return;
  }

  const bool use_attn_res = p->mlp || p->phys > 0;
  const bool is_full = p->is_full != 0;

  if (!use_attn_res) {
    for (int i = tid; i < hidden; i += 256) s_h[i] = h_tok[i];
    __syncthreads();
  } else {
    const float* qptr = is_full ? (p->attn_query + size_t(b) * size_t(hidden)) : p->attn_query;
    DevAttnResMixFused(p->blocks, p->n_blocks, h_in, qptr, t, n_tokens, hidden, eps, s_inv, s_p, s_red, s_h);
  }

  if (has_msg && p->mlp) {
    StageGate(*p, 0, t, s_h, p->msg_mlp_out + size_t(t) * hidden, s_red);
    return;
  }
  if (has_msg) {
    DevAttnResMixFused(p->prev_blocks, p->n_prev_blocks, p->prev_h,
                       p->msg_queries + size_t(b) * size_t(hidden), t, n_tokens, hidden, eps,
                       s_inv, s_p, s_red, s_m);
    StageGate(*p, b, t, s_h, s_m, s_red);
    return;
  }
  NormalizePrep(*p, b, t, s_h, s_red);
}

inline void LaunchInklingAttnPrep(const InklingAttnPrepParams& p, hipStream_t stream) {
  const unsigned branches = p.mlp ? 1 : p.has_msg ? 4 : p.is_full ? 3 : 1;
  const size_t bytes = (p.has_msg && !p.mlp ? 2 : 1) * size_t(p.hidden) * sizeof(float);
  InklingAttnPrepKernel<<<dim3(p.n_tokens, branches), 256, bytes, stream>>>(p);
  HIP_OK(hipGetLastError());
  if (!p.has_msg) return;
  const int gates = p.mlp ? 1 : 3;
  if (p.n_tokens == 1) LaunchMessageGate<1>(p, gates, stream);
  else if (p.n_tokens <= 4) LaunchMessageGate<4>(p, gates, stream);
  else LaunchMessageGate<8>(p, gates, stream);
  InklingGateNormKernel<<<dim3(p.n_tokens, gates), 256, 0, stream>>>(p);
  HIP_OK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Kernel 3a: InklingKvConvClipKernel (Static/Dynamic ShortConv + K L2Clip + V RMSNorm + KV Write)
// ---------------------------------------------------------------------------
// Grid: (kv_heads, R), Block: 256.
// For R == 1, updates conv_k and conv_v rings in-place with zero extra launch.
// For R > 1, caller launches InklingUpdateConvRingKernel right after (race-free).
// For SWA multi-token batches (write_linear_chunk == true), writes post-conv K/V to
// workspace chunk buffers [n_tokens, kv_dim] instead of overwriting the KV ring in place.
template <class Kv = float, class Rows = SerialRows>
__global__ void __launch_bounds__(256) InklingKvConvClipKernel(
    const float* __restrict__ k_lin, const float* __restrict__ v_lin,
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ k_sconv_w, const float* __restrict__ k_sconv_dyn,
    const float* __restrict__ v_sconv_w, const float* __restrict__ v_sconv_dyn,
    float* __restrict__ conv_k_ring, float* __restrict__ conv_v_ring,
    Kv* __restrict__ kv_k_dst, Kv* __restrict__ kv_v_dst,
    int n_tokens, int pos_arg, const int* __restrict__ pos_dev, int kv_heads, int head_dim, int hidden, int sconv_k,
    int kv_cap, bool is_full, bool write_linear_chunk, float qk_l2_clip, float eps, bool bf16_act,
    float* __restrict__ stage_conv_k = nullptr, float* __restrict__ stage_conv_v = nullptr,
    int chunk_pitch = 0, Rows rows = {}, KvPages pages = {}) {
  const int pos0 = DevicePosition(pos_arg, pos_dev);
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= kv_heads || t >= n_tokens) return;
  const int tid = threadIdx.x;
  const int kv_dim = kv_heads * head_dim;
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;

  __shared__ float s_dyn_k[kMaxSconvK];
  __shared__ float s_dyn_v[kMaxSconvK];
  __shared__ float s_red[8];

  if (is_full) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    for (int idx = wave; idx < 2 * sconv_k; idx += 8) {
      const bool is_v = idx >= sconv_k;
      const int lag = is_v ? (idx - sconv_k) : idx;
      const float* wp = (is_v ? v_sconv_dyn : k_sconv_dyn) + size_t(h * sconv_k + lag) * size_t(hidden);
      const float* xin = (is_v ? v_in : k_in) + size_t(t) * size_t(hidden);
      float acc = 0.0f;
      for (int i = lane; i < hidden; i += 32) acc += xin[i] * wp[i];
      acc = crucible::WaveSum(acc);
      if (lane == 0) {
        if (is_v) s_dyn_v[lag] = acc;
        else s_dyn_k[lag] = acc;
      }
    }
    __syncthreads();
  }

  float kval = 0.0f;
  float vval = 0.0f;
  const int c = h * head_dim + tid;
  if (tid < head_dim) {
    const float xk0 = k_lin[size_t(t) * size_t(kv_dim) + size_t(c)];
    const float xv0 = v_lin[size_t(t) * size_t(kv_dim) + size_t(c)];
    if (is_full) {
      const float inv_norm = rsqrtf(float(2 * sconv_k + 1));
      float acc_k = xk0 * (k_sconv_w[size_t(c)] + s_dyn_k[0]);
      float acc_v = xv0 * (v_sconv_w[size_t(c)] + s_dyn_v[0]);
      for (int lag = 1; lag < sconv_k; ++lag) {
        const int src = rows.History(t, lag);
        const float xkl = (src >= 0)
                              ? k_lin[size_t(src) * size_t(kv_dim) + size_t(c)]
                              : conv_k_ring[size_t(hist_len + src) * size_t(kv_dim) + size_t(c)];
        const float xvl = (src >= 0)
                              ? v_lin[size_t(src) * size_t(kv_dim) + size_t(c)]
                              : conv_v_ring[size_t(hist_len + src) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * (k_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_k[lag]);
        acc_v += xvl * (v_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_v[lag]);
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    } else {
      const float inv_norm = rsqrtf(float(sconv_k + 1));
      const float* wk = k_sconv_w + size_t(c) * size_t(sconv_k);
      const float* wv = v_sconv_w + size_t(c) * size_t(sconv_k);
      float acc_k = xk0 * wk[sconv_k - 1];
      float acc_v = xv0 * wv[sconv_k - 1];
      for (int lag = 1; lag < sconv_k; ++lag) {
        const int src = rows.History(t, lag);
        const float xkl = (src >= 0)
                              ? k_lin[size_t(src) * size_t(kv_dim) + size_t(c)]
                              : conv_k_ring[size_t(hist_len + src) * size_t(kv_dim) + size_t(c)];
        const float xvl = (src >= 0)
                              ? v_lin[size_t(src) * size_t(kv_dim) + size_t(c)]
                              : conv_v_ring[size_t(hist_len + src) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * wk[sconv_k - 1 - lag];
        acc_v += xvl * wv[sconv_k - 1 - lag];
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    }

    if (stage_conv_k && hist_len > 0) stage_conv_k[size_t(t) * size_t(kv_dim) + size_t(c)] = xk0;
    if (stage_conv_v && hist_len > 0) stage_conv_v[size_t(t) * size_t(kv_dim) + size_t(c)] = xv0;
    if (n_tokens == 1 && hist_len > 0) {
      for (int i = 0; i + 1 < hist_len; ++i) {
        conv_k_ring[size_t(i) * size_t(kv_dim) + size_t(c)] =
            conv_k_ring[size_t(i + 1) * size_t(kv_dim) + size_t(c)];
        conv_v_ring[size_t(i) * size_t(kv_dim) + size_t(c)] =
            conv_v_ring[size_t(i + 1) * size_t(kv_dim) + size_t(c)];
      }
      conv_k_ring[size_t(hist_len - 1) * size_t(kv_dim) + size_t(c)] = xk0;
      conv_v_ring[size_t(hist_len - 1) * size_t(kv_dim) + size_t(c)] = xv0;
    }
  }

  const float k_sq = crucible::BlockSum<256>(tid < head_dim ? kval * kval : 0.0f, s_red);
  const float v_sq = crucible::BlockSum<256>(tid < head_dim ? vval * vval : 0.0f, s_red);
  if (tid < head_dim) {
    const float k_mult = fminf(1.0f, qk_l2_clip / (sqrtf(k_sq) + 1e-6f));
    const float v_inv = rsqrtf(v_sq / float(head_dim) + eps);
    const int pos = pos0 + t;
    const int idx = write_linear_chunk ? t : (is_full ? pos : (pos % kv_cap));
    const int pitch = write_linear_chunk && chunk_pitch ? chunk_pitch : kv_dim;
    const auto dst = pages.Row(kv_k_dst, kv_v_dst, idx, pitch);
    StoreKv(dst.k + c, kval * k_mult, bf16_act);
    StoreKv(dst.v + c, vval * v_inv, bf16_act);
  }
}

// ---------------------------------------------------------------------------
// Kernel 3c: Race-free commit of last min(n_tokens, kv_cap) staged SWA tokens to ring
// ---------------------------------------------------------------------------
// Grid: ((kv_dim + 255) / 256, keep), Block: 256. keep <= kv_cap guarantees distinct ring slots.
template <class Kv = float>
__global__ void __launch_bounds__(256) InklingCommitSwaChunkKernel(
    const Kv* __restrict__ k_chunk, const Kv* __restrict__ v_chunk,
    Kv* __restrict__ kv_k_cache, Kv* __restrict__ kv_v_cache,
    int pos_arg, const int* __restrict__ pos_dev, int start_t, int keep, int kv_dim, int kv_cap, int chunk_pitch = 0) {
  const int pos0 = DevicePosition(pos_arg, pos_dev);
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int off = blockIdx.y;
  if (c >= kv_dim || off >= keep) return;
  const int t = start_t + off;
  const int ring_idx = (pos0 + t) % kv_cap;
  const size_t src = size_t(t) * (chunk_pitch ? chunk_pitch : kv_dim) + c;
  const size_t dst = size_t(ring_idx) * size_t(kv_dim) + size_t(c);
  kv_k_cache[dst] = k_chunk[src];
  kv_v_cache[dst] = v_chunk[src];
}

// ---------------------------------------------------------------------------
// Kernel 3b: Race-free conv ring tail update for multi-token chunks (R > 1)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingUpdateConvRingKernel(
    const float* __restrict__ seq_in, float* __restrict__ ring,
    int n_tokens, int channels, int hist_len) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= channels || hist_len <= 0 || n_tokens <= 0) return;
  // Ascending slot order is strictly safe in-place: old_slot = slot + n_tokens > slot.
  for (int slot = 0; slot < hist_len; ++slot) {
    const int lag = hist_len - slot;  // lag 1 = newest token (n_tokens - 1)
    if (n_tokens >= lag) {
      ring[size_t(slot) * size_t(channels) + size_t(c)] =
          seq_in[size_t(n_tokens - lag) * size_t(channels) + size_t(c)];
    } else {
      const int old_slot = slot + n_tokens;
      ring[size_t(slot) * size_t(channels) + size_t(c)] =
          ring[size_t(old_slot) * size_t(channels) + size_t(c)];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: InklingQRelClipKernel (Q ScaledL2Clip+LogScale, Rel+rel_proj, sink_proj)
// ---------------------------------------------------------------------------
// Grid: (q_heads, R), Block: 256. With rel_out, writes the clipped rel [R, q_heads, d_rel] instead of bias_table.
template<class Rows = SerialRows, bool ComputeSink = true>
__global__ void __launch_bounds__(256) InklingQRelClipKernel(
    float* __restrict__ q_lin, const float* __restrict__ rel_lin, const float* __restrict__ q_in,
    const float* __restrict__ q_clip_s, const float* __restrict__ rel_clip_s,
    const float* __restrict__ rel_proj, const float* __restrict__ sink_proj,
    int n_tokens, int pos_arg, const int* __restrict__ pos_dev, int q_heads, int head_dim, int d_rel, int rel_ext,
    int hidden, bool is_full, float qk_l2_clip, float rel_l2_clip, float n_floor, float alpha, bool bf16_act,
    float* __restrict__ bias_table, float* __restrict__ sinks, float* __restrict__ rel_out = nullptr, Rows rows = {}) {
  const int pos0 = DevicePosition(pos_arg, pos_dev);
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= q_heads || t >= n_tokens) return;
  const int tid = threadIdx.x;

  const int pos = pos0 + rows.Depth(t);
  const float tau = is_full ? (1.0f + alpha * logf(fmaxf(1.0f, float(pos + 1) / n_floor))) : 1.0f;

  __shared__ float s_red[8];
  __shared__ float s_rel[32];

  // 1. Q scaled L2 clip + log-scale + optional BF16 round.
  float* qh = q_lin + (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  const float* qsh = q_clip_s + size_t(h) * size_t(head_dim);
  float qv = 0.0f;
  if (tid < head_dim) qv = qh[tid] * qsh[tid];
  const float q_sq = crucible::BlockSum<256>(tid < head_dim ? qv * qv : 0.0f, s_red);
  if (tid < head_dim) {
    const float q_mult = fminf(1.0f, qk_l2_clip / (sqrtf(q_sq) + 1e-6f)) * tau;
    qh[tid] = DevMaybeBf16(qv * q_mult, bf16_act);
  }

  // 2. Rel scaled L2 clip + log-scale -> bias_table = rel @ rel_proj.
  const float* rh = rel_lin + (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(d_rel);
  const float* rsh = rel_clip_s + size_t(h) * size_t(d_rel);
  float rv = 0.0f;
  if (tid < d_rel) rv = rh[tid] * rsh[tid];
  const float r_sq = crucible::BlockSum<256>(tid < d_rel ? rv * rv : 0.0f, s_red);
  if (tid < d_rel) {
    const float r_mult = fminf(1.0f, rel_l2_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    s_rel[tid] = rv * r_mult;
    // Flash attention computes rel @ rel_proj itself and does not need the bias table.
    if (rel_out) rel_out[(size_t(t) * size_t(q_heads) + size_t(h)) * size_t(d_rel) + size_t(tid)] = s_rel[tid];
  }
  __syncthreads();

  float* bt = bias_table + (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(rel_ext);
  // Causal attention cannot read a bias for keys before position zero.
  for (int dist = tid; !rel_out && dist < rel_ext && dist <= pos; dist += 256) {
    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) acc += s_rel[r] * rel_proj[size_t(r) * size_t(rel_ext) + size_t(dist)];
    bt[dist] = acc;
  }

  // 3. Per-token attention sink = dot(q_in[t], sink_proj[h]).
  if constexpr (ComputeSink) {
    const float* qin_t = q_in + size_t(t) * size_t(hidden);
    const float* sw = sink_proj + size_t(h) * size_t(hidden);
    float sink_dot = 0.0f;
    for (int i = tid; i < hidden; i += 256) sink_dot += qin_t[i] * sw[i];
    const float sink_val = crucible::BlockSum<256>(sink_dot, s_red);
    if (tid == 0) sinks[size_t(t) * size_t(q_heads) + size_t(h)] = sink_val;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: InklingAttnGatedKernel (GQA SWA/FullAttn + RelBias + Sink + Gated o_proj input)
// ---------------------------------------------------------------------------
// Grid: (q_heads, R), Block: 256 (8 waves x 32 lanes). Supports head_dim <= 128.
// When k_chunk/v_chunk are non-null (SWA multi-token batch), reads pk >= pos0 from the staged
// chunk buffer and pk < pos0 from the ring cache to avoid write races and future-token leakage.
template <bool Mini, class Kv = float, class Rows = SerialRows>
__global__ void __launch_bounds__(256) InklingAttnGatedKernel(
    const float* __restrict__ q, const Kv* __restrict__ kv_k, const Kv* __restrict__ kv_v,
    const std::type_identity_t<Kv>* __restrict__ k_chunk, const std::type_identity_t<Kv>* __restrict__ v_chunk,
    const float* __restrict__ bias_table, const float* __restrict__ sinks,
    const float* __restrict__ gate_lin,
    int n_tokens, int pos_arg, const int* __restrict__ pos_dev, int q_heads, int kv_heads, int head_dim, int rel_ext,
    int sliding_window, int kv_cap, bool is_full, bool bf16_act,
    float* __restrict__ attn_gated_out, Rows rows = {}, KvPages pages = {}) {
  const int pos0 = DevicePosition(pos_arg, pos_dev);
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= q_heads || t >= n_tokens) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * head_dim;
  const int pos = pos0 + rows.Depth(t);
  const int k_start = is_full ? 0 : (pos - sliding_window + 1 > 0 ? pos - sliding_window + 1 : 0);
  const int n_keys = pos - k_start + 1;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMaxHeadDim];

  const float* qh = q + (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  if (tid < head_dim) s_q[tid] = qh[tid];
  __syncthreads();

  const float* bt = bias_table + (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(rel_ext);
  if constexpr (Mini) {
    const float4 query = make_float4(s_q[lane], s_q[lane + 32], s_q[lane + 64], s_q[lane + 96]);
    const size_t stride = 8 * size_t(kv_dim);
    AttentionWave a{};
    for (int pk = k_start + wave; pk <= pos;) {
      // Stop the contiguous prefix at the tree boundary, including full KV.
      constexpr bool tree = std::is_same_v<Rows, BranchRows>;
      auto run = AttentionSpan(pk, pos0, pos + 1, kv_cap, is_full, tree || k_chunk != nullptr, pages.table);
      if constexpr (tree) {
        if (pk >= pos0) {
          const int r = rows.paths->key[t][pk - pos0];
          run = {is_full ? pos0 + r : r, 1, !is_full};
        }
      }
      const auto first = pages.Row(run.staged ? k_chunk : kv_k, run.staged ? v_chunk : kv_v, run.offset, kv_dim);
      const Kv* k = first.k + kvh * 128;
      const Kv* v = first.v + kvh * 128;
      int i = 0;
      for (; i + 4 <= run.keys; i += 4) {
        AttendKeys<4>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      for (; i < run.keys; ++i) {
        AttendKeys<1>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      pk += run.keys * 8;
    }
    if (!lane) {
      s_m[wave] = a.peak;
      s_l[wave] = a.sum;
    }
    s_o[wave][4 * lane] = a.output.x;
    s_o[wave][4 * lane + 1] = a.output.y;
    s_o[wave][4 * lane + 2] = a.output.z;
    s_o[wave][4 * lane + 3] = a.output.w;
  } else {
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j = wave; j < n_keys; j += 8) {
      const int pk = k_start + j;
      const bool from_chunk = (k_chunk != nullptr) && (pk >= pos0);
      size_t k_idx = from_chunk ? size_t(pk - pos0) : size_t(is_full ? pk : (pk % kv_cap));
      if constexpr (std::is_same_v<Rows, BranchRows>) {
        if (pk >= pos0) k_idx = (is_full ? pos0 : 0) + rows.paths->key[t][pk - pos0];
      }
      const auto key = pages.Row(from_chunk ? k_chunk : kv_k, from_chunk ? v_chunk : kv_v, k_idx, kv_dim);
      const Kv* kh = key.k + kvh * head_dim;
      const Kv* vh = key.v + kvh * head_dim;

      float dot = 0.0f;
      if (lane < head_dim) dot += s_q[lane] * LoadKv(kh + lane);
      if (lane + 32 < head_dim) dot += s_q[lane + 32] * LoadKv(kh + lane + 32);
      if (lane + 64 < head_dim) dot += s_q[lane + 64] * LoadKv(kh + lane + 64);
      if (lane + 96 < head_dim) dot += s_q[lane + 96] * LoadKv(kh + lane + 96);
      float sc = crucible::WaveSum(dot) * inv_sqrt_hd;

      const int dist = pos - pk;
      if (dist >= 0 && dist < rel_ext) sc += bt[dist];

      const float m_new = fmaxf(m_w, sc);
      const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      const float beta = expf(sc - m_new);
      l_w = l_w * alpha + beta;
      m_w = m_new;
      if (lane < head_dim) acc0 = acc0 * alpha + beta * LoadKv(vh + lane);
      if (lane + 32 < head_dim) acc1 = acc1 * alpha + beta * LoadKv(vh + lane + 32);
      if (lane + 64 < head_dim) acc2 = acc2 * alpha + beta * LoadKv(vh + lane + 64);
      if (lane + 96 < head_dim) acc3 = acc3 * alpha + beta * LoadKv(vh + lane + 96);
    }

    if (lane == 0) {
      s_m[wave] = m_w;
      s_l[wave] = l_w;
    }
    if (lane < head_dim) s_o[wave][lane] = acc0;
    if (lane + 32 < head_dim) s_o[wave][lane + 32] = acc1;
    if (lane + 64 < head_dim) s_o[wave][lane + 64] = acc2;
    if (lane + 96 < head_dim) s_o[wave][lane + 96] = acc3;
  }
  __syncthreads();

  if (tid < head_dim) {
    const float sink = sinks[size_t(t) * size_t(q_heads) + size_t(h)];
    float m_global = sink;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }
    float sum_e = expf(sink - m_global);
    float out_v = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float ws = expf(s_m[w] - m_global);
        sum_e += s_l[w] * ws;
        out_v += s_o[w][tid] * ws;
      }
    }
    const size_t oidx = (size_t(t) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid);
    const float gated = (out_v / sum_e) * DevSigmoid(gate_lin[oidx]);
    attn_gated_out[oidx] = DevMaybeBf16(gated, bf16_act);
  }
}

// ---------------------------------------------------------------------------
// Multi-slot fused per-slot kernels for B = 2..8 batched decode (bit-exact to B = 1)
// ---------------------------------------------------------------------------
inline constexpr int kMaxSlotBatch = 8;

template <class T>
struct SlotPointers {
  T* ptr[kMaxSlotBatch];
};
using SlotBatchPtrs8 = SlotPointers<float>;

struct SlotBatchMeta8 {
  int pos[kMaxSlotBatch];
  int kv_cap[kMaxSlotBatch];
  KvPages pages[kMaxSlotBatch]{};
};

template <class Kv = float>
__global__ void __launch_bounds__(256) InklingKvConvClipSlotsKernel(
    const float* __restrict__ k_lin_base, const float* __restrict__ v_lin_base,
    const float* __restrict__ k_in_base, const float* __restrict__ v_in_base,
    const float* __restrict__ k_sconv_w, const float* __restrict__ k_sconv_dyn,
    const float* __restrict__ v_sconv_w, const float* __restrict__ v_sconv_dyn,
    SlotBatchPtrs8 conv_k_rings, SlotBatchPtrs8 conv_v_rings,
    SlotPointers<Kv> kv_k_dsts, SlotPointers<Kv> kv_v_dsts,
    SlotBatchMeta8 meta, const int* __restrict__ pos_dev, int n_slots,
    int kv_heads, int head_dim, int hidden, int sconv_k, bool is_full,
    float qk_l2_clip, float eps, bool bf16_act) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= kv_heads || b >= n_slots) return;
  const int pos = pos_dev ? pos_dev[b] : meta.pos[b];
  const int kv_cap = meta.kv_cap[b];
  const int kv_dim = kv_heads * head_dim;
  const float* k_lin = k_lin_base + size_t(b) * size_t(kv_dim);
  const float* v_lin = v_lin_base + size_t(b) * size_t(kv_dim);
  const float* k_in = k_in_base + size_t(b) * size_t(hidden);
  const float* v_in = v_in_base + size_t(b) * size_t(hidden);
  float* conv_k_ring = conv_k_rings.ptr[b];
  float* conv_v_ring = conv_v_rings.ptr[b];
  Kv* kv_k_dst = kv_k_dsts.ptr[b];
  Kv* kv_v_dst = kv_v_dsts.ptr[b];
  const int tid = threadIdx.x;
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;

  __shared__ float s_dyn_k[kMaxSconvK];
  __shared__ float s_dyn_v[kMaxSconvK];
  __shared__ float s_red[8];

  if (is_full) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    for (int idx = wave; idx < 2 * sconv_k; idx += 8) {
      const bool is_v = idx >= sconv_k;
      const int lag = is_v ? (idx - sconv_k) : idx;
      const float* wp = (is_v ? v_sconv_dyn : k_sconv_dyn) + size_t(h * sconv_k + lag) * size_t(hidden);
      const float* xin = is_v ? v_in : k_in;
      float acc = 0.0f;
      for (int i = lane; i < hidden; i += 32) acc += xin[i] * wp[i];
      acc = crucible::WaveSum(acc);
      if (lane == 0) {
        if (is_v) s_dyn_v[lag] = acc;
        else s_dyn_k[lag] = acc;
      }
    }
    __syncthreads();
  }

  float kval = 0.0f, vval = 0.0f;
  const int c = h * head_dim + tid;
  if (tid < head_dim) {
    const float xk0 = k_lin[size_t(c)];
    const float xv0 = v_lin[size_t(c)];
    if (is_full) {
      const float inv_norm = rsqrtf(float(2 * sconv_k + 1));
      float acc_k = xk0 * (k_sconv_w[size_t(c)] + s_dyn_k[0]);
      float acc_v = xv0 * (v_sconv_w[size_t(c)] + s_dyn_v[0]);
      for (int lag = 1; lag < sconv_k; ++lag) {
        const float xkl = conv_k_ring[size_t(hist_len - lag) * size_t(kv_dim) + size_t(c)];
        const float xvl = conv_v_ring[size_t(hist_len - lag) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * (k_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_k[lag]);
        acc_v += xvl * (v_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_v[lag]);
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    } else {
      const float inv_norm = rsqrtf(float(sconv_k + 1));
      const float* wk = k_sconv_w + size_t(c) * size_t(sconv_k);
      const float* wv = v_sconv_w + size_t(c) * size_t(sconv_k);
      float acc_k = xk0 * wk[sconv_k - 1];
      float acc_v = xv0 * wv[sconv_k - 1];
      for (int lag = 1; lag < sconv_k; ++lag) {
        const float xkl = conv_k_ring[size_t(hist_len - lag) * size_t(kv_dim) + size_t(c)];
        const float xvl = conv_v_ring[size_t(hist_len - lag) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * wk[sconv_k - 1 - lag];
        acc_v += xvl * wv[sconv_k - 1 - lag];
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    }

    if (hist_len > 0) {
      for (int i = 0; i + 1 < hist_len; ++i) {
        conv_k_ring[size_t(i) * size_t(kv_dim) + size_t(c)] =
            conv_k_ring[size_t(i + 1) * size_t(kv_dim) + size_t(c)];
        conv_v_ring[size_t(i) * size_t(kv_dim) + size_t(c)] =
            conv_v_ring[size_t(i + 1) * size_t(kv_dim) + size_t(c)];
      }
      conv_k_ring[size_t(hist_len - 1) * size_t(kv_dim) + size_t(c)] = xk0;
      conv_v_ring[size_t(hist_len - 1) * size_t(kv_dim) + size_t(c)] = xv0;
    }
  }

  const float k_sq = crucible::BlockSum<256>(tid < head_dim ? kval * kval : 0.0f, s_red);
  const float v_sq = crucible::BlockSum<256>(tid < head_dim ? vval * vval : 0.0f, s_red);
  if (tid < head_dim) {
    const float k_mult = fminf(1.0f, qk_l2_clip / (sqrtf(k_sq) + 1e-6f));
    const float v_inv = rsqrtf(v_sq / float(head_dim) + eps);
    const int idx = is_full ? pos : (pos % kv_cap);
    const auto dst = meta.pages[b].Row(kv_k_dst, kv_v_dst, idx, kv_dim);
    StoreKv(dst.k + c, kval * k_mult, bf16_act);
    StoreKv(dst.v + c, vval * v_inv, bf16_act);
  }
}

__global__ void __launch_bounds__(256) InklingQRelClipSlotsKernel(
    float* __restrict__ q_lin, const float* __restrict__ rel_lin, const float* __restrict__ q_in,
    const float* __restrict__ q_clip_s, const float* __restrict__ rel_clip_s,
    const float* __restrict__ rel_proj, const float* __restrict__ sink_proj,
    SlotBatchMeta8 meta, const int* __restrict__ pos_dev, int n_slots,
    int q_heads, int head_dim, int d_rel, int rel_ext, int hidden, bool is_full,
    float qk_l2_clip, float rel_l2_clip, float n_floor, float alpha, bool bf16_act,
    float* __restrict__ bias_table, float* __restrict__ sinks) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= q_heads || b >= n_slots) return;
  const int tid = threadIdx.x;
  const int pos = pos_dev ? pos_dev[b] : meta.pos[b];
  const float tau = is_full ? (1.0f + alpha * logf(fmaxf(1.0f, float(pos + 1) / n_floor))) : 1.0f;

  __shared__ float s_red[8];
  __shared__ float s_rel[32];

  float* qh = q_lin + (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  const float* qsh = q_clip_s + size_t(h) * size_t(head_dim);
  float qv = 0.0f;
  if (tid < head_dim) qv = qh[tid] * qsh[tid];
  const float q_sq = crucible::BlockSum<256>(tid < head_dim ? qv * qv : 0.0f, s_red);
  if (tid < head_dim) {
    const float q_mult = fminf(1.0f, qk_l2_clip / (sqrtf(q_sq) + 1e-6f)) * tau;
    qh[tid] = DevMaybeBf16(qv * q_mult, bf16_act);
  }

  const float* rh = rel_lin + (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(d_rel);
  const float* rsh = rel_clip_s + size_t(h) * size_t(d_rel);
  float rv = 0.0f;
  if (tid < d_rel) rv = rh[tid] * rsh[tid];
  const float r_sq = crucible::BlockSum<256>(tid < d_rel ? rv * rv : 0.0f, s_red);
  if (tid < d_rel) {
    const float r_mult = fminf(1.0f, rel_l2_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    s_rel[tid] = rv * r_mult;
  }
  __syncthreads();

  float* bt = bias_table + (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(rel_ext);
  for (int dist = tid; dist < rel_ext && dist <= pos; dist += 256) {
    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) acc += s_rel[r] * rel_proj[size_t(r) * size_t(rel_ext) + size_t(dist)];
    bt[dist] = acc;
  }

  const float* qin_t = q_in + size_t(b) * size_t(hidden);
  const float* sw = sink_proj + size_t(h) * size_t(hidden);
  float sink_dot = 0.0f;
  for (int i = tid; i < hidden; i += 256) sink_dot += qin_t[i] * sw[i];
  const float sink_val = crucible::BlockSum<256>(sink_dot, s_red);
  if (tid == 0) sinks[size_t(b) * size_t(q_heads) + size_t(h)] = sink_val;
}

template <bool Mini, class Kv = float>
__global__ void __launch_bounds__(256) InklingAttnGatedSlotsKernel(
    const float* __restrict__ q, SlotPointers<Kv> kv_ks, SlotPointers<Kv> kv_vs,
    const float* __restrict__ bias_table, const float* __restrict__ sinks,
    const float* __restrict__ gate_lin,
    SlotBatchMeta8 meta, const int* __restrict__ pos_dev, int n_slots,
    int q_heads, int kv_heads, int head_dim, int rel_ext, int sliding_window,
    bool is_full, bool bf16_act, float* __restrict__ attn_gated_out) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= q_heads || b >= n_slots) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * head_dim;
  const int pos = pos_dev ? pos_dev[b] : meta.pos[b];
  const int kv_cap = meta.kv_cap[b];
  const KvPages pages = meta.pages[b];
  const Kv* kv_k = kv_ks.ptr[b];
  const Kv* kv_v = kv_vs.ptr[b];
  const int k_start = is_full ? 0 : (pos - sliding_window + 1 > 0 ? pos - sliding_window + 1 : 0);
  const int n_keys = pos - k_start + 1;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMaxHeadDim];

  const float* qh = q + (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  if (tid < head_dim) s_q[tid] = qh[tid];
  __syncthreads();

  const float* bt = bias_table + (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(rel_ext);
  if constexpr (Mini) {
    const float4 query = make_float4(s_q[lane], s_q[lane + 32], s_q[lane + 64], s_q[lane + 96]);
    const size_t stride = 8 * size_t(kv_dim);
    AttentionWave a{};
    for (int pk = k_start + wave; pk <= pos;) {
      const auto run = AttentionSpan(pk, pos, pos + 1, kv_cap, is_full, false, pages.table);
      const auto first = pages.Row(kv_k, kv_v, run.offset, kv_dim);
      const Kv* k = first.k + kvh * 128;
      const Kv* v = first.v + kvh * 128;
      int i = 0;
      for (; i + 4 <= run.keys; i += 4) {
        AttendKeys<4>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      for (; i < run.keys; ++i) {
        AttendKeys<1>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      pk += run.keys * 8;
    }
    if (!lane) {
      s_m[wave] = a.peak;
      s_l[wave] = a.sum;
    }
    s_o[wave][4 * lane] = a.output.x;
    s_o[wave][4 * lane + 1] = a.output.y;
    s_o[wave][4 * lane + 2] = a.output.z;
    s_o[wave][4 * lane + 3] = a.output.w;
  } else {
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = wave; j < n_keys; j += 8) {
      const int pk = k_start + j;
      const size_t k_idx = size_t(is_full ? pk : (pk % kv_cap));
      const auto key = pages.Row(kv_k, kv_v, k_idx, kv_dim);
      const Kv* kh = key.k + kvh * head_dim;
      const Kv* vh = key.v + kvh * head_dim;
      float dot = 0.0f;
      if (lane < head_dim) dot += s_q[lane] * LoadKv(kh + lane);
      if (lane + 32 < head_dim) dot += s_q[lane + 32] * LoadKv(kh + lane + 32);
      if (lane + 64 < head_dim) dot += s_q[lane + 64] * LoadKv(kh + lane + 64);
      if (lane + 96 < head_dim) dot += s_q[lane + 96] * LoadKv(kh + lane + 96);
      float sc = crucible::WaveSum(dot) * inv_sqrt_hd;
      const int dist = pos - pk;
      if (dist >= 0 && dist < rel_ext) sc += bt[dist];
      const float m_new = fmaxf(m_w, sc);
      const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      const float beta = expf(sc - m_new);
      l_w = l_w * alpha + beta;
      m_w = m_new;
      if (lane < head_dim) acc0 = acc0 * alpha + beta * LoadKv(vh + lane);
      if (lane + 32 < head_dim) acc1 = acc1 * alpha + beta * LoadKv(vh + lane + 32);
      if (lane + 64 < head_dim) acc2 = acc2 * alpha + beta * LoadKv(vh + lane + 64);
      if (lane + 96 < head_dim) acc3 = acc3 * alpha + beta * LoadKv(vh + lane + 96);
    }
    if (lane == 0) {
      s_m[wave] = m_w;
      s_l[wave] = l_w;
    }
    if (lane < head_dim) s_o[wave][lane] = acc0;
    if (lane + 32 < head_dim) s_o[wave][lane + 32] = acc1;
    if (lane + 64 < head_dim) s_o[wave][lane + 64] = acc2;
    if (lane + 96 < head_dim) s_o[wave][lane + 96] = acc3;
  }
  __syncthreads();

  if (tid < head_dim) {
    const float sink = sinks[size_t(b) * size_t(q_heads) + size_t(h)];
    float m_global = sink;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }
    float sum_e = expf(sink - m_global);
    float out_v = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float ws = expf(s_m[w] - m_global);
        sum_e += s_l[w] * ws;
        out_v += s_o[w][tid] * ws;
      }
    }
    const size_t oidx = (size_t(b) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid);
    const float gated = (out_v / sum_e) * DevSigmoid(gate_lin[oidx]);
    attn_gated_out[oidx] = DevMaybeBf16(gated, bf16_act);
  }
}

// ---------------------------------------------------------------------------
// Multi-slot causal verification kernels for batched DFlash2 (B = 2..8, kv_rows = 2..8)
// ---------------------------------------------------------------------------
template <class Kv = float>
__global__ void __launch_bounds__(256) InklingKvConvClipVerifySlotsKernel(
    const float* __restrict__ k_lin_base, const float* __restrict__ v_lin_base,
    const float* __restrict__ k_in_base, const float* __restrict__ v_in_base,
    const float* __restrict__ k_sconv_w, const float* __restrict__ k_sconv_dyn,
    const float* __restrict__ v_sconv_w, const float* __restrict__ v_sconv_dyn,
    SlotBatchPtrs8 conv_k_rings, SlotBatchPtrs8 conv_v_rings,
    SlotPointers<Kv> kv_k_dsts, SlotPointers<Kv> kv_v_dsts,
    SlotBatchPtrs8 stage_conv_k, SlotBatchPtrs8 stage_conv_v,
    SlotBatchMeta8 meta, int n_slots, int kv_rows,
    int kv_heads, int head_dim, int hidden, int sconv_k, bool is_full,
    float qk_l2_clip, float eps, bool bf16_act) {
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int b = row / kv_rows;
  const int t = row - b * kv_rows;
  if (h >= kv_heads || b >= n_slots) return;

  const int pos0 = meta.pos[b];
  const int kv_dim = kv_heads * head_dim;
  const int base_row = b * kv_rows;
  const float* k_lin = k_lin_base + size_t(base_row) * size_t(kv_dim);
  const float* v_lin = v_lin_base + size_t(base_row) * size_t(kv_dim);
  const float* k_in = k_in_base + size_t(row) * size_t(hidden);
  const float* v_in = v_in_base + size_t(row) * size_t(hidden);
  const float* conv_k_ring = conv_k_rings.ptr[b];
  const float* conv_v_ring = conv_v_rings.ptr[b];
  Kv* kv_k_dst = kv_k_dsts.ptr[b];
  Kv* kv_v_dst = kv_v_dsts.ptr[b];
  const int tid = threadIdx.x;
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;

  __shared__ float s_dyn_k[kMaxSconvK];
  __shared__ float s_dyn_v[kMaxSconvK];
  __shared__ float s_red[8];

  if (is_full) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    for (int idx = wave; idx < 2 * sconv_k; idx += 8) {
      const bool is_v = idx >= sconv_k;
      const int lag = is_v ? (idx - sconv_k) : idx;
      const float* wp = (is_v ? v_sconv_dyn : k_sconv_dyn) + size_t(h * sconv_k + lag) * size_t(hidden);
      const float* xin = is_v ? v_in : k_in;
      float acc = 0.0f;
      for (int i = lane; i < hidden; i += 32) acc += xin[i] * wp[i];
      acc = crucible::WaveSum(acc);
      if (lane == 0) {
        if (is_v) s_dyn_v[lag] = acc;
        else s_dyn_k[lag] = acc;
      }
    }
    __syncthreads();
  }

  float kval = 0.0f, vval = 0.0f;
  const int c = h * head_dim + tid;
  if (tid < head_dim) {
    const float xk0 = k_lin[size_t(t) * size_t(kv_dim) + size_t(c)];
    const float xv0 = v_lin[size_t(t) * size_t(kv_dim) + size_t(c)];
    if (hist_len > 0) {
      if (stage_conv_k.ptr[b]) stage_conv_k.ptr[b][size_t(t) * size_t(kv_dim) + size_t(c)] = xk0;
      if (stage_conv_v.ptr[b]) stage_conv_v.ptr[b][size_t(t) * size_t(kv_dim) + size_t(c)] = xv0;
    }
    if (is_full) {
      const float inv_norm = rsqrtf(float(2 * sconv_k + 1));
      float acc_k = xk0 * (k_sconv_w[size_t(c)] + s_dyn_k[0]);
      float acc_v = xv0 * (v_sconv_w[size_t(c)] + s_dyn_v[0]);
      for (int lag = 1; lag < sconv_k; ++lag) {
        const float xkl = (t >= lag)
                              ? k_lin[size_t(t - lag) * size_t(kv_dim) + size_t(c)]
                              : conv_k_ring[size_t(hist_len - (lag - t)) * size_t(kv_dim) + size_t(c)];
        const float xvl = (t >= lag)
                              ? v_lin[size_t(t - lag) * size_t(kv_dim) + size_t(c)]
                              : conv_v_ring[size_t(hist_len - (lag - t)) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * (k_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_k[lag]);
        acc_v += xvl * (v_sconv_w[size_t(lag) * size_t(kv_dim) + size_t(c)] + s_dyn_v[lag]);
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    } else {
      const float inv_norm = rsqrtf(float(sconv_k + 1));
      const float* wk = k_sconv_w + size_t(c) * size_t(sconv_k);
      const float* wv = v_sconv_w + size_t(c) * size_t(sconv_k);
      float acc_k = xk0 * wk[sconv_k - 1];
      float acc_v = xv0 * wv[sconv_k - 1];
      for (int lag = 1; lag < sconv_k; ++lag) {
        const float xkl = (t >= lag)
                              ? k_lin[size_t(t - lag) * size_t(kv_dim) + size_t(c)]
                              : conv_k_ring[size_t(hist_len - (lag - t)) * size_t(kv_dim) + size_t(c)];
        const float xvl = (t >= lag)
                              ? v_lin[size_t(t - lag) * size_t(kv_dim) + size_t(c)]
                              : conv_v_ring[size_t(hist_len - (lag - t)) * size_t(kv_dim) + size_t(c)];
        acc_k += xkl * wk[sconv_k - 1 - lag];
        acc_v += xvl * wv[sconv_k - 1 - lag];
      }
      kval = (acc_k + xk0) * inv_norm;
      vval = (acc_v + xv0) * inv_norm;
    }
  }

  const float k_sq = crucible::BlockSum<256>(tid < head_dim ? kval * kval : 0.0f, s_red);
  const float v_sq = crucible::BlockSum<256>(tid < head_dim ? vval * vval : 0.0f, s_red);
  if (tid < head_dim) {
    const float k_mult = fminf(1.0f, qk_l2_clip / (sqrtf(k_sq) + 1e-6f));
    const float v_inv = rsqrtf(v_sq / float(head_dim) + eps);
    const int idx = is_full ? (pos0 + t) : t;
    const auto dst = meta.pages[b].Row(kv_k_dst, kv_v_dst, idx, kv_dim);
    StoreKv(dst.k + c, kval * k_mult, bf16_act);
    StoreKv(dst.v + c, vval * v_inv, bf16_act);
  }
}

__global__ void __launch_bounds__(256) InklingQRelClipVerifySlotsKernel(
    float* __restrict__ q_lin, const float* __restrict__ rel_lin, const float* __restrict__ q_in,
    const float* __restrict__ q_clip_s, const float* __restrict__ rel_clip_s,
    const float* __restrict__ rel_proj, const float* __restrict__ sink_proj,
    SlotBatchMeta8 meta, int n_slots, int kv_rows,
    int q_heads, int head_dim, int d_rel, int rel_ext, int hidden, bool is_full,
    float qk_l2_clip, float rel_l2_clip, float n_floor, float alpha, bool bf16_act,
    float* __restrict__ bias_table, float* __restrict__ sinks, bool compact_rel = false) {
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int b = row / kv_rows;
  const int t = row - b * kv_rows;
  if (h >= q_heads || b >= n_slots) return;
  const int tid = threadIdx.x;
  const int pos = meta.pos[b] + t;
  const float tau = is_full ? (1.0f + alpha * logf(fmaxf(1.0f, float(pos + 1) / n_floor))) : 1.0f;

  __shared__ float s_red[8];
  __shared__ float s_rel[32];

  float* qh = q_lin + (size_t(row) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  const float* qsh = q_clip_s + size_t(h) * size_t(head_dim);
  float qv = 0.0f;
  if (tid < head_dim) qv = qh[tid] * qsh[tid];
  const float q_sq = crucible::BlockSum<256>(tid < head_dim ? qv * qv : 0.0f, s_red);
  if (tid < head_dim) {
    const float q_mult = fminf(1.0f, qk_l2_clip / (sqrtf(q_sq) + 1e-6f)) * tau;
    qh[tid] = DevMaybeBf16(qv * q_mult, bf16_act);
  }

  const float* rh = rel_lin + (size_t(row) * size_t(q_heads) + size_t(h)) * size_t(d_rel);
  const float* rsh = rel_clip_s + size_t(h) * size_t(d_rel);
  float rv = 0.0f;
  if (tid < d_rel) rv = rh[tid] * rsh[tid];
  const float r_sq = crucible::BlockSum<256>(tid < d_rel ? rv * rv : 0.0f, s_red);
  if (tid < d_rel) {
    const float r_mult = fminf(1.0f, rel_l2_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    s_rel[tid] = rv * r_mult;
  }
  __syncthreads();

  const size_t row_head = size_t(row) * q_heads + h;
  if (compact_rel) {
    if (tid < d_rel) bias_table[row_head * d_rel + tid] = s_rel[tid];
  } else {
    float* bt = bias_table + row_head * rel_ext;
    for (int dist = tid; dist < rel_ext && dist <= pos; dist += 256) {
      float acc = 0.0f;
      for (int r = 0; r < d_rel; ++r) acc += s_rel[r] * rel_proj[size_t(r) * size_t(rel_ext) + size_t(dist)];
      bt[dist] = acc;
    }
  }

  const float* qin_t = q_in + size_t(row) * size_t(hidden);
  const float* sw = sink_proj + size_t(h) * size_t(hidden);
  float sink_dot = 0.0f;
  for (int i = tid; i < hidden; i += 256) sink_dot += qin_t[i] * sw[i];
  const float sink_val = crucible::BlockSum<256>(sink_dot, s_red);
  if (tid == 0) sinks[size_t(row) * size_t(q_heads) + size_t(h)] = sink_val;
}

template <bool Mini, class Kv = float>
__global__ void __launch_bounds__(256) InklingAttnGatedVerifySlotsKernel(
    const float* __restrict__ q, SlotPointers<Kv> kv_ks, SlotPointers<Kv> kv_vs,
    SlotPointers<Kv> stage_ks, SlotPointers<Kv> stage_vs,
    const float* __restrict__ bias_table, const float* __restrict__ sinks,
    const float* __restrict__ gate_lin,
    SlotBatchMeta8 meta, int n_slots, int kv_rows,
    int q_heads, int kv_heads, int head_dim, int rel_ext, int sliding_window,
    bool is_full, bool bf16_act, float* __restrict__ attn_gated_out) {
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int b = row / kv_rows;
  const int t = row - b * kv_rows;
  if (h >= q_heads || b >= n_slots) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * head_dim;
  const int pos0 = meta.pos[b];
  const int pos = pos0 + t;
  const int kv_cap = meta.kv_cap[b];
  const KvPages pages = meta.pages[b];
  const Kv* kv_k = kv_ks.ptr[b];
  const Kv* kv_v = kv_vs.ptr[b];
  const Kv* k_chunk = is_full ? nullptr : stage_ks.ptr[b];
  const Kv* v_chunk = is_full ? nullptr : stage_vs.ptr[b];
  const int k_start = is_full ? 0 : (pos - sliding_window + 1 > 0 ? pos - sliding_window + 1 : 0);
  const int n_keys = pos - k_start + 1;
  const float inv_sqrt_hd = rsqrtf(float(head_dim));

  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMaxHeadDim];

  const float* qh = q + (size_t(row) * size_t(q_heads) + size_t(h)) * size_t(head_dim);
  if (tid < head_dim) s_q[tid] = qh[tid];
  __syncthreads();

  const float* bt = bias_table + (size_t(row) * size_t(q_heads) + size_t(h)) * size_t(rel_ext);
  if constexpr (Mini) {
    const float4 query = make_float4(s_q[lane], s_q[lane + 32], s_q[lane + 64], s_q[lane + 96]);
    const size_t stride = 8 * size_t(kv_dim);
    AttentionWave a{};
    for (int pk = k_start + wave; pk <= pos;) {
      const auto run = AttentionSpan(pk, pos0, pos + 1, kv_cap, is_full, k_chunk != nullptr, pages.table);
      const auto first = pages.Row(run.staged ? k_chunk : kv_k, run.staged ? v_chunk : kv_v, run.offset, kv_dim);
      const Kv* k = first.k + kvh * 128;
      const Kv* v = first.v + kvh * 128;
      int i = 0;
      for (; i + 4 <= run.keys; i += 4) {
        AttendKeys<4>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      for (; i < run.keys; ++i) {
        AttendKeys<1>(a, query, k + i * stride, v + i * stride, stride, bt, pos - pk - 8 * i, rel_ext, inv_sqrt_hd);
      }
      pk += run.keys * 8;
    }
    if (!lane) {
      s_m[wave] = a.peak;
      s_l[wave] = a.sum;
    }
    s_o[wave][4 * lane] = a.output.x;
    s_o[wave][4 * lane + 1] = a.output.y;
    s_o[wave][4 * lane + 2] = a.output.z;
    s_o[wave][4 * lane + 3] = a.output.w;
  } else {
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = wave; j < n_keys; j += 8) {
      const int pk = k_start + j;
      const bool from_chunk = (k_chunk != nullptr) && (pk >= pos0);
      const size_t k_idx = from_chunk ? size_t(pk - pos0) : size_t(is_full ? pk : (pk % kv_cap));
      const auto key = pages.Row(from_chunk ? k_chunk : kv_k, from_chunk ? v_chunk : kv_v, k_idx, kv_dim);
      const Kv* kh = key.k + kvh * head_dim;
      const Kv* vh = key.v + kvh * head_dim;
      float dot = 0.0f;
      if (lane < head_dim) dot += s_q[lane] * LoadKv(kh + lane);
      if (lane + 32 < head_dim) dot += s_q[lane + 32] * LoadKv(kh + lane + 32);
      if (lane + 64 < head_dim) dot += s_q[lane + 64] * LoadKv(kh + lane + 64);
      if (lane + 96 < head_dim) dot += s_q[lane + 96] * LoadKv(kh + lane + 96);
      float sc = crucible::WaveSum(dot) * inv_sqrt_hd;
      const int dist = pos - pk;
      if (dist >= 0 && dist < rel_ext) sc += bt[dist];
      const float m_new = fmaxf(m_w, sc);
      const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      const float beta = expf(sc - m_new);
      l_w = l_w * alpha + beta;
      m_w = m_new;
      if (lane < head_dim) acc0 = acc0 * alpha + beta * LoadKv(vh + lane);
      if (lane + 32 < head_dim) acc1 = acc1 * alpha + beta * LoadKv(vh + lane + 32);
      if (lane + 64 < head_dim) acc2 = acc2 * alpha + beta * LoadKv(vh + lane + 64);
      if (lane + 96 < head_dim) acc3 = acc3 * alpha + beta * LoadKv(vh + lane + 96);
    }
    if (lane == 0) {
      s_m[wave] = m_w;
      s_l[wave] = l_w;
    }
    if (lane < head_dim) s_o[wave][lane] = acc0;
    if (lane + 32 < head_dim) s_o[wave][lane + 32] = acc1;
    if (lane + 64 < head_dim) s_o[wave][lane + 64] = acc2;
    if (lane + 96 < head_dim) s_o[wave][lane + 96] = acc3;
  }
  __syncthreads();

  if (tid < head_dim) {
    const float sink = sinks[size_t(row) * size_t(q_heads) + size_t(h)];
    float m_global = sink;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
    }
    float sum_e = expf(sink - m_global);
    float out_v = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float ws = expf(s_m[w] - m_global);
        sum_e += s_l[w] * ws;
        out_v += s_o[w][tid] * ws;
      }
    }
    const size_t oidx = (size_t(row) * size_t(q_heads) + size_t(h)) * size_t(head_dim) + size_t(tid);
    const float gated = (out_v / sum_e) * DevSigmoid(gate_lin[oidx]);
    attn_gated_out[oidx] = DevMaybeBf16(gated, bf16_act);
  }
}

}  // namespace crucible::inkling2
