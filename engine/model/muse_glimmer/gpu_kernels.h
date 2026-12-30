// SPDX-License-Identifier: Apache-2.0
// Wave32 gfx1151 HIP kernels for Meta Muse-Glimmer-1.5-30B target and DFlash2 drafter.
// All hidden-width reductions use 2-pass L1/L2 loops (zero per-thread register arrays) so every kernel
// compiles with 0 VGPR spills and 0 scratch at hidden=6656 on gfx1151.
#pragma once

#include "../../gfx1151/common.h"
#include "../../gfx1151/prefill_wmma.h"
#include "../../layers/keyed_noise.h"
#include "../../layers/numerics.h"
#include "../../runtime/dflash_tree.h"
#include "dflash_geometry.h"
#include "geometry.h"
#include "gpu_state.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace crucible::muse_glimmer {

// ---- Shared device helpers --------------------------------------------------------------------

__device__ __forceinline__ float MuseBlockSum256(float v, float* smem8) {
  v = crucible::WaveSum(v);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) smem8[wave] = v;
  __syncthreads();
  const float t = (lane < int(blockDim.x >> 5)) ? smem8[lane] : 0.0f;
  return crucible::WaveSum(t);
}

__device__ __forceinline__ float MuseWaveMax32(float v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

__device__ __forceinline__ float MuseSigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float MuseMaybeBf16(float x, bool bf16_act) {
  return bf16_act ? DFlashRoundBf16(x) : x;
}

template <class Kv>
__device__ __forceinline__ Kv EncodeKv(float x) {
  if constexpr (std::is_same_v<Kv, uint16_t>) return DFlashF32ToBf16(x);
  else return x;
}

template <class Kv>
__device__ __forceinline__ float DecodeKv(Kv x) {
  if constexpr (std::is_same_v<Kv, uint16_t>) return DFlashBf16ToF32(x);
  else return x;
}

template <class Kv>
__device__ __forceinline__ float4 LoadKv4(const Kv* p) {
  if constexpr (std::is_same_v<Kv, uint16_t>) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
  } else {
    return *reinterpret_cast<const float4*>(p);
  }
}

template <class Kv>
struct SlotKvViews8 {
  MuseKvView<Kv> slot[kMaxSlotBatch] = {};
};

// ---- Target Kernels: Embedding, Norms, PostNorm+Add+Tap+NextNorm ------------------------------

// Target embedding (apply_embed_norm=true: weightless RMSNorm) or DFlash2 raw embedding (false).
// Grid: (rows), Block: 256. 2-pass L1-hot loop (0 VGPR spills).
__global__ void __launch_bounds__(256) MuseEmbedKernel(
    const int* __restrict__ tokens, const uint16_t* __restrict__ embed_tokens,
    int hidden, float rms_norm_eps, bool apply_embed_norm, bool bf16_act, float* __restrict__ out) {
  __shared__ float smem[8];
  const int r = int(blockIdx.x);
  const int tok = tokens[r];
  const uint16_t* src = embed_tokens + size_t(tok) * size_t(hidden);
  float* dst = out + size_t(r) * size_t(hidden);
  if (!apply_embed_norm) {
    for (int c = int(threadIdx.x); c < hidden; c += 256) dst[c] = DFlashBf16ToF32(src[c]);
    return;
  }
  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float v = DFlashBf16ToF32(src[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(MuseBlockSum256(ss, smem) / float(hidden) + rms_norm_eps);
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    dst[c] = MuseMaybeBf16(DFlashBf16ToF32(src[c]) * inv, bf16_act);
  }
}

// Centered (1 + w) or plain (* w) RMSNorm. Grid: (rows), Block: 256. 2-pass L1-hot loop.
__global__ void __launch_bounds__(256) MuseRmsNormKernel(
    const float* __restrict__ x, const float* __restrict__ w,
    int hidden, float eps, bool centered, bool bf16_act, float* __restrict__ y) {
  __shared__ float smem[8];
  const int r = int(blockIdx.x);
  const float* xr = x + size_t(r) * size_t(hidden);
  float* yr = y + size_t(r) * size_t(hidden);
  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float v = xr[c];
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(MuseBlockSum256(ss, smem) / float(hidden) + eps);
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float scale = centered ? (1.0f + w[c]) : w[c];
    yr[c] = MuseMaybeBf16(xr[c] * inv * scale, bf16_act);
  }
}

// Fused post-sublayer centered RMSNorm + residual add + optional DFlash2 tap store + optional next RMSNorm.
// Grid: (rows), Block: 256. Zero register arrays -> 0 VGPR spills at hidden=6656.
// Fast path uses coalesced float4 loads/stores when !exact && (hidden & 3) == 0; exact mode preserves scalar order.
__global__ void __launch_bounds__(256) MusePostNormAddAndNextKernel(
    const float* __restrict__ sub_out, const float* __restrict__ post_w,
    float* __restrict__ residual, int hidden, float post_eps, bool bf16_act,
    float* __restrict__ tap_out, int tap_slot, int tap_feat_width,
    const float* __restrict__ next_w, float next_eps, bool next_centered, float* __restrict__ next_h,
    bool exact = false) {
  __shared__ float smem[8];
  const int r = int(blockIdx.x);
  const float* sr = sub_out + size_t(r) * size_t(hidden);
  float* rr = residual + size_t(r) * size_t(hidden);
  float* tr = tap_out ? (tap_out + size_t(r) * size_t(tap_feat_width) + size_t(tap_slot) * size_t(hidden)) : nullptr;

  if (!exact && (hidden & 3) == 0) {
    const int n4 = hidden >> 2;
    const float4* sr4 = reinterpret_cast<const float4*>(sr);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    float4* rr4 = reinterpret_cast<float4*>(rr);
    float4* tr4 = reinterpret_cast<float4*>(tr);
    if (n4 <= 7 * 256) {
      // Single-pass register-cached path for hidden <= 7168 (Muse-Glimmer hidden=6656 -> 7 float4/thread, 0 spills):
      // reads sub_out and residual ONCE from global memory instead of twice!
      float4 buf[7];
      float ss1 = 0.0f;
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        const int c = k * 256 + int(threadIdx.x);
        if (c < n4) {
          const float4 v = sr4[c];
          buf[k] = v;
          ss1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss1))));
        }
      }
      const float inv1 = rsqrtf(MuseBlockSum256(ss1, smem) / float(hidden) + post_eps);
      float ss2 = 0.0f;
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        const int c = k * 256 + int(threadIdx.x);
        if (c < n4) {
          const float4 sv = buf[k], pw = pw4[c], rv = rr4[c];
          const float4 rn = make_float4(
              MuseMaybeBf16(rv.x + MuseMaybeBf16(sv.x * inv1 * (1.0f + pw.x), bf16_act), bf16_act),
              MuseMaybeBf16(rv.y + MuseMaybeBf16(sv.y * inv1 * (1.0f + pw.y), bf16_act), bf16_act),
              MuseMaybeBf16(rv.z + MuseMaybeBf16(sv.z * inv1 * (1.0f + pw.z), bf16_act), bf16_act),
              MuseMaybeBf16(rv.w + MuseMaybeBf16(sv.w * inv1 * (1.0f + pw.w), bf16_act), bf16_act));
          rr4[c] = rn;
          if (tr4) tr4[c] = rn;
          buf[k] = rn;
          if (next_h) ss2 = fmaf(rn.x, rn.x, fmaf(rn.y, rn.y, fmaf(rn.z, rn.z, fmaf(rn.w, rn.w, ss2))));
        }
      }
      if (!next_h) return;
      const float inv2 = rsqrtf(MuseBlockSum256(ss2, smem) / float(hidden) + next_eps);
      const float4* nw4 = reinterpret_cast<const float4*>(next_w);
      float4* hr4 = reinterpret_cast<float4*>(next_h + size_t(r) * size_t(hidden));
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        const int c = k * 256 + int(threadIdx.x);
        if (c < n4) {
          const float4 rn = buf[k], nw = nw4[c];
          const float s0 = next_centered ? (1.0f + nw.x) : nw.x;
          const float s1 = next_centered ? (1.0f + nw.y) : nw.y;
          const float s2 = next_centered ? (1.0f + nw.z) : nw.z;
          const float s3 = next_centered ? (1.0f + nw.w) : nw.w;
          hr4[c] = make_float4(
              MuseMaybeBf16(rn.x * inv2 * s0, bf16_act),
              MuseMaybeBf16(rn.y * inv2 * s1, bf16_act),
              MuseMaybeBf16(rn.z * inv2 * s2, bf16_act),
              MuseMaybeBf16(rn.w * inv2 * s3, bf16_act));
        }
      }
      return;
    }
    float ss1 = 0.0f;
    for (int c = int(threadIdx.x); c < n4; c += 256) {
      const float4 v = sr4[c];
      ss1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss1))));
    }
    const float inv1 = rsqrtf(MuseBlockSum256(ss1, smem) / float(hidden) + post_eps);
    float ss2 = 0.0f;
    for (int c = int(threadIdx.x); c < n4; c += 256) {
      const float4 sv = sr4[c], pw = pw4[c], rv = rr4[c];
      const float4 rn = make_float4(
          MuseMaybeBf16(rv.x + MuseMaybeBf16(sv.x * inv1 * (1.0f + pw.x), bf16_act), bf16_act),
          MuseMaybeBf16(rv.y + MuseMaybeBf16(sv.y * inv1 * (1.0f + pw.y), bf16_act), bf16_act),
          MuseMaybeBf16(rv.z + MuseMaybeBf16(sv.z * inv1 * (1.0f + pw.z), bf16_act), bf16_act),
          MuseMaybeBf16(rv.w + MuseMaybeBf16(sv.w * inv1 * (1.0f + pw.w), bf16_act), bf16_act));
      rr4[c] = rn;
      if (tr4) tr4[c] = rn;
      if (next_h) ss2 = fmaf(rn.x, rn.x, fmaf(rn.y, rn.y, fmaf(rn.z, rn.z, fmaf(rn.w, rn.w, ss2))));
    }
    if (!next_h) return;
    const float inv2 = rsqrtf(MuseBlockSum256(ss2, smem) / float(hidden) + next_eps);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* hr4 = reinterpret_cast<float4*>(next_h + size_t(r) * size_t(hidden));
    for (int c = int(threadIdx.x); c < n4; c += 256) {
      const float4 rn = rr4[c], nw = nw4[c];
      const float s0 = next_centered ? (1.0f + nw.x) : nw.x;
      const float s1 = next_centered ? (1.0f + nw.y) : nw.y;
      const float s2 = next_centered ? (1.0f + nw.z) : nw.z;
      const float s3 = next_centered ? (1.0f + nw.w) : nw.w;
      hr4[c] = make_float4(
          MuseMaybeBf16(rn.x * inv2 * s0, bf16_act),
          MuseMaybeBf16(rn.y * inv2 * s1, bf16_act),
          MuseMaybeBf16(rn.z * inv2 * s2, bf16_act),
          MuseMaybeBf16(rn.w * inv2 * s3, bf16_act));
    }
    return;
  }

  float ss1 = 0.0f;
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float v = sr[c];
    ss1 = fmaf(v, v, ss1);
  }
  const float inv1 = rsqrtf(MuseBlockSum256(ss1, smem) / float(hidden) + post_eps);

  float ss2 = 0.0f;
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float pn = MuseMaybeBf16(sr[c] * inv1 * (1.0f + post_w[c]), bf16_act);
    const float res_new = MuseMaybeBf16(rr[c] + pn, bf16_act);
    rr[c] = res_new;
    if (tr) tr[c] = res_new;
    if (next_h) ss2 = fmaf(res_new, res_new, ss2);
  }
  if (!next_h) return;

  const float inv2 = rsqrtf(MuseBlockSum256(ss2, smem) / float(hidden) + next_eps);
  float* hr = next_h + size_t(r) * size_t(hidden);
  for (int c = int(threadIdx.x); c < hidden; c += 256) {
    const float scale = next_centered ? (1.0f + next_w[c]) : next_w[c];
    hr[c] = MuseMaybeBf16(rr[c] * inv2 * scale, bf16_act);
  }
}

// ---- Target QK Weightless RMSNorm + Optional NeoX RoPE + KV Store -----------------------------

__device__ __forceinline__ void MuseWeightlessHeadNormRopeDev(
    float& a, float& b, bool live, int i, int half, int head_dim, float eps,
    bool use_rope, float theta, int pos, bool bf16_act, float* smem2) {
  float ss = live ? (a * a + b * b) : 0.0f;
  ss = crucible::WaveSum(ss);
  if ((threadIdx.x & 31) == 0) smem2[threadIdx.x >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem2[0] + smem2[1]) / float(head_dim) + eps);
  if (!live) return;
  float na = MuseMaybeBf16(a * inv, bf16_act);
  float nb = MuseMaybeBf16(b * inv, bf16_act);
  if (use_rope) {
    const float inv_freq = 1.0f / powf(theta, float(2 * i) / float(head_dim));
    const float ang = float(pos) * inv_freq;
    const float cs = cosf(ang), sn = sinf(ang);
    a = MuseMaybeBf16(na * cs - nb * sn, bf16_act);
    b = MuseMaybeBf16(nb * cs + na * sn, bf16_act);
  } else {
    a = na;
    b = nb;
  }
}

// Single-slot Q/K norm + RoPE + KV write (sequential, staged linear verify, or rooted tree verify).
// Grid: (q_heads + kv_heads, rows), Block: 64 (head_dim == 128).
// The tree row, not its depth, selects the physical destination before compaction.
// When write_to_kv == false (SWA prefill chunk rows > 1): keeps normalized K and rounded V in k/v workspaces
//   (rounded to Kv precision if Kv is uint16_t so prefill == serial bit-for-bit!).
template <class Kv>
__global__ void __launch_bounds__(64) MuseQkNormRopeKernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    MuseKvView<Kv> cache, MuseKvView<Kv> stage,
    int q_heads, int kv_heads, int head_dim, float eps, bool use_rope, float theta,
    int pos0, int swa_cap, bool is_full, bool write_to_kv, bool bf16_act,
    const dflash::TreePaths* __restrict__ tree = nullptr,
    const int* __restrict__ pos_dev = nullptr) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x);
  const int r = int(blockIdx.y);
  const int i = int(threadIdx.x);
  const int half = head_dim >> 1;
  const bool live = i < half;
  const int p0 = pos_dev ? *pos_dev : pos0;
  const int pos = p0 + (tree ? int(tree->depth[r]) : r);
  const bool is_k = bh >= q_heads;
  if (!is_k) {
    float* qp = q + (size_t(r) * q_heads + bh) * head_dim;
    float a = live ? qp[i] : 0.0f, b = live ? qp[i + half] : 0.0f;
    MuseWeightlessHeadNormRopeDev(a, b, live, i, half, head_dim, eps, use_rope, theta, pos, bf16_act, smem);
    if (live) {
      qp[i] = a;
      qp[i + half] = b;
    }
    return;
  }
  const int h = bh - q_heads;
  const int kv_dim = kv_heads * head_dim;
  float* kp = k + size_t(r) * kv_dim + size_t(h) * head_dim;
  float* vp = v + size_t(r) * kv_dim + size_t(h) * head_dim;
  float a = live ? kp[i] : 0.0f, b = live ? kp[i + half] : 0.0f;
  MuseWeightlessHeadNormRopeDev(a, b, live, i, half, head_dim, eps, use_rope, theta, pos, bf16_act, smem);
  if (!live) return;
  const float va = MuseMaybeBf16(vp[i], bf16_act);
  const float vb = MuseMaybeBf16(vp[i + half], bf16_act);
  const Kv ka_q = EncodeKv<Kv>(a), kb_q = EncodeKv<Kv>(b);
  const Kv va_q = EncodeKv<Kv>(va), vb_q = EncodeKv<Kv>(vb);
  if (!write_to_kv) {
    kp[i] = DecodeKv(ka_q);
    kp[i + half] = DecodeKv(kb_q);
    vp[i] = DecodeKv(va_q);
    vp[i + half] = DecodeKv(vb_q);
    return;
  }
  const auto row = cache.Current(p0, r, swa_cap, kv_dim, is_full, stage);
  Kv* dk = row.k + size_t(h) * head_dim;
  Kv* dv = row.v + size_t(h) * head_dim;
  dk[i] = ka_q;
  dk[i + half] = kb_q;
  dv[i] = va_q;
  dv[i + half] = vb_q;
}

// Multi-slot Q/K norm + RoPE + KV write for batched AR (rows_per_slot == 1), batched linear verify
// (rows_per_slot <= 16), or batched tree verify (rows_per_slot <= 32, trees != nullptr).
// Grid: (q_heads + kv_heads, B * rows_per_slot), Block: 64.
template <class Kv>
__global__ void __launch_bounds__(64) MuseQkNormRopeSlotsKernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    SlotKvViews8<Kv> caches, SlotKvViews8<Kv> stages,
    SlotMeta8 meta, int rows_per_slot, int q_heads, int kv_heads, int head_dim,
    float eps, bool use_rope, float theta, bool is_full, bool bf16_act,
    const dflash::TreePaths* __restrict__ trees = nullptr,
    const SlotMeta8* __restrict__ meta_dev = nullptr) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x);
  const int r_glob = int(blockIdx.y);
  const int b = r_glob / rows_per_slot;
  const int r = r_glob - b * rows_per_slot;
  const int i = int(threadIdx.x);
  const int half = head_dim >> 1;
  const bool live = i < half;
  const int pos0 = meta_dev ? meta_dev->pos[b] : meta.pos[b];
  const int swa_cap = meta_dev ? meta_dev->swa_cap[b] : meta.swa_cap[b];
  const int pos = pos0 + (trees ? int(trees[b].depth[r]) : r);
  const bool is_k = bh >= q_heads;
  if (!is_k) {
    float* qp = q + (size_t(r_glob) * q_heads + bh) * head_dim;
    float a = live ? qp[i] : 0.0f, bval = live ? qp[i + half] : 0.0f;
    MuseWeightlessHeadNormRopeDev(a, bval, live, i, half, head_dim, eps, use_rope, theta, pos, bf16_act, smem);
    if (live) {
      qp[i] = a;
      qp[i + half] = bval;
    }
    return;
  }
  const int h = bh - q_heads;
  const int kv_dim = kv_heads * head_dim;
  float* kp = k + size_t(r_glob) * kv_dim + size_t(h) * head_dim;
  float* vp = v + size_t(r_glob) * kv_dim + size_t(h) * head_dim;
  float a = live ? kp[i] : 0.0f, bval = live ? kp[i + half] : 0.0f;
  MuseWeightlessHeadNormRopeDev(a, bval, live, i, half, head_dim, eps, use_rope, theta, pos, bf16_act, smem);
  if (!live) return;
  const float va = MuseMaybeBf16(vp[i], bf16_act);
  const float vb = MuseMaybeBf16(vp[i + half], bf16_act);
  const auto row = caches.slot[b].Current(pos0, r, swa_cap, kv_dim, is_full, stages.slot[b]);
  Kv* dk = row.k + size_t(h) * head_dim;
  Kv* dv = row.v + size_t(h) * head_dim;
  dk[i] = EncodeKv<Kv>(a);
  dk[i + half] = EncodeKv<Kv>(bval);
  dv[i] = EncodeKv<Kv>(va);
  dv[i + half] = EncodeKv<Kv>(vb);
}

// Copies the last min(n_tokens, swa_cap) rows of FP32 k/v workspace into the wrapping SWA ring after prefill.
// Grid: (ceil(kv_dim / 256), min(n_tokens, swa_cap)), Block: 256.
template <class Kv>
__global__ void __launch_bounds__(256) MuseCommitSwaChunkKernel(
    const float* __restrict__ k_ws, const float* __restrict__ v_ws,
    Kv* __restrict__ swa_k, Kv* __restrict__ swa_v,
    int n_tokens, int pos0, int swa_cap, int kv_dim) {
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= kv_dim) return;
  const int r_start = (n_tokens > swa_cap) ? (n_tokens - swa_cap) : 0;
  const int r = r_start + int(blockIdx.y);
  if (r >= n_tokens) return;
  const int slot = (pos0 + r) % swa_cap;
  swa_k[size_t(slot) * kv_dim + c] = EncodeKv<Kv>(k_ws[size_t(r) * kv_dim + c]);
  swa_v[size_t(slot) * kv_dim + c] = EncodeKv<Kv>(v_ws[size_t(r) * kv_dim + c]);
}

// ---- Target Attention Kernels -----------------------------------------------------------------

// Exact Wave32 FP32 online-softmax GQA with fused output gate sigmoid(gate_proj).
// Supports:
//   - Sequential decode / prefill / linear verify (tree == nullptr)
//   - Rooted tree verify (tree != nullptr)
//   - SWA ring + in-batch chunk/staging OR Global full attention
// Produces bit-identical FP32 outputs for serial R=1, linear verify R<=16, and tree verify R<=32!
// Grid: (q_heads, rows), Block: 32 (1 wave per head per row; head_dim = 128 -> 4 floats/lane).
template <class Kv>
__global__ void __launch_bounds__(32) MuseAttnExactKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache, MuseKvView<Kv> stage,
    const float* __restrict__ ws_k, const float* __restrict__ ws_v,
    int q_heads, int kv_heads, int head_dim, float attn_scale,
    int pos0, int swa_cap, int sliding_window, bool is_full, bool bf16_act,
    float* __restrict__ out, const dflash::TreePaths* __restrict__ tree = nullptr,
    const int* __restrict__ pos_dev = nullptr) {
  const int h = int(blockIdx.x);
  const int r = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * head_dim;
  const int per = head_dim >> 5;  // 4 for head_dim == 128
  const int p0_val = pos_dev ? *pos_dev : pos0;
  const int depth_r = tree ? int(tree->depth[r]) : r;
  const int row_pos = p0_val + depth_r;
  const int k_min = is_full ? 0 : max(0, row_pos - sliding_window + 1);
  const size_t q_base = (size_t(r) * q_heads + h) * head_dim + size_t(lane) * per;

  float qv[4] = {}, acc[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) qv[j] = q[q_base + j];
  }

  float m = -INFINITY, l = 0.0f;
  auto attend = [&](float dot_part, const float vv[4]) {
    const float sc = crucible::WaveSum(dot_part) * attn_scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float beta = expf(sc - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  // Prefix keys [k_min .. p0_val).
  const int prefix_end = min(p0_val, row_pos + 1);
  for (int p = k_min; p < prefix_end; ++p) {
    const size_t slot = is_full ? size_t(p) : size_t(p % swa_cap);
    const auto row = cache.At(slot, kv_dim);
    const size_t off = size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], DecodeKv(row.k[off + j]), d);
        vv[j] = DecodeKv(row.v[off + j]);
      }
    }
    attend(d, vv);
  }

  // Current-batch keys in exact logical rank order 0 .. depth_r.
  for (int rank = 0; rank <= depth_r; ++rank) {
    const int pk = p0_val + rank;
    if (pk < k_min) continue;
    const int k_row = tree ? int(tree->key[r][rank]) : rank;
    float d = 0.0f, vv[4] = {};
    const size_t off = size_t(kvh) * head_dim + size_t(lane) * per;
    if (ws_k && !is_full && !stage.k) {
      const size_t base = size_t(k_row) * kv_dim + off;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) {
          d = fmaf(qv[j], ws_k[base + j], d);
          vv[j] = ws_v[base + j];
        }
      }
    } else {
      const auto row = cache.Current(p0_val, k_row, swa_cap, kv_dim, is_full, stage);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) {
          d = fmaf(qv[j], DecodeKv(row.k[off + j]), d);
          vv[j] = DecodeKv(row.v[off + j]);
        }
      }
    }
    attend(d, vv);
  }

  const float inv_l = 1.0f / l;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) {
      const float val = MuseMaybeBf16(acc[j] * inv_l, bf16_act);
      const float gval = MuseSigmoid(gate[q_base + j]);
      out[q_base + j] = MuseMaybeBf16(val * gval, bf16_act);
    }
  }
}

// Fast vectorized R=1 decode attention (!NumericsExact, head_dim == 128, short context < 1024).
// Uses LoadKv4 (single 64-bit BF16 load per lane) and hardware __expf while leaving MuseAttnExactKernel untouched.
// Grid: (q_heads), Block: 32.
template <class Kv>
__global__ void __launch_bounds__(32) MuseAttnDecode1Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache,
    int q_heads, int kv_heads, float attn_scale,
    int pos0, int swa_cap, int sliding_window, bool is_full, bool bf16_act,
    float* __restrict__ out, const int* __restrict__ pos_dev = nullptr) {
  constexpr int HD = 128;
  const int h = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int p0 = pos_dev ? *pos_dev : pos0;
  const int k_min = is_full ? 0 : max(0, p0 - sliding_window + 1);
  const size_t q_base = size_t(h) * HD + size_t(lane) * 4u;
  const float4 qv = *reinterpret_cast<const float4*>(q + q_base);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int p = k_min; p <= p0; ++p) {
    const size_t slot = is_full ? size_t(p) : size_t(p % swa_cap);
    const auto row = cache.At(slot, kv_dim);
    const size_t off = size_t(kvh) * HD + size_t(lane) * 4u;
    const float4 kv = LoadKv4(row.k + off);
    const float4 vv = LoadKv4(row.v + off);
    const float d = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
    const float sc = crucible::WaveSum(d) * attn_scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(sc - m_new);
    l = fmaf(l, alpha, beta);
    acc0 = fmaf(acc0, alpha, beta * vv.x);
    acc1 = fmaf(acc1, alpha, beta * vv.y);
    acc2 = fmaf(acc2, alpha, beta * vv.z);
    acc3 = fmaf(acc3, alpha, beta * vv.w);
    m = m_new;
  }
  const float inv_l = 1.0f / l;
  const float4 gv = *reinterpret_cast<const float4*>(gate + q_base);
  const float4 res = make_float4(
      MuseMaybeBf16(MuseMaybeBf16(acc0 * inv_l, bf16_act) * MuseSigmoid(gv.x), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc1 * inv_l, bf16_act) * MuseSigmoid(gv.y), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc2 * inv_l, bf16_act) * MuseSigmoid(gv.z), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc3 * inv_l, bf16_act) * MuseSigmoid(gv.w), bf16_act));
  *reinterpret_cast<float4*>(out + q_base) = res;
}

// Split-KV fast attention for long-context B=1 decode (!NumericsExact).
// Grid: (q_heads, splits), Block: 32.
template <class Kv>
__global__ void __launch_bounds__(32) MuseAttnSplitKvKernel(
    const float* __restrict__ q, MuseKvView<Kv> cache,
    int q_heads, int kv_heads, int head_dim, float attn_scale,
    int k_min, int k_end, int swa_cap, bool is_full, int splits,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ pos_dev = nullptr, int sliding_window = 0) {
  const int h = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * head_dim;
  const int per = head_dim >> 5;
  int eff_min = k_min;
  int eff_end = k_end;
  if (pos_dev) {
    const int p0_val = *pos_dev;
    eff_min = is_full ? 0 : max(0, p0_val - sliding_window + 1);
    eff_end = p0_val + 1;
  }
  const int total_k = eff_end - eff_min;
  const int p0 = eff_min + (total_k * s) / splits;
  const int p1 = eff_min + (total_k * (s + 1)) / splits;

  const size_t q_base = size_t(h) * head_dim + size_t(lane) * per;
  float qv[4] = {}, acc[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) qv[j] = q[q_base + j];
  }
  float m = -INFINITY, l = 0.0f;
  for (int p = p0; p < p1; ++p) {
    const size_t slot = is_full ? size_t(p) : size_t(p % swa_cap);
    const auto row = cache.At(slot, kv_dim);
    const size_t off = size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], DecodeKv(row.k[off + j]), d);
        vv[j] = DecodeKv(row.v[off + j]);
      }
    }
    const float sc = crucible::WaveSum(d) * attn_scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(sc - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  }
  const size_t po = (size_t(h) * splits + s) * head_dim + size_t(lane) * per;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) part_out[po + j] = acc[j];
  }
  if (lane == 0) {
    part_m[size_t(h) * splits + s] = m;
    part_l[size_t(h) * splits + s] = l;
  }
}

// Grid: (q_heads), Block: 32.
__global__ void __launch_bounds__(32) MuseAttnSplitKvReduceKernel(
    const float* __restrict__ part_out, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ gate, int head_dim, int splits, bool bf16_act, float* __restrict__ out) {
  const int h = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const int per = head_dim >> 5;
  float m_all = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    if (part_l[size_t(h) * splits + s] > 0.0f) m_all = fmaxf(m_all, part_m[size_t(h) * splits + s]);
  }
  float l_all = 0.0f, acc[4] = {};
  for (int s = 0; s < splits; ++s) {
    const float ls = part_l[size_t(h) * splits + s];
    if (!(ls > 0.0f)) continue;
    const float scale = expf(part_m[size_t(h) * splits + s] - m_all);
    l_all = fmaf(ls, scale, l_all);
    const size_t po = (size_t(h) * splits + s) * head_dim + size_t(lane) * per;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) acc[j] = fmaf(part_out[po + j], scale, acc[j]);
    }
  }
  const float inv_l = 1.0f / l_all;
  const size_t o_base = size_t(h) * head_dim + size_t(lane) * per;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) {
      const float val = MuseMaybeBf16(acc[j] * inv_l, bf16_act);
      out[o_base + j] = MuseMaybeBf16(val * MuseSigmoid(gate[o_base + j]), bf16_act);
    }
  }
}

// Multi-slot exact AR attention (rows_per_slot == 1) and multi-slot exact verify/tree attention.
// Grid: (q_heads, B * rows_per_slot), Block: 32.
template <class Kv>
__global__ void __launch_bounds__(32) MuseAttnSlotsExactKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    SlotKvViews8<Kv> caches, SlotKvViews8<Kv> stages,
    SlotMeta8 meta, int rows_per_slot, int q_heads, int kv_heads, int head_dim,
    float attn_scale, int sliding_window, bool is_full, bool bf16_act,
    float* __restrict__ out, const dflash::TreePaths* __restrict__ trees = nullptr,
    const SlotMeta8* __restrict__ meta_dev = nullptr) {
  const int h = int(blockIdx.x);
  const int r_glob = int(blockIdx.y);
  const int b = r_glob / rows_per_slot;
  const int r = r_glob - b * rows_per_slot;
  const int lane = int(threadIdx.x);
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * head_dim;
  const int per = head_dim >> 5;
  const int pos0 = meta_dev ? meta_dev->pos[b] : meta.pos[b];
  const int swa_cap = meta_dev ? meta_dev->swa_cap[b] : meta.swa_cap[b];
  const dflash::TreePaths* tree = trees ? &trees[b] : nullptr;
  const int depth_r = tree ? int(tree->depth[r]) : r;
  const int row_pos = pos0 + depth_r;
  const int k_min = is_full ? 0 : max(0, row_pos - sliding_window + 1);
  const size_t q_base = (size_t(r_glob) * q_heads + h) * head_dim + size_t(lane) * per;
  const auto cache = caches.slot[b];

  float qv[4] = {}, acc[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) qv[j] = q[q_base + j];
  }
  float m = -INFINITY, l = 0.0f;
  auto attend = [&](float dot_part, const float vv[4]) {
    const float sc = crucible::WaveSum(dot_part) * attn_scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float beta = expf(sc - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  const int prefix_end = min(pos0, row_pos + 1);
  for (int p = k_min; p < prefix_end; ++p) {
    const size_t slot = is_full ? size_t(p) : size_t(p % swa_cap);
    const auto row = cache.At(slot, kv_dim);
    const size_t off = size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], DecodeKv(row.k[off + j]), d);
        vv[j] = DecodeKv(row.v[off + j]);
      }
    }
    attend(d, vv);
  }
  for (int rank = 0; rank <= depth_r; ++rank) {
    const int pk = pos0 + rank;
    if (pk < k_min) continue;
    const int k_row = tree ? int(tree->key[r][rank]) : rank;
    const auto row = cache.Current(pos0, k_row, swa_cap, kv_dim, is_full, stages.slot[b]);
    const size_t off = size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], DecodeKv(row.k[off + j]), d);
        vv[j] = DecodeKv(row.v[off + j]);
      }
    }
    attend(d, vv);
  }
  const float inv_l = 1.0f / l;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) {
      const float val = MuseMaybeBf16(acc[j] * inv_l, bf16_act);
      out[q_base + j] = MuseMaybeBf16(val * MuseSigmoid(gate[q_base + j]), bf16_act);
    }
  }
}

template <class Kv>
__device__ __forceinline__ void CopyKv4(Kv* dst, const Kv* src) {
  if constexpr (std::is_same_v<Kv, uint16_t>) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
  } else {
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
  }
}

// GQA-16 grouped split-KV decode attention: 16 Wave32 warps share one KV head and stage
// TileK KV rows cooperatively in LDS (16 KiB -> 2 WGs/CU), cutting global KV reads 16x.
// Preserves exact per-head ascending FMA, WaveSum, __expf, and split boundaries (0-ULP vs MuseAttnSplitKvKernel).
// Grid: (q_heads / 16, splits), Block: 512 (16 waves).
template <class Kv>
__global__ void __launch_bounds__(512) MuseAttnSplitKvGqa16Kernel(
    const float* __restrict__ q, MuseKvView<Kv> cache,
    int q_heads, int kv_heads, float attn_scale,
    int k_min, int k_end, int swa_cap, bool is_full, int splits,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ pos_dev = nullptr, int sliding_window = 0) {
  constexpr int HD = 128;
  constexpr int TileK = std::is_same_v<Kv, uint16_t> ? 32 : 16;
  const int group = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int wave = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int h = group * 16 + wave;
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;

  int eff_min = k_min;
  int eff_end = k_end;
  if (pos_dev) {
    const int p0_val = *pos_dev;
    eff_min = is_full ? 0 : max(0, p0_val - sliding_window + 1);
    eff_end = p0_val + 1;
  }
  const int total_k = eff_end - eff_min;
  const int p0 = eff_min + (total_k * s) / splits;
  const int p1 = eff_min + (total_k * (s + 1)) / splits;

  const size_t q_base = size_t(h) * HD + size_t(lane) * 4u;
  const float4 qv = *reinterpret_cast<const float4*>(q + q_base);

  alignas(16) __shared__ Kv s_k[TileK][HD];
  alignas(16) __shared__ Kv s_v[TileK][HD];

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  const size_t kv_off = size_t(kvh) * HD + size_t(lane) * 4u;

  for (int base = p0; base < p1; base += TileK) {
    const int n_tile = min(TileK, p1 - base);
#pragma unroll
    for (int t = wave; t < TileK; t += 16) {
      if (t < n_tile) {
        const int pk = base + t;
        const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
        const auto row = cache.At(slot, kv_dim);
        CopyKv4(&s_k[t][lane * 4], row.k + kv_off);
        CopyKv4(&s_v[t][lane * 4], row.v + kv_off);
      }
    }
    __syncthreads();
    for (int t = 0; t < n_tile; ++t) {
      const float4 kv = LoadKv4(&s_k[t][lane * 4]);
      const float4 vv = LoadKv4(&s_v[t][lane * 4]);
      float d = 0.0f;
      d = fmaf(qv.x, kv.x, d);
      d = fmaf(qv.y, kv.y, d);
      d = fmaf(qv.z, kv.z, d);
      d = fmaf(qv.w, kv.w, d);
      const float sc = crucible::WaveSum(d) * attn_scale;
      const float m_new = fmaxf(m, sc);
      const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
      const float beta = __expf(sc - m_new);
      l = fmaf(l, alpha, beta);
      acc0 = fmaf(acc0, alpha, beta * vv.x);
      acc1 = fmaf(acc1, alpha, beta * vv.y);
      acc2 = fmaf(acc2, alpha, beta * vv.z);
      acc3 = fmaf(acc3, alpha, beta * vv.w);
      m = m_new;
    }
    __syncthreads();
  }

  const size_t po = (size_t(h) * splits + s) * HD + size_t(lane) * 4u;
  *reinterpret_cast<float4*>(part_out + po) = make_float4(acc0, acc1, acc2, acc3);
  if (lane == 0) {
    part_m[size_t(h) * splits + s] = m;
    part_l[size_t(h) * splits + s] = l;
  }
}

// GQA-16 grouped single-slot R=1 decode attention (head_dim == 128).
// ExactExp=true matches MuseAttnExactKernel (ascending FMA + expf, 0-ULP under CRUCIBLE_EXACT=1).
// ExactExp=false matches MuseAttnDecode1Kernel (descending FMA + __expf, 0-ULP).
// Grid: (q_heads / 16), Block: 512 (16 waves).
template <class Kv, bool ExactExp>
__global__ void __launch_bounds__(512) MuseAttnDecode1Gqa16Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache,
    int q_heads, int kv_heads, float attn_scale,
    int pos0, int swa_cap, int sliding_window, bool is_full, bool bf16_act,
    float* __restrict__ out, const int* __restrict__ pos_dev = nullptr) {
  constexpr int HD = 128;
  constexpr int TileK = std::is_same_v<Kv, uint16_t> ? 32 : 16;
  const int group = int(blockIdx.x);
  const int wave = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int h = group * 16 + wave;
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int p0 = pos_dev ? *pos_dev : pos0;
  const int k_min = is_full ? 0 : max(0, p0 - sliding_window + 1);
  const int k_end = p0 + 1;

  const size_t q_base = size_t(h) * HD + size_t(lane) * 4u;
  const float4 qv = *reinterpret_cast<const float4*>(q + q_base);

  alignas(16) __shared__ Kv s_k[TileK][HD];
  alignas(16) __shared__ Kv s_v[TileK][HD];

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  const size_t kv_off = size_t(kvh) * HD + size_t(lane) * 4u;

  for (int base = k_min; base < k_end; base += TileK) {
    const int n_tile = min(TileK, k_end - base);
#pragma unroll
    for (int t = wave; t < TileK; t += 16) {
      if (t < n_tile) {
        const int pk = base + t;
        const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
        const auto row = cache.At(slot, kv_dim);
        CopyKv4(&s_k[t][lane * 4], row.k + kv_off);
        CopyKv4(&s_v[t][lane * 4], row.v + kv_off);
      }
    }
    __syncthreads();
    for (int t = 0; t < n_tile; ++t) {
      const float4 kv = LoadKv4(&s_k[t][lane * 4]);
      const float4 vv = LoadKv4(&s_v[t][lane * 4]);
      float d;
      if constexpr (ExactExp) {
        d = 0.0f;
        d = fmaf(qv.x, kv.x, d);
        d = fmaf(qv.y, kv.y, d);
        d = fmaf(qv.z, kv.z, d);
        d = fmaf(qv.w, kv.w, d);
      } else {
        d = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
      }
      const float sc = crucible::WaveSum(d) * attn_scale;
      const float m_new = fmaxf(m, sc);
      const float alpha = (l > 0.0f) ? (ExactExp ? expf(m - m_new) : __expf(m - m_new)) : 0.0f;
      const float beta = ExactExp ? expf(sc - m_new) : __expf(sc - m_new);
      l = fmaf(l, alpha, beta);
      acc0 = fmaf(acc0, alpha, beta * vv.x);
      acc1 = fmaf(acc1, alpha, beta * vv.y);
      acc2 = fmaf(acc2, alpha, beta * vv.z);
      acc3 = fmaf(acc3, alpha, beta * vv.w);
      m = m_new;
    }
    __syncthreads();
  }

  const float inv_l = 1.0f / l;
  const float4 gv = *reinterpret_cast<const float4*>(gate + q_base);
  const float4 res = make_float4(
      MuseMaybeBf16(MuseMaybeBf16(acc0 * inv_l, bf16_act) * MuseSigmoid(gv.x), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc1 * inv_l, bf16_act) * MuseSigmoid(gv.y), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc2 * inv_l, bf16_act) * MuseSigmoid(gv.z), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc3 * inv_l, bf16_act) * MuseSigmoid(gv.w), bf16_act));
  *reinterpret_cast<float4*>(out + q_base) = res;
}

// GQA-16 grouped multi-slot AR decode attention (rows_per_slot == 1, non-staged, head_dim == 128).
// 0-ULP identical to MuseAttnSlotsExactKernel while cutting global KV reads 16x across 16 query heads.
// Grid: (q_heads / 16, B), Block: 512 (16 waves).
template <class Kv>
__global__ void __launch_bounds__(512) MuseAttnSlotsExactGqa16Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    SlotKvViews8<Kv> caches, SlotMeta8 meta, int q_heads, int kv_heads,
    float attn_scale, int sliding_window, bool is_full, bool bf16_act,
    float* __restrict__ out, const SlotMeta8* __restrict__ meta_dev = nullptr) {
  constexpr int HD = 128;
  constexpr int TileK = std::is_same_v<Kv, uint16_t> ? 32 : 16;
  const int group = int(blockIdx.x);
  const int b = int(blockIdx.y);
  const int wave = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int h = group * 16 + wave;
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int pos0 = meta_dev ? meta_dev->pos[b] : meta.pos[b];
  const int swa_cap = meta_dev ? meta_dev->swa_cap[b] : meta.swa_cap[b];
  const int k_min = is_full ? 0 : max(0, pos0 - sliding_window + 1);
  const int k_end = pos0 + 1;
  const auto cache = caches.slot[b];

  const size_t q_base = (size_t(b) * q_heads + h) * HD + size_t(lane) * 4u;
  const float4 qv = *reinterpret_cast<const float4*>(q + q_base);

  alignas(16) __shared__ Kv s_k[TileK][HD];
  alignas(16) __shared__ Kv s_v[TileK][HD];

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  const size_t kv_off = size_t(kvh) * HD + size_t(lane) * 4u;

  for (int base = k_min; base < k_end; base += TileK) {
    const int n_tile = min(TileK, k_end - base);
#pragma unroll
    for (int t = wave; t < TileK; t += 16) {
      if (t < n_tile) {
        const int pk = base + t;
        const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
        const auto row = cache.At(slot, kv_dim);
        CopyKv4(&s_k[t][lane * 4], row.k + kv_off);
        CopyKv4(&s_v[t][lane * 4], row.v + kv_off);
      }
    }
    __syncthreads();
    for (int t = 0; t < n_tile; ++t) {
      const float4 kv = LoadKv4(&s_k[t][lane * 4]);
      const float4 vv = LoadKv4(&s_v[t][lane * 4]);
      float d = 0.0f;
      d = fmaf(qv.x, kv.x, d);
      d = fmaf(qv.y, kv.y, d);
      d = fmaf(qv.z, kv.z, d);
      d = fmaf(qv.w, kv.w, d);
      const float sc = crucible::WaveSum(d) * attn_scale;
      const float m_new = fmaxf(m, sc);
      const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
      const float beta = expf(sc - m_new);
      l = fmaf(l, alpha, beta);
      acc0 = fmaf(acc0, alpha, beta * vv.x);
      acc1 = fmaf(acc1, alpha, beta * vv.y);
      acc2 = fmaf(acc2, alpha, beta * vv.z);
      acc3 = fmaf(acc3, alpha, beta * vv.w);
      m = m_new;
    }
    __syncthreads();
  }

  const float inv_l = 1.0f / l;
  const float4 gv = *reinterpret_cast<const float4*>(gate + q_base);
  const float4 res = make_float4(
      MuseMaybeBf16(MuseMaybeBf16(acc0 * inv_l, bf16_act) * MuseSigmoid(gv.x), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc1 * inv_l, bf16_act) * MuseSigmoid(gv.y), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc2 * inv_l, bf16_act) * MuseSigmoid(gv.z), bf16_act),
      MuseMaybeBf16(MuseMaybeBf16(acc3 * inv_l, bf16_act) * MuseSigmoid(gv.w), bf16_act));
  *reinterpret_cast<float4*>(out + q_base) = res;
}

// Fast BQ=16 x BK=32 Wave32 FP16 WMMA Prefill Attention (head_dim == 128, !NumericsExact).
// Supports both SWA (reading prefix from the ring and current chunk from ws_k/ws_v) and Global Full.
// Grid: (q_heads, ceil(n_tokens / 16)), Block: 128 (4 waves). LDS: 27,840 B (2 WGs/CU).
template <class Kv>
__global__ void __launch_bounds__(128) MuseAttnPrefillWmmaKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache,
    const float* __restrict__ ws_k, const float* __restrict__ ws_v,
    int n_tokens, int pos0, int q_heads, int kv_heads, float attn_scale,
    int sliding_window, int swa_cap, bool is_full, bool bf16_act, float* __restrict__ out) {
  constexpr int HD = 128, BQ = 16, BK = 32;
  const int h = int(blockIdx.x);
  const int q_row0 = int(blockIdx.y) * BQ;
  if (h >= q_heads || q_row0 >= n_tokens) return;

  const int tid = int(threadIdx.x);
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int n_q = min(BQ, n_tokens - q_row0);

  __shared__ __align__(16) _Float16 s_q[BQ][HD];
  __shared__ __align__(16) _Float16 s_k[BK][HD];
  __shared__ __align__(16) _Float16 s_v[HD][BK + 8];
  __shared__ float s_s[2][BQ][BK];
  __shared__ __align__(16) _Float16 s_p[BQ][BK];
  __shared__ float s_m[BQ], s_l[BQ], s_alpha[BQ];

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  {
    const int chunk = lane >> 1, sub = lane & 1;
    for (int r = w; r < BQ; r += 4) {
      H4 h4 = {};
      if (r < n_q) {
        const float4 qv = *reinterpret_cast<const float4*>(q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4);
        h4 = {(_Float16)(qv.x * attn_scale), (_Float16)(qv.y * attn_scale),
              (_Float16)(qv.z * attn_scale), (_Float16)(qv.w * attn_scale)};
      }
      *reinterpret_cast<H4*>(&s_q[r][(chunk ^ (r & 7)) * 8 + sub * 4]) = h4;
    }
  }
  if (tid < BQ) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  const int pos_min = pos0 + q_row0;
  const int pos_max = pos0 + q_row0 + n_q - 1;
  const int k_min = is_full ? 0 : max(0, pos_min - sliding_window + 1);
  const int k_max = pos_max;
  const int k_half = w & 1, d_half = w >> 1, r16_sw = row16 & 7;
  crucible::GemmF8 o_acc[2] = {};

  for (int k0 = k_min; k0 <= k_max; k0 += BK) {
    {
      const int chunk = lane >> 1, sub = lane & 1;
      for (int kk = w; kk < BK; kk += 4) {
        const int pk = k0 + kk;
        H4 kh4 = {}, vh4 = {};
        if (pk <= k_max) {
          float4 kv, vv;
          if (!is_full && ws_k && pk >= pos0) {
            const size_t off = size_t(pk - pos0) * kv_dim + size_t(kvh) * HD + lane * 4;
            kv = *reinterpret_cast<const float4*>(ws_k + off);
            vv = *reinterpret_cast<const float4*>(ws_v + off);
          } else {
            const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
            const auto row = cache.At(slot, kv_dim);
            const size_t off = size_t(kvh) * HD + lane * 4;
            kv = LoadKv4(row.k + off);
            vv = LoadKv4(row.v + off);
          }
          kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
          vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
        }
        *reinterpret_cast<H4*>(&s_k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = kh4;
        s_v[lane * 4 + 0][kk] = vh4[0];
        s_v[lane * 4 + 1][kk] = vh4[1];
        s_v[lane * 4 + 2][kk] = vh4[2];
        s_v[lane * 4 + 3][kk] = vh4[3];
      }
    }
    __syncthreads();

    crucible::GemmF8 sc_acc = {};
    const int k_row = k_half * 16 + row16;
    const int kr_sw = k_row & 7;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int c0 = d_half * 8 + st * 2, c1 = c0 + 1;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[row16][(c0 ^ r16_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[row16][(c1 ^ r16_sw) * 8]);
      bp[0] = *reinterpret_cast<const U4*>(&s_k[k_row][(c0 ^ kr_sw) * 8]);
      bp[1] = *reinterpret_cast<const U4*>(&s_k[k_row][(c1 ^ kr_sw) * 8]);
      sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) s_s[d_half][crucible::prefill::FragmentRow(z)][k_row] = sc_acc[z];
    __syncthreads();

    for (int r = w * 4; r < w * 4 + 4; ++r) {
      const int pos_q = pos0 + q_row0 + r;
      const int pk = k0 + lane;
      const bool valid = (r < n_q) && (pk <= pos_q) && (is_full || pk >= pos_q - sliding_window + 1);
      const float sc = valid ? (s_s[0][r][lane] + s_s[1][r][lane]) : -INFINITY;
      const float rmax = MuseWaveMax32(sc);
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, rmax);
      const float l_old = s_l[r];
      const float alpha = (l_old > 0.0f && m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
      const float pval = (valid && m_new > -INFINITY) ? expf(sc - m_new) : 0.0f;
      const float psum = crucible::WaveSum(pval);
      s_p[r][lane] = (_Float16)pval;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = l_old * alpha + psum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float a = s_alpha[crucible::prefill::FragmentRow(z)];
      o_acc[0][z] *= a;
      o_acc[1][z] *= a;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int d_col = (w * 2 + u) * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  if (tid < n_q) s_alpha[tid] = 1.0f / s_l[tid];
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int d_col = (w * 2 + u) * 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = crucible::prefill::FragmentRow(z);
      if (r < n_q) {
        const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
        const float val = MuseMaybeBf16(o_acc[u][z] * s_alpha[r], bf16_act);
        out[oidx] = MuseMaybeBf16(val * MuseSigmoid(gate[oidx]), bf16_act);
      }
    }
  }
}

// Fast GQA-4 BQ=16 x BK=32 Wave32 FP16 WMMA Prefill Flash-Attention (head_dim == 128, gqa % 4 == 0, !NumericsExact).
// 4 waves (128 threads) own 4 Q-heads sharing ONE KV head: 4x fewer KV loads, in-register online softmax
// with hardware exp2f, 31.7 KB LDS (2 WGs/CU), ~115 VGPRs (0 spills, 0 scratch), 128 WMMAs per WG per tile!
// Grid: (q_heads / 4, ceil(n_tokens / 16)), Block: 128.
template <class Kv>
__global__ void __launch_bounds__(128) MuseAttnPrefillGqa4Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache,
    const float* __restrict__ ws_k, const float* __restrict__ ws_v,
    int n_tokens, int pos0, int q_heads, int kv_heads, float attn_scale,
    int sliding_window, int swa_cap, bool is_full, bool bf16_act, float* __restrict__ out) {
  constexpr int HD = 128, BQ = 16, BK = 32;
  const int tid = int(threadIdx.x);
  const int w = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, row16 = lane & 15;
  const int h = int(blockIdx.x) * 4 + w;
  const int q_row0 = int(blockIdx.y) * BQ;
  if (h >= q_heads || q_row0 >= n_tokens) return;

  const int kvh = (int(blockIdx.x) * 4) / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int n_q = min(BQ, n_tokens - q_row0);

  union KvShared {
    _Float16 k[BK][HD];
    _Float16 v[HD][BK + 8];
  };
  __shared__ __align__(16) _Float16 s_q[4][BQ][HD];
  __shared__ __align__(16) KvShared s_kv;
  __shared__ __align__(16) _Float16 s_p[4][BQ][BK + 8];

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  const int chunk = lane >> 1, sub = lane & 1;
  const float scale_log2 = attn_scale * 1.4426950408889634f;
  for (int r = 0; r < BQ; ++r) {
    H4 h4 = {};
    if (r < n_q) {
      const float4 qv = *reinterpret_cast<const float4*>(q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4);
      h4 = {(_Float16)(qv.x * scale_log2), (_Float16)(qv.y * scale_log2),
            (_Float16)(qv.z * scale_log2), (_Float16)(qv.w * scale_log2)};
    }
    *reinterpret_cast<H4*>(&s_q[w][r][(chunk ^ (r & 7)) * 8 + sub * 4]) = h4;
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

  crucible::GemmF8 o_acc[8] = {};
  float m_row[8], l_row[8];
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    m_row[z] = -INFINITY;
    l_row[z] = 0.0f;
  }

  const int pos_min = pos0 + q_row0;
  const int pos_max = pos0 + q_row0 + n_q - 1;
  const int k_min = is_full ? 0 : max(0, pos_min - sliding_window + 1);
  const int k_max = pos_max;
  const int r16_sw = row16 & 7;

  for (int k0 = k_min; k0 <= k_max; k0 += BK) {
    // Stage 1: Cooperative K load shared across all 4 Q-heads of this GQA group.
    for (int kk = w; kk < BK; kk += 4) {
      const int pk = k0 + kk;
      H4 kh4 = {};
      if (pk <= k_max) {
        float4 kv;
        if (!is_full && ws_k && pk >= pos0) {
          const size_t off = size_t(pk - pos0) * kv_dim + size_t(kvh) * HD + lane * 4;
          kv = *reinterpret_cast<const float4*>(ws_k + off);
        } else {
          const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
          const auto row = cache.At(slot, kv_dim);
          const size_t off = size_t(kvh) * HD + lane * 4;
          kv = LoadKv4(row.k + off);
        }
        kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
      }
      *reinterpret_cast<H4*>(&s_kv.k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = kh4;
    }
    __syncthreads();

    // Stage 2: Per-wave Q_w * K^T (16x128 @ 128x32 -> sc_acc[0..1]).
    crucible::GemmF8 sc_acc[2] = {};
#pragma unroll 2
    for (int st = 0; st < 8; ++st) {
      const int c0 = st * 2, c1 = c0 + 1;
      const int off0 = (c0 ^ r16_sw) * 8;
      const int off1 = (c1 ^ r16_sw) * 8;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[w][row16][off0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[w][row16][off1]);
      bp[0] = *reinterpret_cast<const U4*>(&s_kv.k[row16][off0]);
      bp[1] = *reinterpret_cast<const U4*>(&s_kv.k[row16][off1]);
      sc_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc[0]);
      bp[0] = *reinterpret_cast<const U4*>(&s_kv.k[16 + row16][off0]);
      bp[1] = *reinterpret_cast<const U4*>(&s_kv.k[16 + row16][off1]);
      sc_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc[1]);
    }
    __syncthreads();

    // Stage 3: Cooperative V load into union + in-register online softmax (exp2f).
    for (int kk = w; kk < BK; kk += 4) {
      const int pk = k0 + kk;
      H4 vh4 = {};
      if (pk <= k_max) {
        float4 vv;
        if (!is_full && ws_v && pk >= pos0) {
          const size_t off = size_t(pk - pos0) * kv_dim + size_t(kvh) * HD + lane * 4;
          vv = *reinterpret_cast<const float4*>(ws_v + off);
        } else {
          const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
          const auto row = cache.At(slot, kv_dim);
          const size_t off = size_t(kvh) * HD + lane * 4;
          vv = LoadKv4(row.v + off);
        }
        vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
      }
      s_kv.v[lane * 4 + 0][kk] = vh4[0];
      s_kv.v[lane * 4 + 1][kk] = vh4[1];
      s_kv.v[lane * 4 + 2][kk] = vh4[2];
      s_kv.v[lane * 4 + 3][kk] = vh4[3];
    }

    const int pk0 = k0 + row16;
    const int pk1 = k0 + 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = 2 * z + half;
      const int pos_q = pos0 + q_row0 + r;
      const bool v0 = (r < n_q) && (pk0 <= pos_q) && (is_full || pk0 >= pos_q - sliding_window + 1);
      const bool v1 = (r < n_q) && (pk1 <= pos_q) && (is_full || pk1 >= pos_q - sliding_window + 1);
      const float s0 = v0 ? sc_acc[0][z] : -INFINITY;
      const float s1 = v1 ? sc_acc[1][z] : -INFINITY;
      float rmax = fmaxf(s0, s1);
      rmax = fmaxf(rmax, __shfl_xor(rmax, 8));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 4));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
      const float m_old = m_row[z];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (l_row[z] > 0.0f && m_new > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
      const float p0 = (v0 && m_new > -INFINITY) ? exp2f(s0 - m_new) : 0.0f;
      const float p1 = (v1 && m_new > -INFINITY) ? exp2f(s1 - m_new) : 0.0f;
      float psum = p0 + p1;
      psum += __shfl_xor(psum, 8);
      psum += __shfl_xor(psum, 4);
      psum += __shfl_xor(psum, 2);
      psum += __shfl_xor(psum, 1);
      m_row[z] = m_new;
      l_row[z] = l_row[z] * alpha + psum;
#pragma unroll
      for (int u = 0; u < 8; ++u) o_acc[u][z] *= alpha;
      s_p[w][r][row16] = (_Float16)p0;
      s_p[w][r][16 + row16] = (_Float16)p1;
    }
    __syncthreads();

    // Stage 4: Per-wave P_w * V (16x32 @ 32x128 -> o_acc[0..7]).
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[w][row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[w][row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int d_col = u * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_kv.v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_kv.v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  // Final output scaling + sigmoid gate directly from registers.
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = 2 * z + half;
    if (r >= n_q) continue;
    const float inv_l = 1.0f / l_row[z];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d_col = u * 16 + row16;
      const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
      const float val = MuseMaybeBf16(o_acc[u][z] * inv_l, bf16_act);
      out[oidx] = MuseMaybeBf16(val * MuseSigmoid(gate[oidx]), bf16_act);
    }
  }
}

// Fast BQ=16 x BK=32 Wave32 FP16 WMMA Speculative Verify & Tree Attention for B = 1..8 slots (!NumericsExact).
// Handles BOTH linear verify (rows_per_slot <= 16, trees == nullptr) AND 31-node rooted tree verify
// (rows_per_slot <= 32, trees != nullptr) in one unified kernel!
// Reads prefix KV [k_min..pos0) ONCE per BQ=16 query tile and evaluates all speculative rows in 1 BK=32 tile.
// Grid: (q_heads, B, ceil(rows_per_slot / 16)), Block: 128 (4 waves).
template <class Kv>
__global__ void __launch_bounds__(128) MuseAttnSpecSlotsWmmaKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    SlotKvViews8<Kv> caches, SlotKvViews8<Kv> stages,
    SlotMeta8 meta, int rows_per_slot, int q_heads, int kv_heads, float attn_scale,
    int sliding_window, bool is_full, bool bf16_act, float* __restrict__ out,
    const dflash::TreePaths* __restrict__ trees = nullptr,
    const SlotMeta8* __restrict__ meta_dev = nullptr) {
  constexpr int HD = 128, BQ = 16, BK = 32;
  const int h = int(blockIdx.x);
  const int b = int(blockIdx.y);
  const int r_tile0 = int(blockIdx.z) * BQ;
  if (h >= q_heads || r_tile0 >= rows_per_slot) return;

  const int tid = int(threadIdx.x);
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int kvh = h / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int n_q = min(BQ, rows_per_slot - r_tile0);
  const int q_row0 = b * rows_per_slot + r_tile0;
  const int pos0 = meta_dev ? meta_dev->pos[b] : meta.pos[b];
  const int swa_cap = meta_dev ? meta_dev->swa_cap[b] : meta.swa_cap[b];
  const auto cache = caches.slot[b];
  const dflash::TreePaths* tree = trees ? &trees[b] : nullptr;

  __shared__ __align__(16) _Float16 s_q[BQ][HD];
  __shared__ __align__(16) _Float16 s_k[BK][HD];
  __shared__ __align__(16) _Float16 s_v[HD][BK + 8];
  __shared__ float s_s[2][BQ][BK];
  __shared__ __align__(16) _Float16 s_p[BQ][BK];
  __shared__ float s_m[BQ], s_l[BQ], s_alpha[BQ];

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  {
    const int chunk = lane >> 1, sub = lane & 1;
    for (int r = w; r < BQ; r += 4) {
      H4 h4 = {};
      if (r < n_q) {
        const float4 qv = *reinterpret_cast<const float4*>(q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4);
        h4 = {(_Float16)(qv.x * attn_scale), (_Float16)(qv.y * attn_scale),
              (_Float16)(qv.z * attn_scale), (_Float16)(qv.w * attn_scale)};
      }
      *reinterpret_cast<H4*>(&s_q[r][(chunk ^ (r & 7)) * 8 + sub * 4]) = h4;
    }
  }
  if (tid < BQ) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  const int k_half = w & 1, d_half = w >> 1, r16_sw = row16 & 7;
  crucible::GemmF8 o_acc[2] = {};

  // Phase 1: Prefix keys [k_min .. pos0).
  const int prefix_k_min = is_full ? 0 : max(0, pos0 - sliding_window + 1);
  for (int k0 = prefix_k_min; k0 < pos0; k0 += BK) {
    {
      const int chunk = lane >> 1, sub = lane & 1;
      for (int kk = w; kk < BK; kk += 4) {
        const int pk = k0 + kk;
        H4 kh4 = {}, vh4 = {};
        if (pk < pos0) {
          const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
          const auto row = cache.At(slot, kv_dim);
          const size_t off = size_t(kvh) * HD + lane * 4;
          const float4 kv = LoadKv4(row.k + off);
          const float4 vv = LoadKv4(row.v + off);
          kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
          vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
        }
        *reinterpret_cast<H4*>(&s_k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = kh4;
        s_v[lane * 4 + 0][kk] = vh4[0];
        s_v[lane * 4 + 1][kk] = vh4[1];
        s_v[lane * 4 + 2][kk] = vh4[2];
        s_v[lane * 4 + 3][kk] = vh4[3];
      }
    }
    __syncthreads();

    crucible::GemmF8 sc_acc = {};
    const int k_row = k_half * 16 + row16;
    const int kr_sw = k_row & 7;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int c0 = d_half * 8 + st * 2, c1 = c0 + 1;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[row16][(c0 ^ r16_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[row16][(c1 ^ r16_sw) * 8]);
      bp[0] = *reinterpret_cast<const U4*>(&s_k[k_row][(c0 ^ kr_sw) * 8]);
      bp[1] = *reinterpret_cast<const U4*>(&s_k[k_row][(c1 ^ kr_sw) * 8]);
      sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) s_s[d_half][crucible::prefill::FragmentRow(z)][k_row] = sc_acc[z];
    __syncthreads();

    for (int r = w * 4; r < w * 4 + 4; ++r) {
      const int rl = r_tile0 + r;
      const int depth_r = (r < n_q) ? (tree ? int(tree->depth[rl]) : rl) : 0;
      const int pos_q = pos0 + depth_r;
      const int pk = k0 + lane;
      const bool valid = (r < n_q) && (pk < pos0) && (is_full || pk >= pos_q - sliding_window + 1);
      const float sc = valid ? (s_s[0][r][lane] + s_s[1][r][lane]) : -INFINITY;
      const float rmax = MuseWaveMax32(sc);
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, rmax);
      const float l_old = s_l[r];
      const float alpha = (l_old > 0.0f && m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
      const float pval = (valid && m_new > -INFINITY) ? expf(sc - m_new) : 0.0f;
      const float psum = crucible::WaveSum(pval);
      s_p[r][lane] = (_Float16)pval;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = l_old * alpha + psum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float a = s_alpha[crucible::prefill::FragmentRow(z)];
      o_acc[0][z] *= a;
      o_acc[1][z] *= a;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int d_col = (w * 2 + u) * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  // Phase 2: All speculative rows [0 .. rows_per_slot) fit in ONE BK=32 tile!
  {
    const int chunk = lane >> 1, sub = lane & 1;
    for (int kk = w; kk < BK; kk += 4) {
      H4 kh4 = {}, vh4 = {};
      if (kk < rows_per_slot) {
        const auto row = cache.Current(pos0, kk, swa_cap, kv_dim, is_full, stages.slot[b]);
        const size_t off = size_t(kvh) * HD + lane * 4;
        const float4 kv = LoadKv4(row.k + off);
        const float4 vv = LoadKv4(row.v + off);
        kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
        vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
      }
      *reinterpret_cast<H4*>(&s_k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = kh4;
      s_v[lane * 4 + 0][kk] = vh4[0];
      s_v[lane * 4 + 1][kk] = vh4[1];
      s_v[lane * 4 + 2][kk] = vh4[2];
      s_v[lane * 4 + 3][kk] = vh4[3];
    }
  }
  __syncthreads();

  {
    crucible::GemmF8 sc_acc = {};
    const int k_row = k_half * 16 + row16;
    const int kr_sw = k_row & 7;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int c0 = d_half * 8 + st * 2, c1 = c0 + 1;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[row16][(c0 ^ r16_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[row16][(c1 ^ r16_sw) * 8]);
      bp[0] = *reinterpret_cast<const U4*>(&s_k[k_row][(c0 ^ kr_sw) * 8]);
      bp[1] = *reinterpret_cast<const U4*>(&s_k[k_row][(c1 ^ kr_sw) * 8]);
      sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) s_s[d_half][crucible::prefill::FragmentRow(z)][k_row] = sc_acc[z];
    __syncthreads();

    for (int r = w * 4; r < w * 4 + 4; ++r) {
      const int rl = r_tile0 + r;
      bool valid = false;
      if (r < n_q && lane < rows_per_slot) {
        if (tree) {
          const int dr = int(tree->depth[rl]);
          const int dj = int(tree->depth[lane]);
          valid = (dj <= dr) && (int(tree->key[rl][dj]) == lane) && (is_full || (dr - dj) < sliding_window);
        } else {
          valid = (lane <= rl) && (is_full || (rl - lane) < sliding_window);
        }
      }
      const float sc = valid ? (s_s[0][r][lane] + s_s[1][r][lane]) : -INFINITY;
      const float rmax = MuseWaveMax32(sc);
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, rmax);
      const float l_old = s_l[r];
      const float alpha = (l_old > 0.0f && m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
      const float pval = (valid && m_new > -INFINITY) ? expf(sc - m_new) : 0.0f;
      const float psum = crucible::WaveSum(pval);
      s_p[r][lane] = (_Float16)pval;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = l_old * alpha + psum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float a = s_alpha[crucible::prefill::FragmentRow(z)];
      o_acc[0][z] *= a;
      o_acc[1][z] *= a;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int d_col = (w * 2 + u) * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  if (tid < n_q) s_alpha[tid] = 1.0f / s_l[tid];
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int d_col = (w * 2 + u) * 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = crucible::prefill::FragmentRow(z);
      if (r < n_q) {
        const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
        const float val = MuseMaybeBf16(o_acc[u][z] * s_alpha[r], bf16_act);
        out[oidx] = MuseMaybeBf16(val * MuseSigmoid(gate[oidx]), bf16_act);
      }
    }
  }
}

// ---- Target SwiGLU, Logit Softcap, Tree Compaction, Prefix Commit, GPU Sampler ----------------

__global__ void __launch_bounds__(256) MuseSiluMulKernel(
    float* __restrict__ gate, const float* __restrict__ up, int n, bool bf16_act) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i >= n) return;
  const float x = gate[i];
  gate[i] = MuseMaybeBf16((x * MuseSigmoid(x)) * up[i], bf16_act);
}

__global__ void __launch_bounds__(256) MuseLogitSoftcapKernel(
    float* __restrict__ logits, int rows, int vocab, int stride, float output_multiplier, float cap) {
  const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
  const int r = int(blockIdx.y);
  if (v >= vocab || r >= rows) return;
  float& val = logits[size_t(r) * stride + v];
  const float scaled = val * output_multiplier;
  val = (cap > 0.0f) ? (cap * tanhf(scaled / cap)) : scaled;
}

// Copies one lateral tree row (src -> dst) across all sliding staging layers and global full layers.
// Grid: (ceil(kv_dim / 256), layers), Block: 256.
template <class Kv>
__global__ void __launch_bounds__(256) MuseCompactTreeKernel(
    Kv* __restrict__ swa_k, Kv* __restrict__ swa_v,
    Kv* __restrict__ full_k, Kv* __restrict__ full_v, uint8_t* const* pages,
    int n_swa, int kv_dim, int stage_rows, int max_ctx, int pos0, int dst, int src) {
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= kv_dim) return;
  const int m = int(blockIdx.y);
  if (m < n_swa) {
    const size_t off = size_t(m) * stage_rows * kv_dim;
    MuseKvView<Kv>{swa_k + off, swa_v + off}.CopyChannel(dst, src, kv_dim, c);
    return;
  }
  const int visit = m - n_swa;
  const size_t off = size_t(visit) * max_ctx * kv_dim;
  const auto cache = pages ? MuseKvView<Kv>{nullptr, nullptr, pages, visit}
                           : MuseKvView<Kv>{full_k + off, full_v + off};
  cache.CopyChannel(pos0 + dst, pos0 + src, kv_dim, c);
}

// Commits accepted prefix rows [0..keep) from verify staging into the wrapping SWA rings.
// Grid: (ceil(kv_dim / 256), n_swa * 2, keep), Block: 256.
template <class Kv>
__global__ void __launch_bounds__(256) MuseCommitVerifyPrefixKernel(
    const Kv* __restrict__ stage_k, const Kv* __restrict__ stage_v,
    Kv* __restrict__ swa_k, Kv* __restrict__ swa_v,
    int n_swa, int kv_dim, int stage_rows, int swa_cap, int pos0) {
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= kv_dim) return;
  const int m = int(blockIdx.y);
  const int r = int(blockIdx.z);
  const int s = (m < n_swa) ? m : (m - n_swa);
  const Kv* src = (m < n_swa ? stage_k : stage_v) + (size_t(s) * stage_rows + r) * kv_dim;
  Kv* dst = (m < n_swa ? swa_k : swa_v) + (size_t(s) * swa_cap + size_t((pos0 + r) % swa_cap)) * kv_dim;
  dst[c] = src[c];
}

// ---- Exact GPU Argmax and Keyed-Noise Sampler -------------------------------------------------

__device__ __forceinline__ bool MuseBetterSample(int id_a, float v_a, int id_b, float v_b) {
  if (id_a == -1) return id_b != -1;
  if (id_b == -1) return false;
  if (id_a < 0) return false;
  if (id_b < 0) return true;
  return v_a > v_b || (v_a == v_b && id_a < id_b);
}

__global__ void __launch_bounds__(256) MuseLogitMaxChunkKernel(
    const float* __restrict__ logits, int stride, int vocab,
    int* __restrict__ chunk_ids, float* __restrict__ chunk_vals) {
  const int ch = int(blockIdx.x), r = int(blockIdx.y), tid = int(threadIdx.x);
  const int chunk = (vocab + kSampleChunks - 1) / kSampleChunks;
  const int begin = ch * chunk, end = min(vocab, begin + chunk);
  const float* row = logits + size_t(r) * stride;
  bool nonfinite = false, found = false;
  float best_v = -INFINITY;
  int best_id = -2;
  for (int i = begin + tid; i < end; i += 256) {
    const float v = row[i];
    if (isnan(v) || v == INFINITY) {
      nonfinite = true;
      break;
    }
    if (!isfinite(v)) continue;
    if (!found || v > best_v || (v == best_v && i < best_id)) {
      found = true;
      best_v = v;
      best_id = i;
    }
  }
  if (nonfinite) best_id = -1;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const int oid = __shfl_xor(best_id, m);
    const float ov = __shfl_xor(best_v, m);
    if (MuseBetterSample(oid, ov, best_id, best_v)) {
      best_id = oid;
      best_v = ov;
    }
  }
  __shared__ int s_id[8];
  __shared__ float s_val[8];
  const int lane = tid & 31, wave = tid >> 5;
  if (lane == 0) {
    s_id[wave] = best_id;
    s_val[wave] = best_v;
  }
  __syncthreads();
  if (tid == 0) {
    int rid = s_id[0];
    float rv = s_val[0];
    for (int w = 1; w < 8; ++w) {
      if (MuseBetterSample(s_id[w], s_val[w], rid, rv)) {
        rid = s_id[w];
        rv = s_val[w];
      }
    }
    chunk_ids[r * kSampleChunks + ch] = rid;
    chunk_vals[r * kSampleChunks + ch] = rv;
  }
}

__global__ void __launch_bounds__(32) MuseLogitMaxMergeKernel(
    int* __restrict__ chunk_ids, float* __restrict__ chunk_vals, int* __restrict__ out_ids) {
  const int r = int(blockIdx.x), lane = int(threadIdx.x);
  int best_id = chunk_ids[r * kSampleChunks + lane];
  float best_v = chunk_vals[r * kSampleChunks + lane];
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const int oid = __shfl_xor(best_id, m);
    const float ov = __shfl_xor(best_v, m);
    if (MuseBetterSample(oid, ov, best_id, best_v)) {
      best_id = oid;
      best_v = ov;
    }
  }
  if (lane == 0) {
    out_ids[r] = best_id;
    chunk_vals[r * kSampleChunks] = best_v;
  }
}

__global__ void __launch_bounds__(256) MuseLogitKeyedChunkKernel(
    const float* __restrict__ logits, int stride, int vocab,
    const int* __restrict__ max_ids, const float* __restrict__ chunk_vals,
    const uint64_t* __restrict__ seeds, const uint64_t* __restrict__ positions,
    const float* __restrict__ temps, int* __restrict__ chunk_ids, double* __restrict__ chunk_rates) {
  const int ch = int(blockIdx.x), r = int(blockIdx.y), tid = int(threadIdx.x);
  const int top_id = max_ids[r];
  const float temp = temps[r];
  if (top_id < 0 || !(temp > 0.0f)) {
    if (tid == 0) {
      chunk_ids[r * kSampleChunks + ch] = top_id;
      chunk_rates[r * kSampleChunks + ch] = -1.0;
    }
    return;
  }
  const float max_v = chunk_vals[r * kSampleChunks];
  const uint64_t seed = seeds[r], pos = positions[r];
  const double top_u = crucible::sampling::KeyedUniform(seed, pos, top_id);
  const double top_rate = 1.0 / -log(top_u);
  constexpr double kMinExp = 1.1102230246251565e-16;
  const double w_floor = top_rate * kMinExp * 0.25;
  const float v_cut = (w_floor > 0.0) ? float(double(max_v) + double(temp) * log(w_floor)) - 1e-3f : -INFINITY;

  const int chunk = (vocab + kSampleChunks - 1) / kSampleChunks;
  const int begin = ch * chunk, end = min(vocab, begin + chunk);
  const float* row = logits + size_t(r) * stride;
  double best_rate = -1.0;
  int best_id = -2;
  const double inv_t = 1.0 / double(temp);
  for (int i = begin + tid; i < end; i += 256) {
    const float v = row[i];
    if (v < v_cut || !isfinite(v)) continue;
    const double w = exp((double(v) - double(max_v)) * inv_t);
    if (!(w > 0.0)) continue;
    const double rate = w / -log(crucible::sampling::KeyedUniform(seed, pos, i));
    if (rate > best_rate || (rate == best_rate && (best_id < 0 || i < best_id))) {
      best_rate = rate;
      best_id = i;
    }
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const double orate = __shfl_xor(best_rate, m);
    const int oid = __shfl_xor(best_id, m);
    if (oid >= 0 && (best_id < 0 || orate > best_rate || (orate == best_rate && oid < best_id))) {
      best_rate = orate;
      best_id = oid;
    }
  }
  __shared__ int s_id[8];
  __shared__ double s_rate[8];
  const int lane = tid & 31, wave = tid >> 5;
  if (lane == 0) {
    s_id[wave] = best_id;
    s_rate[wave] = best_rate;
  }
  __syncthreads();
  if (tid == 0) {
    int rid = s_id[0];
    double rr = s_rate[0];
    for (int w = 1; w < 8; ++w) {
      if (s_id[w] >= 0 && (rid < 0 || s_rate[w] > rr || (s_rate[w] == rr && s_id[w] < rid))) {
        rr = s_rate[w];
        rid = s_id[w];
      }
    }
    chunk_ids[r * kSampleChunks + ch] = rid;
    chunk_rates[r * kSampleChunks + ch] = rr;
  }
}

__global__ void __launch_bounds__(32) MuseLogitKeyedMergeKernel(
    const int* __restrict__ chunk_ids, const double* __restrict__ chunk_rates,
    const float* __restrict__ temps, int* __restrict__ out_ids) {
  const int r = int(blockIdx.x);
  if (out_ids[r] < 0 || !(temps[r] > 0.0f)) return;
  const int lane = int(threadIdx.x);
  int best_id = chunk_ids[r * kSampleChunks + lane];
  double best_rate = chunk_rates[r * kSampleChunks + lane];
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const double orate = __shfl_xor(best_rate, m);
    const int oid = __shfl_xor(best_id, m);
    if (oid >= 0 && (best_id < 0 || orate > best_rate || (orate == best_rate && oid < best_id))) {
      best_rate = orate;
      best_id = oid;
    }
  }
  if (lane == 0 && best_id >= 0) out_ids[r] = best_id;
}

// ---- DFlash 2 Drafter Kernels (0 VGPR spills at hidden = 6656, unified B = 1..8) --------------

struct MuseDFlashBatchRings8 {
  const uint16_t* k[kMaxSlotBatch] = {};
  const uint16_t* v[kMaxSlotBatch] = {};
};

struct MuseDFlashBatchWriteRings8 {
  uint16_t* k[kMaxSlotBatch] = {};
  uint16_t* v[kMaxSlotBatch] = {};
};

struct MuseDFlashTapDsts8 {
  float* dst[kMaxSlotBatch] = {};
};

struct MuseDFlashCommitMeta8 {
  int pos0[kMaxSlotBatch] = {};
  int row0[kMaxSlotBatch] = {};
  int count[kMaxSlotBatch] = {};
};

__global__ void __launch_bounds__(256) MuseDFlashRmsNormKernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w, int d, float eps, float* __restrict__ y) {
  __shared__ float smem[8];
  const float* xr = x + size_t(blockIdx.x) * d;
  float* yr = y + size_t(blockIdx.x) * d;
  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < d; c += 256) ss = fmaf(xr[c], xr[c], ss);
  const float inv = rsqrtf(MuseBlockSum256(ss, smem) / float(d) + eps);
  for (int c = int(threadIdx.x); c < d; c += 256) {
    yr[c] = DFlashRoundBf16(xr[c] * inv * DFlashBf16ToF32(w[c]));
  }
}

// Grouped dynamic conv side 0 (supports B = 1..8 slots of block_size rows).
// Grid: (ceil(d / 256), B * block_size), Block: 256.
__global__ void __launch_bounds__(256) MuseDFlashConvKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    int side, int d, int taps, int group_size, int block_size, float* __restrict__ y) {
  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= d) return;
  const int slot = r / block_size;
  const int t = r - slot * block_size;
  const int r_base = slot * block_size;
  const int groups = d / group_size, nc = 2 * taps * groups, grp = c / group_size;
  float acc = 0.0f;
  for (int tap = 0; tap < taps && tap <= t; ++tap) {
    const float delta = DFlashRoundBf16(proj[size_t(r) * nc + side * taps * groups + tap * groups + grp]);
    acc = fmaf(DFlashBf16ToF32(base[size_t(side * taps + tap) * d + c]) + delta,
               x[size_t(r_base + t - tap) * d + c], acc);
  }
  y[size_t(r) * d + c] = DFlashRoundBf16(acc);
}

// 2-pass zero-spill fused side-1 conv + residual add + RMSNorm for hidden = 6656 (B = 1..8).
// Grid: (B * (block_size - row_begin)), Block: 256. Zero per-thread float arrays -> 0 VGPR spills!
__global__ void __launch_bounds__(256) MuseDFlashConvFinishAddNormKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    float* __restrict__ residual, const uint16_t* __restrict__ norm_w,
    int d, int taps, int group_size, float eps, int block_size, int row_begin, float* __restrict__ y_norm) {
  __shared__ float smem[8];
  const int out_per_slot = block_size - row_begin;
  const int idx = int(blockIdx.x);
  const int slot = idx / out_per_slot;
  const int t = (idx - slot * out_per_slot) + row_begin;
  const int r_base = slot * block_size;
  const int r = r_base + t;
  const int groups = d / group_size, nc = 2 * taps * groups;

  // Pass 1: side-1 conv + residual add -> write residual in place, accumulate ss.
  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < d; c += 256) {
    const int grp = c / group_size;
    float acc = 0.0f;
    for (int tap = 0; tap < taps && tap <= t; ++tap) {
      const float delta = DFlashRoundBf16(proj[size_t(r) * nc + taps * groups + tap * groups + grp]);
      acc = fmaf(DFlashBf16ToF32(base[size_t(taps + tap) * d + c]) + delta,
                 x[size_t(r_base + t - tap) * d + c], acc);
    }
    const float s = DFlashRoundBf16(DFlashRoundBf16(acc) + residual[size_t(r) * d + c]);
    residual[size_t(r) * d + c] = s;
    ss = fmaf(s, s, ss);
  }
  const float inv = rsqrtf(MuseBlockSum256(ss, smem) / float(d) + eps);
  // Pass 2: read updated residual from L1/L2, normalize, store y_norm[idx].
  for (int c = int(threadIdx.x); c < d; c += 256) {
    y_norm[size_t(idx) * d + c] = DFlashRoundBf16(residual[size_t(r) * d + c] * inv * DFlashBf16ToF32(norm_w[c]));
  }
}

__device__ __forceinline__ void MuseDFlashHeadNormRopeDev(
    float& a, float& b, bool live, const uint16_t* nw, int i, int half, int head_dim,
    float eps, float theta, int pos, float* smem2) {
  float ss = live ? (a * a + b * b) : 0.0f;
  ss = crucible::WaveSum(ss);
  if ((threadIdx.x & 31) == 0) smem2[threadIdx.x >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem2[0] + smem2[1]) / float(head_dim) + eps);
  if (!live) return;
  const float na = a * inv * DFlashBf16ToF32(nw[i]);
  const float nb = b * inv * DFlashBf16ToF32(nw[i + half]);
  const float inv_freq = 1.0f / powf(theta, float(2 * i) / float(head_dim));
  const float ang = float(pos) * inv_freq;
  const float cs = cosf(ang), sn = sinf(ang);
  a = na * cs - nb * sn;
  b = nb * cs + na * sn;
}

// Grid: (q_heads + kv_heads, B * block_size), Block: 64.
__global__ void __launch_bounds__(64) MuseDFlashBlockQkNormRopeKernel(
    float* __restrict__ q, float* __restrict__ k,
    const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn,
    int q_heads, int kv_heads, int head_dim, float eps, float theta,
    int block_size, MuseDFlashBatchMeta8 meta,
    const MuseDFlashBatchMeta8* __restrict__ meta_dev = nullptr) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x), r = int(blockIdx.y), i = int(threadIdx.x), half = head_dim >> 1;
  const int slot = r / block_size, t = r - slot * block_size;
  const bool is_k = bh >= q_heads;
  const int h = is_k ? (bh - q_heads) : bh;
  float* p = is_k ? (k + (size_t(r) * kv_heads + h) * head_dim) : (q + (size_t(r) * q_heads + h) * head_dim);
  const bool live = i < half;
  float a = live ? p[i] : 0.0f, bval = live ? p[i + half] : 0.0f;
  const int pos = meta_dev ? meta_dev->pos[slot] : meta.pos[slot];
  MuseDFlashHeadNormRopeDev(a, bval, live, is_k ? kn : qn, i, half, head_dim, eps, theta,
                            pos + t, smem);
  if (live) {
    p[i] = DFlashRoundBf16(a);
    p[i + half] = DFlashRoundBf16(bval);
  }
}

// Grid: (kv_heads, n), Block: 64.
__global__ void __launch_bounds__(64) MuseDFlashCtxKvWriteKernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const uint16_t* __restrict__ kn, int kv_heads, int head_dim, float eps, float theta,
    int window, int pos0, uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float smem[2];
  if (int(blockIdx.y) < int(gridDim.y) - window) return;
  const int h = int(blockIdx.x), r = int(blockIdx.y), i = int(threadIdx.x), half = head_dim >> 1;
  const int kvd = kv_heads * head_dim;
  const bool live = i < half;
  const float* kr = k_in + size_t(r) * kvd + size_t(h) * head_dim;
  const float* vr = v_in + size_t(r) * kvd + size_t(h) * head_dim;
  float a = live ? kr[i] : 0.0f, bval = live ? kr[i + half] : 0.0f;
  const int pos = pos0 + r;
  MuseDFlashHeadNormRopeDev(a, bval, live, kn, i, half, head_dim, eps, theta, pos, smem);
  if (!live) return;
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  k_ring[off + i] = DFlashF32ToBf16(a);
  k_ring[off + i + half] = DFlashF32ToBf16(bval);
  v_ring[off + i] = DFlashF32ToBf16(vr[i]);
  v_ring[off + i + half] = DFlashF32ToBf16(vr[i + half]);
}

// Grid: (kv_heads, max_count, B), Block: 64.
__global__ void __launch_bounds__(64) MuseDFlashCtxKvWriteBatchKernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const uint16_t* __restrict__ kn, int kv_heads, int head_dim, float eps, float theta,
    int window, MuseDFlashCommitMeta8 cmeta, MuseDFlashBatchWriteRings8 rings) {
  __shared__ float smem[2];
  const int h = int(blockIdx.x), r = int(blockIdx.y), b = int(blockIdx.z);
  const int count = cmeta.count[b];
  if (r >= count || r < count - window) return;
  const int i = int(threadIdx.x), half = head_dim >> 1, kvd = kv_heads * head_dim;
  const bool live = i < half;
  const int src_row = cmeta.row0[b] + r;
  const float* kr = k_in + size_t(src_row) * kvd + size_t(h) * head_dim;
  const float* vr = v_in + size_t(src_row) * kvd + size_t(h) * head_dim;
  float a = live ? kr[i] : 0.0f, bval = live ? kr[i + half] : 0.0f;
  const int pos = cmeta.pos0[b] + r;
  MuseDFlashHeadNormRopeDev(a, bval, live, kn, i, half, head_dim, eps, theta, pos, smem);
  if (!live) return;
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  rings.k[b][off + i] = DFlashF32ToBf16(a);
  rings.k[b][off + i + half] = DFlashF32ToBf16(bval);
  rings.v[b][off + i] = DFlashF32ToBf16(vr[i]);
  rings.v[b][off + i + half] = DFlashF32ToBf16(vr[i + half]);
}

__global__ void __launch_bounds__(256) MuseDFlashScatterTapsSlotsKernel(
    const float* __restrict__ src_taps, MuseDFlashTapDsts8 dsts, int n_slots, int feat_width) {
  const int b = int(blockIdx.x);
  if (b >= n_slots || b >= kMaxSlotBatch) return;
  float* dst = dsts.dst[b];
  if (!dst) return;
  const float* src = src_taps + size_t(b) * size_t(feat_width);
  const int n4 = feat_width >> 2;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* s4 = reinterpret_cast<const float4*>(src);
  for (int i = int(threadIdx.x); i < n4; i += 256) d4[i] = s4[i];
}

// Bidirectional sliding-window GQA for DFlash2 (B = 1..8 slots).
// Grid: (q_heads, B * block_size), Block: 32.
__global__ void __launch_bounds__(32) MuseDFlashBlockAttnKernel(
    const float* __restrict__ q, MuseDFlashBatchRings8 rings,
    const float* __restrict__ kb, const float* __restrict__ vb,
    int q_heads, int kv_heads, int head_dim, int block_size, int window,
    MuseDFlashBatchMeta8 meta, float* __restrict__ out,
    const MuseDFlashBatchMeta8* __restrict__ meta_dev = nullptr) {
  const int qh = int(blockIdx.x), r = int(blockIdx.y), lane = int(threadIdx.x);
  const int slot = r / block_size, t = r - slot * block_size;
  const int r_base = slot * block_size;
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim;
  const int per = head_dim >> 5;
  const float scale = rsqrtf(float(head_dim));
  const uint16_t* k_ring = rings.k[slot];
  const uint16_t* v_ring = rings.v[slot];
  const int pos = meta_dev ? meta_dev->pos[slot] : meta.pos[slot];
  const int ctx_rows = meta_dev ? meta_dev->ctx_rows[slot] : meta.ctx_rows[slot];

  float qv[4] = {}, acc[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) qv[j] = q[(size_t(r) * q_heads + qh) * head_dim + lane * per + j];
  }
  float m = -INFINITY, l = 0.0f;
  auto step = [&](float dot_part, const float* vv) {
    const float s = crucible::WaveSum(dot_part) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  const int first = max(pos - ctx_rows, pos + t - window + 1);
  for (int p = first; p < pos; ++p) {
    const size_t off = size_t(p % window) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], DFlashBf16ToF32(k_ring[off + j]), d);
        vv[j] = DFlashBf16ToF32(v_ring[off + j]);
      }
    }
    step(d, vv);
  }
  for (int jrow = 0; jrow < block_size; ++jrow) {
    const size_t off = size_t(r_base + jrow) * kvd + size_t(kvh) * head_dim + size_t(lane) * per;
    float d = 0.0f, vv[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) {
        d = fmaf(qv[j], kb[off + j], d);
        vv[j] = vb[off + j];
      }
    }
    step(d, vv);
  }
  const float inv_l = 1.0f / l;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) out[(size_t(r) * q_heads + qh) * head_dim + lane * per + j] = DFlashRoundBf16(acc[j] * inv_l);
  }
}

__global__ void __launch_bounds__(256) MuseDFlashSiluMulKernel(
    float* __restrict__ gate, const float* __restrict__ up, int n) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i >= n) return;
  const float x = gate[i];
  gate[i] = DFlashRoundBf16((x * MuseSigmoid(x)) * up[i]);
}

__device__ __forceinline__ bool MuseDFlashBetter(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && (bid < 0 || (id >= 0 && id < bid)));
}

__device__ __forceinline__ void MuseDFlashBlockArgmax(float& v, int& id, float* sv, int* si) {
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float ov = __shfl_xor(v, m);
    const int oi = __shfl_xor(id, m);
    if (MuseDFlashBetter(ov, oi, v, id)) {
      v = ov;
      id = oi;
    }
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) {
    sv[wave] = v;
    si[wave] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w) {
      if (MuseDFlashBetter(sv[w], si[w], sv[0], si[0])) {
        sv[0] = sv[w];
        si[0] = si[w];
      }
    }
  }
  __syncthreads();
  v = sv[0];
  id = si[0];
}

// Stage 1 Top-K: Grid (kDFlashTopKChunks=64, rows), Block 256. 13 floats/thread -> 0 VGPR spills!
__global__ void __launch_bounds__(256) MuseDFlashTopKChunkKernel(
    const float* __restrict__ logits, int stride, int n, int k,
    int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int ch = int(blockIdx.x), r = int(blockIdx.y);
  const int chunk = (n + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  const int begin = ch * chunk, end = min(n, begin + chunk);
  const float* row = logits + size_t(r) * stride;
  constexpr int kRegCap = 13;
  const bool use_reg = (end - begin) <= kRegCap * 256;
  float rvals[kRegCap];
  if (use_reg) {
#pragma unroll
    for (int t = 0; t < kRegCap; ++t) {
      const int i = begin + t * 256 + int(threadIdx.x);
      rvals[t] = (i < end) ? row[i] : -INFINITY;
    }
  }
  float prev_v = INFINITY;
  int prev_id = -1;
  bool have_prev = false;
  for (int j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bid = -1;
    if (!have_prev || prev_id >= 0) {
      if (use_reg) {
#pragma unroll
        for (int t = 0; t < kRegCap; ++t) {
          const int i = begin + t * 256 + int(threadIdx.x);
          if (i < end) {
            const float v = rvals[t];
            const bool after = !have_prev || v < prev_v || (v == prev_v && i > prev_id);
            if (after && MuseDFlashBetter(v, i, bv, bid)) {
              bv = v;
              bid = i;
            }
          }
        }
      } else {
        for (int i = begin + int(threadIdx.x); i < end; i += 256) {
          const float v = row[i];
          const bool after = !have_prev || v < prev_v || (v == prev_v && i > prev_id);
          if (after && MuseDFlashBetter(v, i, bv, bid)) {
            bv = v;
            bid = i;
          }
        }
      }
    }
    MuseDFlashBlockArgmax(bv, bid, sv, si);
    if (threadIdx.x == 0) {
      const size_t o = (size_t(r) * kDFlashTopKChunks + ch) * k + j;
      tmp_ids[o] = bid;
      tmp_vals[o] = (bid >= 0) ? bv : -INFINITY;
    }
    prev_v = bv;
    prev_id = bid;
    have_prev = true;
  }
}

__global__ void __launch_bounds__(256) MuseDFlashTopKMergeKernel(
    const int* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int k,
    int* __restrict__ cand_ids, float* __restrict__ unary) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int r = int(blockIdx.x), m = kDFlashTopKChunks * k;
  const int* ids = tmp_ids + size_t(r) * m;
  const float* vals = tmp_vals + size_t(r) * m;
  float prev_v = INFINITY;
  int prev_id = -1;
  bool have_prev = false;
  for (int j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bid = -1;
    for (int i = int(threadIdx.x); i < m && (!have_prev || prev_id >= 0); i += 256) {
      const int id = ids[i];
      const float v = vals[i];
      if (id < 0) continue;
      const bool after = !have_prev || v < prev_v || (v == prev_v && id > prev_id);
      if (after && MuseDFlashBetter(v, id, bv, bid)) {
        bv = v;
        bid = id;
      }
    }
    MuseDFlashBlockArgmax(bv, bid, sv, si);
    if (threadIdx.x == 0) {
      cand_ids[r * k + j] = (bid >= 0) ? bid : 0;
      unary[r * k + j] = (bid >= 0) ? bv : -INFINITY;
    }
    prev_v = bv;
    prev_id = bid;
    have_prev = true;
  }
}

// Grid: (k, B * proposals), Block: 256 (rank <= 256).
__global__ void __launch_bounds__(256) MuseDFlashLatticeKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
    const float* __restrict__ hproj, const int* __restrict__ cand_ids, const float* __restrict__ unary,
    int proposals, int k, int rank, float cap, MuseDFlashBatchMeta8 meta, float* __restrict__ scores,
    const MuseDFlashBatchMeta8* __restrict__ meta_dev = nullptr) {
  __shared__ float smem[8];
  const int p = int(blockIdx.x), idx = int(blockIdx.y), t = int(threadIdx.x);
  const int slot = idx / proposals;
  const int e = idx - slot * proposals;
  const int anchor_tok = meta_dev ? meta_dev->anchor[slot] : meta.anchor[slot];
  const int pred_raw = (e == 0) ? anchor_tok : cand_ids[(idx - 1) * k + p];
  const int pred = (pred_raw >= 0) ? pred_raw : 0;
  const float ph = (t < rank)
                       ? DFlashRoundBf16(DFlashBf16ToF32(pred_cb[size_t(pred) * rank + t]) *
                                         hproj[size_t(idx) * rank + t])
                       : 0.0f;
  for (int c = 0; c < k; ++c) {
    const int cid_raw = cand_ids[idx * k + c];
    const int cid = (cid_raw >= 0) ? cid_raw : 0;
    const float part = (t < rank) ? (ph * DFlashBf16ToF32(succ_cb[size_t(cid) * rank + t])) : 0.0f;
    const float dot = MuseBlockSum256(part, smem);
    if (t == 0) {
      const float raw = unary[idx * k + c] + DFlashRoundBf16(dot);
      scores[(size_t(idx) * k + p) * k + c] = (cap > 0.0f) ? (cap * tanhf(raw / cap)) : raw;
    }
  }
}

// Grid: (B), Block: 32 (1 wave per slot). Greedy or keyed-noise walk over proposals steps.
__global__ void __launch_bounds__(32) MuseDFlashWalkKernel(
    const float* __restrict__ scores, const int* __restrict__ cand_ids,
    int proposals, int k, MuseDFlashBatchMeta8 meta,
    int* __restrict__ path, int* __restrict__ tokens, float* __restrict__ q,
    const MuseDFlashBatchMeta8* __restrict__ meta_dev = nullptr) {
  const int slot = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const float temperature = meta_dev ? meta_dev->temperature[slot] : meta.temperature[slot];
  const uint64_t seed = meta_dev ? meta_dev->seed[slot] : meta.seed[slot];
  // Target verify row e evaluates the token at position r.state.pos + 1 + e (meta.pos[slot] == r.state.pos).
  const uint64_t pos0 = uint64_t(meta_dev ? meta_dev->pos[slot] : meta.pos[slot]) + 1u;
  const size_t row_off = size_t(slot) * size_t(proposals);

  if (temperature > 0.0f) {
    int prev = 0;
    for (int e = 0; e < proposals; ++e) {
      const size_t idx = row_off + e;
      const int id = (lane < k) ? cand_ids[idx * k + lane] : INT_MAX;
      const double u = crucible::sampling::KeyedUniform(seed, pos0 + uint64_t(e), id);
      const float logit = (lane < k) ? scores[(idx * k + prev) * k + lane] : -INFINITY;
      float mx = logit;
      for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d));
      const float weight = expf((logit - mx) / temperature);
      float sum = weight;
      for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
      if (lane < k) q[idx * k + lane] = weight / sum;
      double rate = double(weight) / -log(u);
      int winner = id, rank = lane;
      for (int d = 16; d; d >>= 1) {
        const double other = __shfl_xor(rate, d);
        const int token = __shfl_xor(winner, d), r_o = __shfl_xor(rank, d);
        if (other > rate || (other == rate && token < winner)) {
          rate = other;
          winner = token;
          rank = r_o;
        }
      }
      prev = rank;
      if (lane == 0) {
        path[idx] = rank;
        tokens[idx] = winner;
      }
    }
    return;
  }

  if (lane != 0) return;
  int prev = 0;
  for (int e = 0; e < proposals; ++e) {
    const size_t idx = row_off + e;
    const float* s = scores + (idx * k + prev) * k;
    float* qe = q + idx * k;
    int best = 0;
    for (int c = 1; c < k; ++c) {
      if (s[c] > s[best]) best = c;
    }
    for (int c = 0; c < k; ++c) qe[c] = (c == best) ? 1.0f : 0.0f;
    path[idx] = best;
    tokens[idx] = cand_ids[idx * k + best];
    prev = best;
  }
}

}  // namespace crucible::muse_glimmer
