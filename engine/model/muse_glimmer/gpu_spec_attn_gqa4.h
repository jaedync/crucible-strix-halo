// SPDX-License-Identifier: Apache-2.0
// Four waves share one KV head. Each wave keeps a 16-row softmax and
// a 16 x 128 output for one query head across the prefix and verify tiles.
#pragma once

#include "gpu_kernels.h"
#include "verify_plan.h"

namespace crucible::muse_glimmer {
namespace spec_gqa4 {

constexpr int kGroupHeads = 4, kQueries = 16, kKeys = 32, kDim = 128;
static_assert(kKeys == dflash::kTreeRows);
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using GqaHalf8 = _Float16 __attribute__((ext_vector_type(8)));

struct alignas(16) Tiles {
  _Float16 q[kGroupHeads][kQueries][kDim];
  union {
    _Float16 k[kKeys][kDim];
    _Float16 v[kDim][kKeys + 8];
  };
  _Float16 prob[kGroupHeads][kQueries][kKeys + 8];
  uint32_t mask[kKeys];
  int8_t depth[kKeys];
};
static_assert(sizeof(Tiles) == 31744 + 160);

// The XOR rotates banks across rows, preserving aligned 128-bit loads.
__device__ __forceinline__ int Swizzle(int row, int col) {
  return col ^ ((row & 7) * 8);
}

__device__ __forceinline__ GemmH16 Fragment(const _Float16* row, int lo, int hi) {
  GemmH16 frag;
  auto* halves = reinterpret_cast<GqaHalf8*>(&frag);
  halves[0] = *reinterpret_cast<const GqaHalf8*>(row + lo);
  halves[1] = *reinterpret_cast<const GqaHalf8*>(row + hi);
  return frag;
}

template <bool Value, class Kv>
__device__ __forceinline__ void LoadTile(Tiles& t, MuseKvView<Kv> cache, int head, int stride,
                                         int start, int count, int cap) {
  const int lane = threadIdx.x & 31;
#pragma unroll 2
  for (int i = threadIdx.x >> 5; i < kKeys; i += kGroupHeads) {
    Half4 h = {};
    if (i < count) {
      const int pos = cap ? (start + i) % cap : start + i;
      const auto row = cache.At(pos, stride);
      const float4 x = LoadKv4((Value ? row.v : row.k) + head + lane * 4);
      h = {(_Float16)x.x, (_Float16)x.y, (_Float16)x.z, (_Float16)x.w};
    }
    if constexpr (Value) {
#pragma unroll
      for (int j = 0; j < 4; ++j) t.v[MuseVtRow(lane * 4 + j)][i] = h[j];
    } else {
      *reinterpret_cast<Half4*>(&t.k[i][Swizzle(i, lane * 4)]) = h;
    }
  }
}

// Preserve the two 64-channel dot products of MuseAttnSpecSlotsWmmaKernel.
// One 16-lane half-wave now owns both halves of a 32-key row.
__device__ __forceinline__ void Scores(const Tiles& t, int wave, int col, GemmF8 (&scores)[2]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    GemmF8 sum[2] = {};
#pragma unroll 1
    for (int d = half * 64; d < half * 64 + 64; d += 16) {
      const int lo = Swizzle(col, d), hi = Swizzle(col, d + 8);
      const auto a = Fragment(t.q[wave][col], lo, hi);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const auto b = Fragment(t.k[16 * i + col], lo, hi);
        sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sum[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) scores[i] = half ? scores[i] + sum[i] : sum[i];
  }
}

__device__ __forceinline__ void Softmax(Tiles& t, int wave, int tile, int live, int pk, int prefix_end,
                                        int window, bool tail, const GemmF8 (&scores)[2],
                                        GemmF8& maxima, GemmF8& sums, GemmF8 (&out)[8]) {
  const int col = threadIdx.x & 15;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = prefill::FragmentRow(z);
    const int query = tile + r;
    const int depth = t.depth[query];
    const uint32_t path = t.mask[query];
    float s[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int key = i * 16 + col;
      const int pos = pk + key;
      const bool visible = tail ? ((path >> key) & 1u) && (!window || depth - t.depth[key] < window)
                                : pos < prefix_end && (!window || pos >= prefix_end + depth - window + 1);
      s[i] = r < live && visible ? scores[i][z] : -INFINITY;
    }
    float peak = fmaxf(s[0], s[1]);
    peak = fmaxf(peak, LaneXor<8>(peak));
    peak = fmaxf(peak, LaneXor<4>(peak));
    peak = fmaxf(peak, LaneXor<2>(peak));
    peak = fmaxf(peak, LaneXor<1>(peak));
    peak = fmaxf(maxima[z], peak);
    const float alpha = sums[z] > 0.0f && peak > -INFINITY ? expf(maxima[z] - peak) : 0.0f;
    float psum[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float p = peak > -INFINITY ? expf(s[i] - peak) : 0.0f;
      t.prob[wave][r][i * 16 + col] = (_Float16)p;
      // MuseWaveSum pairs lanes in ascending XOR order. Add key 16 last.
      psum[i] = p;
      psum[i] += LaneXor<1>(psum[i]);
      psum[i] += LaneXor<2>(psum[i]);
      psum[i] += LaneXor<4>(psum[i]);
      psum[i] += LaneXor<8>(psum[i]);
    }
    maxima[z] = peak;
    sums[z] = sums[z] * alpha + (psum[0] + psum[1]);
#pragma unroll
    for (int u = 0; u < 8; ++u) out[u][z] *= alpha;
  }
}

}  // namespace spec_gqa4

template <class Kv>
__global__ void __launch_bounds__(128) MuseAttnSpecSlotsGqa4Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    SlotKvViews8<Kv> caches, SlotKvViews8<Kv> stages,
    SlotMeta8 meta, int rows_per_slot, int q_heads, int kv_heads, float attn_scale,
    int sliding_window, bool is_full, bool bf16_act, float* __restrict__ out,
    const dflash::TreePaths* __restrict__ trees, const SlotMeta8* __restrict__ meta_dev) {
  using namespace spec_gqa4;
  __shared__ Tiles t;
  const int slot = blockIdx.y, tile = blockIdx.z * kQueries;
  const auto& layout = meta_dev ? *meta_dev : meta;
  const int pos = layout.pos[slot], cap = layout.swa_cap[slot];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
  const int h = blockIdx.x * kGroupHeads + wave;
  const int kv = (blockIdx.x * kGroupHeads / (q_heads / kv_heads)) * kDim;
  const int stride = kv_heads * kDim;
  const int row0 = layout.Base(slot, rows_per_slot) + tile;
  rows_per_slot = layout.Rows(slot, rows_per_slot);
  const int live = min(kQueries, rows_per_slot - tile);
  if (tid < kKeys) {
    const uint32_t path = trees ? trees[slot].mask[tid] : (0xffffffffu >> (31 - tid));
    // Shorter batched trees pad with root copies and a zero mask.
    t.mask[tid] = tid < rows_per_slot ? (path ? path : 1u) : 0u;
    t.depth[tid] = trees ? trees[slot].depth[tid] : int8_t(tid);
  }
#pragma unroll 2
  for (int r = 0; r < kQueries; ++r) {
    Half4 x = {};
    if (r < live) {
      const size_t off = (size_t(row0 + r) * q_heads + h) * kDim + lane * 4;
      const float4 f = *reinterpret_cast<const float4*>(q + off);
      x = {(_Float16)(f.x * attn_scale), (_Float16)(f.y * attn_scale),
           (_Float16)(f.z * attn_scale), (_Float16)(f.w * attn_scale)};
    }
    *reinterpret_cast<Half4*>(&t.q[wave][r][Swizzle(r, lane * 4)]) = x;
  }
  GemmF8 acc[8] = {}, sums = {}, maxima;
#pragma unroll
  for (int z = 0; z < 8; ++z) maxima[z] = -INFINITY;

  // Keep the speculative keys in their own tile, even for a short prefix.
  const int first = is_full ? 0 : max(0, pos - sliding_window + 1);
  const int prefix_tiles = (pos - first + kKeys - 1) / kKeys;
  for (int i = 0; i <= prefix_tiles; ++i) {
    const bool tail = i == prefix_tiles;
    const int pk = first + i * kKeys;
    const int count = tail ? rows_per_slot : pos - pk;
    const int start = tail ? (is_full ? pos : 0) : pk;
    const int ring = is_full || tail ? 0 : cap;
    const auto cache = tail && !is_full ? stages.slot[slot] : caches.slot[slot];
    LoadTile<false>(t, cache, kv, stride, start, count, ring);
    __syncthreads();
    GemmF8 scores[2];
    Scores(t, wave, col, scores);
    __syncthreads();  // All waves must finish K before the same space holds V.
    LoadTile<true>(t, cache, kv, stride, start, count, ring);
    Softmax(t, wave, tile, live, pk, pos, is_full ? 0 : sliding_window, tail, scores, maxima, sums, acc);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kKeys; j += 16) {
      const auto a = Fragment(t.prob[wave][col], j, j + 8);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const auto b = Fragment(t.v[MuseVtRow(16 * u + col)], j, j + 8);
        acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[u]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = prefill::FragmentRow(z);
    if (r >= live) continue;
    const float inv = 1.0f / sums[z];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const size_t off = (size_t(row0 + r) * q_heads + h) * kDim + 16 * u + col;
      const float val = MuseMaybeBf16(acc[u][z] * inv, bf16_act);
      out[off] = MuseMaybeBf16(val * MuseSigmoid(gate[off]), bf16_act);
    }
  }
}

}  // namespace crucible::muse_glimmer
