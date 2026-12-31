// SPDX-License-Identifier: Apache-2.0
// GQA-16 grouped decode attention kernels for Meta Muse-Glimmer-1.5-30B (gfx1151).
// Each 512-thread workgroup stages K/V once per KV head in 16 KiB LDS and serves 16 query heads.
#pragma once

#include "gpu_kernels.h"

namespace crucible::muse_glimmer {

// Key tiles of a GQA-16 workgroup. Each of the 16 waves fetches its rows of the next tile into registers while
// the waves use the current tile in LDS.
template <class Kv>
struct MuseGqa16Tiles {
  static constexpr int kKeys = std::is_same_v<Kv, uint16_t> ? 32 : 16;
  static constexpr int kRows = kKeys / 16;
  MuseKvView<Kv> cache;
  size_t off;
  int dim, wave, lane, end, cap;  // cap is 0 when the cache is not a ring
  int slot;                       // slot of the first key of the tile to fetch
  const Kv *k0, *v0, *k1, *v1;    // keys and values of the first and the last page of the tile to fetch
  MuseKvRows<Kv, kRows> next;

  // Reads the page table one tile early. A range with no keys has no page.
  __device__ __forceinline__ void Locate() {
    if (cap || slot >= end) return;
    const auto head = cache.Page(slot, dim), tail = cache.Page(min(slot + kKeys, end) - 1, dim);
    k0 = head.k;
    v0 = head.v;
    k1 = tail.k;
    v1 = tail.v;
  }

  __device__ __forceinline__ void Fetch(int first) {
    if (first >= end) return;
    const int n = end - first;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int j = i * 16 + wave < n ? i * 16 + wave : 0;
      const int at = cap ? MuseRingSlot(slot, j, cap) : slot + j;
      const bool same_page = at / int(kMuseKvPageTokens) == slot / int(kMuseKvPageTokens);
      const size_t row = size_t(cache.pages ? at % int(kMuseKvPageTokens) : at) * dim + off;
      // Select between sums, not between members: a selected member address keeps the struct in scratch.
      const Kv* k = cap ? cache.k + row : same_page ? k0 + row : k1 + row;
      const Kv* v = cap ? cache.v + row : same_page ? v0 + row : v1 + row;
      next.Fetch(i, k, v);
    }
    slot = cap ? MuseRingSlot(slot, kKeys, cap) : slot + kKeys;
    Locate();
  }
  __device__ __forceinline__ void Stage(Kv (&k)[kKeys][128], Kv (&v)[kKeys][128]) const {
    using Bits = typename MuseKvRows<Kv, kRows>::Bits;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      *reinterpret_cast<Bits*>(&k[i * 16 + wave][lane * 4]) = next.k[i];
      *reinterpret_cast<Bits*>(&v[i * 16 + wave][lane * 4]) = next.v[i];
    }
  }
};

// GQA-16 grouped split-KV decode attention: 16 Wave32 warps share one KV head and stage
// TileK KV rows cooperatively in LDS (16 KiB for BF16 and FP32 -> 2 WGs/CU), cutting global KV reads 16x.
// Preserves exact per-head ascending FMA, MuseWaveSum, __expf, and split boundaries (0-ULP vs MuseAttnSplitKvKernel).
// Grid: (q_heads / 16, splits), Block: 512 (16 waves).
template <class Kv>
__global__ void __launch_bounds__(512) MuseAttnSplitKvGqa16Kernel(
    const float* __restrict__ q, MuseKvView<Kv> cache,
    int q_heads, int kv_heads, float attn_scale,
    int k_min, int k_end, int swa_cap, bool is_full, int splits,
    float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ pos_dev = nullptr, int sliding_window = 0) {
  constexpr int HD = 128;
  constexpr int TileK = MuseGqa16Tiles<Kv>::kKeys;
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

  const int cap = is_full ? 0 : swa_cap;
  MuseGqa16Tiles<Kv> tiles{cache, kv_off, kv_dim, wave, lane, p1, cap, cap ? p0 % cap : p0};
  tiles.Locate();
  tiles.Fetch(p0);
  for (int base = p0; base < p1; base += TileK) {
    const int n_tile = min(TileK, p1 - base);
    tiles.Stage(s_k, s_v);
    tiles.Fetch(base + TileK);
    MuseLocalSync();
    for (int t = 0; t < n_tile; ++t) {
      const float4 kv = LoadKv4(&s_k[t][lane * 4]);
      const float4 vv = LoadKv4(&s_v[t][lane * 4]);
      float d = 0.0f;
      d = fmaf(qv.x, kv.x, d);
      d = fmaf(qv.y, kv.y, d);
      d = fmaf(qv.z, kv.z, d);
      d = fmaf(qv.w, kv.w, d);
      const float sc = MuseWaveSum(d) * attn_scale;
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
    MuseLocalSync();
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
  constexpr int TileK = MuseGqa16Tiles<Kv>::kKeys;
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

  const int cap = is_full ? 0 : swa_cap;
  MuseGqa16Tiles<Kv> tiles{cache, kv_off, kv_dim, wave, lane, k_end, cap, cap ? k_min % cap : k_min};
  tiles.Locate();
  tiles.Fetch(k_min);
  for (int base = k_min; base < k_end; base += TileK) {
    const int n_tile = min(TileK, k_end - base);
    tiles.Stage(s_k, s_v);
    tiles.Fetch(base + TileK);
    MuseLocalSync();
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
      const float sc = MuseWaveSum(d) * attn_scale;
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
    MuseLocalSync();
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
  constexpr int TileK = MuseGqa16Tiles<Kv>::kKeys;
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

  const int cap = is_full ? 0 : swa_cap;
  MuseGqa16Tiles<Kv> tiles{cache, kv_off, kv_dim, wave, lane, k_end, cap, cap ? k_min % cap : k_min};
  tiles.Locate();
  tiles.Fetch(k_min);
  for (int base = k_min; base < k_end; base += TileK) {
    const int n_tile = min(TileK, k_end - base);
    tiles.Stage(s_k, s_v);
    tiles.Fetch(base + TileK);
    MuseLocalSync();
    for (int t = 0; t < n_tile; ++t) {
      const float4 kv = LoadKv4(&s_k[t][lane * 4]);
      const float4 vv = LoadKv4(&s_v[t][lane * 4]);
      float d = 0.0f;
      d = fmaf(qv.x, kv.x, d);
      d = fmaf(qv.y, kv.y, d);
      d = fmaf(qv.z, kv.z, d);
      d = fmaf(qv.w, kv.w, d);
      const float sc = MuseWaveSum(d) * attn_scale;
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
    MuseLocalSync();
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


}  // namespace crucible::muse_glimmer
