// SPDX-License-Identifier: Apache-2.0
// Streaming cutoff-filtered FP16 DSA index scoring and compact top-k merge for long contexts (> 16K).
// Preserves exact bit-for-bit ID lists of launch_dsa_panel_select_f16 while eliminating per-window
// full win_scores DRAM write+read traffic on windows 1..W-1 and 6-pass DRAM reads on window 0.
#pragma once

#include "dsa.h"
#include "native_select_fp8.h"
#if defined(__HIPCC__) || defined(__HIP__)
#include "native_select.h"
#endif

#include <array>

namespace crucible::nemochonk::kernels::native_select_stream {

using dsa_detail::kStreamMaxQueries;
using dsa_detail::kStreamWindowF16;
using dsa_detail::RadixCut;
using dsa_detail::StreamSelectMeta;
using native_select_fp8::FilteredCand;
using native_select_fp8::kCandCap;
using native_select_fp8::kFilterQueryTiles;
using native_select_fp8::kKStripTiles;

// Window score slice cap (512 * 16384 * 4 B = 32 MiB, reused across 512-query slices for Window 0
// and rare overflow fallback). Filtered streaming batches process up to 1024 queries at once inside
// 80.02 MiB <= 84 MiB (kDsaFrontBytes), halving retained-key DRAM passes across long contexts.
inline constexpr int kWinScoreMaxQueries = kStreamMaxQueries;
inline constexpr int kFilteredMaxQueries = 1024;
inline constexpr int kFilteredWindowF16 = kStreamWindowF16;

// Direct-FP8 streaming batching places kept_keys/kept_ids/meta inside freed a->retained (48.25 MiB)
// and win_scores/cand_buf/cand_counts/any_overflow inside kDsaFrontBytes (84 MiB).
inline constexpr int kFilteredFp8MaxQueries = 2048;
inline constexpr int kFilteredFp8ContextCrossover = 49152;
inline constexpr int kFilteredFp8SinglePassMaxQ = kWinScoreMaxQueries + 128;
inline constexpr size_t kFilteredFp8OverflowBytes = 16u;

inline constexpr int FilteredFp8BatchQueries(int context) noexcept {
  return context > kFilteredFp8ContextCrossover ? kFilteredFp8MaxQueries : kFilteredMaxQueries;
}

inline constexpr size_t FilteredFp8RetainedBytes(int queries, int k = kDsaTopK) noexcept {
  if (queries <= 0 || k <= 0) return 0;
  return size_t(queries) * size_t(k) * sizeof(uint32_t) +
         size_t(queries) * size_t(k) * sizeof(int) +
         size_t(queries) * sizeof(StreamSelectMeta);
}

inline constexpr size_t FilteredFp8FixedScratchBytes(int queries) noexcept {
  if (queries <= 0) return 0;
  const size_t cand_bytes = size_t(queries) * size_t(kCandCap) * sizeof(FilteredCand);
  const size_t count_bytes = (size_t(queries) * sizeof(uint32_t) + 15u) & ~size_t(15u);
  return kFilteredFp8OverflowBytes + cand_bytes + count_bytes;
}

inline constexpr int FilteredFp8WinQueries(int queries, int window, size_t scratch_bytes) noexcept {
  if (queries <= 0 || window <= 0) return 0;
  const size_t fixed = FilteredFp8FixedScratchBytes(queries);
  if (scratch_bytes <= fixed) return 0;
  const size_t fit = (scratch_bytes - fixed) / (size_t(window) * sizeof(float));
  if (fit == 0) return 0;
  if (fit >= size_t(queries)) return queries;
  const int max_fit = int(fit);
  const int cap = max_fit >= 32 ? (max_fit & ~31) : (max_fit & ~3);
  if (cap < 4) return 0;
  const int slices = (queries + cap - 1) / cap;
  const int balanced = (queries + slices - 1) / slices;
  if (cap >= 32) {
    const int aligned32 = (balanced + 31) & ~31;
    if (aligned32 <= cap) return aligned32;
  }
  const int aligned4 = (balanced + 3) & ~3;
  return aligned4 <= cap ? aligned4 : cap;
}

inline constexpr size_t FilteredFp8ScratchBytes(int queries, int window = kStreamWindowF16) noexcept {
  if (queries <= 0 || window <= 0) return 0;
  const int win_q = queries <= kFilteredFp8SinglePassMaxQ
                        ? queries
                        : (queries <= kFilteredMaxQueries ? kWinScoreMaxQueries : 256);
  return FilteredFp8FixedScratchBytes(queries) + size_t(win_q) * size_t(window) * sizeof(float);
}

// Scratch layout inside Tiles() front (kDsaFrontBytes = 84 MiB):
//   [win_scores: min(queries, 512) * window * 4 B] (32 MiB at 512 x 16384)
//   [kept_keys:  queries * k * 4 B]                ( 8 MiB at 1024 x 2048, single-buffer in-place)
//   [kept_ids:   queries * k * 4 B]                ( 8 MiB at 1024 x 2048, single-buffer in-place)
//   [meta:       queries * 16 B]                   (16 KiB)
//   [cand_buf:   queries * kCandCap * 8 B]         (32 MiB at 1024 x 4096)
//   [cand_counts:queries * 4 B]                    ( 4 KiB)
// Total = 80.02 MiB <= 84 MiB.
inline constexpr size_t FilteredStreamScratchBytes(int queries, int k = kDsaTopK,
                                                   int window = kStreamWindowF16) {
  if (queries <= 0 || k <= 0 || window <= 0) return 0;
  const int win_q = queries < kWinScoreMaxQueries ? queries : kWinScoreMaxQueries;
  const size_t scores_bytes = size_t(win_q) * size_t(window) * sizeof(float);
  const size_t kept_keys_bytes = size_t(queries) * size_t(k) * sizeof(uint32_t);
  const size_t kept_ids_bytes = size_t(queries) * size_t(k) * sizeof(int);
  const size_t meta_bytes = size_t(queries) * sizeof(StreamSelectMeta);
  const size_t cand_bytes = size_t(queries) * size_t(kCandCap) * sizeof(FilteredCand);
  const size_t count_bytes = size_t(queries) * sizeof(uint32_t);
  return scores_bytes + kept_keys_bytes + kept_ids_bytes + meta_bytes + cand_bytes + count_bytes;
}

#if defined(__HIPCC__) || defined(__HIP__)
using dsa_detail::DsaU32x4;
using dsa_detail::F16x16;
using dsa_detail::F8;
using dsa_detail::IndexPanelF16;

namespace detail {

__device__ __forceinline__ unsigned WaveMinU32(unsigned x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor(x, d, 32));
  return x;
}

__device__ __forceinline__ unsigned BlockMinU32(unsigned x, unsigned* tails) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  x = WaveMinU32(x);
  if (lane == 0) tails[wave] = x;
  __syncthreads();
  unsigned out = tails[0];
#pragma unroll
  for (unsigned w = 1; w < 8; ++w) out = min(out, tails[w]);
  __syncthreads();
  return out;
}

// Register-resident single-pass initial window top-k initializer (works for any win_start >= 0).
// Reads each score once into registers and initializes kept_keys0, kept_ids0, meta, and cand_counts.
template <int Blocks>
__global__ void __launch_bounds__(256)
    SelectWindow0Init(const float* __restrict__ win_scores, int win_stride, int win_start, int win_end,
                      DsaBatch batch, int k, uint32_t* __restrict__ kept_keys0, int* __restrict__ kept_ids0,
                      StreamSelectMeta* __restrict__ meta, uint32_t* __restrict__ cand_counts,
                      uint32_t* __restrict__ any_overflow = nullptr) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x;
  if (any_overflow && r == 0 && !tid) {
    any_overflow[0] = 0u;
    any_overflow[1] = 0u;
  }
  const int n = max(0, min(batch.visible(r), win_end) - win_start);
  const float* row_scores = win_scores + size_t(r) * size_t(win_stride);
  uint32_t* dst_keys = kept_keys0 + size_t(r) * size_t(k);
  int* dst_ids = kept_ids0 + size_t(r) * size_t(k);
  if (n <= 0) {
    for (int i = tid; i < k; i += 256) dst_ids[i] = -1;
    if (!tid) {
      meta[r] = {0u, 0, 0, 0};
      cand_counts[r] = 0u;
    }
    return;
  }

  DsaU32x4 raw[Blocks];
#pragma unroll
  for (int b = 0; b < Blocks; ++b) raw[b] = native_select::detail::LoadScores(row_scores, 1024 * b + 4 * tid, n);
  using Column = unsigned __attribute__((ext_vector_type(Blocks)));
  Column keys[4];
#pragma unroll
  for (int b = 0; b < Blocks; ++b)
#pragma unroll
    for (int z = 0; z < 4; ++z)
      keys[z][b] = 1024 * b + 4 * tid + z < n ? dsa_detail::score_key(__uint_as_float(raw[b][z])) : 0u;

  unsigned pivot = 0, mask = 0, need = n > k ? unsigned(k) : 0u;
#pragma unroll 1
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    const unsigned first = pivot ? pivot : 1u, range = (pivot | ~mask) - first;
#pragma unroll
    for (int b = 0; b < Blocks; ++b)
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const unsigned key = keys[z][b];
        if (key - first <= range) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
      }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = dsa_detail::exclusive(count, tails, total);
    if (__builtin_amdgcn_readfirstlane(total) < need) {
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need)
      cut = dsa_detail::radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    __syncthreads();
    pivot = __builtin_amdgcn_readfirstlane(cut.pivot);
    need = __builtin_amdgcn_readfirstlane(cut.need);
    mask |= 255u << shift;
  }

  const unsigned tie_key = pivot ? pivot : ~0u;
  unsigned greater = 0, equal = 0, local_min = 0xffffffffu;
#pragma unroll 1
  for (int b = 0; b < Blocks; ++b) {
    unsigned flags = 0, total;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      flags += unsigned(key > pivot) | (unsigned(key == tie_key) << 16);
    }
    const unsigned prior = dsa_detail::exclusive(flags, tails, total);
    unsigned above = greater + (prior & 65535u), ties = equal + (prior >> 16);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      const bool wins = key > pivot, tie = key == tie_key;
      if (wins || (tie && ties < need)) {
        const unsigned idx = above + (ties < need ? ties : need);
        dst_keys[idx] = key;
        dst_ids[idx] = win_start + 1024 * b + 4 * tid + z;
        local_min = min(local_min, key);
      }
      above += wins;
      ties += tie;
    }
    greater += total & 65535u;
    equal += total >> 16;
  }
  const unsigned used = greater + (equal < need ? equal : need);
  for (unsigned i = used + unsigned(tid); i < unsigned(k); i += 256) dst_ids[i] = -1;
  const unsigned min_key = (used == unsigned(k)) ? BlockMinU32(local_min, tails) : 0u;
  if (!tid) {
    meta[r] = {min_key, int(used), 0, 0};
    cand_counts[r] = 0u;
  }
}

using native_select_fp8::detail::DsaU32x12;
using native_select_fp8::detail::DsaU32x32;
using native_select_fp8::detail::ZeroDotShift;

struct KeyTilePrefetch {
  DsaU32x4 lo, hi;
  float scale;
};

__device__ __forceinline__ KeyTilePrefetch PrefetchTwoKeyTiles(
    const IndexPanelF16* __restrict__ keys, int k_cur, int max_ktile, int key_start, int key_end) {
  const int tid = int(threadIdx.x);
  const int kt = tid >> 7;
  const int jj = (tid >> 4) & 7;
  const int ll = tid & 15;
  const F16x16 v = keys[min(k_cur + kt, max_ktile)].data[jj][ll];
  KeyTilePrefetch out{};
  __builtin_memcpy(&out.lo, &v, 16);
  __builtin_memcpy(&out.hi, reinterpret_cast<const char*>(&v) + 16, 16);
  if (tid < 32) {
    const int skt = tid >> 4;
    const int sll = tid & 15;
    const int kp = key_start + (k_cur + skt) * 16 + sll;
    out.scale = kp < key_end ? keys[min(k_cur + skt, max_ktile)].scale[sll] : 0.0f;
  }
  return out;
}

__device__ __forceinline__ void StoreTwoKeyTilesLds(
    const KeyTilePrefetch& p, DsaU32x4 s_k[2][8][2][16], float s_scale[2][16]) {
  const int tid = int(threadIdx.x);
  const int kt = tid >> 7;
  const int jj = (tid >> 4) & 7;
  const int ll = tid & 15;
  s_k[kt][jj][0][ll] = p.lo;
  s_k[kt][jj][1][ll] = p.hi;
  if (tid < 32) s_scale[tid >> 4][tid & 15] = p.scale;
}

struct KeyPairOps {
  DsaU32x32 r;

  __device__ __forceinline__ void Load(const DsaU32x4 s_k[2][8][2][16], int j, int lane) {
    const DsaU32x4 a0 = s_k[0][j][0][lane], a1 = s_k[0][j][1][lane];
    const DsaU32x4 b0 = s_k[1][j][0][lane], b1 = s_k[1][j][1][lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r[2 + i] = a0[i];
      r[6 + i] = a1[i];
      r[10 + i] = b0[i];
      r[14 + i] = b1[i];
    }
    asm volatile("" : "+v"(r));
  }
  __device__ __forceinline__ F16x16 K0() const {
    return __builtin_bit_cast(F16x16, __builtin_shufflevector(r, r, 2, 3, 4, 5, 6, 7, 8, 9));
  }
  __device__ __forceinline__ F16x16 K1() const {
    return __builtin_bit_cast(F16x16, __builtin_shufflevector(r, r, 10, 11, 12, 13, 14, 15, 16, 17));
  }
};

// Q-stationary 32 Q x 256 K double-buffered LDS FP16 WMMA scorer (8 Q-tiles x 16 K-tiles per block).
// Keeps all 8 Q fragments and query weights in registers across 8 K-steps of 32 keys, skips causal-masked
// key steps, and preserves exact bit-for-bit accumulation order of PanelIndexScoresF16.
template <bool WindowLocal = false>
__global__ void __launch_bounds__(256)
    PanelIndexScoresF16Tiled(const DsaIndexQuery* __restrict__ query,
                             const IndexPanelF16* __restrict__ keys,
                             const IndexPanelF16* __restrict__ queries,
                             float* __restrict__ scores, DsaBatch batch,
                             int key_start, int key_end, int score_stride = 0) {
  __shared__ DsaU32x4 s_k[2][2][8][2][16];
  __shared__ float s_scale[2][2][16];

  const int first_qt = int(blockIdx.x) * 8;
  const int k_strip_base = int(blockIdx.y) * kKStripTiles;
  const int score_key_tiles = (key_end - key_start + 15) / 16;
  const int rem_tiles = score_key_tiles - k_strip_base;
  if (rem_tiles <= 0) return;
  const int strip_steps = min(kKStripTiles / 2, (rem_tiles + 1) / 2);
  const int max_ktile = score_key_tiles - 1;

  const int last_q = min(batch.queries - 1, (first_qt + 8) * 4 - 1);
  const int max_vis_wg = batch.visible(last_q);
  const int vis_tiles = max(0, (min(max_vis_wg, key_end) - key_start + 15) / 16);
  const int vis_steps = min(strip_steps, max(0, (vis_tiles - k_strip_base + 1) / 2));

  const int w = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 15;
  const int half = (int(threadIdx.x) >> 4) & 1;
  const int q_wave = first_qt + w;
  const int max_qtile = (batch.queries - 1) / 4;
  const int stride = WindowLocal ? score_stride : batch.context;

  int r_id[2], r_vis[2];
  float wv[2][4];
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r = q_wave * 4 + pair * 2 + half;
    r_id[pair] = r;
    if (r < batch.queries) {
      r_vis[pair] = batch.visible(r);
#pragma unroll
      for (int h = 0; h < 4; ++h) wv[pair][h] = query[r].weight[h];
    } else {
      r_vis[pair] = 0;
#pragma unroll
      for (int h = 0; h < 4; ++h) wv[pair][h] = 0.0f;
    }
  }

  if (vis_steps > 0) {
    F16x16 q_reg[8];
    const IndexPanelF16* q_panel = queries + min(q_wave, max_qtile);
#pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = q_panel->data[j][lane];

    StoreTwoKeyTilesLds(PrefetchTwoKeyTiles(keys, k_strip_base, max_ktile, key_start, key_end), s_k[0], s_scale[0]);
    dsa_detail::panel_barrier();
    KeyTilePrefetch pref{};
    if (vis_steps > 1) pref = PrefetchTwoKeyTiles(keys, k_strip_base + 2, max_ktile, key_start, key_end);

#pragma unroll 1
    for (int step = 0, buf = 0; step < vis_steps; ++step, buf ^= 1) {
      const int k_cur = k_strip_base + step * 2;
      F8 dot0 = ZeroDotShift(), dot1 = ZeroDotShift();
      KeyPairOps k_ops;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        k_ops.Load(s_k[buf], j, lane);
        dot0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[j], k_ops.K0(), dot0);
        dot1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[j], k_ops.K1(), dot1);
        __builtin_amdgcn_sched_barrier(0);
      }

      const int p0 = key_start + k_cur * 16 + lane;
      const int p1 = key_start + (k_cur + 1) * 16 + lane;
      const float sc0 = s_scale[buf][0][lane], sc1 = s_scale[buf][1][lane];
      const int col0 = WindowLocal ? (p0 - key_start) : p0;
      const int col1 = WindowLocal ? (p1 - key_start) : p1;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int r = r_id[pair];
        if (r >= batch.queries) continue;
        const int vis = r_vis[pair];
        if (p0 < key_end) {
          float s0 = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) s0 += fmaxf(0.0f, dot0[pair * 4 + h]) * wv[pair][h];
          scores[size_t(r) * size_t(stride) + size_t(col0)] = p0 < vis ? s0 * sc0 : -dsa_detail::inf;
        }
        if (p1 < key_end) {
          float s1 = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) s1 += fmaxf(0.0f, dot1[pair * 4 + h]) * wv[pair][h];
          scores[size_t(r) * size_t(stride) + size_t(col1)] = p1 < vis ? s1 * sc1 : -dsa_detail::inf;
        }
      }

      if (step + 1 < vis_steps) {
        StoreTwoKeyTilesLds(pref, s_k[buf ^ 1], s_scale[buf ^ 1]);
        dsa_detail::panel_barrier();
        if (step + 2 < vis_steps)
          pref = PrefetchTwoKeyTiles(keys, k_strip_base + (step + 2) * 2, max_ktile, key_start, key_end);
      }
    }
  }

  for (int step = vis_steps; step < strip_steps; ++step) {
    const int k_cur = k_strip_base + step * 2;
    const int p0 = key_start + k_cur * 16 + lane;
    const int p1 = key_start + (k_cur + 1) * 16 + lane;
    const int col0 = WindowLocal ? (p0 - key_start) : p0;
    const int col1 = WindowLocal ? (p1 - key_start) : p1;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = r_id[pair];
      if (r >= batch.queries) continue;
      if (p0 < key_end) scores[size_t(r) * size_t(stride) + size_t(col0)] = -dsa_detail::inf;
      if (p1 < key_end) scores[size_t(r) * size_t(stride) + size_t(col1)] = -dsa_detail::inf;
    }
  }
}

// Q-stationary 32 Q x 256 K double-buffered LDS FP16 WMMA filtered scorer for window [key_start, key_end).
// Emits ONLY candidates beating meta[r].cutoff (strict '>' forward, '>=' in reverse order for lower-ID ties).
// Zero Q reloads and zero weight/meta reloads across all 256 keys of a strip.
template <bool ReverseOrder = false>
__global__ void __launch_bounds__(256)
    PanelIndexScoresF16Filtered(const DsaIndexQuery* __restrict__ query,
                                const IndexPanelF16* __restrict__ keys,
                                const IndexPanelF16* __restrict__ queries,
                                DsaBatch batch, int k, int key_start, int key_end,
                                const StreamSelectMeta* __restrict__ meta,
                                FilteredCand* __restrict__ cand_buf,
                                uint32_t* __restrict__ cand_counts) {
  const int first_qt = int(blockIdx.x) * 8;
  const int k_strip_base = int(blockIdx.y) * kKStripTiles;
  const int last_q = min(batch.queries - 1, (first_qt + 8) * 4 - 1);
  const int max_vis_wg = batch.visible(last_q);
  const int score_key_tiles = (key_end - key_start + 15) / 16;
  const int vis_tiles = (min(max_vis_wg, key_end) - key_start + 15) / 16;
  const int rem_tiles = min(score_key_tiles, vis_tiles) - k_strip_base;
  if (rem_tiles <= 0) return;
  const int strip_steps = min(kKStripTiles / 2, (rem_tiles + 1) / 2);
  const int max_ktile = score_key_tiles - 1;

  __shared__ DsaU32x4 s_k[2][2][8][2][16];
  __shared__ float s_scale[2][2][16];

  const int w = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 15;
  const int half = (int(threadIdx.x) >> 4) & 1;
  const int q_wave = first_qt + w;
  const int max_qtile = (batch.queries - 1) / 4;

  F16x16 q_reg[8];
  const IndexPanelF16* q_panel = queries + min(q_wave, max_qtile);
#pragma unroll
  for (int j = 0; j < 8; ++j) q_reg[j] = q_panel->data[j][lane];

  int r_id[2], r_vis[2];
  uint32_t r_cut[2];
  bool r_full[2];
  float wv[2][4];
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int r = q_wave * 4 + pair * 2 + half;
    r_id[pair] = r;
    if (r < batch.queries) {
      r_vis[pair] = batch.visible(r);
      const StreamSelectMeta m = meta[r];
      r_cut[pair] = m.cutoff;
      r_full[pair] = (m.count == k);
#pragma unroll
      for (int h = 0; h < 4; ++h) wv[pair][h] = query[r].weight[h];
    } else {
      r_vis[pair] = 0;
      r_cut[pair] = 0xffffffffu;
      r_full[pair] = true;
#pragma unroll
      for (int h = 0; h < 4; ++h) wv[pair][h] = 0.0f;
    }
  }

  StoreTwoKeyTilesLds(PrefetchTwoKeyTiles(keys, k_strip_base, max_ktile, key_start, key_end), s_k[0], s_scale[0]);
  dsa_detail::panel_barrier();
  KeyTilePrefetch pref{};
  if (strip_steps > 1) pref = PrefetchTwoKeyTiles(keys, k_strip_base + 2, max_ktile, key_start, key_end);

#pragma unroll 1
  for (int step = 0, buf = 0; step < strip_steps; ++step, buf ^= 1) {
    const int k_cur = k_strip_base + step * 2;
    F8 dot0 = ZeroDotShift(), dot1 = ZeroDotShift();
    KeyPairOps k_ops;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      k_ops.Load(s_k[buf], j, lane);
      dot0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[j], k_ops.K0(), dot0);
      dot1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[j], k_ops.K1(), dot1);
      __builtin_amdgcn_sched_barrier(0);
    }

    const int p0 = key_start + k_cur * 16 + lane;
    const int p1 = key_start + (k_cur + 1) * 16 + lane;
    const float sc0 = s_scale[buf][0][lane], sc1 = s_scale[buf][1][lane];
    const uint32_t lid0 = uint32_t(p0 - key_start), lid1 = uint32_t(p1 - key_start);

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = r_id[pair];
      bool qual0 = false, qual1 = false;
      uint32_t key0 = 0u, key1 = 0u;
      if (r < batch.queries) {
        const int vis = r_vis[pair];
        const uint32_t cut = r_cut[pair];
        const bool full = r_full[pair];
        if (p0 < key_end && p0 < vis) {
          float s0 = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) s0 += fmaxf(0.0f, dot0[pair * 4 + h]) * wv[pair][h];
          key0 = dsa_detail::score_key(s0 * sc0);
          qual0 = (key0 != 0u) && (!full || (ReverseOrder ? (key0 >= cut) : (key0 > cut)));
        }
        if (p1 < key_end && p1 < vis) {
          float s1 = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) s1 += fmaxf(0.0f, dot1[pair * 4 + h]) * wv[pair][h];
          key1 = dsa_detail::score_key(s1 * sc1);
          qual1 = (key1 != 0u) && (!full || (ReverseOrder ? (key1 >= cut) : (key1 > cut)));
        }
      }
      const uint64_t b0 = __ballot(qual0), b1 = __ballot(qual1);
      const unsigned m0 = half ? unsigned((b0 >> 16) & 0xffffu) : unsigned(b0 & 0xffffu);
      const unsigned m1 = half ? unsigned((b1 >> 16) & 0xffffu) : unsigned(b1 & 0xffffu);
      if (m0 | m1) {
        const unsigned c0 = __popc(m0), tot = c0 + __popc(m1);
        const unsigned r0 = __popc(m0 & ((1u << lane) - 1u));
        const unsigned r1 = c0 + __popc(m1 & ((1u << lane) - 1u));
        unsigned base = 0u;
        if (lane == 0) base = atomicAdd(&cand_counts[r], tot);
        base = __shfl(base, half ? 16 : 0, 32);
        FilteredCand* dst = cand_buf + size_t(r) * size_t(kCandCap);
        if (qual0 && base + r0 < unsigned(kCandCap)) dst[base + r0] = {key0, lid0};
        if (qual1 && base + r1 < unsigned(kCandCap)) dst[base + r1] = {key1, lid1};
      }
    }

    if (step + 1 < strip_steps) {
      StoreTwoKeyTilesLds(pref, s_k[buf ^ 1], s_scale[buf ^ 1]);
      dsa_detail::panel_barrier();
      if (step + 2 < strip_steps)
        pref = PrefetchTwoKeyTiles(keys, k_strip_base + (step + 2) * 2, max_ktile, key_start, key_end);
    }
  }
}

// Device-only overflow fallback: returns immediately (~2 us) when no query in this X-block overflowed kCandCap.
// Computes exact win_scores ONLY for queries where cand_counts[r] > kCandCap.
__global__ void __launch_bounds__(256)
    PanelIndexScoresF16Overflow(const DsaIndexQuery* __restrict__ query,
                                const IndexPanelF16* __restrict__ keys,
                                const IndexPanelF16* __restrict__ queries,
                                float* __restrict__ win_scores, DsaBatch batch,
                                int key_start, int key_end, int score_stride,
                                const uint32_t* __restrict__ cand_counts) {
  constexpr int kQT = kFilterQueryTiles;
  const int first = blockIdx.x * kQT;
  __shared__ unsigned any_ov;
  if (threadIdx.x == 0) any_ov = 0u;
  __syncthreads();
  if (threadIdx.x < kQT * 4) {
    const int r = first * 4 + int(threadIdx.x);
    if (r < batch.queries && cand_counts[r] > unsigned(kCandCap)) any_ov = 1u;
  }
  __syncthreads();
  if (!any_ov) return;

  const int tile = int(blockIdx.y) * 8 + int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x) & 15;
  const int half = (int(threadIdx.x) >> 4) & 1;
  if (tile * 16 >= key_end - key_start) return;
  const int p = key_start + tile * 16 + lane;
  const int max_qtile = (batch.queries - 1) / 4;
  F8 dot[kQT] = {};
#pragma unroll 2
  for (int j = 0; j < 8; ++j) {
    const F16x16 k_frag = keys[tile].data[j][lane];
#pragma unroll
    for (int t = 0; t < kQT; ++t) {
      const F16x16 q_frag = queries[min(first + t, max_qtile)].data[j][lane];
      dot[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag, k_frag, dot[t]);
    }
  }
  if (p >= key_end) return;
  const float page_scale = keys[tile].scale[lane];
#pragma unroll
  for (int t = 0; t < kQT; ++t) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = (first + t) * 4 + pair * 2 + half;
      if (r >= batch.queries || cand_counts[r] <= unsigned(kCandCap)) continue;
      float score = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) score += fmaxf(0.0f, dot[t][pair * 4 + h]) * query[r].weight[h];
      score *= page_scale;
      win_scores[size_t(r) * size_t(score_stride) + size_t(p - key_start)] =
          p < batch.visible(r) ? score : -dsa_detail::inf;
    }
  }
}

// Prefix-sum popcounts of a Words-word (Words*32-bit) local_id bitmask into word_off[Words].
template <int Words>
__device__ __forceinline__ unsigned PrefixSumMask(const unsigned* mask, unsigned* word_off, unsigned* tails) {
  static_assert(Words % 256 == 0);
  const int tid = threadIdx.x;
  unsigned running = 0u;
#pragma unroll
  for (int base = 0; base < Words; base += 256) {
    unsigned tot = 0u;
    const unsigned p = dsa_detail::exclusive(__popc(mask[base + tid]), tails, tot);
    word_off[base + tid] = running + p;
    running += tot;
  }
  __syncthreads();
  return running;
}

// Find the exact local_id threshold for the `rem_eq`-th lowest set bit in `eq_mask[Words]`.
template <int Words>
__device__ __forceinline__ uint32_t FindTieLidCutoff(const unsigned* eq_mask, const unsigned* word_off,
                                                     unsigned rem_eq) {
  static_assert(Words % 256 == 0);
  const int tid = threadIdx.x;
  __shared__ uint32_t found;
  if (tid == 0) found = 0xffffffffu;
  __syncthreads();
#pragma unroll
  for (int base = 0; base < Words; base += 256) {
    const int word_idx = base + tid;
    const unsigned word = eq_mask[word_idx];
    const unsigned cnt = __popc(word);
    const unsigned prior = word_off[word_idx];
    if (prior < rem_eq && prior + cnt >= rem_eq) {
      unsigned need = rem_eq - prior;
      unsigned w = word;
      int bit = 0;
      while (need > 0u) {
        bit = __ffs(w) - 1;
        w &= w - 1u;
        --need;
      }
      found = uint32_t(word_idx * 32 + bit);
    }
  }
  __syncthreads();
  return found;
}

struct MergeResult {
  unsigned emitted;
  unsigned local_min;
};

// Rare overflow fallback (cand_counts[r] > kCandCap): exact radix select directly from win_scores[r].
template <bool ReverseOrder = false>
__device__ __forceinline__ MergeResult MergeOverflowFromScores(
    const float* __restrict__ row_scores, int local_n, int win_start, int k, int old_count, uint32_t old_cutoff,
    const uint32_t (&old_keys)[8], const int (&old_ids)[8], uint32_t* __restrict__ dst_keys,
    int* __restrict__ dst_ids, unsigned* bins, unsigned* tails, RadixCut& cut) {
  const int tid = threadIdx.x;
  const bool full = (old_count == k);
  unsigned pivot = 0, mask = 0, need = unsigned(k);
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const unsigned key = old_keys[b];
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    for (int i = tid; i < local_n; i += 256) {
      const unsigned key = dsa_detail::score_key(row_scores[i]);
      const bool beats = !full || (ReverseOrder ? (key >= old_cutoff) : (key > old_cutoff));
      if (key && beats && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = dsa_detail::exclusive(count, tails, total);
    if (total < need) { pivot = need = 0; break; }
    if (prior < need && prior + count >= need)
      cut = dsa_detail::radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    __syncthreads();
    pivot = cut.pivot;
    need = cut.need;
    mask |= 255u << shift;
  }
  unsigned greater = 0, equal = 0, local_min = 0xffffffffu;
  auto emit_old = [&] {
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      if (b * 256 >= old_count) break;
      const unsigned key = old_keys[b];
      const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
      unsigned total;
      const unsigned prior = dsa_detail::exclusive<true>(flags, tails, total);
      const unsigned eq = equal + (prior >> 16);
      if (key > pivot || (key && key == pivot && eq < need)) {
        const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
        dst_keys[out_idx] = key;
        dst_ids[out_idx] = old_ids[b];
        local_min = min(local_min, key);
      }
      greater += total & 65535u;
      equal += total >> 16;
      if (greater + (equal < need ? equal : need) == unsigned(k)) break;
    }
  };
  auto emit_new = [&] {
    for (int base = 0; base < local_n; base += 256) {
      const int i = base + tid;
      unsigned key = i < local_n ? dsa_detail::score_key(row_scores[i]) : 0u;
      if (full && (ReverseOrder ? (key < old_cutoff) : (key <= old_cutoff))) key = 0u;
      const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
      unsigned total;
      const unsigned prior = dsa_detail::exclusive<true>(flags, tails, total);
      const unsigned eq = equal + (prior >> 16);
      if (key > pivot || (key && key == pivot && eq < need)) {
        const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
        dst_keys[out_idx] = key;
        dst_ids[out_idx] = win_start + i;
        local_min = min(local_min, key);
      }
      greater += total & 65535u;
      equal += total >> 16;
      if (greater + (equal < need ? equal : need) == unsigned(k)) break;
    }
  };
  if constexpr (ReverseOrder) {
    emit_new();
    if (greater + (equal < need ? equal : need) < unsigned(k)) emit_old();
  } else {
    emit_old();
    if (greater + (equal < need ? equal : need) < unsigned(k)) emit_new();
  }
  return {greater + (equal < need ? equal : need), local_min};
}

// Fast path when all surviving old items + all qualifying new candidates fit within k.
template <int Words, bool ReverseOrder = false>
__device__ __forceinline__ MergeResult MergeSmallCandidates(
    const FilteredCand* __restrict__ row_cand, int cand_n, int win_start, int old_count,
    const uint32_t (&old_keys)[8], const int (&old_ids)[8], uint32_t* __restrict__ dst_keys,
    int* __restrict__ dst_ids, unsigned* lid_mask, unsigned* word_off, unsigned* tails) {
  const int tid = threadIdx.x;
  unsigned local_min = 0xffffffffu;
#pragma unroll
  for (int base = 0; base < Words; base += 256) lid_mask[base + tid] = 0u;
  __syncthreads();
  for (int i = tid; i < cand_n; i += 256) {
    const uint32_t lid = row_cand[i].local_id;
    atomicOr(&lid_mask[lid >> 5], 1u << (lid & 31u));
  }
  __syncthreads();
  const unsigned new_emitted = PrefixSumMask<Words>(lid_mask, word_off, tails);
  const int new_off = ReverseOrder ? 0 : old_count;
  const int old_off = ReverseOrder ? int(new_emitted) : 0;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int i = b * 256 + tid;
    if (i < old_count) {
      dst_keys[old_off + i] = old_keys[b];
      dst_ids[old_off + i] = old_ids[b];
      local_min = min(local_min, old_keys[b]);
    }
  }
  for (int i = tid; i < cand_n; i += 256) {
    const FilteredCand c = row_cand[i];
    const unsigned w = c.local_id >> 5;
    const unsigned bit = c.local_id & 31u;
    const unsigned pos = word_off[w] + __popc(lid_mask[w] & ((1u << bit) - 1u));
    dst_keys[new_off + int(pos)] = c.key;
    dst_ids[new_off + int(pos)] = win_start + int(c.local_id);
    local_min = min(local_min, c.key);
  }
  return {unsigned(old_count) + new_emitted, local_min};
}

// Exact radix selection over register-resident old_keys ++ row_cand[0..cand_n), emitting strictly ascending IDs.
template <int Words, bool ReverseOrder = false>
__device__ __forceinline__ MergeResult MergeRadixCandidates(
    const FilteredCand* __restrict__ row_cand, int cand_n, int win_start, int k, int old_count,
    const uint32_t (&old_keys)[8], const int (&old_ids)[8], uint32_t* __restrict__ dst_keys,
    int* __restrict__ dst_ids, unsigned* bins, unsigned* lid_mask, unsigned* word_off, unsigned* tails,
    RadixCut& cut) {
  const int tid = threadIdx.x;
  unsigned pivot = 0, mask = 0, need = unsigned(k);
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const unsigned key = old_keys[b];
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    for (int i = tid; i < cand_n; i += 256) {
      const unsigned key = row_cand[i].key;
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = dsa_detail::exclusive(count, tails, total);
    if (total < need) { pivot = need = 0; break; }
    if (prior < need && prior + count >= need)
      cut = dsa_detail::radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    __syncthreads();
    pivot = cut.pivot;
    need = cut.need;
    mask |= 255u << shift;
  }

  if constexpr (!ReverseOrder) {
    unsigned greater = 0, equal = 0, local_min = 0xffffffffu;
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      if (b * 256 >= old_count) break;
      const unsigned key = old_keys[b];
      const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
      unsigned total;
      const unsigned prior = dsa_detail::exclusive<true>(flags, tails, total);
      const unsigned eq = equal + (prior >> 16);
      if (key > pivot || (key && key == pivot && eq < need)) {
        const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
        dst_keys[out_idx] = key;
        dst_ids[out_idx] = old_ids[b];
        local_min = min(local_min, key);
      }
      greater += total & 65535u;
      equal += total >> 16;
      if (greater + (equal < need ? equal : need) == unsigned(k)) break;
    }
    const unsigned old_emitted = greater + (equal < need ? equal : need);
    unsigned new_emitted = 0u;
    if (old_emitted < unsigned(k)) {
      const unsigned rem_eq = (equal < need) ? (need - equal) : 0u;
      uint32_t tie_lid_max = 0u;
      if (rem_eq > 0u) {
#pragma unroll
        for (int base = 0; base < Words; base += 256) lid_mask[base + tid] = 0u;
        __syncthreads();
        for (int i = tid; i < cand_n; i += 256) {
          const FilteredCand c = row_cand[i];
          if (c.key == pivot) atomicOr(&lid_mask[c.local_id >> 5], 1u << (c.local_id & 31u));
        }
        __syncthreads();
        (void)PrefixSumMask<Words>(lid_mask, word_off, tails);
        tie_lid_max = FindTieLidCutoff<Words>(lid_mask, word_off, rem_eq);
      }
#pragma unroll
      for (int base = 0; base < Words; base += 256) lid_mask[base + tid] = 0u;
      __syncthreads();
      for (int i = tid; i < cand_n; i += 256) {
        const FilteredCand c = row_cand[i];
        if ((c.key > pivot) || (rem_eq > 0u && c.key == pivot && c.local_id <= tie_lid_max))
          atomicOr(&lid_mask[c.local_id >> 5], 1u << (c.local_id & 31u));
      }
      __syncthreads();
      new_emitted = PrefixSumMask<Words>(lid_mask, word_off, tails);
      for (int i = tid; i < cand_n; i += 256) {
        const FilteredCand c = row_cand[i];
        if ((c.key > pivot) || (rem_eq > 0u && c.key == pivot && c.local_id <= tie_lid_max)) {
          const unsigned w = c.local_id >> 5, bit = c.local_id & 31u;
          const unsigned pos = word_off[w] + __popc(lid_mask[w] & ((1u << bit) - 1u));
          dst_keys[old_emitted + pos] = c.key;
          dst_ids[old_emitted + pos] = win_start + int(c.local_id);
          local_min = min(local_min, c.key);
        }
      }
    }
    return {old_emitted + new_emitted, local_min};
  } else {
    // ReverseOrder: every new ID < every old ID -> new ties win before old ties and new IDs come first.
    unsigned new_eq_total = 0u;
    uint32_t tie_lid_max = 0u;
    if (need > 0u) {
#pragma unroll
      for (int base = 0; base < Words; base += 256) lid_mask[base + tid] = 0u;
      __syncthreads();
      for (int i = tid; i < cand_n; i += 256) {
        const FilteredCand c = row_cand[i];
        if (c.key == pivot) atomicOr(&lid_mask[c.local_id >> 5], 1u << (c.local_id & 31u));
      }
      __syncthreads();
      new_eq_total = PrefixSumMask<Words>(lid_mask, word_off, tails);
      if (new_eq_total > need) tie_lid_max = FindTieLidCutoff<Words>(lid_mask, word_off, need);
      else tie_lid_max = 0xffffffffu;
    }
    const unsigned take_new_eq = new_eq_total < need ? new_eq_total : need;
    const unsigned old_need = need - take_new_eq;
#pragma unroll
    for (int base = 0; base < Words; base += 256) lid_mask[base + tid] = 0u;
    __syncthreads();
    for (int i = tid; i < cand_n; i += 256) {
      const FilteredCand c = row_cand[i];
      if ((c.key > pivot) || (take_new_eq > 0u && c.key == pivot && c.local_id <= tie_lid_max))
        atomicOr(&lid_mask[c.local_id >> 5], 1u << (c.local_id & 31u));
    }
    __syncthreads();
    const unsigned new_emitted = PrefixSumMask<Words>(lid_mask, word_off, tails);
    unsigned local_min = 0xffffffffu;
    for (int i = tid; i < cand_n; i += 256) {
      const FilteredCand c = row_cand[i];
      if ((c.key > pivot) || (take_new_eq > 0u && c.key == pivot && c.local_id <= tie_lid_max)) {
        const unsigned w = c.local_id >> 5, bit = c.local_id & 31u;
        const unsigned pos = word_off[w] + __popc(lid_mask[w] & ((1u << bit) - 1u));
        dst_keys[pos] = c.key;
        dst_ids[pos] = win_start + int(c.local_id);
        local_min = min(local_min, c.key);
      }
    }
    unsigned greater = 0, equal = 0;
    if (new_emitted < unsigned(k)) {
#pragma unroll 1
      for (int b = 0; b < 8; ++b) {
        if (b * 256 >= old_count) break;
        const unsigned key = old_keys[b];
        const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
        unsigned total;
        const unsigned prior = dsa_detail::exclusive<true>(flags, tails, total);
        const unsigned eq = equal + (prior >> 16);
        if (key > pivot || (key && key == pivot && eq < old_need)) {
          const unsigned out_idx = new_emitted + greater + (prior & 65535u) + (eq < old_need ? eq : old_need);
          dst_keys[out_idx] = key;
          dst_ids[out_idx] = old_ids[b];
          local_min = min(local_min, key);
        }
        greater += total & 65535u;
        equal += total >> 16;
        if (new_emitted + greater + (equal < old_need ? equal : old_need) == unsigned(k)) break;
      }
    }
    return {new_emitted + greater + (equal < old_need ? equal : old_need), local_min};
  }
}

// Single-buffer in-place register-resident merge of filtered candidates into running exact top-k.
// Resets cand_counts[r] = 0u before returning, eliminating per-window hipMemsetAsync launches.
template <int Words, bool InlineOverflow = true, bool ReverseOrder = false>
__global__ void __launch_bounds__(256)
    MergeFilteredWindow(const float* __restrict__ win_scores, int win_stride, int win_start, int win_end,
                        DsaBatch batch, int k, uint32_t* __restrict__ kept_keys_base,
                        int* __restrict__ kept_ids_base, StreamSelectMeta* __restrict__ meta,
                        const FilteredCand* __restrict__ cand_buf, uint32_t* __restrict__ cand_counts,
                        uint32_t* __restrict__ next_overflow = nullptr) {
  __shared__ unsigned bins[256], tails[8], lid_mask[Words], word_off[Words];
  __shared__ RadixCut cut;

  const int tid = threadIdx.x, r = blockIdx.x;
  if (next_overflow && r == 0 && !tid) *next_overflow = 0u;
  const uint32_t raw_cnt = cand_counts[r];
  if (raw_cnt == 0u) return;
  if constexpr (!InlineOverflow) {
    if (raw_cnt > unsigned(kCandCap)) return;
  }

  const StreamSelectMeta m = meta[r];
  uint32_t* dst_keys = kept_keys_base + size_t(r) * size_t(k);
  int* dst_ids = kept_ids_base + size_t(r) * size_t(k);

  uint32_t old_keys[8];
  int old_ids[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int idx = b * 256 + tid;
    old_keys[b] = idx < m.count ? dst_keys[idx] : 0u;
    old_ids[b] = idx < m.count ? dst_ids[idx] : -1;
  }

  MergeResult res{};
  if (InlineOverflow && raw_cnt > unsigned(kCandCap)) {
    const int local_n = min(batch.visible(r), win_end) - win_start;
    const float* row_scores = win_scores + size_t(r) * size_t(win_stride);
    res = MergeOverflowFromScores<ReverseOrder>(row_scores, local_n, win_start, k, m.count, m.cutoff, old_keys,
                                                old_ids, dst_keys, dst_ids, bins, tails, cut);
  } else {
    const int cand_n = int(raw_cnt);
    const FilteredCand* row_cand = cand_buf + size_t(r) * size_t(kCandCap);
    if (m.count + cand_n <= k) {
      res = MergeSmallCandidates<Words, ReverseOrder>(row_cand, cand_n, win_start, m.count, old_keys, old_ids,
                                                      dst_keys, dst_ids, lid_mask, word_off, tails);
    } else {
      res = MergeRadixCandidates<Words, ReverseOrder>(row_cand, cand_n, win_start, k, m.count, old_keys, old_ids,
                                                      dst_keys, dst_ids, bins, lid_mask, word_off, tails, cut);
    }
  }

  for (int i = int(res.emitted) + tid; i < k; i += 256) dst_ids[i] = -1;
  const unsigned min_key = (res.emitted == unsigned(k)) ? BlockMinU32(res.local_min, tails) : 0u;
  if (!tid) {
    meta[r] = {min_key, int(res.emitted), 0, 0};
    cand_counts[r] = 0u;
  }
}

// Overflow-only pass 2 merge with 1-scalar-load fast-exit when *any_overflow == 0u.
template <bool ReverseOrder = false>
__global__ void __launch_bounds__(256)
    MergeOverflowOnly(const float* __restrict__ win_scores, int win_stride, int win_start, int win_end,
                      DsaBatch batch, int k, uint32_t* __restrict__ kept_keys_base,
                      int* __restrict__ kept_ids_base, StreamSelectMeta* __restrict__ meta,
                      uint32_t* __restrict__ cand_counts, const uint32_t* __restrict__ any_overflow) {
  if (!__builtin_amdgcn_readfirstlane(*any_overflow)) return;
  const int tid = threadIdx.x, r = blockIdx.x;
  if (cand_counts[r] <= unsigned(kCandCap)) return;

  __shared__ unsigned bins[256], tails[8];
  __shared__ RadixCut cut;
  const StreamSelectMeta m = meta[r];
  uint32_t* dst_keys = kept_keys_base + size_t(r) * size_t(k);
  int* dst_ids = kept_ids_base + size_t(r) * size_t(k);
  uint32_t old_keys[8];
  int old_ids[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int idx = b * 256 + tid;
    old_keys[b] = idx < m.count ? dst_keys[idx] : 0u;
    old_ids[b] = idx < m.count ? dst_ids[idx] : -1;
  }
  const int local_n = min(batch.visible(r), win_end) - win_start;
  const float* row_scores = win_scores + size_t(r) * size_t(win_stride);
  const MergeResult res = MergeOverflowFromScores<ReverseOrder>(
      row_scores, local_n, win_start, k, m.count, m.cutoff, old_keys, old_ids,
      dst_keys, dst_ids, bins, tails, cut);
  for (int i = int(res.emitted) + tid; i < k; i += 256) dst_ids[i] = -1;
  const unsigned min_key = (res.emitted == unsigned(k)) ? BlockMinU32(res.local_min, tails) : 0u;
  if (!tid) {
    meta[r] = {min_key, int(res.emitted), 0, 0};
    cand_counts[r] = 0u;
  }
}

inline hipError_t LaunchWindow0InitFp8(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                       const IndexPanelF16* packed_queries, float* win_scores, int width,
                                       int win_q, int win_start, int win_end, DsaBatch batch, int k,
                                       uint32_t* kept_keys, int* kept_ids, StreamSelectMeta* meta,
                                       uint32_t* cand_counts, uint32_t* any_overflow, hipStream_t stream) {
  const int key_tiles = (win_end - win_start + 15) / 16;
  for (int q_off = 0; q_off < batch.queries; q_off += win_q) {
    const int sub_q = std::min(win_q, batch.queries - q_off);
    DsaBatch sub = batch;
    sub.queries = sub_q;
    sub.first = batch.first + q_off;
    const int sub_q_tiles = (sub_q + 3) / 4;
    const dim3 init_grid((sub_q_tiles + 7) / 8, (key_tiles + kKStripTiles - 1) / kKStripTiles);
    native_select_fp8::PanelIndexScoresFp8Tiled<true><<<init_grid, 256, 0, stream>>>(
        query + q_off, pages, packed_queries + q_off / 4, win_scores, sub, win_start, win_end, width);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    uint32_t* ov_init = (q_off == 0) ? any_overflow : nullptr;
    if (win_end - win_start <= 8192) {
      SelectWindow0Init<8><<<sub_q, 256, 0, stream>>>(
          win_scores, width, win_start, win_end, sub, k, kept_keys + size_t(q_off) * k,
          kept_ids + size_t(q_off) * k, meta + q_off, cand_counts + q_off, ov_init);
    } else {
      SelectWindow0Init<16><<<sub_q, 256, 0, stream>>>(
          win_scores, width, win_start, win_end, sub, k, kept_keys + size_t(q_off) * k,
          kept_ids + size_t(q_off) * k, meta + q_off, cand_counts + q_off, ov_init);
    }
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

template <bool ReverseOrder>
inline hipError_t LaunchFilteredStepFp8(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                        const IndexPanelF16* packed_queries, float* win_scores, int width,
                                        int win_q, int start, int score_end, DsaBatch batch, int k,
                                        uint32_t* kept_keys, int* kept_ids, StreamSelectMeta* meta,
                                        FilteredCand* cand_buf, uint32_t* cand_counts,
                                        uint32_t* cur_overflow, uint32_t* next_overflow, hipStream_t stream) {
  const int queries = (batch.queries + 3) / 4;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  const int score_keys_tiles = (score_end - start + 15) / 16;
  const dim3 tiled_grid((queries + 7) / 8, (score_keys_tiles + kKStripTiles - 1) / kKStripTiles);
  native_select_fp8::PanelIndexScoresFp8Filtered<ReverseOrder><<<tiled_grid, 256, 0, stream>>>(
      query, pages, packed_queries, batch, k, start, score_end, meta, cand_buf, cand_counts, cur_overflow);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;

  // Pass 1: merge all non-overflow queries in one launch and clear the ping-pong flag for the next window.
  MergeFilteredWindow<512, false, ReverseOrder><<<batch.queries, 256, 0, stream>>>(
      nullptr, 0, start, score_end, batch, k, kept_keys, kept_ids, meta, cand_buf, cand_counts, next_overflow);
  status = hipGetLastError();
  if (status != hipSuccess) return status;

  // Pass 2: overflow fallback per win_q slice; exits in 1 scalar load when *cur_overflow == 0u.
  for (int q_off = 0; q_off < batch.queries; q_off += win_q) {
    const int sub_q = std::min(win_q, batch.queries - q_off);
    DsaBatch sub = batch;
    sub.queries = sub_q;
    sub.first = batch.first + q_off;
    const int sub_q_tiles = (sub_q + 3) / 4;
    const dim3 ov_grid((sub_q_tiles + tiles - 1) / tiles, (score_keys_tiles + 7) / 8);
    native_select_fp8::PanelIndexScoresFp8Overflow<<<ov_grid, 256, 0, stream>>>(
        query + q_off, pages, packed_queries + q_off / 4, win_scores, sub, start, score_end, width,
        cand_counts + q_off, cur_overflow);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    MergeOverflowOnly<ReverseOrder><<<sub_q, 256, 0, stream>>>(
        win_scores, width, start, score_end, sub, k, kept_keys + size_t(q_off) * k,
        kept_ids + size_t(q_off) * k, meta + q_off, cand_counts + q_off, cur_overflow);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

inline hipError_t LaunchWindow0Init(const DsaIndexQuery* query, const IndexPanelF16* packed_keys,
                                    const IndexPanelF16* packed_queries, float* win_scores, int width,
                                    int win_start, int win_end, DsaBatch batch, int k,
                                    uint32_t* kept_keys, int* kept_ids, StreamSelectMeta* meta,
                                    uint32_t* cand_counts, hipStream_t stream) {
  const int key_tiles = (win_end - win_start + 15) / 16;
  for (int q_off = 0; q_off < batch.queries; q_off += kWinScoreMaxQueries) {
    const int sub_q = std::min(kWinScoreMaxQueries, batch.queries - q_off);
    DsaBatch sub = batch;
    sub.queries = sub_q;
    sub.first = batch.first + q_off;
    const int sub_q_tiles = (sub_q + 3) / 4;
    const dim3 init_grid((sub_q_tiles + 7) / 8, (key_tiles + kKStripTiles - 1) / kKStripTiles);
    PanelIndexScoresF16Tiled<true><<<init_grid, 256, 0, stream>>>(
        query + q_off, packed_keys, packed_queries + q_off / 4, win_scores, sub, win_start, win_end, width);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (win_end - win_start <= 8192) {
      SelectWindow0Init<8><<<sub_q, 256, 0, stream>>>(
          win_scores, width, win_start, win_end, sub, k, kept_keys + size_t(q_off) * k,
          kept_ids + size_t(q_off) * k, meta + q_off, cand_counts + q_off);
    } else {
      SelectWindow0Init<16><<<sub_q, 256, 0, stream>>>(
          win_scores, width, win_start, win_end, sub, k, kept_keys + size_t(q_off) * k,
          kept_ids + size_t(q_off) * k, meta + q_off, cand_counts + q_off);
    }
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

template <bool ReverseOrder>
inline hipError_t LaunchFilteredStep(const DsaIndexQuery* query, const IndexPanelF16* packed_keys,
                                     const IndexPanelF16* packed_queries, float* win_scores, int width,
                                     int start, int score_end, DsaBatch batch, int k,
                                     uint32_t* kept_keys, int* kept_ids, StreamSelectMeta* meta,
                                     FilteredCand* cand_buf, uint32_t* cand_counts, hipStream_t stream) {
  const int queries = (batch.queries + 3) / 4;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  const int score_keys_tiles = (score_end - start + 15) / 16;
  const dim3 tiled_grid((queries + 7) / 8, (score_keys_tiles + kKStripTiles - 1) / kKStripTiles);
  PanelIndexScoresF16Filtered<ReverseOrder><<<tiled_grid, 256, 0, stream>>>(
      query, packed_keys, packed_queries, batch, k, start, score_end, meta, cand_buf, cand_counts);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  for (int q_off = 0; q_off < batch.queries; q_off += kWinScoreMaxQueries) {
    const int sub_q = std::min(kWinScoreMaxQueries, batch.queries - q_off);
    DsaBatch sub = batch;
    sub.queries = sub_q;
    sub.first = batch.first + q_off;
    const int sub_q_tiles = (sub_q + 3) / 4;
    const dim3 ov_grid((sub_q_tiles + tiles - 1) / tiles, (score_keys_tiles + 7) / 8);
    PanelIndexScoresF16Overflow<<<ov_grid, 256, 0, stream>>>(
        query + q_off, packed_keys, packed_queries + q_off / 4, win_scores, sub, start, score_end, width,
        cand_counts + q_off);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    MergeFilteredWindow<512, true, ReverseOrder><<<sub_q, 256, 0, stream>>>(
        win_scores, width, start, score_end, sub, k, kept_keys + size_t(q_off) * k,
        kept_ids + size_t(q_off) * k, meta + q_off, cand_buf + size_t(q_off) * kCandCap,
        cand_counts + q_off);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

}  // namespace detail

// Drop-in bit-exact replacement for launch_dsa_panel_select_f16 with cutoff-filtered streaming windows.
inline hipError_t LaunchPanelSelectFilteredF16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                               DsaBatch batch, int k, IndexPanelF16* panels,
                                               bool pack_keys, void* select_scratch, size_t select_scratch_bytes,
                                               int** out_ids, hipStream_t stream,
                                               int key_window = kStreamWindowF16,
                                               IndexPanelF16* retained = nullptr) {
  if (!batch.valid() || k <= 0 || k > kDsaTopK) return hipErrorInvalidValue;
  if (key_window <= 0 || key_window > kStreamWindowF16 || (key_window & 15)) return hipErrorInvalidValue;
  if (!out_ids) return hipErrorInvalidValue;
  if (!batch.queries) { *out_ids = nullptr; return hipSuccess; }
  if (!select_scratch || (reinterpret_cast<uintptr_t>(select_scratch) & 15u)) return hipErrorInvalidValue;
  if (!batch.context) {
    const size_t need_ids = size_t(batch.queries) * size_t(k) * sizeof(int);
    if (select_scratch_bytes < need_ids) return hipErrorInvalidValue;
    auto* ids0 = static_cast<int*>(select_scratch);
    *out_ids = ids0;
    dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(nullptr, ids0, batch, k);
    return hipGetLastError();
  }
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !panels) return hipErrorInvalidValue;
  const int width = key_window < batch.context ? key_window : batch.context;
  if (!pack_keys && !retained && width < batch.context) return hipErrorInvalidValue;
  const size_t need_bytes = FilteredStreamScratchBytes(batch.queries, k, width);
  if (select_scratch_bytes < need_bytes) {
    return launch_dsa_panel_select_f16(query, pages, batch, k, panels, pack_keys, select_scratch,
                                       select_scratch_bytes, out_ids, stream, key_window, retained);
  }

  const int win_q = std::min(batch.queries, kWinScoreMaxQueries);
  auto* win_scores = static_cast<float*>(select_scratch);
  const size_t scores_floats = size_t(win_q) * size_t(width);
  auto* kept_keys = reinterpret_cast<uint32_t*>(win_scores + scores_floats);
  const size_t kept_count = size_t(batch.queries) * size_t(k);
  auto* kept_ids = reinterpret_cast<int*>(kept_keys + kept_count);
  auto* meta = reinterpret_cast<StreamSelectMeta*>(kept_ids + kept_count);
  auto* cand_buf = reinterpret_cast<FilteredCand*>(meta + batch.queries);
  auto* cand_counts = reinterpret_cast<uint32_t*>(cand_buf + size_t(batch.queries) * size_t(kCandCap));
  *out_ids = kept_ids;

  const int max_visible = batch.visible(batch.queries - 1);
  const int scan_end = max_visible < batch.context ? max_visible : batch.context;
  const int pack_limit =
      !pack_keys ? scan_end
                 : (retained ? std::min(batch.context, dsa_detail::kRetainedKeysF16)
                             : (width == batch.context ? batch.context : scan_end));
  const int loop_end = std::max(scan_end, pack_limit);

  if (scan_end <= 0) {
    detail::SelectWindow0Init<8><<<batch.queries, 256, 0, stream>>>(
        win_scores, width, 0, 0, batch, k, kept_keys, kept_ids, meta, cand_counts);
    const auto status = hipGetLastError();
    if (status != hipSuccess || pack_limit <= 0) return status;
  }

  // Pack all retained keys (once per Attend pass) + queries (once per batch) in a single launch when retained.
  const int queries = (batch.queries + 3) / 4;
  auto* packed_queries = panels + (width + 15) / 16;
  bool packed_q = false;
  const bool all_retained = retained != nullptr && dsa_detail::retain_window_f16(scan_end);
  if (retained != nullptr && pack_limit > 0) {
    const int retain_end = std::min(batch.context, dsa_detail::kRetainedKeysF16);
    const int key_tiles = pack_keys ? (retain_end + 15) / 16 : 0;
    const int q_blocks = scan_end > 0 ? queries : 0;
    if (key_tiles + q_blocks > 0) {
      dsa_detail::PackIndexPanelsF16<<<key_tiles + q_blocks, 128, 0, stream>>>(
          query, pages, retained, packed_queries, batch, key_tiles, 0, retain_end);
      const auto status = hipGetLastError();
      if (status != hipSuccess) return status;
      if (q_blocks) packed_q = true;
    }
    if (scan_end <= 0) return hipSuccess;
  }

  // Recent-first window order when keys are retained: initialize cutoff from the most recent window
  // where every query has >= k visible keys (exploiting LLM recency bias to filter >90% of older keys).
  if (all_retained && scan_end > width) {
    const int vis0 = std::min(batch.visible(0), scan_end);
    int init_start = ((std::max(1, vis0) - 1) / width) * width;
    if (init_start > 0 && (vis0 - init_start) < k) init_start -= width;
    const int init_end = std::min(init_start + width, scan_end);
    auto status = detail::LaunchWindow0Init(
        query, retained + init_start / 16, packed_queries, win_scores, width, init_start, init_end,
        batch, k, kept_keys, kept_ids, meta, cand_counts, stream);
    if (status != hipSuccess) return status;

    // 1. Any trailing windows strictly above init_end (forward order, IDs > init_end).
    for (int s = init_end; s < scan_end; s += width) {
      const int e = std::min(s + width, scan_end);
      status = detail::LaunchFilteredStep<false>(
          query, retained + s / 16, packed_queries, win_scores, width, s, e,
          batch, k, kept_keys, kept_ids, meta, cand_buf, cand_counts, stream);
      if (status != hipSuccess) return status;
    }
    // 2. Older 16K windows strictly below init_start (reverse order; stays well below kCandCap=4096).
    for (int e = init_start; e > 0;) {
      const int s = std::max(0, e - width);
      status = detail::LaunchFilteredStep<true>(
          query, retained + s / 16, packed_queries, win_scores, width, s, e,
          batch, k, kept_keys, kept_ids, meta, cand_buf, cand_counts, stream);
      if (status != hipSuccess) return status;
      e = s;
    }
    return hipSuccess;
  }

  for (int start = 0; start < loop_end; start += width) {
    const int full_end = std::min(start + width, batch.context);
    const bool keep = retained && dsa_detail::retain_window_f16(full_end);
    const bool reusable = keep || (!retained && width == batch.context);
    const bool score_win = (start < scan_end);
    const int score_end = std::min(start + width, scan_end);
    const int pack_end = (pack_keys && reusable) ? full_end : score_end;
    if (!score_win && !(pack_keys && reusable)) break;

    auto* packed_keys = keep ? retained + start / 16 : panels;
    if (!keep) {
      const int pack_keys_tiles = (pack_end - start + 15) / 16;
      const int count = dsa_detail::pack_window_f16(pack_keys, retained != nullptr, full_end) ? pack_keys_tiles : 0;
      const int q_blocks = (score_win && !packed_q) ? queries : 0;
      if (count + q_blocks) {
        dsa_detail::PackIndexPanelsF16<<<count + q_blocks, 128, 0, stream>>>(
            query, pages, packed_keys, packed_queries, batch, count, start, pack_end);
        const auto status = hipGetLastError();
        if (status != hipSuccess) return status;
        if (q_blocks) packed_q = true;
      }
    }
    if (!score_win) continue;

    if (start == 0) {
      const auto status = detail::LaunchWindow0Init(
          query, packed_keys, packed_queries, win_scores, width, start, score_end,
          batch, k, kept_keys, kept_ids, meta, cand_counts, stream);
      if (status != hipSuccess) return status;
    } else {
      const auto status = detail::LaunchFilteredStep<false>(
          query, packed_keys, packed_queries, win_scores, width, start, score_end,
          batch, k, kept_keys, kept_ids, meta, cand_buf, cand_counts, stream);
      if (status != hipSuccess) return status;
    }
  }
  return hipSuccess;
}

// Drop-in Q-stationary 32 Q x 256 K tiled replacement for native_select::LaunchCausalScores (context <= 16K).
inline hipError_t LaunchCausalScoresTiled(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores,
                                          DsaBatch batch, IndexPanelF16* panels, bool pack_keys,
                                          hipStream_t stream) {
  if (!batch.valid() || batch.first < 0 || batch.queries <= 0 || batch.context <= 0) return hipErrorInvalidValue;
  if (!query || !scores || !panels || (!pages && (!batch.idx_segs || !batch.page_ids))) return hipErrorInvalidValue;
  const int all_keys = (batch.context + 15) / 16, query_tiles = (batch.queries + 3) / 4;
  const int packed = pack_keys ? all_keys : 0;
  auto* packed_queries = panels + all_keys;
  dsa_detail::PackIndexPanelsF16<<<packed + query_tiles, 128, 0, stream>>>(
      query, pages, panels, packed_queries, batch, packed, 0, batch.context);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const DsaBatch seen = native_select::CausalBatch(batch);
  const int seen_tiles = (seen.context + 15) / 16;
  const dim3 grid((query_tiles + 7) / 8, (seen_tiles + kKStripTiles - 1) / kKStripTiles);
  detail::PanelIndexScoresF16Tiled<false><<<grid, 256, 0, stream>>>(
      query, panels, packed_queries, scores, seen, 0, seen.context);
  return hipGetLastError();
}

// Direct-FP8 cutoff-filtered streaming selection with recent-first ordering to 1,048,576 context,
// zero key packing, adaptive win_q, and scalar overflow fast-skip.
// Stores kept_keys/kept_ids/meta in retained_storage (a->retained) and win_scores/cand_buf/cand_counts/
// any_overflow in select_scratch (kDsaFrontBytes). packed_queries requires ceil(batch.queries/4) panels.
inline hipError_t LaunchPanelSelectFilteredFp8(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                               DsaBatch batch, int k, IndexPanelF16* packed_queries,
                                               void* select_scratch, size_t select_scratch_bytes,
                                               void* retained_storage, size_t retained_storage_bytes,
                                               int** out_ids, hipStream_t stream,
                                               int key_window = kStreamWindowF16) {
  if (!batch.valid() || k <= 0 || k > kDsaTopK) return hipErrorInvalidValue;
  if (key_window <= 0 || key_window > kStreamWindowF16 || (key_window & 31)) return hipErrorInvalidValue;
  if (!out_ids) return hipErrorInvalidValue;
  if (!batch.queries) { *out_ids = nullptr; return hipSuccess; }
  if (!select_scratch || (reinterpret_cast<uintptr_t>(select_scratch) & 15u)) return hipErrorInvalidValue;
  if (!retained_storage || (reinterpret_cast<uintptr_t>(retained_storage) & 15u)) return hipErrorInvalidValue;
  if (!batch.context) {
    const size_t need_ids = size_t(batch.queries) * size_t(k) * sizeof(int);
    if (retained_storage_bytes < need_ids) return hipErrorInvalidValue;
    auto* ids0 = static_cast<int*>(retained_storage);
    *out_ids = ids0;
    dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(nullptr, ids0, batch, k);
    return hipGetLastError();
  }
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !packed_queries) return hipErrorInvalidValue;
  if (retained_storage_bytes < FilteredFp8RetainedBytes(batch.queries, k)) return hipErrorInvalidValue;
  const int width = key_window < batch.context ? key_window : batch.context;
  const int win_q = FilteredFp8WinQueries(batch.queries, width, select_scratch_bytes);
  if (win_q <= 0) return hipErrorInvalidValue;

  auto* kept_keys = static_cast<uint32_t*>(retained_storage);
  const size_t kept_count = size_t(batch.queries) * size_t(k);
  auto* kept_ids = reinterpret_cast<int*>(kept_keys + kept_count);
  auto* meta = reinterpret_cast<StreamSelectMeta*>(kept_ids + kept_count);
  *out_ids = kept_ids;

  auto* scratch_u8 = static_cast<uint8_t*>(select_scratch);
  auto* any_overflow = reinterpret_cast<uint32_t*>(scratch_u8);
  auto* cand_buf = reinterpret_cast<FilteredCand*>(scratch_u8 + kFilteredFp8OverflowBytes);
  const size_t cand_bytes = size_t(batch.queries) * size_t(kCandCap) * sizeof(FilteredCand);
  auto* cand_counts = reinterpret_cast<uint32_t*>(scratch_u8 + kFilteredFp8OverflowBytes + cand_bytes);
  const size_t count_bytes = (size_t(batch.queries) * sizeof(uint32_t) + 15u) & ~size_t(15u);
  auto* win_scores = reinterpret_cast<float*>(scratch_u8 + kFilteredFp8OverflowBytes + cand_bytes + count_bytes);

  const int max_visible = batch.visible(batch.queries - 1);
  const int scan_end = max_visible < batch.context ? max_visible : batch.context;
  if (scan_end <= 0) {
    detail::SelectWindow0Init<8><<<batch.queries, 256, 0, stream>>>(
        win_scores, width, 0, 0, batch, k, kept_keys, kept_ids, meta, cand_counts, any_overflow);
    return hipGetLastError();
  }

  const int query_tiles = (batch.queries + 3) / 4;
  dsa_detail::PackIndexPanelsF16<<<query_tiles, 128, 0, stream>>>(
      query, nullptr, nullptr, packed_queries, batch, 0, 0, 0);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;

  if (scan_end <= width) {
    return detail::LaunchWindow0InitFp8(query, pages, packed_queries, win_scores, width, win_q, 0, scan_end,
                                        batch, k, kept_keys, kept_ids, meta, cand_counts, any_overflow, stream);
  }

  // Recent-first window order across the entire 1,048,576-token context range.
  const int vis0 = std::min(batch.visible(0), scan_end);
  int init_start = ((std::max(1, vis0) - 1) / width) * width;
  if (init_start > 0 && (vis0 - init_start) < k) init_start -= width;
  const int init_end = std::min(init_start + width, scan_end);
  status = detail::LaunchWindow0InitFp8(query, pages, packed_queries, win_scores, width, win_q, init_start,
                                        init_end, batch, k, kept_keys, kept_ids, meta, cand_counts, any_overflow,
                                        stream);
  if (status != hipSuccess) return status;

  int step_idx = 0;
  for (int s = init_end; s < scan_end; s += width) {
    const int e = std::min(s + width, scan_end);
    status = detail::LaunchFilteredStepFp8<false>(
        query, pages, packed_queries, win_scores, width, win_q, s, e, batch, k, kept_keys, kept_ids, meta,
        cand_buf, cand_counts, any_overflow + (step_idx & 1), any_overflow + ((step_idx + 1) & 1), stream);
    if (status != hipSuccess) return status;
    ++step_idx;
  }
  for (int e = init_start; e > 0;) {
    const int s = std::max(0, e - width);
    status = detail::LaunchFilteredStepFp8<true>(
        query, pages, packed_queries, win_scores, width, win_q, s, e, batch, k, kept_keys, kept_ids, meta,
        cand_buf, cand_counts, any_overflow + (step_idx & 1), any_overflow + ((step_idx + 1) & 1), stream);
    if (status != hipSuccess) return status;
    ++step_idx;
    e = s;
  }
  return hipSuccess;
}

// Direct-FP8 causal score launcher for context <= 16K (packs queries only, zero key packing).
inline hipError_t LaunchCausalScoresTiledFp8(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                             float* scores, DsaBatch batch, IndexPanelF16* packed_queries,
                                             hipStream_t stream) {
  if (!batch.valid() || batch.first < 0 || batch.queries <= 0 || batch.context <= 0) return hipErrorInvalidValue;
  if (!query || !scores || !packed_queries || (!pages && (!batch.idx_segs || !batch.page_ids)))
    return hipErrorInvalidValue;
  const int query_tiles = (batch.queries + 3) / 4;
  dsa_detail::PackIndexPanelsF16<<<query_tiles, 128, 0, stream>>>(
      query, nullptr, nullptr, packed_queries, batch, 0, 0, 0);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const DsaBatch seen = native_select::CausalBatch(batch);
  const int seen_tiles = (seen.context + 15) / 16;
  const dim3 grid((query_tiles + 7) / 8, (seen_tiles + kKStripTiles - 1) / kKStripTiles);
  native_select_fp8::PanelIndexScoresFp8Tiled<false><<<grid, 256, 0, stream>>>(
      query, pages, packed_queries, scores, seen, 0, seen.context);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_select_stream
#else
}  // namespace crucible::nemochonk::kernels::native_select_stream
#endif
