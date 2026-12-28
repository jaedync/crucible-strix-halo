// SPDX-License-Identifier: Apache-2.0
// Direct FP8 E4M3FN-to-LDS WMMA DSA index scorers for NemoChonk (gfx1151 Wave32).
// Reads raw DsaIndexPage keys directly (132 B/key) without PackIndexPanelsF16 DRAM traffic,
// removing the 180,224-key retention cliff across the full 1,048,576-token context range.
#pragma once

#include "dsa.h"
#if defined(__HIPCC__) || defined(__HIP__)
#include "native_select.h"
#endif

#include <cstdint>

namespace crucible::nemochonk::kernels::native_select_fp8 {

inline constexpr int kCandCap = 4096;
inline constexpr int kFilterQueryTiles = dsa_detail::kQueryTilesF16;
inline constexpr int kKStripTiles = 16;  // 16 K-tiles = 256 keys per WG (8 steps of 32 keys).

struct alignas(8) FilteredCand {
  uint32_t key;
  uint32_t local_id;
};
static_assert(sizeof(FilteredCand) == 8);

#if defined(__HIPCC__) || defined(__HIP__)
namespace detail {

using dsa_detail::DsaU32x4;
using dsa_detail::F16x16;
using dsa_detail::F8;
using dsa_detail::IndexPanelF16;
using dsa_detail::StreamSelectMeta;

using DsaU32x12 = unsigned __attribute__((ext_vector_type(12)));
using DsaU32x32 = unsigned __attribute__((ext_vector_type(32)));

// Pin zero accumulators at +1 mod 4 (VReg_384) and both K fragments together at +2 mod 4 (VReg_1024)
// so Q (bank 0), dot (bank 1), and K0/K1 (bank 2) hit three distinct VGPR banks on gfx1151.
__device__ __forceinline__ F8 ZeroDotShift() {
  DsaU32x12 z{};
  asm volatile("" : "+v"(z));
  return __builtin_bit_cast(F8, __builtin_shufflevector(z, z, 1, 2, 3, 4, 5, 6, 7, 8));
}

struct KeyPairOpsSwizzled {
  DsaU32x32 r;

  __device__ __forceinline__ void Load(const DsaU32x4 s_k[2][8][2][16], int j, int lane) {
    const int col = lane ^ j;
    const DsaU32x4 a0 = s_k[0][j][0][col], a1 = s_k[0][j][1][col];
    const DsaU32x4 b0 = s_k[1][j][0][col], b1 = s_k[1][j][1][col];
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

// Resolve one uniform SGPR page pointer for a 32-key or 16-key aligned step inside a 64-token page.
__device__ __forceinline__ const DsaIndexPage* UniformTilePage(
    const DsaIndexPage* pages, DsaBatch batch, int p_base) {
  const int logical = __builtin_amdgcn_readfirstlane(p_base >> 6);
  if (!batch.page_ids) return pages + size_t(logical);
  const int phys = __builtin_amdgcn_readfirstlane(batch.page_ids[logical]);
  return dsa_detail::resolve_seg_page_const(pages, batch.idx_segs, phys);
}

// Raw E4M3FN prefetch: 5 VGPRs per thread (vs 9 in KeyTilePrefetch).
struct KeyTilePrefetchFp8 {
  DsaU32x4 raw;
  float scale;
};

// Coalesced load of 32 contiguous FP8 keys (4096 B) + 32 scales (128 B) from one DsaIndexPage.
// Every 8 consecutive threads read one 128 B key line; out-of-range keys on partial pages are zero-filled.
__device__ __forceinline__ KeyTilePrefetchFp8 PrefetchTwoKeyTilesFp8(
    const DsaIndexPage* __restrict__ pages, DsaBatch batch, int k_cur, int key_start, int key_end) {
  const int p_base = key_start + k_cur * 16;
  KeyTilePrefetchFp8 out{};
  if (p_base >= key_end) return out;
  const DsaIndexPage* pg = UniformTilePage(pages, batch, p_base);
  const int slot0 = __builtin_amdgcn_readfirstlane(p_base & 63);
  const int tid = int(threadIdx.x);
  const int r_load = tid >> 3;
  const int j_load = tid & 7;
  if (p_base + r_load < key_end) {
    __builtin_memcpy(&out.raw, pg->k[slot0 + r_load] + 16 * j_load, 16);
  }
  if (tid < 32 && p_base + tid < key_end) {
    out.scale = pg->scale[slot0 + tid];
  }
  return out;
}

// Unpack 16 E4M3FN bytes once per thread per 32 keys outside the inner WMMA loop and write XOR-swizzled
// LDS tiles (col = ll ^ j) for zero LDS bank conflicts on both quarter-wave writes and half-wave reads.
__device__ __forceinline__ void StoreTwoKeyTilesLdsFp8(
    const KeyTilePrefetchFp8& p, DsaU32x4 s_k[2][8][2][16], float s_scale[2][16]) {
  const int tid = int(threadIdx.x);
  const int kt = tid >> 7;
  const int ll = (tid >> 3) & 15;
  const int jj = tid & 7;
  const F16x16 v = dsa_detail::unpack_e4m3_16(p.raw);
  DsaU32x4 lo, hi;
  __builtin_memcpy(&lo, &v, 16);
  __builtin_memcpy(&hi, reinterpret_cast<const char*>(&v) + 16, 16);
  const int col = ll ^ jj;
  s_k[kt][jj][0][col] = lo;
  s_k[kt][jj][1][col] = hi;
  if (tid < 32) s_scale[tid >> 4][tid & 15] = p.scale;
}

}  // namespace detail

// Q-stationary 32 Q x 256 K double-buffered LDS direct-FP8 WMMA scorer.
// Requires key_start % 32 == 0 so every 32-key step stays inside one 64-token DsaIndexPage.
// Preserves exact bit-for-bit score outputs of PanelIndexScoresF16Tiled.
template <bool WindowLocal = false>
__global__ void __launch_bounds__(256)
    PanelIndexScoresFp8Tiled(const DsaIndexQuery* __restrict__ query,
                             const DsaIndexPage* __restrict__ pages,
                             const dsa_detail::IndexPanelF16* __restrict__ queries,
                             float* __restrict__ scores, DsaBatch batch,
                             int key_start, int key_end, int score_stride = 0) {
  using detail::DsaU32x4;
  using detail::F16x16;
  using detail::F8;
  using detail::IndexPanelF16;
  using detail::KeyPairOpsSwizzled;
  using detail::KeyTilePrefetchFp8;
  using detail::PrefetchTwoKeyTilesFp8;
  using detail::StoreTwoKeyTilesLdsFp8;
  using detail::ZeroDotShift;

  __shared__ DsaU32x4 s_k[2][2][8][2][16];
  __shared__ float s_scale[2][2][16];

  const int first_qt = int(blockIdx.x) * 8;
  const int k_strip_base = int(blockIdx.y) * kKStripTiles;
  const int score_key_tiles = (key_end - key_start + 15) / 16;
  const int rem_tiles = score_key_tiles - k_strip_base;
  if (rem_tiles <= 0) return;
  const int strip_steps = min(kKStripTiles / 2, (rem_tiles + 1) / 2);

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

    StoreTwoKeyTilesLdsFp8(PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base, key_start, key_end),
                           s_k[0], s_scale[0]);
    dsa_detail::panel_barrier();
    KeyTilePrefetchFp8 pref{};
    if (vis_steps > 1) pref = PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base + 2, key_start, key_end);

#pragma unroll 1
    for (int step = 0, buf = 0; step < vis_steps; ++step, buf ^= 1) {
      const int k_cur = k_strip_base + step * 2;
      F8 dot0 = ZeroDotShift(), dot1 = ZeroDotShift();
      KeyPairOpsSwizzled k_ops;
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
        StoreTwoKeyTilesLdsFp8(pref, s_k[buf ^ 1], s_scale[buf ^ 1]);
        dsa_detail::panel_barrier();
        if (step + 2 < vis_steps)
          pref = PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base + (step + 2) * 2, key_start, key_end);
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

// Q-stationary 32 Q x 256 K double-buffered LDS direct-FP8 WMMA filtered scorer.
// Emits only candidates beating meta[r].cutoff and sets *any_overflow = 1u when a query exceeds kCandCap.
template <bool ReverseOrder = false>
__global__ void __launch_bounds__(256)
    PanelIndexScoresFp8Filtered(const DsaIndexQuery* __restrict__ query,
                                const DsaIndexPage* __restrict__ pages,
                                const dsa_detail::IndexPanelF16* __restrict__ queries,
                                DsaBatch batch, int k, int key_start, int key_end,
                                const dsa_detail::StreamSelectMeta* __restrict__ meta,
                                FilteredCand* __restrict__ cand_buf,
                                uint32_t* __restrict__ cand_counts,
                                uint32_t* __restrict__ any_overflow) {
  using detail::DsaU32x4;
  using detail::F16x16;
  using detail::F8;
  using detail::IndexPanelF16;
  using detail::KeyPairOpsSwizzled;
  using detail::KeyTilePrefetchFp8;
  using detail::PrefetchTwoKeyTilesFp8;
  using detail::StoreTwoKeyTilesLdsFp8;
  using detail::StreamSelectMeta;
  using detail::ZeroDotShift;

  const int first_qt = int(blockIdx.x) * 8;
  const int k_strip_base = int(blockIdx.y) * kKStripTiles;
  const int last_q = min(batch.queries - 1, (first_qt + 8) * 4 - 1);
  const int max_vis_wg = batch.visible(last_q);
  const int score_key_tiles = (key_end - key_start + 15) / 16;
  const int vis_tiles = (min(max_vis_wg, key_end) - key_start + 15) / 16;
  const int rem_tiles = min(score_key_tiles, vis_tiles) - k_strip_base;
  if (rem_tiles <= 0) return;
  const int strip_steps = min(kKStripTiles / 2, (rem_tiles + 1) / 2);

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

  StoreTwoKeyTilesLdsFp8(PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base, key_start, key_end),
                         s_k[0], s_scale[0]);
  dsa_detail::panel_barrier();
  KeyTilePrefetchFp8 pref{};
  if (strip_steps > 1) pref = PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base + 2, key_start, key_end);

#pragma unroll 1
  for (int step = 0, buf = 0; step < strip_steps; ++step, buf ^= 1) {
    const int k_cur = k_strip_base + step * 2;
    F8 dot0 = ZeroDotShift(), dot1 = ZeroDotShift();
    KeyPairOpsSwizzled k_ops;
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
        if (lane == 0) {
          base = atomicAdd(&cand_counts[r], tot);
          if (base + tot > unsigned(kCandCap)) atomicOr(any_overflow, 1u);
        }
        base = __shfl(base, half ? 16 : 0, 32);
        FilteredCand* dst = cand_buf + size_t(r) * size_t(kCandCap);
        if (qual0 && base + r0 < unsigned(kCandCap)) dst[base + r0] = {key0, lid0};
        if (qual1 && base + r1 < unsigned(kCandCap)) dst[base + r1] = {key1, lid1};
      }
    }

    if (step + 1 < strip_steps) {
      StoreTwoKeyTilesLdsFp8(pref, s_k[buf ^ 1], s_scale[buf ^ 1]);
      dsa_detail::panel_barrier();
      if (step + 2 < strip_steps)
        pref = PrefetchTwoKeyTilesFp8(pages, batch, k_strip_base + (step + 2) * 2, key_start, key_end);
    }
  }
}

// Device-only overflow fallback with 1-scalar-load fast-exit when *any_overflow == 0u.
// Computes exact win_scores directly from DsaIndexPage only for queries with cand_counts[r] > kCandCap.
__global__ void __launch_bounds__(256)
    PanelIndexScoresFp8Overflow(const DsaIndexQuery* __restrict__ query,
                                const DsaIndexPage* __restrict__ pages,
                                const dsa_detail::IndexPanelF16* __restrict__ queries,
                                float* __restrict__ win_scores, DsaBatch batch,
                                int key_start, int key_end, int score_stride,
                                const uint32_t* __restrict__ cand_counts,
                                const uint32_t* __restrict__ any_overflow) {
  if (!__builtin_amdgcn_readfirstlane(*any_overflow)) return;

  using detail::DsaU32x4;
  using detail::F16x16;
  using detail::F8;
  using detail::UniformTilePage;

  constexpr int kQT = kFilterQueryTiles;
  const int first = int(blockIdx.x) * kQT;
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
  const int tile_start = key_start + tile * 16;
  const int p = tile_start + lane;
  const DsaIndexPage* pg = UniformTilePage(pages, batch, tile_start);
  const int slot = __builtin_amdgcn_readfirstlane(tile_start & 63) + lane;
  const bool valid_key = (p < key_end);
  const int max_qtile = (batch.queries - 1) / 4;
  F8 dot[kQT] = {};
#pragma unroll 2
  for (int j = 0; j < 8; ++j) {
    DsaU32x4 raw = {};
    if (valid_key) __builtin_memcpy(&raw, pg->k[slot] + 16 * j, 16);
    const F16x16 k_frag = dsa_detail::unpack_e4m3_16(raw);
#pragma unroll
    for (int t = 0; t < kQT; ++t) {
      const F16x16 q_frag = queries[min(first + t, max_qtile)].data[j][lane];
      dot[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag, k_frag, dot[t]);
    }
  }
  if (!valid_key) return;
  const float page_scale = pg->scale[slot];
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

#endif  // defined(__HIPCC__) || defined(__HIP__)

}  // namespace crucible::nemochonk::kernels::native_select_fp8
