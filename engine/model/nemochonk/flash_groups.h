// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"
#include "flash_schema.h"
#include "ops.h"

namespace crucible::nemochonk::flash::groups {
// Group by expert (which fixes both bit rates and compacted width).
// Decode stays 0-ULP GEMV: up to eight rows share one read of an expert's weights.
// Default prefill groups across the full panel into WMMA tiles (16/32/64/128 rows) for each bit rate.
inline constexpr int kPanels = 4, kRows = kPanels * kExactChunk;
inline constexpr int kRoutes = kRows * kTop, kShort = 8, kWide = 128;
// Short tiles are padded to a stride of 1, 2, 4 or 8 rows, so ten routes can take 16 row places.
inline constexpr int kPlaces = 2 * kRoutes;
inline constexpr int kShortKinds = 4;  // 1, 2, 3 to 4, 5 to 8 rows

struct Tile { int id, base, count; };
// stride > 0: rows of a packed WMMA tile. stride < 0: interleave step of a short tile.
struct Place { int base, row, stride; };

struct Plan {
  int shorts[kShortKinds];
  Tile short_tiles[kShortKinds][kRoutes / kShort + kExperts];
  // side 0 = W1, side 1 = W2; k_idx in 0..3 -> K in {1, 15, 2, 25}.
  int n16[2][4], n32[2][4], n64[2][4], n128[2][4];
  Tile t16[2][4][kExperts];
  Tile t32[2][4][kExperts];
  Tile t64[2][4][kExperts];
  Tile t128[2][4][kRoutes / 65 + kExperts];
  Place places[kRoutes];
  int inv[kPlaces];
};

__host__ __device__ constexpr int ShortKind(int rows) { return rows > 4 ? 3 : (rows > 2 ? 2 : rows - 1); }
__host__ __device__ constexpr int ShortPlaces(int rows) {
  return rows / kShort * kShort + window::StrideOf(rows % kShort);
}

// Each route owns one output. Every chunk of a wide expert stays in WMMA so
// non-deterministic atomicAdd slot order never splits routes across WMMA and GEMV.
static __global__ void __launch_bounds__(kExperts) Schedule(
    Plan* plan, const ExpertView* table, const int* ids, int slots, int panel, bool decode, bool full_panel) {
  __shared__ int counts[kPanels][kExperts], starts[2][kExperts], sizes[2][kExperts], totals[2][kExperts];
  __shared__ int next;
  __shared__ int shorts[kShortKinds];
  __shared__ int n16[2][4], n32[2][4], n64[2][4], n128[2][4];
  const int id = int(threadIdx.x);
  for (int j = 0; j < kPanels; j++) counts[j][id] = 0;
  if (id == 0) next = 0;
  if (id < 8) {
    const int s = id >> 2, k = id & 3;
    if (!s) shorts[k] = 0;
    n16[s][k] = n32[s][k] = n64[s][k] = n128[s][k] = 0;
  }
  __syncthreads();
  if (full_panel && !decode) {
    for (int s = id; s < slots; s += kExperts) atomicAdd(&counts[0][ids[s]], 1);
  } else {
    for (int s = id; s < slots; s += kExperts) atomicAdd(&counts[s / panel][ids[s]], 1);
  }
  __syncthreads();
  int n[2] = {};
  if (full_panel && !decode) {
    const int c = counts[0][id];
    n[c >= 5] = c;
  } else {
    for (int j = 0; j < kPanels; j++) n[!decode && counts[j][id] >= 16] += counts[j][id];
  }
  totals[0][id] = n[0];
  totals[1][id] = n[1];
  const int k1 = ExpertKIdx(table[id].k);
  const int k2 = ExpertKIdx(table[kExperts + id].k);
  const int ks[2] = {k1, k2};
  for (int wide = 0; wide < 2; wide++) {
    if (!n[wide]) continue;
    const int first = atomicAdd(&next, wide ? n[1] : ShortPlaces(n[0]));
    starts[wide][id] = first;
    sizes[wide][id] = 0;
    if (!wide) {
      for (int r = 0; r < n[0]; r += kShort) {
        const int cnt = min(n[0] - r, kShort);
        const int kind = ShortKind(cnt);
        plan->short_tiles[kind][atomicAdd(&shorts[kind], 1)] = {id, first + r, cnt};
      }
    } else {
      for (int r = 0; r < n[1]; r += kWide) {
        const int cnt = min(n[1] - r, kWide);
        const Tile t{id, first + r, cnt};
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int ki = ks[side];
          if (cnt <= 16) plan->t16[side][ki][atomicAdd(&n16[side][ki], 1)] = t;
          else if (cnt <= 32) plan->t32[side][ki][atomicAdd(&n32[side][ki], 1)] = t;
          else if (cnt <= 64) plan->t64[side][ki][atomicAdd(&n64[side][ki], 1)] = t;
          else plan->t128[side][ki][atomicAdd(&n128[side][ki], 1)] = t;
        }
      }
    }
  }
  __syncthreads();
  if (id < 8) {
    const int s = id >> 2, k = id & 3;
    if (!s) plan->shorts[k] = shorts[k];
    plan->n16[s][k] = n16[s][k]; plan->n32[s][k] = n32[s][k];
    plan->n64[s][k] = n64[s][k]; plan->n128[s][k] = n128[s][k];
  }
  for (int s = id; s < slots; s += kExperts) {
    const int e = ids[s];
    const int wide = decode ? 0 : (full_panel ? int(counts[0][e] >= 5) : int(counts[s / panel][e] >= 16));
    const int pos = atomicAdd(&sizes[wide][e], 1);
    const int first = starts[wide][e];
    plan->inv[first + pos] = s;
    if (!wide) {
      const int start = pos / kShort * kShort;
      plan->places[s] = {first + start, pos - start, -window::StrideOf(min(kShort, totals[0][e] - start))};
    } else {
      const int chunk_start = (pos / kWide) * kWide;
      const int cnt = min(kWide, totals[1][e] - chunk_start);
      plan->places[s] = {first + chunk_start, pos - chunk_start, cnt};
    }
  }
}

// One input pair of each row in turn, as window::Sums reads them.
__device__ __forceinline__ void StoreInterleaved(uint16_t* tile, int col, int row, int stride, const uint16_t (&v)[4]) {
  uint32_t pair[2];
  __builtin_memcpy(pair, v, sizeof(pair));
  auto* words = reinterpret_cast<uint32_t*>(tile) + row;
  words[(col / 2) * stride] = pair[0];
  words[(col / 2 + 1) * stride] = pair[1];
}

// Load each token's input row once and share across all top routes in registers.
static __global__ void __launch_bounds__(128) MapIn(
    const Plan* plan, const ExpertView* table, const int* ids, int top,
    const float* x, uint16_t* xh) {
  const int row = int(blockIdx.y);
  const int c = int(blockIdx.x) * 512 + int(threadIdx.x) * 4;
  const float* src = x + size_t(row) * kRank + c;
  const float s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
  for (int r = 0; r < top; ++r) {
    const int s = row * top + r;
    const int id = ids[s];
    const auto p = plan->places[s];
    float v[4] = {s0, s1, s2, s3};
    uint16_t enc[4];
    exl3::TransformIn(v, table[id].su + c, enc);
    uint16_t* tile = xh + size_t(p.base) * kRank;
    if (p.stride < 0) {
      StoreInterleaved(tile, c, p.row, -p.stride, enc);
      continue;
    }
    uint16_t* dst = tile + PackedIndex(p.row, c, p.stride);
#pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = enc[i];
  }
}

// ---- Short GEMV tiles (0-ULP, one kernel for each side, all bit rates) ----

// W1 activates and packs the W2 input. W2 scatters rank outputs to their routes.
template <bool Down, class OutT>
__device__ __forceinline__ void FinishShort(const Plan* plan, const ExpertView* table, const Tile& tile, int col,
                                            const float (*partial)[128], uint16_t* xh_w2, OutT* output) {
  const int row = int(threadIdx.x) >> 5, c = col + (int(threadIdx.x) & 31) * 4;
  if (row >= tile.count) return;
  float v[4];
  LinOutLane<true>(partial[row] + (c - col), reinterpret_cast<const __half*>(table[(Down ? kExperts : 0) + tile.id].sv + c), v);
  if constexpr (Down) {
    StoreExpertOut4(output + size_t(plan->inv[tile.base + row]) * kRank + c, v);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) vector_ops::Activate{v, true}(i);
    uint16_t enc[4];
    exl3::TransformIn(v, table[kExperts + tile.id].su + c, enc);
    StoreInterleaved(xh_w2 + size_t(tile.base) * kExpert, c, row, window::StrideOf(tile.count), enc);
  }
}

// Tiles with the most rows run first. Two to eight rows share a window. One row holds its full input in LDS.
template <bool Down, class OutT>
static __global__ void __launch_bounds__(256) ProductShort(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_w1, uint16_t* xh_w2, OutT* output) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int col = int(blockIdx.x) * 128, lane = int(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 5);
  for (int i = int(blockIdx.y);; i += int(gridDim.y)) {
    int kind = kShortKinds - 1, at = i;
    while (kind >= 0 && at >= plan->shorts[kind]) at -= plan->shorts[kind--];
    if (kind < 0) return;
    const Tile tile = plan->short_tiles[kind][at];
    const auto w = table[(Down ? kExperts : 0) + tile.id];
    if (col >= w.out) continue;
    const uint16_t* x = Down ? xh_w2 + size_t(tile.base) * kExpert : xh_w1 + size_t(tile.base) * kRank;
    const int blocks = w.in / 16;
    auto* partial = reinterpret_cast<float(*)[128]>(lds + (tile.count == 1 ? w.in / 2 : 2 * window::kWindowWords));
    auto run = [&]<int K>() {
      const uint32_t* tiles = w.tiles + size_t(col / 16) * blocks * TileDwords(K);
      if (tile.count == 1) {
        LinJob job{};
        job.tiles = tiles;
        job.xh = const_cast<__half*>(reinterpret_cast<const __half*>(x));
        job.partial = partial[0];
        job.I = w.in; job.O = 128; job.S = 1; job.R = 1;
        LinGemvBody<K, 1, kCacheSlcDlc, false, true, kCbMul1, 8, kPrefetch, true>(job, {0, 0, 0, 8}, lds, false);
        return;
      }
      auto rows = [&]<int R>() {
        window::SharedGemv<K, R, window::StrideOf(R)>(
            tiles + size_t(wave) * blocks * TileDwords(K), reinterpret_cast<const uint32_t*>(x), blocks, wave, lane,
            reinterpret_cast<uint32_t(*)[window::kWindowWords]>(lds), partial);
      };
      switch (tile.count) {
        case 2: rows.template operator()<2>(); break;
        case 3: rows.template operator()<3>(); break;
        case 4: rows.template operator()<4>(); break;
        case 5: case 6: rows.template operator()<6>(); break;
        default: rows.template operator()<8>(); break;
      }
      window::LocalBarrier();
    };
    switch (w.k) {
      case 1: run.template operator()<1>(); break;
      case 15: run.template operator()<15>(); break;
      case 2: run.template operator()<2>(); break;
      case 25: run.template operator()<25>(); break;
    }
    FinishShort<Down>(plan, table, tile, col, partial, xh_w2, output);
    window::LocalBarrier();
  }
}

// ---- Per-K 2-word Prefill MoE WMMA ----
// RM = 1, 2: NB = 1 (256 threads = 8 waves, PF = 4, kCacheSlcDlc, 52-67 VGPRs, +20% on RM=1!).
template <int K, int RM, bool Down, class OutT = float>
static __global__ void __launch_bounds__(256) ProductWmmaNb1Kernel(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_w1,
    uint16_t* xh_w2, OutT* output) {
  constexpr int side = Down ? 1 : 0;
  constexpr int ki = ExpertKIdx(K);
  const int n = (RM == 1) ? plan->n16[side][ki] : plan->n32[side][ki];
  const int idx = int(blockIdx.y);
  if (idx >= n) return;
  const Tile tile = (RM == 1) ? plan->t16[side][ki][idx] : plan->t32[side][ki][idx];
  const auto w = table[(Down ? kExperts : 0) + tile.id];
  const int b0 = int(blockIdx.x) * 8;
  if (b0 * 16 >= w.out) return;

  constexpr int T = TileDwords(K), PF = 4;
  const int t = int(threadIdx.x), lane = t & 31;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int b = b0 + wave, A = w.in / 16, rows = tile.count;
  const LaneWindow<K> win(lane);
  alignas(16) __shared__ float stage[16 * kFusedPad];
  uint32_t* wlds = reinterpret_cast<uint32_t*>(stage) + wave * kGemmWaveWords;

  const auto rs = StreamRsrc(w.tiles + size_t(b) * A * T, uint32_t(A * T * 4));
  const __half* x_tile = reinterpret_cast<const __half*>(
      Down ? (xh_w2 + size_t(tile.base) * kExpert) : (xh_w1 + size_t(tile.base) * kRank));
  const uint32_t xbytes = uint32_t(rows) * uint32_t(w.in) * 2u;
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(x_tile), xbytes);
  const int astep = rows * 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = row < rows ? uint32_t(row) * 32u : xbytes;
  }
  const int o0 = win.d0 * 4, o1 = ((win.d0 + 1) % T) * 4;
  uint32_t raw[PF][2];
#pragma unroll
  for (int f = 0; f < PF; ++f) {
    raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + f * T * 4, 0, kCacheSlcDlc);
    raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + f * T * 4, 0, kCacheSlcDlc);
  }
  GemmF8 acc[RM] = {};
  for (int base = 0; base < A; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int a = base + f;
      GemmH16 afr[RM];
#pragma unroll
      for (int r = 0; r < RM; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
      asm volatile("" ::: "memory");
      const uint32_t w0 = raw[f][0], w1 = raw[f][1];
      const int next = (a + PF) * T * 4;
      raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + next, 0, kCacheSlcDlc);
      raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + next, 0, kCacheSlcDlc);
      __half2 p[4];
      DecodeLane<K, kMulTrue16>(w0, w1, 0u, win.shift, p);
      const GemmH16 bf = GemmBFragment<true>(p, wlds, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r)
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[r]);
    }
  }
  const int col = b0 * 16 + lane * 4;
  __half sv_sc[4];
  LinScaleLane(reinterpret_cast<const __half*>(w.sv), col, sv_sc);
  const uint16_t* w2_su = Down ? nullptr : table[kExperts + tile.id].su;
  uint16_t* dst_w2 = Down ? nullptr : (xh_w2 + size_t(tile.base) * kExpert);
  const int* inv = Down ? (plan->inv + tile.base) : nullptr;
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = r * 16;
    if (r0 >= rows) break;
    GemmGroupSync();
#pragma unroll
    for (int z = 0; z < 8; ++z)
      stage[(2 * z + (lane >> 4)) * kFusedPad + wave * 16 + (lane & 15)] = acc[r][z];
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lr = wave * 2 + j;
      if (r0 + lr >= rows) break;
      float v[4];
      LinOutLane<true>(stage + lr * kFusedPad + lane * 4, sv_sc, v);
      if constexpr (!Down) {
#pragma unroll
        for (int i = 0; i < 4; ++i) vector_ops::Activate{v, true}(i);
        uint16_t enc[4];
        exl3::TransformIn(v, w2_su + col, enc);
        uint16_t* dst = dst_w2 + PackedIndex(r0 + lr, col, rows);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = enc[i];
      } else {
        StoreExpertOut4(output + size_t(inv[r0 + lr]) * kRank + col, v);
      }
    }
  }
}

// RM = 4 (t64) and RM = 8 (t128): NB = 2 (128 threads = 4 waves, 2-word loads, zero 4-way switch).
// Computes xo on the fly and re-reads tile metadata after the GEMM loop so RM=8 stays 100% spill-free (0 scratch!).
template <int K, int RM, bool Down, class OutT = float>
static __global__ void __launch_bounds__(128) ProductWmmaNb2Kernel(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_w1,
    uint16_t* xh_w2, OutT* output) {
  constexpr int side = Down ? 1 : 0;
  constexpr int ki = ExpertKIdx(K);
  const int n = (RM == 4) ? plan->n64[side][ki] : plan->n128[side][ki];
  const int idx = int(blockIdx.y);
  if (idx >= n) return;
  const int b0 = int(blockIdx.x) * 8;
  const int t = int(threadIdx.x), lane = t & 31;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
  alignas(16) __shared__ float stage[16 * kFusedPad];
  GemmF8 acc[2 * RM] = {};
  {
    const Tile tile = (RM == 4) ? plan->t64[side][ki][idx] : plan->t128[side][ki][idx];
    const auto w = table[(Down ? kExperts : 0) + tile.id];
    if (b0 * 16 >= w.out) return;
    constexpr int T = TileDwords(K);
    const int b = b0 + wave * 2, A = w.in / 16, rows = tile.count;
    const LaneWindow<K> win(lane);
    uint32_t* wlds = reinterpret_cast<uint32_t*>(stage) + wave * kGemmWaveWords;
    __amdgpu_buffer_rsrc_t rs[2];
    rs[0] = StreamRsrc(w.tiles + size_t(b) * A * T, uint32_t(A * T * 4));
    rs[1] = StreamRsrc(w.tiles + size_t(b + 1) * A * T, uint32_t(A * T * 4));
    const __half* x_tile = reinterpret_cast<const __half*>(
        Down ? (xh_w2 + size_t(tile.base) * kExpert) : (xh_w1 + size_t(tile.base) * kRank));
    const uint32_t xbytes = uint32_t(rows) * uint32_t(w.in) * 2u;
    const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(x_tile), xbytes);
    const int astep = rows * 32;
    const uint32_t l15 = uint32_t(lane & 15);
    const int o0 = win.d0 * 4, o1 = ((win.d0 + 1) % T) * 4;
    uint32_t raw[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      raw[j][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[j], o0, 0, kCacheDefault);
      raw[j][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[j], o1, 0, kCacheDefault);
    }
    for (int a = 0; a < A; ++a) {
      GemmH16 afr[RM];
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        const uint32_t row = uint32_t(r * 16) + l15;
        const uint32_t xo_r = (row < uint32_t(rows)) ? (row * 32u) : xbytes;
        afr[r] = GemmAFragment<false>(xrs, xo_r, a, nullptr, 0, astep);
      }
      asm volatile("" ::: "memory");
      const int next = (a + 1) * T * 4;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t w0 = raw[j][0], w1 = raw[j][1];
        raw[j][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[j], o0 + next, 0, kCacheDefault);
        raw[j][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[j], o1 + next, 0, kCacheDefault);
        __half2 p[4];
        DecodeLane<K, kMulTrue16>(w0, w1, 0u, win.shift, p);
        const GemmH16 bf = GemmBFragment<true>(p, wlds, lane);
#pragma unroll
        for (int r = 0; r < RM; ++r)
          acc[j * RM + r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[j * RM + r]);
      }
    }
  }
  const Tile tile = (RM == 4) ? plan->t64[side][ki][idx] : plan->t128[side][ki][idx];
  const int rows = tile.count;
  const int col = b0 * 16 + lane * 4;
  __half sv_sc[4];
  LinScaleLane(reinterpret_cast<const __half*>(table[(Down ? kExperts : 0) + tile.id].sv), col, sv_sc);
  const uint16_t* w2_su = Down ? nullptr : table[kExperts + tile.id].su;
  uint16_t* dst_w2 = Down ? nullptr : (xh_w2 + size_t(tile.base) * kExpert);
  const int* inv = Down ? (plan->inv + tile.base) : nullptr;
  // Force compile-time acc[] indexing via index_sequence so LLVM never promotes acc[] to private scratch.
  auto emit_row_tile = [&]<int R>() {
    constexpr int r0 = R * 16;
    if (r0 >= rows) return;
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * 2 + j) * 16 + (lane & 15)] = acc[j * RM + R][z];
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lr = wave * 4 + j;
      if (r0 + lr >= rows) break;
      float v[4];
      LinOutLane<true>(stage + lr * kFusedPad + lane * 4, sv_sc, v);
      if constexpr (!Down) {
#pragma unroll
        for (int i = 0; i < 4; ++i) vector_ops::Activate{v, true}(i);
        uint16_t enc[4];
        exl3::TransformIn(v, w2_su + col, enc);
        uint16_t* dst = dst_w2 + PackedIndex(r0 + lr, col, rows);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = enc[i];
      } else {
        StoreExpertOut4(output + size_t(inv[r0 + lr]) * kRank + col, v);
      }
    }
  };
  [&]<size_t... Rs>(std::index_sequence<Rs...>) {
    (emit_row_tile.template operator()<int(Rs)>(), ...);
  }(std::make_index_sequence<RM>{});
}

// Precondition: router top-k selection assigns distinct expert IDs within each row
// (ids[r * top + i] != ids[r * top + j] for i != j), so each row's slots map to disjoint expert groups.
template <class OutT = float>
inline void Run(Plan* plan, const ExpertView* table, const int* ids, int rows, int top, const float* x,
                float* middle, uint16_t* xh, OutT* output, bool decode, bool full_panel = false,
                uint8_t w1_kmask = 0xf, uint8_t w2_kmask = 0xf) {
  if (rows <= 0 || rows > kRows || top <= 0 || top > kTop)
    throw std::invalid_argument("invalid Flash route shape");
  const int slots = rows * top;
  Schedule<<<1, kExperts>>>(plan, table, ids, slots, kExactChunk * top, decode, full_panel && !decode);
  HIP_OK(hipGetLastError());
  constexpr int waves = 4;
  static_assert(kRank % (128 * waves) == 0 && kExpert % (128 * waves) == 0);
  MapIn<<<dim3(kRank / (128 * waves), rows), 32 * waves>>>(plan, table, ids, top, x, xh);
  HIP_OK(hipGetLastError());
  auto* xh_w2 = reinterpret_cast<uint16_t*>(middle);

  // The default stream runs the launches in order. A tile is short or wide on both sides, so the short W2
  // tiles need only the short W1 tiles.
  auto launch_short = [&]<bool Down>() {
    const int cols = (Down ? kRank : kExpert) / 128, in = Down ? kExpert : kRank;
    constexpr size_t kWindow = sizeof(uint32_t) * 2 * window::kWindowWords + kShort * 128 * sizeof(float);
    ProductShort<Down, OutT><<<dim3(cols, std::min(slots, 128)), 256, std::max(kWindow, linear_gpu::GroupBytes(1, in))>>>(
        plan, table, xh, xh_w2, output);
    HIP_OK(hipGetLastError());
  };
  launch_short.template operator()<false>();
  launch_short.template operator()<true>();

  const bool use_wmma = !decode && (full_panel ? rows >= 5 : rows >= 16);
  if (use_wmma) {
    auto launch_nb1 = [&]<int RM>(int gy) {
      auto run_w1 = [&]<int K>() {
        if (w1_kmask & (1u << ExpertKIdx(K))) {
          ProductWmmaNb1Kernel<K, RM, false, OutT><<<dim3(kExpert / 128, gy), 256>>>(plan, table, xh, xh_w2, output);
          HIP_OK(hipGetLastError());
        }
      };
      auto run_w2 = [&]<int K>() {
        if (w2_kmask & (1u << ExpertKIdx(K))) {
          ProductWmmaNb1Kernel<K, RM, true, OutT><<<dim3(kRank / 128, gy), 256>>>(plan, table, xh, xh_w2, output);
          HIP_OK(hipGetLastError());
        }
      };
      run_w1.template operator()<15>(); run_w1.template operator()<2>();
      run_w1.template operator()<25>(); run_w1.template operator()<1>();
      run_w2.template operator()<15>(); run_w2.template operator()<2>();
      run_w2.template operator()<25>(); run_w2.template operator()<1>();
    };
    auto launch_nb2 = [&]<int RM>(int gy) {
      auto run_w1 = [&]<int K>() {
        if (w1_kmask & (1u << ExpertKIdx(K))) {
          ProductWmmaNb2Kernel<K, RM, false, OutT><<<dim3(kExpert / 128, gy), 128>>>(plan, table, xh, xh_w2, output);
          HIP_OK(hipGetLastError());
        }
      };
      auto run_w2 = [&]<int K>() {
        if (w2_kmask & (1u << ExpertKIdx(K))) {
          ProductWmmaNb2Kernel<K, RM, true, OutT><<<dim3(kRank / 128, gy), 128>>>(plan, table, xh, xh_w2, output);
          HIP_OK(hipGetLastError());
        }
      };
      run_w1.template operator()<15>(); run_w1.template operator()<2>();
      run_w1.template operator()<25>(); run_w1.template operator()<1>();
      run_w2.template operator()<15>(); run_w2.template operator()<2>();
      run_w2.template operator()<25>(); run_w2.template operator()<1>();
    };
    launch_nb1.template operator()<1>(std::min(kExperts, slots / 5 + 1));
    if (rows >= 17) launch_nb1.template operator()<2>(std::min(kExperts, slots / 17 + 1));
    if (rows >= 33) launch_nb2.template operator()<4>(std::min(kExperts, slots / 33 + 1));
    if (rows >= 65) launch_nb2.template operator()<8>(std::min(kRoutes / 65 + 1, slots / 65 + 1));
  }
}
}  // namespace crucible::nemochonk::flash::groups
