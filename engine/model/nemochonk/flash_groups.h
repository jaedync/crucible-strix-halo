// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"
#include "flash_schema.h"
#include "ops.h"

namespace crucible::nemochonk::flash::groups {
// Group by expert (which fixes both bit rates and compacted width).
// Decode stays 0-ULP GEMV across all batch sizes; default prefill groups across
// the full panel into sized WMMA tiles (16/32/64 rows) with fused W1/W2 epilogues.
inline constexpr int kPanels = 4, kRows = kPanels * kExactChunk;
inline constexpr int kRoutes = kRows * kTop, kShort = 4, kWide = 64;

struct Tile { int id, base, count; };
struct Place { int base, row, stride; };
struct Plan {
  int small, small1, smallN, small12, small34, n16, n32, n64;
  Tile gemv[kRoutes / kShort + kExperts];
  Tile gemv1[kRoutes / 2 + kExperts];
  Tile gemvN[kRoutes / 2 + kExperts];
  Tile gemv12[kRoutes / 2 + kExperts];
  Tile gemv34[kRoutes / 3 + kExperts];
  Tile t16[kExperts];
  Tile t32[kExperts];
  Tile t64[kRoutes / 32 + kExperts];
  Place places[kRoutes];
  int inv[kRoutes];
};

// Each route owns one output. Every chunk of a wide expert stays in WMMA so
// non-deterministic atomicAdd slot order never splits routes across WMMA and GEMV.
static __global__ void __launch_bounds__(kExperts) Schedule(
    Plan* plan, const int* ids, int slots, int panel, bool decode, bool full_panel) {
  __shared__ int counts[kPanels][kExperts], starts[2][kExperts], sizes[2][kExperts], totals[2][kExperts];
  __shared__ int next, small, small1, smallN, small12, small34, n16, n32, n64;
  const int id = threadIdx.x;
  for (int j = 0; j < kPanels; j++) counts[j][id] = 0;
  if (!id) next = small = small1 = smallN = small12 = small34 = n16 = n32 = n64 = 0;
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
  for (int wide = 0; wide < 2; wide++) {
    if (!n[wide]) continue;
    const int first = atomicAdd(&next, n[wide]);
    starts[wide][id] = first;
    sizes[wide][id] = 0;
    if (!wide) {
      for (int r = 0; r < n[0]; r += kShort) {
        const int cnt = min(n[0] - r, kShort);
        const Tile t{id, first + r, cnt};
        plan->gemv[atomicAdd(&small, 1)] = t;
        if (cnt == 1) plan->gemv1[atomicAdd(&small1, 1)] = t;
        else plan->gemvN[atomicAdd(&smallN, 1)] = t;
        if (cnt <= 2) plan->gemv12[atomicAdd(&small12, 1)] = t;
        else plan->gemv34[atomicAdd(&small34, 1)] = t;
      }
    } else {
      for (int r = 0; r < n[1]; r += kWide) {
        const int cnt = min(n[1] - r, kWide);
        const Tile t{id, first + r, cnt};
        if (cnt <= 16) plan->t16[atomicAdd(&n16, 1)] = t;
        else if (cnt <= 32) plan->t32[atomicAdd(&n32, 1)] = t;
        else plan->t64[atomicAdd(&n64, 1)] = t;
      }
    }
  }
  __syncthreads();
  if (!id) {
    plan->small = small; plan->small1 = small1; plan->smallN = smallN;
    plan->small12 = small12; plan->small34 = small34;
    plan->n16 = n16; plan->n32 = n32; plan->n64 = n64;
  }
  for (int s = id; s < slots; s += kExperts) {
    const int e = ids[s];
    const int wide = decode ? 0 : (full_panel ? int(counts[0][e] >= 5) : int(counts[s / panel][e] >= 16));
    const int pos = atomicAdd(&sizes[wide][e], 1);
    const int first = starts[wide][e];
    plan->inv[first + pos] = s;
    if (!wide) {
      plan->places[s] = {first, pos, 0};
    } else {
      const int chunk_start = (pos / kWide) * kWide;
      const int cnt = min(kWide, totals[1][e] - chunk_start);
      plan->places[s] = {first + chunk_start, pos - chunk_start, cnt};
    }
  }
}

// W12-06: Load each token's input row once and share across all top routes in registers.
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
    uint16_t* dst = p.stride ? (xh + size_t(p.base) * kRank + PackedIndex(p.row, c, p.stride))
                             : (xh + size_t(p.base + p.row) * kRank + c);
#pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = enc[i];
  }
}

// ---- ShortTile GEMV (0-ULP bit-exact, fused W1/W2 epilogues, 2 WG/CU on W2) ----

template <int K, int R>
__device__ __forceinline__ void ShortW1Tile(
    const ExpertView& w1, const ExpertView& w2, const uint16_t* xh_in, uint16_t* xh_out,
    int col, uint32_t* lds) {
  LinJob job{};
  job.tiles = w1.tiles + size_t(col / 16) * (w1.in / 16) * TileDwords(K);
  job.xh = const_cast<__half*>(reinterpret_cast<const __half*>(xh_in));
  job.partial = reinterpret_cast<float*>(lds + size_t(R) * w1.in / 2);
  job.I = w1.in; job.O = 128; job.S = 1; job.R = R;
  LinGemvBody<K, R, kCacheSlcDlc, false, true, kCbMul1, 8, kPrefetch, true>(
      job, {0, 0, 0, 8}, lds, false);
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  if (wave < R) {
    float v[4];
    LinOutLane<true>(job.partial + size_t(wave) * 128 + lane * 4,
                     reinterpret_cast<const __half*>(w1.sv + col + lane * 4), v);
#pragma unroll
    for (int i = 0; i < 4; i++) vector_ops::Activate{v, true}(i);
    exl3::TransformIn(v, w2.su + col + lane * 4, xh_out + size_t(wave) * w1.out + col + lane * 4);
  }
  __syncthreads();
}

template <int K, int R>
__device__ __forceinline__ void ShortW2LdsTile(
    const ExpertView& w2, const uint16_t* xh_in, float* output, const int* inv, int col, uint32_t* lds) {
  LinJob job{};
  job.tiles = w2.tiles + size_t(col / 16) * (w2.in / 16) * TileDwords(K);
  job.xh = const_cast<__half*>(reinterpret_cast<const __half*>(xh_in));
  job.partial = reinterpret_cast<float*>(lds + size_t(R) * w2.in / 2);
  job.I = w2.in; job.O = 128; job.S = 1; job.R = R;
  LinGemvBody<K, R, kCacheSlcDlc, false, true, kCbMul1, 8, kPrefetch, true>(
      job, {0, 0, 0, 8}, lds, false);
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  if (wave < R) {
    float v[4];
    LinOutLane<true>(job.partial + size_t(wave) * 128 + lane * 4,
                     reinterpret_cast<const __half*>(w2.sv + col + lane * 4), v);
    float* dst = output + size_t(inv[wave]) * kRank + col + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = v[i];
  }
  __syncthreads();
}

// Read W2's transformed inputs directly from L1/MALL for R=3,4 so W2 uses only 2 KiB LDS
// (full 2 WG/CU occupancy across C=1..8) while keeping exact Dot2 order.
template <int K, int R>
__device__ __forceinline__ void ShortW2Tile(
    const ExpertView& w2, const uint16_t* xh_in, float* output, const int* inv, int col, uint32_t* lds) {
  constexpr int T = TileDwords(K), PF = 2;
  const int lane = int(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 5), q = lane & 3;
  const int b = col / 16 + wave, blocks = w2.in / 16;
  const LaneWindow<K> win(lane);
  const auto rs = StreamRsrc(w2.tiles + size_t(b) * blocks * T, uint32_t(blocks * T * 4));
  const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xh_in);
  const size_t row_words = size_t(w2.in / 2);
  float lo[R][2] = {}, hi[R][2] = {};
  uint32_t words[PF][3];
  auto load = [&](int a, int f) {
#pragma unroll
    for (int j = 0; j < 3; j++)
      words[f][j] = __builtin_amdgcn_raw_buffer_load_b32(rs, 4 * ((win.d0 + j) % T) + a * T * 4, 0, kCacheSlcDlc);
  };
#pragma unroll
  for (int f = 0; f < PF; f++) load(f, f);
  for (int base = 0; base < blocks; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; f++) {
      const int a = base + f;
      uint32_t xa[R], xb[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        xa[r] = x32[size_t(r) * row_words + a * 8 + q];
        xb[r] = x32[size_t(r) * row_words + a * 8 + 4 + q];
      }
      __half2 p[4];
      DecodeLane<K, kMulMode>(words[f][0], words[f][1], words[f][2], win.shift, p);
      load(a + PF, f);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int r = 0; r < R; r++) {
        auto low = __builtin_bit_cast(__half2, xa[r]);
        auto high = __builtin_bit_cast(__half2, xb[r]);
        lo[r][0] = Dot2(p[0], low, lo[r][0]); hi[r][0] = Dot2(p[1], high, hi[r][0]);
        lo[r][1] = Dot2(p[2], low, lo[r][1]); hi[r][1] = Dot2(p[3], high, hi[r][1]);
      }
    }
  }
  float* partial = reinterpret_cast<float*>(lds);
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float sum = lo[r][j] + hi[r][j];
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      if (!q) partial[r * 128 + wave * 16 + (lane >> 2) + j * 8] = sum;
    }
  }
  __syncthreads();
  if (wave < R) {
    float v[4];
    LinOutLane<true>(partial + wave * 128 + lane * 4, reinterpret_cast<const __half*>(w2.sv + col + lane * 4), v);
    float* dst = output + size_t(inv[wave]) * kRank + col + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = v[i];
  }
  __syncthreads();
}

static __global__ void __launch_bounds__(256) ProductShortW1(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, uint16_t* xh_out) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->small;
  const int col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemv[i];
    const auto w1 = table[tile.id], w2 = table[kExperts + tile.id];
    if (col >= w1.out) continue;
    const uint16_t* src = xh_in + size_t(tile.base) * kRank;
    uint16_t* dst = xh_out + size_t(tile.base) * kExpert;
    auto dispatch_r = [&]<int K>() {
      switch (tile.count) {
        case 1: ShortW1Tile<K, 1>(w1, w2, src, dst, col, lds); break;
        case 2: ShortW1Tile<K, 2>(w1, w2, src, dst, col, lds); break;
        case 3: ShortW1Tile<K, 3>(w1, w2, src, dst, col, lds); break;
        case 4: ShortW1Tile<K, 4>(w1, w2, src, dst, col, lds); break;
      }
    };
    switch (w1.k) {
      case 1: dispatch_r.template operator()<1>(); break;
      case 15: dispatch_r.template operator()<15>(); break;
      case 2: dispatch_r.template operator()<2>(); break;
      case 25: dispatch_r.template operator()<25>(); break;
    }
  }
}

// Keep R=1,2 (256-thread LDS GEMV, ~82 VGPRs, 3-4 WG/CU) separate from R=3,4 (L1/MALL PF=2, 2 WG/CU).
static __global__ void __launch_bounds__(256) ProductShortW2R12(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, float* output) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->small12;
  const int col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemv12[i];
    const auto w2 = table[kExperts + tile.id];
    const uint16_t* src = xh_in + size_t(tile.base) * kExpert;
    const int* inv = plan->inv + tile.base;
    auto dispatch_r = [&]<int K>() {
      if (tile.count == 1) ShortW2LdsTile<K, 1>(w2, src, output, inv, col, lds);
      else ShortW2LdsTile<K, 2>(w2, src, output, inv, col, lds);
    };
    switch (w2.k) {
      case 1: dispatch_r.template operator()<1>(); break;
      case 15: dispatch_r.template operator()<15>(); break;
      case 2: dispatch_r.template operator()<2>(); break;
      case 25: dispatch_r.template operator()<25>(); break;
    }
  }
}

static __global__ void __launch_bounds__(256) ProductShortW2R34(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, float* output) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->small34;
  const int col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemv34[i];
    const auto w2 = table[kExperts + tile.id];
    const uint16_t* src = xh_in + size_t(tile.base) * kExpert;
    const int* inv = plan->inv + tile.base;
    auto dispatch_r = [&]<int K>() {
      if (tile.count == 3) ShortW2Tile<K, 3>(w2, src, output, inv, col, lds);
      else ShortW2Tile<K, 4>(w2, src, output, inv, col, lds);
    };
    switch (w2.k) {
      case 1: dispatch_r.template operator()<1>(); break;
      case 15: dispatch_r.template operator()<15>(); break;
      case 2: dispatch_r.template operator()<2>(); break;
      case 25: dispatch_r.template operator()<25>(); break;
    }
  }
}

static __global__ void __launch_bounds__(256) ProductShortW1R1(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, uint16_t* xh_out) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->small1, col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemv1[i];
    const auto w1 = table[tile.id], w2 = table[kExperts + tile.id];
    if (col >= w1.out) continue;
    const uint16_t* src = xh_in + size_t(tile.base) * kRank;
    uint16_t* dst = xh_out + size_t(tile.base) * kExpert;
    switch (w1.k) {
      case 1: ShortW1Tile<1, 1>(w1, w2, src, dst, col, lds); break;
      case 15: ShortW1Tile<15, 1>(w1, w2, src, dst, col, lds); break;
      case 2: ShortW1Tile<2, 1>(w1, w2, src, dst, col, lds); break;
      case 25: ShortW1Tile<25, 1>(w1, w2, src, dst, col, lds); break;
    }
  }
}

static __global__ void __launch_bounds__(256) ProductShortW1RN(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, uint16_t* xh_out) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->smallN, col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemvN[i];
    const auto w1 = table[tile.id], w2 = table[kExperts + tile.id];
    if (col >= w1.out) continue;
    const uint16_t* src = xh_in + size_t(tile.base) * kRank;
    uint16_t* dst = xh_out + size_t(tile.base) * kExpert;
    auto dispatch_r = [&]<int K>() {
      switch (tile.count) {
        case 2: ShortW1Tile<K, 2>(w1, w2, src, dst, col, lds); break;
        case 3: ShortW1Tile<K, 3>(w1, w2, src, dst, col, lds); break;
        case 4: ShortW1Tile<K, 4>(w1, w2, src, dst, col, lds); break;
      }
    };
    switch (w1.k) {
      case 1: dispatch_r.template operator()<1>(); break;
      case 15: dispatch_r.template operator()<15>(); break;
      case 2: dispatch_r.template operator()<2>(); break;
      case 25: dispatch_r.template operator()<25>(); break;
    }
  }
}

static __global__ void __launch_bounds__(256) ProductShortW2R1(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, float* output) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->small1, col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemv1[i];
    const auto w2 = table[kExperts + tile.id];
    const uint16_t* src = xh_in + size_t(tile.base) * kExpert;
    const int* inv = plan->inv + tile.base;
    switch (w2.k) {
      case 1: ShortW2LdsTile<1, 1>(w2, src, output, inv, col, lds); break;
      case 15: ShortW2LdsTile<15, 1>(w2, src, output, inv, col, lds); break;
      case 2: ShortW2LdsTile<2, 1>(w2, src, output, inv, col, lds); break;
      case 25: ShortW2LdsTile<25, 1>(w2, src, output, inv, col, lds); break;
    }
  }
}

static __global__ void __launch_bounds__(256) ProductShortW2RN(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_in, float* output) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->smallN, col = int(blockIdx.x) * 128;
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = plan->gemvN[i];
    const auto w2 = table[kExperts + tile.id];
    const uint16_t* src = xh_in + size_t(tile.base) * kExpert;
    const int* inv = plan->inv + tile.base;
    auto dispatch_r = [&]<int K>() {
      switch (tile.count) {
        case 2: ShortW2LdsTile<K, 2>(w2, src, output, inv, col, lds); break;
        case 3: ShortW2Tile<K, 3>(w2, src, output, inv, col, lds); break;
        case 4: ShortW2Tile<K, 4>(w2, src, output, inv, col, lds); break;
      }
    };
    switch (w2.k) {
      case 1: dispatch_r.template operator()<1>(); break;
      case 15: dispatch_r.template operator()<15>(); break;
      case 2: dispatch_r.template operator()<2>(); break;
      case 25: dispatch_r.template operator()<25>(); break;
    }
  }
}

// ---- Sized Packed WMMA Tiles (RM = 1, 2, 4; NB = 2; Fused W1/W2 Epilogues) ----

template <int K, int RM, bool Down>
__device__ __forceinline__ void WmmaTileBody(
    const ExpertView& w, const uint16_t* w2_su, const __half* x_tile,
    __half* xh_w2, float* output, const int* inv, int rows, int b0, float* stage) {
  const Exl3GemmJob job{w.tiles, x_tile, nullptr, nullptr, w.in, w.out, rows, 1, K, rows, 0};
  const Exl3GemmItem item{0, 0, 0, b0};
  GemmF8 acc[2 * RM];
  PrefillWideBody<K, RM, 2, true, true, true>(job, item, reinterpret_cast<uint32_t*>(stage), acc);
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int col = b0 * 16 + lane * 4;
  __half sv_sc[4];
  LinScaleLane(reinterpret_cast<const __half*>(w.sv), col, sv_sc);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = r * 16;
    if (r0 >= rows) break;
    GemmGroupSync();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * 2 + n) * 16 + (lane & 15)] = acc[n * RM + r][z];
    }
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
        __half* dst = xh_w2 + PackedIndex(r0 + lr, col, rows);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = __ushort_as_half(enc[i]);
      } else {
        float* dst = output + size_t(inv[r0 + lr]) * kRank + col;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v[i];
      }
    }
  }
  GemmGroupSync();
}

template <int RM, bool Down>
static __global__ void __launch_bounds__(128) ProductWmmaKernel(
    const Plan* plan, const ExpertView* table, const uint16_t* xh_w1,
    uint16_t* xh_w2, float* output) {
  const Tile* tasks = RM == 1 ? plan->t16 : (RM == 2 ? plan->t32 : plan->t64);
  const int n = RM == 1 ? plan->n16 : (RM == 2 ? plan->n32 : plan->n64);
  const int b0 = int(blockIdx.x) * 8;
  alignas(16) __shared__ float stage[16 * kFusedPad];
  for (int i = int(blockIdx.y); i < n; i += int(gridDim.y)) {
    const auto tile = tasks[i];
    const auto w = table[(Down ? kExperts : 0) + tile.id];
    if (b0 * 16 >= w.out) continue;
    const uint16_t* w2_su = Down ? nullptr : table[kExperts + tile.id].su;
    const __half* x_tile = reinterpret_cast<const __half*>(
        Down ? (xh_w2 + size_t(tile.base) * kExpert) : (xh_w1 + size_t(tile.base) * kRank));
    __half* dst_w2 = Down ? nullptr : reinterpret_cast<__half*>(xh_w2 + size_t(tile.base) * kExpert);
    const int* inv = Down ? (plan->inv + tile.base) : nullptr;
    auto run = [&]<int K>() {
      WmmaTileBody<K, RM, Down>(w, w2_su, x_tile, dst_w2, output, inv, tile.count, b0, stage);
    };
    switch (w.k) {
      case 1: run.template operator()<1>(); break;
      case 15: run.template operator()<15>(); break;
      case 2: run.template operator()<2>(); break;
      case 25: run.template operator()<25>(); break;
    }
  }
}

// Precondition: router top-k selection assigns distinct expert IDs within each row
// (ids[r * top + i] != ids[r * top + j] for i != j), so each row's slots map to disjoint expert groups.
inline void Run(Plan* plan, const ExpertView* table, const int* ids, int rows, int top, const float* x,
                float* middle, uint16_t* xh, float* output, bool decode, bool full_panel = false) {
  if (rows <= 0 || rows > kRows || top <= 0 || top > kTop)
    throw std::invalid_argument("invalid Flash route shape");
  const int slots = rows * top;
  Schedule<<<1, kExperts>>>(plan, ids, slots, kExactChunk * top, decode, full_panel && !decode);
  HIP_OK(hipGetLastError());
  constexpr int waves = 4;
  static_assert(kRank % (128 * waves) == 0 && kExpert % (128 * waves) == 0);
  MapIn<<<dim3(kRank / (128 * waves), rows), 32 * waves>>>(plan, table, ids, top, x, xh);
  HIP_OK(hipGetLastError());
  // Reuse middle (float[kRoutes*kExpert]) as packed/contiguous uint16_t xh_w2 (<= half its bytes).
  auto* xh_w2 = reinterpret_cast<uint16_t*>(middle);
  const int y_short = std::min(slots, 128);
  const bool split_r1 = (rows >= 6);
  if (split_r1) {
    const int yN = std::min(slots / 2, 128);
    ProductShortW1R1<<<dim3(kExpert / 128, y_short), 256, kRank * 2 + 128 * 4>>>(plan, table, xh, xh_w2);
    HIP_OK(hipGetLastError());
    ProductShortW1RN<<<dim3(kExpert / 128, yN), 256, kShort * (kRank * 2 + 128 * 4)>>>(plan, table, xh, xh_w2);
    HIP_OK(hipGetLastError());
  } else {
    const int w1_rows = std::min(rows, kShort);
    ProductShortW1<<<dim3(kExpert / 128, y_short), 256, size_t(w1_rows) * (kRank * 2 + 128 * 4)>>>(
        plan, table, xh, xh_w2);
    HIP_OK(hipGetLastError());
  }
  const bool use_wmma = !decode && (full_panel ? rows >= 5 : rows >= 16);
  if (use_wmma) {
    const int y16 = std::min(kExperts, 128);
    ProductWmmaKernel<1, false><<<dim3(kExpert / 128, y16), 128>>>(plan, table, xh, xh_w2, output);
    HIP_OK(hipGetLastError());
    if (rows >= 17) {
      ProductWmmaKernel<2, false><<<dim3(kExpert / 128, std::min(kExperts, 128)), 128>>>(plan, table, xh, xh_w2, output);
      HIP_OK(hipGetLastError());
    }
    if (rows >= 33) {
      ProductWmmaKernel<4, false><<<dim3(kExpert / 128, std::min(std::max(1, slots / 16), 128)), 128>>>(
          plan, table, xh, xh_w2, output);
      HIP_OK(hipGetLastError());
    }
  }
  if (split_r1) {
    const int yN = std::min(slots / 2, 128);
    ProductShortW2R1<<<dim3(kRank / 128, y_short), 256, kExpert * 2 + 128 * 4>>>(plan, table, xh_w2, output);
    HIP_OK(hipGetLastError());
    ProductShortW2RN<<<dim3(kRank / 128, yN), 256, 2 * (kExpert * 2 + 128 * 4)>>>(plan, table, xh_w2, output);
    HIP_OK(hipGetLastError());
  } else {
    const int w2_r12 = std::min(rows, 2);
    ProductShortW2R12<<<dim3(kRank / 128, y_short), 256, size_t(w2_r12) * (kExpert * 2 + 128 * 4)>>>(
        plan, table, xh_w2, output);
    HIP_OK(hipGetLastError());
    if (rows >= 3) {
      const int y34 = std::min(std::max(1, slots / 3), 128);
      ProductShortW2R34<<<dim3(kRank / 128, y34), 256, size_t(kShort) * 128 * 4>>>(plan, table, xh_w2, output);
      HIP_OK(hipGetLastError());
    }
  }
  if (use_wmma) {
    const int y16 = std::min(kExperts, 128);
    ProductWmmaKernel<1, true><<<dim3(kRank / 128, y16), 128>>>(plan, table, xh, xh_w2, output);
    HIP_OK(hipGetLastError());
    if (rows >= 17) {
      ProductWmmaKernel<2, true><<<dim3(kRank / 128, std::min(kExperts, 128)), 128>>>(plan, table, xh, xh_w2, output);
      HIP_OK(hipGetLastError());
    }
    if (rows >= 33) {
      ProductWmmaKernel<4, true><<<dim3(kRank / 128, std::min(std::max(1, slots / 16), 128)), 128>>>(
          plan, table, xh, xh_w2, output);
      HIP_OK(hipGetLastError());
    }
  }
}
}  // namespace crucible::nemochonk::flash::groups
