// SPDX-License-Identifier: Apache-2.0
// FrontTile mul1. The caller owns the split plan, scratch and output mapping.
#pragma once
#include "prefill_linear.h"
#include <stdexcept>

namespace crucible::lin_fused {
// Four waves double the number of blocks on short projections. For large
// batches, share one activation transform across all eight column tiles.
template<int R> inline constexpr int kWaves = R <= 4 ? 4 : 8;
// Prefetch one 128-input transform at a time. The two chunks keep the
// weight ring small enough for the mixed one-row grids on gfx1151.
constexpr int kPrefetchChunks = 128 / (16 * kFrontTiles);
template<int K> inline constexpr int kWords = kFrontTiles * TileDwords(K);
constexpr int kVectorWords = 32 * sizeof(U32x4) / sizeof(uint32_t);

// One wave owns four contiguous tiles. K3 and K3.5 use exactly 24 and 28
// lanes. K5 adds one full wave of dwords after the 512-byte vector load.
template<int K> struct Chunk {
  static_assert(K == 3 || K == 35 || K == 4 || K == 5);
  U32x4 lo;
  uint32_t hi;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, uint32_t offset, int lane) {
    // Keep the step in an SGPR until use, but include it in the bounds-checked
    // vector offset. Unused lanes read zero into padding, not the next column.
    asm volatile("" : "+s"(offset));
    const uint32_t vo = lane < kWords<K> / 4 ? offset + lane * 16 : UINT32_MAX - 15;
    lo = LoadB128<kCacheSlcDlc>(rs, vo, 0);
    if constexpr (K == 5)
      hi = __builtin_amdgcn_raw_buffer_load_b32(rs, offset + 4 * (kVectorWords + lane), 0, kCacheSlcDlc);
    __builtin_amdgcn_sched_barrier(0);
  }

  __device__ __forceinline__ void Stage(uint32_t* tile, int lane) const {
    // Only this wave reads or overwrites the window, including ring wraparound.
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
    reinterpret_cast<U32x4*>(tile)[lane] = lo;
    if constexpr (K == 5) tile[kVectorWords + lane] = hi;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
  }
};

template<int R>
__device__ __forceinline__ void Transform(const LinJob& j, int split, int blocks, int wave, int lane,
                                           __half* xs) {
  // Interleave the R rows of each 16-column fragment for ds_read2.
  for (int i = wave; i < R * blocks; i += kWaves<R>) {
    const int row = i / blocks, blk = i % blocks;
    const int c = (split * blocks + blk) * 128 + 4 * lane;
    float v[4];
    LinInLane<false, true>(j.src + size_t(row) * j.lds + c, j.suh + c, v);
    const int offset = ((blk * 8 + lane / 4) * R + row) * 16 + (lane % 4) * 4;
#pragma unroll
    for (int h = 0; h < 4; ++h) xs[offset + h] = __float2half(v[h] * kHadNorm);
  }
}

// Each pair shares one activation. Swap only the factors on Y so the two
// reads in each source slot use different gfx11 banks. Give each unrolled
// row its own even/odd accumulator pair to avoid copies between dots.
__device__ __forceinline__ void DecodeDots(int row, const __half2 w[4], __half2 a, __half2 b,
                                           float& x, float& y) {
#if defined(__gfx1151__)
  const auto bits = [](__half2 h) { return __builtin_bit_cast(uint32_t, h); };
#define FRONT_DOTS(X, Y)                                                                            \
  asm("v_dual_dot2acc_f32_f16 %0, %2, %6 :: v_dual_dot2acc_f32_f16 %1, %6, %4\n\t"                \
      "v_dual_dot2acc_f32_f16 %0, %3, %7 :: v_dual_dot2acc_f32_f16 %1, %7, %5"                    \
      : "+{v" #X "}"(x), "+{v" #Y "}"(y)                                                          \
      : "{v1}"(bits(w[0])), "{v3}"(bits(w[1])), "{v2}"(bits(w[2])), "{v6}"(bits(w[3])),           \
        "{v4}"(bits(a)), "{v5}"(bits(b)))
  switch (row) {
    case 0: FRONT_DOTS(8, 9); return;
    case 1: FRONT_DOTS(10, 11); return;
    case 2: FRONT_DOTS(12, 13); return;
    case 3: FRONT_DOTS(14, 15); return;
    case 4: FRONT_DOTS(16, 17); return;
    case 5: FRONT_DOTS(18, 19); return;
    case 6: FRONT_DOTS(20, 21); return;
    case 7: FRONT_DOTS(22, 23); return;
  }
#undef FRONT_DOTS
#endif
  DualDot2(w, a, b, x, y);
}

template<int K, bool PairDots, int R>
__device__ __forceinline__ void Contract(const uint32_t* tile, const __half2* xs, int lane,
                                         float (&acc)[R][2]) {
  constexpr int T = TileDwords(K);
  const LaneWindow<K> win(lane);
#pragma unroll
  for (int f = 0; f < kFrontTiles; ++f) {
    const auto* t = tile + f * T;
    __half2 p[4];
    DecodeLane<K, kMulMode, kCbMul1>(t[win.d0], t[(win.d0 + 1) % T], t[(win.d0 + 2) % T], win.shift, p);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto* x = xs + (f * R + r) * 8 + (lane & 3);
      if constexpr (PairDots) DecodeDots(r, p, x[0], x[4], acc[r][0], acc[r][1]);
      else DualDot2(p, x[0], x[4], acc[r][0], acc[r][1]);
      // Finish these dots before the scheduling barrier. Otherwise LLVM
      // can keep four tiles of decoded pairs and activations live together.
      asm volatile("" : "+v"(acc[r][0]), "+v"(acc[r][1]));
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

template<class Store>
__device__ __forceinline__ void StoreLane(Store store, int row, int col, const float (&v)[4]) {
  if constexpr (requires { store.Store4(row, col, v); }) {
    store.Store4(row, col, v);
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c) store(row, col + c, v[c]);
  }
}

template<int R, class Store>
__device__ __forceinline__ void Finish(const LinJob& j, Store store, int split, int group, int b,
                                       int wave, int lane, float (&acc)[R][2], uint32_t* last) {
  constexpr int parts = kFrontCols / kWaves<R>;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float* out = j.partial + (size_t(split) * R + r) * j.O + 16 * b + lane / 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = acc[r][h];
      v += __shfl_xor(v, 1);
      v += __shfl_xor(v, 2);
      if (!(lane & 3)) out[8 * h] = v;
    }
  }
  // Release every producer's stores before election. The barrier also ends
  // all reads of the activation buffer before wave zero reuses its first word.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* counter = j.done + group;
    *last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            unsigned(parts * j.S - 1);
    if (*last) __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!*last || wave >= R) return;
  // Invalidate L0/L1 on every consumer wave before reading other blocks' partials.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  const int col = 128 * group + 4 * lane;
  for (int row = wave; row < R; row += kWaves<R>) {
    float sum[4] = {};
    for (int s = 0; s < j.S; ++s) {
      const float* p = j.partial + (size_t(s) * R + row) * size_t(j.O) + col;
#pragma unroll
      for (int c = 0; c < 4; ++c) sum[c] += p[c];
    }
    float v[4];
    // Keep the five output WHT signs out of the weight loop's live registers.
    asm volatile("" : "+v"(lane));
    LinOutLaneAt(sum, j.svh + col, v, lane);
    StoreLane(store, row, col, v);
  }
}

// Mixed MoE grids also call this helper. Only the two front grids opt in.
template<int K, int R, bool PairDots, class Store>
__device__ __forceinline__ void DecodeBlock(const LinJob& j, Store store, int idx,
                                            uint32_t* weight, uint32_t* xs) {
  constexpr int waves = kWaves<R>, parts = kFrontCols / waves, depth = kPrefetchChunks;
  constexpr uint32_t bytes = kWords<K> * sizeof(uint32_t);
  constexpr int staged = std::max(kWords<K>, kVectorWords);
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  // Flatten FrontTile's [split, group, column] order, with part varying fastest.
  const int groups = j.O / 128;
  auto* tile = weight + wave * staged;
  const int split = idx / groups, group = idx % groups;
  const int column = (blockIdx.x % parts) * waves + wave;
  const int steps = j.I / j.S / (16 * kFrontTiles);
  const uint32_t stride = j.S * groups * kFrontCols * bytes;
  const auto* base = j.tiles + (size_t(idx) * kFrontCols + column) * kWords<K>;
  const auto rs = StreamRsrc(base, (steps - 1) * stride + bytes);
  Transform<R>(j, split, steps / 2, wave, lane, reinterpret_cast<__half*>(xs));
  __syncthreads();
  Chunk<K> ring[depth];
#pragma unroll
  for (int d = 0; d < depth; ++d) ring[d].Load(rs, d * stride, lane);
  float acc[R][2] = {};
  const auto* x = reinterpret_cast<const __half2*>(xs);
  // Apply validates whole transforms, so every iteration has two chunks.
#pragma unroll 1
  for (int q = 0; q < steps; q += depth) {
#pragma unroll
    for (int d = 0; d < depth; ++d) {
      ring[d].Stage(tile, lane);
      ring[d].Load(rs, (q + d + depth) * stride, lane);
      Contract<K, PairDots>(tile, x + (q + d) * kFrontTiles * R * 8, lane, acc);
    }
  }
  Finish<R>(j, store, split, group, group * kFrontCols + column, wave, lane, acc, xs);
}

template<int K, int R, class Store>
__global__ void __launch_bounds__(32 * kWaves<R>) FrontDecode(LinJob j, Store store) {
  constexpr int parts = kFrontCols / kWaves<R>;
  __shared__ __attribute__((aligned(16))) uint32_t weight[kWaves<R> * std::max(kWords<K>, kVectorWords)];
  extern __shared__ __attribute__((aligned(16))) uint32_t xs[];
  DecodeBlock<K, R, true>(j, store, blockIdx.x / parts, weight, xs);
}

// Single-pass Split-K FrontTile WMMA for batched decode/verify (R in [9..32]).
// Eight waves own 128 output columns with coalesced FrontTile b128/b32 loads,
// zero K-loop group barriers, and deterministic split-order reduction.
template<int K, int RM, class Store>
__device__ __forceinline__ void FrontWmmaSplitBlock(const LinJob& j, Store store, int idx,
                                                    uint32_t* w_chunk, uint32_t* b_stage, uint32_t* last) {
  static_assert(RM == 1 || RM == 2);
  constexpr int T = TileDwords(K);
  constexpr int depth = kPrefetchChunks;
  constexpr uint32_t bytes = kWords<K> * sizeof(uint32_t);
  constexpr int staged = std::max(kWords<K>, kVectorWords);
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int groups = j.O / 128;
  const int split = idx / groups, group = idx % groups;
  const int steps = j.I / j.S / (16 * kFrontTiles);
  const int span = steps * kFrontTiles;
  const uint32_t stride = uint32_t(j.S) * uint32_t(groups) * kFrontCols * bytes;
  const auto* base = j.tiles + (size_t(idx) * kFrontCols + wave) * kWords<K>;
  const auto rs = StreamRsrc(base, (steps - 1) * stride + bytes);
  Chunk<K> ring[depth];
#pragma unroll
  for (int d = 0; d < depth; ++d) ring[d].Load(rs, d * stride, lane);

  const uint32_t xbytes = uint32_t(size_t(j.R) * size_t(j.I) * sizeof(__half));
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.xh), xbytes);
  const int astep = j.R * 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = row < j.R ? uint32_t(row) * 32u : xbytes;
  }

  uint32_t* tile = w_chunk + wave * staged;
  uint32_t* b_wave = b_stage + wave * kGemmWaveWords;
  const LaneWindow<K> lw(lane);
  GemmF8 acc[RM] = {};
  const int a_start = split * span;

#pragma unroll 1
  for (int q = 0; q < steps; q += depth) {
#pragma unroll
    for (int d = 0; d < depth; ++d) {
      ring[d].Stage(tile, lane);
      ring[d].Load(rs, (q + d + depth) * stride, lane);
#pragma unroll
      for (int f = 0; f < kFrontTiles; ++f) {
        const int a = a_start + (q + d) * kFrontTiles + f;
        GemmH16 afr[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r)
          afr[r] = GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
        const uint32_t* t = tile + f * T;
        __half2 p2[4];
        DecodeLane<K, kMulTrue16, kCbMul1>(t[lw.d0], t[(lw.d0 + 1) % T], t[(lw.d0 + 2) % T], lw.shift, p2);
        const GemmH16 bf = GemmBFragment<true>(p2, b_wave, lane);
#pragma unroll
        for (int r = 0; r < RM; ++r)
          acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[r]);
      }
    }
  }

  const size_t col_base = size_t(group) * 128u + size_t(wave) * 16u + size_t(lane & 15);
  float* p_split = j.partial + size_t(split) * size_t(j.R) * size_t(j.O) + col_base;
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = r * 16 + 2 * z + (lane >> 4);
      if (row < j.R) p_split[size_t(row) * size_t(j.O)] = acc[r][z];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* counter = j.done + group;
    *last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            unsigned(j.S - 1);
    if (*last) __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!*last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  const int col = 128 * group + 4 * lane;
  for (int row = wave; row < j.R; row += 8) {
    float sum[4] = {};
    for (int s = 0; s < j.S; ++s) {
      const float* p = j.partial + (size_t(s) * size_t(j.R) + size_t(row)) * size_t(j.O) + col;
#pragma unroll
      for (int c = 0; c < 4; ++c) sum[c] += p[c];
    }
    float v[4];
    int out_lane = lane;
    asm volatile("" : "+v"(out_lane));
    LinOutLaneAt(sum, j.svh + col, v, out_lane);
    StoreLane(store, row, col, v);
  }
}

template<int K, int RM, class Store>
__global__ void __launch_bounds__(256) FrontWmmaSplit(LinJob j, Store store) {
  __shared__ __attribute__((aligned(16))) uint32_t w_chunk[8 * std::max(kWords<K>, kVectorWords)];
  __shared__ __attribute__((aligned(16))) uint32_t b_stage[8 * kGemmWaveWords];
  __shared__ uint32_t last;
  FrontWmmaSplitBlock<K, RM>(j, store, blockIdx.x, w_chunk, b_stage, &last);
}

// Packed [I/16,R,16] input, without device job lists or allocations during capture.
__device__ __forceinline__ void PackRow(const LinJob& j) {
  const int row = blockIdx.y, c = 128 * blockIdx.x + 4 * (threadIdx.x & 31);
  float v[4];
  LinInLane<false, true>(j.src + size_t(row) * size_t(j.lds) + c, j.suh + c, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) j.xh[PackedIndex(row, c + i, j.R)] = __float2half(v[i] * kHadNorm);
}
static __global__ void PackInput(LinJob j) { PackRow(j); }

static __global__ void __launch_bounds__(256) PackInputBatch(LinJob j) {
  const int row = int(blockIdx.y) * 8 + (threadIdx.x >> 5);
  if (row >= j.R) return;
  const int c = 128 * int(blockIdx.x) + 4 * (threadIdx.x & 31);
  float v[4];
  LinInLane<false, true>(j.src + size_t(row) * size_t(j.lds) + c, j.suh + c, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) j.xh[PackedIndex(row, c + i, j.R)] = __float2half(v[i] * kHadNorm);
}

// Larger panels reuse each decoded tile across more WMMA fragments. Keep
// two for short prompts so there are enough workgroups to fill the GPU.
constexpr int PrefillRows(int rows) { return rows >= 256 ? 128 : rows >= 128 ? 64 : 32; }
constexpr int kPrefillStage = 16 * kFusedPad;

// The WMMA sequence of PrefillWideBody<K, Rows, 1> with Depth input tiles in
// flight. A short prompt has too few waves to hide one load in each step.
template<int K, int Rows, int Depth>
__device__ __forceinline__ void PrefillRing(const Exl3GemmJob& j, const Exl3GemmItem& it, uint32_t* ws, GemmF8* acc) {
  constexpr int T = TileDwords(K);
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int tiles = j.I / 16, stride = j.Xrows * 32;
  const LaneWindow<K> win(lane);
  const size_t col = PrefillTileWalk::Col(it.b0 + wave), total = size_t(tiles) * (j.O / 16);
  const auto weights = StreamRsrc(j.tiles + col * T, uint32_t((total - col) * T * 4));
  const uint32_t extent = uint32_t(j.Xrows) * j.I * 2;
  const auto inputs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.x), extent);
  uint32_t row[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const int i = it.m0 + r * 16 + (lane & 15);
    row[r] = i < j.M ? uint32_t(i) * 32 : extent;
  }
  uint32_t* stage = ws + wave * kGemmWaveWords;
  const int o0 = win.d0 * 4, o1 = (win.d0 + 1) % T * 4, o2 = (win.d0 + 2) % T * 4;
  struct Tile { uint32_t raw[3]; GemmH16 a[Rows]; };
  Tile ring[Depth];
  PrefillTileWalk walk(j);
  auto read = [&](Tile& t, int a) {
    if (a >= tiles) return;
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      if (it.m0 + r * 16 < j.M) t.a[r] = GemmAFragment<false>(inputs, row[r], a, nullptr, 0, stride);
    const int base = walk.base * T * 4;
    t.raw[0] = __builtin_amdgcn_raw_buffer_load_b32(weights, o0 + base, 0, 0);
    t.raw[1] = __builtin_amdgcn_raw_buffer_load_b32(weights, o1 + base, 0, 0);
    t.raw[2] = K >= 5 ? __builtin_amdgcn_raw_buffer_load_b32(weights, o2 + base, 0, 0) : 0;
    walk.Next();
  };
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r] = {};
#pragma unroll
  for (int d = 0; d < Depth; ++d) read(ring[d], d);
#pragma unroll 1
  for (int a = 0; a < tiles; a += Depth) {
#pragma unroll
    for (int d = 0; d < Depth; ++d) {
      const Tile t = ring[d];
      read(ring[d], a + d + Depth);
      __half2 pair[4];
      DecodeLane<K, kMulTrue16>(t.raw[0], t.raw[1], t.raw[2], win.shift, pair);
      const GemmH16 b = GemmBFragment<true>(pair, stage, lane);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        if (it.m0 + r * 16 >= j.M) break;
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t.a[r], b, acc[r]);
      }
    }
  }
}

// Stage one fragment at a time so the output WHT can cross column boundaries.
template<int K, int Fragments, class Store>
__device__ __forceinline__ void PrefillBlock(const LinJob& j, Store store, int column, int first, float* stage) {
  static_assert(8 * kGemmWaveWords <= kPrefillStage);
  const int col = 128 * column;
  const Exl3GemmJob gemm{j.tiles, j.xh, nullptr, nullptr, j.I, j.O, j.R, 1, K, j.R, j.S};
  const Exl3GemmItem it{0, 0, first, col / 16};
  GemmF8 acc[Fragments];
  auto* words = reinterpret_cast<uint32_t*>(stage);
  if constexpr (Fragments <= 4) PrefillRing<K, Fragments, 8 / Fragments>(gemm, it, words, acc);
  else PrefillWideBody<K, Fragments, 1, true, false, false, false, true>(gemm, it, words, acc);
  const int wave = threadIdx.x / 32, lane = threadIdx.x & 31;
#pragma unroll
  for (int r = 0; r < Fragments; ++r) {
    const int base = first + 16 * r;
    if (base >= j.R) break;
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z)
      stage[(2 * z + lane / 16) * kFusedPad + 16 * wave + lane % 16] = acc[r][z];
    __syncthreads();
    for (int i = wave; i < 16 && base + i < j.R; i += 8) {
      float v[4];
      LinOutLane<true>(stage + i * kFusedPad + 4 * lane, j.svh + col + 4 * lane, v);
      StoreLane(store, base + i, col + 4 * lane, v);
    }
  }
}

template<int K, int Fragments, class Store>
__global__ void __launch_bounds__(256) FrontPrefill(LinJob j, Store store) {
  __shared__ float stage[kPrefillStage];
  PrefillBlock<K, Fragments>(j, store, blockIdx.x, 16 * Fragments * blockIdx.y, stage);
}

template<int K, int R = 1, class Store>
inline void Launch(const LinJob& j, Store store, hipStream_t stream, bool prefill = false) {
  if (prefill || j.R > 32) {
    // Check both 32-bit raw-buffer extents used by PrefillWideBody<..., FRONT=true>.
    // Divide first so very large I, O or R cannot overflow the check.
    constexpr size_t tile_bytes = size_t(TileDwords(K)) * sizeof(uint32_t);
    if (size_t(j.O / 16) > UINT32_MAX / tile_bytes / size_t(j.I / 16))
      throw std::invalid_argument("fused mul1 weight offset exceeds 32 bits");
    if (size_t(j.R) > UINT32_MAX / (size_t(j.I) * sizeof(__half)))
      throw std::invalid_argument("fused mul1 activation extent exceeds 32 bits");
    PackInput<<<dim3(j.I / 128, j.R), 32, 0, stream>>>(j);
    HIP_OK(hipGetLastError());
    const int rows = PrefillRows(j.R);
    const dim3 grid(j.O / 128, (j.R + rows - 1) / rows);
    if (rows == 128) FrontPrefill<K, 8><<<grid, 256, 0, stream>>>(j, store);
    else if (rows == 64) FrontPrefill<K, 4><<<grid, 256, 0, stream>>>(j, store);
    else FrontPrefill<K, 2><<<grid, 256, 0, stream>>>(j, store);
  } else if (j.R > 8) {
    constexpr size_t bytes = kWords<K> * sizeof(uint32_t);
    const int steps = j.I / j.S / (16 * kFrontTiles);
    if (size_t(j.S) * (j.O / 128) > (UINT32_MAX - bytes) / ((steps - 1 + kPrefetchChunks) * kFrontCols * bytes))
      throw std::invalid_argument("fused mul1 weight offset exceeds 32 bits");
    if (size_t(j.R) > UINT32_MAX / (size_t(j.I) * sizeof(__half)))
      throw std::invalid_argument("fused mul1 activation extent exceeds 32 bits");
    PackInputBatch<<<dim3(j.I / 128, (j.R + 7) / 8), 256, 0, stream>>>(j);
    HIP_OK(hipGetLastError());
    const int blocks = j.S * (j.O / 128);
    if (j.R <= 16) FrontWmmaSplit<K, 1><<<blocks, 256, 0, stream>>>(j, store);
    else FrontWmmaSplit<K, 2><<<blocks, 256, 0, stream>>>(j, store);
  } else if (j.R == R) {
    // Check the largest vector offset, including the speculative drain.
    // Divide first so even very large I, O and S cannot overflow the check.
    constexpr size_t bytes = kWords<K> * sizeof(uint32_t);
    const int steps = j.I / j.S / (16 * kFrontTiles);
    if (size_t(j.S) * (j.O / 128) > (UINT32_MAX - bytes) / ((steps - 1 + kPrefetchChunks) * kFrontCols * bytes))
      throw std::invalid_argument("fused mul1 weight offset exceeds 32 bits");
    const size_t lds = R * (j.I / j.S) * sizeof(__half);
    const int blocks = j.S * (j.O / (16 * kWaves<R>));
    FrontDecode<K, R><<<blocks, 32 * kWaves<R>, lds, stream>>>(j, store);
  } else if constexpr (R < 8) {
    return Launch<K, R + 1>(j, store, stream, false);
  }
  HIP_OK(hipGetLastError());
}

// Decode (R <= 8) needs partial[S,R,O] and zero-initialized done[O/128].
// Batched split-K WMMA (R in [9..32], !prefill) needs xh[R,I], partial[S,R,O], and done[O/128].
// Prefill needs xh[R,I]. Scratch can overlap between calls on the same stream.
template<size_t N = 0, class Store>
inline void Apply(const LinJob& j, Store store, hipStream_t stream = nullptr, bool prefill = false) {
  constexpr int k = kFusedMul1K[N];
  if (j.K == k) {
    const bool use_split_wmma = !prefill && j.R > 8 && j.R <= 32;
    const bool use_prefill = prefill || j.R > 32;
    const bool bad_scratch = use_split_wmma ? (!j.xh || !j.partial || !j.done)
                           : use_prefill ? !j.xh
                                         : (!j.partial || !j.done);
    if (j.R < 1 || j.R > 65535 || j.I <= 0 || j.O <= 0 || j.O % 128 || j.S <= 0 || j.I % j.S ||
        (j.I / j.S) % 128 || j.I / j.S > 1024 || j.lds < j.I || !j.tiles || !j.suh || !j.svh ||
        !j.src || bad_scratch)
      throw std::invalid_argument("invalid fused mul1 shape");
    Launch<k>(j, store, stream, use_prefill);
  } else if constexpr (N + 1 < kFusedMul1K.size()) {
    Apply<N + 1>(j, store, stream, prefill);
  } else {
    throw std::invalid_argument("unsupported fused mul1 width");
  }
}
}  // namespace crucible::lin_fused
