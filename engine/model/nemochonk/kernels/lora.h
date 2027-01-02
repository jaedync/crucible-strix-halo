// SPDX-License-Identifier: Apache-2.0
// Production gfx1151 (RDNA 3.5, Wave32) PEFT / rsLoRA kernels for Mistral 5 Nano (NemoChonk).
//
// Computes per-projection LoRA deltas in FP32 accumulation with 0 VGPR/SGPR scratch spills:
//   mid[row, j] = eff * sum_{k=0..in-1} A[j, k] * act(RoundBf(x[row, k]))
//   y[row, o]   = Round ? RoundBf(y[row, o] + sum_{j=0..r-1} B_T[j, o] * mid[row, j])
//                       :         (y[row, o] + sum_{j=0..r-1} B_T[j, o] * mid[row, j])
//
// Fixed-order reduction guarantees 0-ULP parity across decode (m=1..16), verify, prefill (m=17..16384),
// and the host reference in nemochonk_lora.h: every (row, j) runs the same 32-lane x 8-element
// stride-256 FMA chain and wave32 butterfly sum, and every (row, o) runs j = 0..rank-1 sequentially.
#pragma once

#include "../../../gfx1151/common.h"
#include "../nemochonk_lora.h"
#include "decode.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace crucible::nemochonk::kernels::lora {

inline constexpr int kWaveSize = 32;
inline constexpr int kStrideA = 256;       // 32 lanes * 8 BF16 elements (128-bit uint4 load per lane)
inline constexpr int kFastRankCap = 64;    // 4x unroll threshold in decode AddB
inline constexpr int kPrefillMinRows = 17; // Zero-LDS decode (m=1..16) vs 32x128 LDS prefill (m>=17)
static_assert(kLoraMidRows == 8);

namespace detail {

__device__ __forceinline__ void SchedBarrier() noexcept {
#if defined(__AMDGCN__)
  __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ uint4 LoadU32x4Aligned(const void* p) noexcept {
  uint4 v;
  __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
  return v;
}

__device__ __forceinline__ uint2 LoadU32x2Aligned(const void* p) noexcept {
  uint2 v;
  __builtin_memcpy(&v, __builtin_assume_aligned(p, 8), sizeof(v));
  return v;
}

__device__ __forceinline__ float4 LoadF32x4Aligned(const void* p) noexcept {
  float4 v;
  __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
  return v;
}

__device__ __forceinline__ void StoreF32x4Aligned(void* p, float4 v) noexcept {
  __builtin_memcpy(__builtin_assume_aligned(p, 16), &v, sizeof(v));
}

__device__ __forceinline__ void StoreU32x2Aligned(void* p, uint2 v) noexcept {
  __builtin_memcpy(__builtin_assume_aligned(p, 8), &v, sizeof(v));
}

// Single-instruction BF16 unpacking from packed u32 pairs on gfx1151.
__device__ __forceinline__ float ExpandBf16Lo(uint32_t pair) noexcept { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float ExpandBf16Hi(uint32_t pair) noexcept { return __uint_as_float(pair & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t PackBf16Pair(uint16_t lo, uint16_t hi) noexcept {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Deterministic wave32 butterfly reduction matching LoraProjectACpu's binary tree on lane 0.
__device__ __forceinline__ float Wave32SumXor(float v) noexcept {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
  return v;
}

// Matches linear::InputBits<true>(raw, false) and dense_activation[raw] bit-for-bit.
__device__ __forceinline__ uint16_t Relu2Clamp16Bf16(uint16_t raw) noexcept {
  if (raw == 0u || (raw & 0x8000u) != 0u || raw > 0x7F80u) return 0u;
  const float x = format::Expand(raw);
  const float z = fmaxf(0.f, 16.f * tanhf(x * (1.f / 16.f)));
  return format::Bfloat(z * z);
}

__device__ __forceinline__ uint32_t Relu2PairInline(uint32_t pair) noexcept {
  return PackBf16Pair(Relu2Clamp16Bf16(static_cast<uint16_t>(pair)),
                      Relu2Clamp16Bf16(static_cast<uint16_t>(pair >> 16)));
}

__device__ __forceinline__ uint32_t Relu2PairLut(uint32_t pair, const uint16_t* __restrict__ act_lut) noexcept {
  return PackBf16Pair(act_lut[static_cast<uint16_t>(pair)], act_lut[static_cast<uint16_t>(pair >> 16)]);
}

// SchedBarrier() between inline tanhf pairs caps live VGPRs (<= 58 -> 0 spills) when act_lut is null.
template <bool Activate>
__device__ __forceinline__ uint4 ApplyActVec8(uint4 packed, const uint16_t* __restrict__ act_lut) noexcept {
  if constexpr (!Activate) {
    (void)act_lut;
    return packed;
  } else {
    if (act_lut != nullptr) {
      packed.x = Relu2PairLut(packed.x, act_lut);
      packed.y = Relu2PairLut(packed.y, act_lut);
      packed.z = Relu2PairLut(packed.z, act_lut);
      packed.w = Relu2PairLut(packed.w, act_lut);
    } else {
      packed.x = Relu2PairInline(packed.x);
      SchedBarrier();
      packed.y = Relu2PairInline(packed.y);
      SchedBarrier();
      packed.z = Relu2PairInline(packed.z);
      SchedBarrier();
      packed.w = Relu2PairInline(packed.w);
    }
    return packed;
  }
}

template <bool Activate, class Input, bool Full256>
__device__ __forceinline__ uint4 LoadX8Act(const Input* __restrict__ x_row, int col, int in_dim,
                                           const uint16_t* __restrict__ act_lut) noexcept {
  uint4 packed = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (Full256) {
    (void)in_dim;
    if constexpr (std::is_same_v<Input, float>) {
      const float4 f0 = LoadF32x4Aligned(x_row + col);
      const float4 f1 = LoadF32x4Aligned(x_row + col + 4);
      packed.x = PackBf16Pair(format::Bfloat(f0.x), format::Bfloat(f0.y));
      packed.y = PackBf16Pair(format::Bfloat(f0.z), format::Bfloat(f0.w));
      packed.z = PackBf16Pair(format::Bfloat(f1.x), format::Bfloat(f1.y));
      packed.w = PackBf16Pair(format::Bfloat(f1.z), format::Bfloat(f1.w));
    } else {
      packed = LoadU32x4Aligned(x_row + col);
    }
  } else {
    uint16_t tmp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (col + c < in_dim) {
        if constexpr (std::is_same_v<Input, float>) tmp[c] = format::Bfloat(x_row[col + c]);
        else tmp[c] = x_row[col + c];
      }
    }
    packed.x = PackBf16Pair(tmp[0], tmp[1]);
    packed.y = PackBf16Pair(tmp[2], tmp[3]);
    packed.z = PackBf16Pair(tmp[4], tmp[5]);
    packed.w = PackBf16Pair(tmp[6], tmp[7]);
  }
  return ApplyActVec8<Activate>(packed, act_lut);
}

template <bool Full256>
__device__ __forceinline__ uint4 LoadA8(const uint16_t* __restrict__ a_row, int col, int in_dim) noexcept {
  if constexpr (Full256) {
    (void)in_dim;
    return LoadU32x4Aligned(a_row + col);
  } else {
    uint16_t tmp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (col + c < in_dim) tmp[c] = a_row[col + c];
    }
    return make_uint4(PackBf16Pair(tmp[0], tmp[1]), PackBf16Pair(tmp[2], tmp[3]),
                      PackBf16Pair(tmp[4], tmp[5]), PackBf16Pair(tmp[6], tmp[7]));
  }
}

__device__ __forceinline__ float Dot8Accum(float acc, uint4 xv, uint4 av) noexcept {
  acc = __fmaf_rn(ExpandBf16Lo(xv.x), ExpandBf16Lo(av.x), acc);
  acc = __fmaf_rn(ExpandBf16Hi(xv.x), ExpandBf16Hi(av.x), acc);
  acc = __fmaf_rn(ExpandBf16Lo(xv.y), ExpandBf16Lo(av.y), acc);
  acc = __fmaf_rn(ExpandBf16Hi(xv.y), ExpandBf16Hi(av.y), acc);
  acc = __fmaf_rn(ExpandBf16Lo(xv.z), ExpandBf16Lo(av.z), acc);
  acc = __fmaf_rn(ExpandBf16Hi(xv.z), ExpandBf16Hi(av.z), acc);
  acc = __fmaf_rn(ExpandBf16Lo(xv.w), ExpandBf16Lo(av.w), acc);
  acc = __fmaf_rn(ExpandBf16Hi(xv.w), ExpandBf16Hi(av.w), acc);
  return acc;
}

// One wave32 computes a (TileR x TileK) tile of `mid` with compile-time register indexing (0 spills).
template <bool Activate, class Input, int TileR, int TileK, bool Full256>
__device__ __forceinline__ void LoraAWaveTile(const Input* __restrict__ x, LoraView v, float* __restrict__ mid,
                                              int rows, int row0, int rank0, int lane,
                                              const uint16_t* __restrict__ act_lut) noexcept {
  const int tile_rows = ((rows - row0) < TileR) ? (rows - row0) : TileR;
  const int tile_ranks = ((v.rank - rank0) < TileK) ? (v.rank - rank0) : TileK;
  if (tile_rows <= 0 || tile_ranks <= 0) return;

  const Input* x_base = x + static_cast<size_t>(row0) * static_cast<size_t>(v.in);
  const uint16_t* a_base = v.a + static_cast<size_t>(rank0) * static_cast<size_t>(v.in);

  float sum[TileR][TileK];
#pragma unroll
  for (int r = 0; r < TileR; ++r) {
#pragma unroll
    for (int k = 0; k < TileK; ++k) sum[r][k] = 0.f;
  }

  const bool full_r = (tile_rows == TileR);
  const bool full_k = (tile_ranks == TileK);
  const int lane_col = 8 * lane;

#pragma unroll 1
  for (int base = 0; base < v.in; base += kStrideA) {
    const int col = base + lane_col;
    uint4 x_bf[TileR];
#pragma unroll
    for (int r = 0; r < TileR; ++r) {
      if (full_r || r < tile_rows) {
        x_bf[r] = LoadX8Act<Activate, Input, Full256>(
            x_base + static_cast<size_t>(r) * static_cast<size_t>(v.in), col, v.in, act_lut);
      } else {
        x_bf[r] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int k = 0; k < TileK; ++k) {
      if (full_k || k < tile_ranks) {
        const uint4 ak = LoadA8<Full256>(a_base + static_cast<size_t>(k) * static_cast<size_t>(v.in), col, v.in);
#pragma unroll
        for (int r = 0; r < TileR; ++r) {
          if (full_r || r < tile_rows) sum[r][k] = Dot8Accum(sum[r][k], x_bf[r], ak);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < TileR; ++r) {
    if (full_r || r < tile_rows) {
#pragma unroll
      for (int k = 0; k < TileK; ++k) {
        if (full_k || k < tile_ranks) {
          const float val = Wave32SumXor(sum[r][k]) * v.eff;
          if (lane == 0) mid[LoraMidIndex(row0 + r, rank0 + k, v.rank)] = val;
        }
      }
    }
  }
}

template <bool Activate, class Input, int TileR, int TileK, int BlockThreads, bool Full256>
static __global__ void __launch_bounds__(BlockThreads)
    LoraAKernel(const Input* __restrict__ x, LoraView v, float* __restrict__ mid, int rows,
                const uint16_t* __restrict__ act_lut) {
  static_assert(BlockThreads % kWaveSize == 0);
  constexpr int kWavesPerBlock = BlockThreads / kWaveSize;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = static_cast<int>(blockIdx.x) * kWavesPerBlock + (static_cast<int>(threadIdx.x) >> 5);
  const int k_groups = (v.rank + TileK - 1) / TileK;
  const int row0 = (wave / k_groups) * TileR;
  const int rank0 = (wave % k_groups) * TileK;
  if (row0 >= rows) return;
  LoraAWaveTile<Activate, Input, TileR, TileK, Full256>(x, v, mid, rows, row0, rank0, lane, act_lut);
}

// Reads shared `x` once for two targets (e.g. DSA q_proj + v_proj, rank <= 8 each), halving DRAM reads.
template <bool Activate, class Input, bool Full256>
static __global__ void __launch_bounds__(128)
    LoraASharedPair8x8Kernel(const Input* __restrict__ x, LoraView v0, float* __restrict__ mid0, LoraView v1,
                             float* __restrict__ mid1, int rows, const uint16_t* __restrict__ act_lut) {
  constexpr int kWavesPerBlock = 128 / kWaveSize;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * kWavesPerBlock + (static_cast<int>(threadIdx.x) >> 5);
  if (row >= rows) return;

  const Input* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(v0.in);
  float s0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float s1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int lane_col = 8 * lane;
  const int in_dim = v0.in;
  const bool full0 = (v0.rank == 8);
  const bool full1 = (v1.rank == 8);

#pragma unroll 1
  for (int base = 0; base < in_dim; base += kStrideA) {
    const int col = base + lane_col;
    const uint4 xv = LoadX8Act<Activate, Input, Full256>(x_row, col, in_dim, act_lut);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (full0 || k < v0.rank) {
        const uint4 ak = LoadA8<Full256>(v0.a + static_cast<size_t>(k) * static_cast<size_t>(in_dim), col, in_dim);
        s0[k] = Dot8Accum(s0[k], xv, ak);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (full1 || k < v1.rank) {
        const uint4 ak = LoadA8<Full256>(v1.a + static_cast<size_t>(k) * static_cast<size_t>(in_dim), col, in_dim);
        s1[k] = Dot8Accum(s1[k], xv, ak);
      }
    }
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (full0 || k < v0.rank) {
      const float val = Wave32SumXor(s0[k]) * v0.eff;
      if (lane == 0) mid0[LoraMidIndex(row, k, v0.rank)] = val;
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (full1 || k < v1.rank) {
      const float val = Wave32SumXor(s1[k]) * v1.eff;
      if (lane == 0) mid1[LoraMidIndex(row, k, v1.rank)] = val;
    }
  }
}

template <bool Round, class OutT>
__device__ __forceinline__ void AddStoreScalar(OutT* __restrict__ dst, float delta) noexcept {
  if constexpr (std::is_same_v<OutT, float>) {
    const float cur = *dst + delta;
    *dst = Round ? RoundBf(cur) : cur;
  } else {
    *dst = format::Bfloat(format::Expand(*dst) + delta);
  }
}

template <bool Round, class OutT>
__device__ __forceinline__ void AddStoreVec4(OutT* __restrict__ dst, float d0, float d1, float d2, float d3) noexcept {
  if constexpr (std::is_same_v<OutT, float>) {
    float4 cur = LoadF32x4Aligned(dst);
    cur.x += d0;
    cur.y += d1;
    cur.z += d2;
    cur.w += d3;
    if constexpr (Round) {
      cur.x = RoundBf(cur.x);
      cur.y = RoundBf(cur.y);
      cur.z = RoundBf(cur.z);
      cur.w = RoundBf(cur.w);
    }
    StoreF32x4Aligned(dst, cur);
  } else {
    const uint2 cur = LoadU32x2Aligned(dst);
    const uint16_t r0 = format::Bfloat(ExpandBf16Lo(cur.x) + d0);
    const uint16_t r1 = format::Bfloat(ExpandBf16Hi(cur.x) + d1);
    const uint16_t r2 = format::Bfloat(ExpandBf16Lo(cur.y) + d2);
    const uint16_t r3 = format::Bfloat(ExpandBf16Hi(cur.y) + d3);
    StoreU32x2Aligned(dst, make_uint2(PackBf16Pair(r0, r1), PackBf16Pair(r2, r3)));
  }
}

template <bool Full4>
__device__ __forceinline__ uint2 LoadB4(const uint16_t* __restrict__ b_row, int col, int out_dim) noexcept {
  if constexpr (Full4) {
    (void)out_dim;
    return LoadU32x2Aligned(b_row + col);
  } else {
    uint16_t tmp[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (col + c < out_dim) tmp[c] = b_row[col + c];
    }
    return make_uint2(PackBf16Pair(tmp[0], tmp[1]), PackBf16Pair(tmp[2], tmp[3]));
  }
}

// Decode AddB (m = 1..16): zero LDS, wave-uniform SGPR mid loads, guarded rows (never reads unwritten mid).
template <bool Round, class OutT, int TileRows, int BlockThreads, bool FastRank, bool Full4>
static __global__ void __launch_bounds__(BlockThreads)
    LoraBAddDecodeKernel(const float* __restrict__ mid, LoraView v, OutT* __restrict__ y, int rows) {
  const int col = 4 * (static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x));
  const int row0 = static_cast<int>(blockIdx.y) * TileRows;
  if (col >= v.out) return;
  const int tile_rows = ((rows - row0) < TileRows) ? (rows - row0) : TileRows;
  if (tile_rows <= 0) return;

  float acc[TileRows][4];
#pragma unroll
  for (int r = 0; r < TileRows; ++r) {
    acc[r][0] = 0.f;
    acc[r][1] = 0.f;
    acc[r][2] = 0.f;
    acc[r][3] = 0.f;
  }

  const bool full_r = (tile_rows == TileRows);
  constexpr int kUnroll = FastRank ? 4 : 2;
#pragma clang loop unroll_count(kUnroll)
  for (int k = 0; k < v.rank; ++k) {
    const uint2 bv = LoadB4<Full4>(v.b + static_cast<size_t>(k) * static_cast<size_t>(v.out), col, v.out);
    const float b0 = ExpandBf16Lo(bv.x);
    const float b1 = ExpandBf16Hi(bv.x);
    const float b2 = ExpandBf16Lo(bv.y);
    const float b3 = ExpandBf16Hi(bv.y);
#pragma unroll
    for (int r = 0; r < TileRows; ++r) {
      if (full_r || r < tile_rows) {
        const float mv = mid[LoraMidIndex(row0 + r, k, v.rank)];
        acc[r][0] = __fmaf_rn(mv, b0, acc[r][0]);
        acc[r][1] = __fmaf_rn(mv, b1, acc[r][1]);
        acc[r][2] = __fmaf_rn(mv, b2, acc[r][2]);
        acc[r][3] = __fmaf_rn(mv, b3, acc[r][3]);
      }
    }
  }

  OutT* y_base = y + static_cast<size_t>(row0) * static_cast<size_t>(v.out) + static_cast<size_t>(col);
#pragma unroll
  for (int r = 0; r < TileRows; ++r) {
    if (full_r || r < tile_rows) {
      OutT* dst = y_base + static_cast<size_t>(r) * static_cast<size_t>(v.out);
      if constexpr (Full4) {
        AddStoreVec4<Round>(dst, acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      } else {
        if (col + 0 < v.out) AddStoreScalar<Round>(dst + 0, acc[r][0]);
        if (col + 1 < v.out) AddStoreScalar<Round>(dst + 1, acc[r][1]);
        if (col + 2 < v.out) AddStoreScalar<Round>(dst + 2, acc[r][2]);
        if (col + 3 < v.out) AddStoreScalar<Round>(dst + 3, acc[r][3]);
      }
    }
  }
}

// Prefill AddB (m >= 17): 32x128 tile per 256-thread WG (13 KiB LDS -> 4 WGs/CU, 32x B_T reuse, 0 bank conflicts).
template <bool Round, class OutT, bool Full128>
static __global__ void __launch_bounds__(256)
    LoraBAddTiled32x128Kernel(const float* __restrict__ mid, LoraView v, OutT* __restrict__ y, int rows) {
  __shared__ alignas(16) float s_mid[32][40];
  __shared__ alignas(16) uint16_t s_b[32][128];
  const int col0 = static_cast<int>(blockIdx.x) * 128;
  const int row0 = static_cast<int>(blockIdx.y) * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 31;
  const int ty = tid >> 5;

  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    acc[r][0] = 0.f;
    acc[r][1] = 0.f;
    acc[r][2] = 0.f;
    acc[r][3] = 0.f;
  }

  const int b_row_local = tid >> 4;
  const int b_vec_col = (tid & 15) * 8;
  const int kk_mid = tid >> 3;
  const int r8 = tid & 7;
  const int g0 = row0 >> 3;

  for (int k0 = 0; k0 < v.rank; k0 += 32) {
    const int k_mid = k0 + kk_mid;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int r_local = g * 8 + r8;
      const int row_idx = row0 + r_local;
      float val = 0.f;
      if (row_idx < rows && k_mid < v.rank) {
        const size_t off = (static_cast<size_t>(g0 + g) * static_cast<size_t>(v.rank) + static_cast<size_t>(k_mid)) *
                               8u +
                           static_cast<size_t>(r8);
        val = mid[off];
      }
      s_mid[kk_mid][r_local] = val;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int kk = half * 16 + b_row_local;
      const int k_idx = k0 + kk;
      const int c_abs = col0 + b_vec_col;
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (k_idx < v.rank) {
        const uint16_t* b_row = v.b + static_cast<size_t>(k_idx) * static_cast<size_t>(v.out);
        if constexpr (Full128) {
          raw = LoadU32x4Aligned(b_row + c_abs);
        } else {
          uint16_t tmp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            if (c_abs + c < v.out) tmp[c] = b_row[c_abs + c];
          }
          raw = make_uint4(PackBf16Pair(tmp[0], tmp[1]), PackBf16Pair(tmp[2], tmp[3]),
                           PackBf16Pair(tmp[4], tmp[5]), PackBf16Pair(tmp[6], tmp[7]));
        }
      }
      __builtin_memcpy(__builtin_assume_aligned(&s_b[kk][b_vec_col], 16), &raw, sizeof(raw));
    }

    __syncthreads();

    const int kend = ((v.rank - k0) < 32) ? (v.rank - k0) : 32;
#pragma unroll 4
    for (int kk = 0; kk < kend; ++kk) {
      const float4 mv = LoadF32x4Aligned(&s_mid[kk][ty * 4]);
      const uint2 b4 = LoadU32x2Aligned(&s_b[kk][tx * 4]);
      const float b0 = ExpandBf16Lo(b4.x);
      const float b1 = ExpandBf16Hi(b4.x);
      const float b2 = ExpandBf16Lo(b4.y);
      const float b3 = ExpandBf16Hi(b4.y);
      acc[0][0] = __fmaf_rn(mv.x, b0, acc[0][0]);
      acc[0][1] = __fmaf_rn(mv.x, b1, acc[0][1]);
      acc[0][2] = __fmaf_rn(mv.x, b2, acc[0][2]);
      acc[0][3] = __fmaf_rn(mv.x, b3, acc[0][3]);
      acc[1][0] = __fmaf_rn(mv.y, b0, acc[1][0]);
      acc[1][1] = __fmaf_rn(mv.y, b1, acc[1][1]);
      acc[1][2] = __fmaf_rn(mv.y, b2, acc[1][2]);
      acc[1][3] = __fmaf_rn(mv.y, b3, acc[1][3]);
      acc[2][0] = __fmaf_rn(mv.z, b0, acc[2][0]);
      acc[2][1] = __fmaf_rn(mv.z, b1, acc[2][1]);
      acc[2][2] = __fmaf_rn(mv.z, b2, acc[2][2]);
      acc[2][3] = __fmaf_rn(mv.z, b3, acc[2][3]);
      acc[3][0] = __fmaf_rn(mv.w, b0, acc[3][0]);
      acc[3][1] = __fmaf_rn(mv.w, b1, acc[3][1]);
      acc[3][2] = __fmaf_rn(mv.w, b2, acc[3][2]);
      acc[3][3] = __fmaf_rn(mv.w, b3, acc[3][3]);
    }

    __syncthreads();
  }

  const int col = col0 + tx * 4;
  if (!Full128 && col >= v.out) return;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row_idx = row0 + ty * 4 + r;
    if (row_idx < rows) {
      OutT* dst = y + static_cast<size_t>(row_idx) * static_cast<size_t>(v.out) + static_cast<size_t>(col);
      if constexpr (Full128) {
        AddStoreVec4<Round>(dst, acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      } else {
        if (col + 0 < v.out) AddStoreScalar<Round>(dst + 0, acc[r][0]);
        if (col + 1 < v.out) AddStoreScalar<Round>(dst + 1, acc[r][1]);
        if (col + 2 < v.out) AddStoreScalar<Round>(dst + 2, acc[r][2]);
        if (col + 3 < v.out) AddStoreScalar<Round>(dst + 3, acc[r][3]);
      }
    }
  }
}

}  // namespace detail

// x is [rows, in] in FP32 or BF16. mid must hold LoraMidIndex values of `rows` rows, rounded up to eight.
// Optional act_lut: pass a_->gpu.dense_activation when Activate=true and !exact_ for LUT speed with 0-ULP parity.
template <bool Activate = false, class Input>
inline hipError_t ProjectA(const Input* x, int rows, const LoraView& v, float* mid, hipStream_t stream = nullptr,
                           const uint16_t* act_lut = nullptr) {
  static_assert(std::is_same_v<Input, float> || std::is_same_v<Input, uint16_t>);
  if (!x || !mid || !v.a || rows <= 0 || v.rank <= 0 || v.in <= 0) return hipErrorInvalidValue;
  const bool x_aligned = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
  const bool a_aligned = (reinterpret_cast<uintptr_t>(v.a) & 15u) == 0u;
  const bool full256 = ((v.in & 255) == 0) && x_aligned && a_aligned;

  auto launch = [&]<int TileR, int TileK, int BlockThreads>() -> hipError_t {
    constexpr int kWavesPerBlock = BlockThreads / kWaveSize;
    const int k_groups = (v.rank + TileK - 1) / TileK;
    const int r_groups = (rows + TileR - 1) / TileR;
    const int blocks = (r_groups * k_groups + kWavesPerBlock - 1) / kWavesPerBlock;
    if (full256) {
      detail::LoraAKernel<Activate, Input, TileR, TileK, BlockThreads, true>
          <<<blocks, BlockThreads, 0, stream>>>(x, v, mid, rows, act_lut);
    } else {
      detail::LoraAKernel<Activate, Input, TileR, TileK, BlockThreads, false>
          <<<blocks, BlockThreads, 0, stream>>>(x, v, mid, rows, act_lut);
    }
    return hipGetLastError();
  };

  if (rows == 1) {
    if (v.rank <= 16) return launch.template operator()<1, 1, 32>();
    return launch.template operator()<1, 2, 64>();
  }
  if (rows <= 4) return launch.template operator()<4, 2, 64>();
  if (rows < kPrefillMinRows || v.rank < 8) return launch.template operator()<4, 4, 128>();
  return launch.template operator()<2, 8, 128>();
}

// Reads shared `x` once for two targets with identical `in` width (e.g. DSA q_proj + v_proj).
template <bool Activate = false, class Input>
inline hipError_t ProjectASharedPair(const Input* x, int rows, const LoraView& v0, float* mid0, const LoraView& v1,
                                     float* mid1, hipStream_t stream = nullptr, const uint16_t* act_lut = nullptr) {
  static_assert(std::is_same_v<Input, float> || std::is_same_v<Input, uint16_t>);
  if (!x || !mid0 || !mid1 || !v0.a || !v1.a || rows <= 0 || v0.in <= 0 || v0.in != v1.in || v0.rank <= 0 ||
      v1.rank <= 0) {
    return hipErrorInvalidValue;
  }
  if (rows > 1 && v0.rank <= 8 && v1.rank <= 8) {
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v0.a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v1.a) & 15u) == 0u);
    const bool full256 = ((v0.in & 255) == 0) && aligned;
    const int blocks = (rows + 3) / 4;
    if (full256) {
      detail::LoraASharedPair8x8Kernel<Activate, Input, true>
          <<<blocks, 128, 0, stream>>>(x, v0, mid0, v1, mid1, rows, act_lut);
    } else {
      detail::LoraASharedPair8x8Kernel<Activate, Input, false>
          <<<blocks, 128, 0, stream>>>(x, v0, mid0, v1, mid1, rows, act_lut);
    }
    return hipGetLastError();
  }
  const hipError_t e0 = ProjectA<Activate>(x, rows, v0, mid0, stream, act_lut);
  if (e0 != hipSuccess) return e0;
  return ProjectA<Activate>(x, rows, v1, mid1, stream, act_lut);
}

// y is [rows, out] in FP32 or BF16. Round is false only for routed_expert_down_proj.
template <bool Round = true, class OutT = float>
inline hipError_t AddB(const float* mid, int rows, const LoraView& v, OutT* y, hipStream_t stream = nullptr) {
  static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, uint16_t>);
  static_assert(Round || std::is_same_v<OutT, float>, "BF16 output requires Round == true");
  if (!mid || !y || !v.b || rows <= 0 || v.rank <= 0 || v.out <= 0) return hipErrorInvalidValue;

  const size_t y_align = std::is_same_v<OutT, float> ? 16u : 8u;
  const bool y_aligned = (reinterpret_cast<uintptr_t>(y) & (y_align - 1u)) == 0u;
  const bool b_aligned8 = (reinterpret_cast<uintptr_t>(v.b) & 7u) == 0u;
  const bool b_aligned16 = (reinterpret_cast<uintptr_t>(v.b) & 15u) == 0u;

  if (rows >= kPrefillMinRows) {
    const dim3 grid(static_cast<unsigned>((v.out + 127) / 128), static_cast<unsigned>((rows + 31) / 32));
    const bool full128 = ((v.out & 127) == 0) && y_aligned && b_aligned16;
    if (full128) {
      detail::LoraBAddTiled32x128Kernel<Round, OutT, true><<<grid, 256, 0, stream>>>(mid, v, y, rows);
    } else {
      detail::LoraBAddTiled32x128Kernel<Round, OutT, false><<<grid, 256, 0, stream>>>(mid, v, y, rows);
    }
    return hipGetLastError();
  }

  const bool full4 = ((v.out & 3) == 0) && y_aligned && b_aligned8;
  const bool fast_rank = (v.rank <= kFastRankCap);
  auto launch_decode = [&]<int TileRows, int BlockThreads>() -> hipError_t {
    const dim3 grid(static_cast<unsigned>((v.out + 4 * BlockThreads - 1) / (4 * BlockThreads)),
                    static_cast<unsigned>((rows + TileRows - 1) / TileRows));
    auto go = [&]<bool FastR, bool F4>() {
      detail::LoraBAddDecodeKernel<Round, OutT, TileRows, BlockThreads, FastR, F4>
          <<<grid, BlockThreads, 0, stream>>>(mid, v, y, rows);
    };
    if (fast_rank) {
      if (full4) go.template operator()<true, true>();
      else go.template operator()<true, false>();
    } else {
      if (full4) go.template operator()<false, true>();
      else go.template operator()<false, false>();
    }
    return hipGetLastError();
  };

  if (rows == 1) return launch_decode.template operator()<1, 32>();
  if (rows <= 4) return launch_decode.template operator()<4, 32>();
  return launch_decode.template operator()<4, 64>();
}

// The device side of NemoLoraRun.
struct Exec {
  template <bool Activate, class Input>
  static void Project(const Input* x, int rows, const LoraView& v, float* mid, const uint16_t* act_lut = nullptr) {
    HIP_OK(ProjectA<Activate>(x, rows, v, mid, nullptr, act_lut));
  }
  static void ProjectPair(const float* x, int rows, const LoraView& v0, float* mid0, const LoraView& v1, float* mid1) {
    HIP_OK(ProjectASharedPair<false>(x, rows, v0, mid0, v1, mid1));
  }
  template <bool Round>
  static void Add(const float* mid, int rows, const LoraView& v, float* y) {
    HIP_OK(AddB<Round>(mid, rows, v, y));
  }
};

}  // namespace crucible::nemochonk::kernels::lora
