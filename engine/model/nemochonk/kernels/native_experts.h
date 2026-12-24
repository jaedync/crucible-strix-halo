// SPDX-License-Identifier: Apache-2.0
// Native prefill expert kernels (Wave 1 Arm 1):
// - Design A: BF16 stored-order W2 (PackedW2Bf16Small, PromptW2Bf16) + fused PrefillMixNormPanel
// - Design B: Coalesced 128B NarrowW1<16, 32> (8x8 register transpose) + PromptW2Bf16 at all lengths
// - Design C: WideW2Bf16_LowReg128 (128x256 stored-order W2, grid.x=3, 24 KB LDS)
// - GroupInputTiled: 8x32 LDS transpose with 128B coalesced stores
// Stock decode kernels remain untouched.
#pragma once

#include "g64.h"
#include "panel.h"
#include "sparse_decode.h"
#include "sparse_prompt.h"
#include "tiled.h"

namespace crucible::nemochonk::kernels::native_experts {

__device__ __forceinline__ float RoundBfExact(float x) {
  const uint32_t u = __builtin_bit_cast(uint32_t, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;
  return format::Expand(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
}

__device__ __forceinline__ float NormSum256(float x) {
  __shared__ float partial[8];
  const int t = threadIdx.x;
#pragma unroll
  for (int d = 16; d; d /= 2) x += __shfl_down(x, d, 32);
  if ((t & 31) == 0) partial[t >> 5] = x;
  __syncthreads();
  float result = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) result += partial[i];
  __syncthreads();
  return result;
}

// Tiled GroupInput: 8 rows x 32 U32x4 (4.2 KB LDS), 100% coalesced reads + 128B coalesced writes.
static __global__ void __launch_bounds__(256) GroupInputTiledKernel(
    const float* __restrict__ x, uint16_t* __restrict__ dst,
    const int* __restrict__ perm, int slots) {
  __shared__ U32x4 smem[8][33];  // +1 pad eliminates 8-way transpose bank conflicts
  const int t = threadIdx.x;
  const int r_loc = t >> 5;
  const int c_loc = t & 31;
  const int c0 = blockIdx.x * 32;
  const int r0 = blockIdx.y * 8;
  const int r = r0 + r_loc;
  if (r < slots) {
    const int tok = perm[r] / linear::kTop;
    smem[r_loc][c_loc] = linear::Prepared(x + size_t(tok) * w2::kOut + (c0 + c_loc) * 8);
  }
  __syncthreads();
  const int r_out = t & 7;
  const int c_out = t >> 3;
  const int dst_r = r0 + r_out;
  if (dst_r < slots) {
    reinterpret_cast<U32x4*>(dst)[size_t(c0 + c_out) * slots + dst_r] = smem[r_out][c_out];
  }
}

// Design B: Coalesced 128B NarrowW1<M> (M=16, 32) using 64 threads (2 waves) and 8x8 register transpose.
__device__ __forceinline__ void SwapU32x4(U32x4& lo, U32x4& hi_v, int d, bool hi) {
  U32x4 a = lo, b = hi_v;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t send = hi ? a[c] : b[c];
    const uint32_t recv = __shfl_xor(send, d, 8);
    a[c] = hi ? recv : a[c];
    b[c] = hi ? b[c] : recv;
  }
  lo = a;
  hi_v = b;
}

__device__ __forceinline__ void Transpose8x8(
    U32x4& r0, U32x4& r1, U32x4& r2, U32x4& r3,
    U32x4& r4, U32x4& r5, U32x4& r6, U32x4& r7, int l) {
  const bool b0 = (l & 1) != 0;
  SwapU32x4(r0, r1, 1, b0);
  SwapU32x4(r2, r3, 1, b0);
  SwapU32x4(r4, r5, 1, b0);
  SwapU32x4(r6, r7, 1, b0);
  const bool b1 = (l & 2) != 0;
  SwapU32x4(r0, r2, 2, b1);
  SwapU32x4(r1, r3, 2, b1);
  SwapU32x4(r4, r6, 2, b1);
  SwapU32x4(r5, r7, 2, b1);
  const bool b2 = (l & 4) != 0;
  SwapU32x4(r0, r4, 4, b2);
  SwapU32x4(r1, r5, 4, b2);
  SwapU32x4(r2, r6, 4, b2);
  SwapU32x4(r3, r7, 4, b2);
}

template <int M>
struct NarrowW1Stage {
  U32x4 a[4][M];
  U32x4 b[4][64];
};

template <int M>
__device__ __forceinline__ void NarrowW1Body(
    NarrowW1Stage<M>& stage, linear::PanelExpert w, const uint16_t* x, uint16_t* y, int span) {
  constexpr int groups = M / 16;
  const int t = threadIdx.x;
  const int first = blockIdx.x * 64;
  const int col = first + t;
  const int c0 = (t >> 5) * 32 + (t & 15);
  const int g = t >> 3;
  const int k_seg = t & 7;
  const auto* codes = reinterpret_cast<const uint32_t*>(w.scale);
  uint32_t words[2];
  __builtin_memcpy(words, codes + col * 2, sizeof(words));
  linear::Float8 acc[groups][2] = {};

#pragma unroll 1
  for (int k0 = 0; k0 < 768; k0 += 256) {
    const auto* wbase =
        reinterpret_cast<const U32x4*>(w.weight + ((first + g * 8) * 768 + k0) / 2 + k_seg * 16);
    U32x4 r0 = wbase[0 * 24], r1 = wbase[1 * 24], r2 = wbase[2 * 24], r3 = wbase[3 * 24];
    U32x4 r4 = wbase[4 * 24], r5 = wbase[5 * 24], r6 = wbase[6 * 24], r7 = wbase[7 * 24];
    Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7, k_seg);

    auto run_strip = [&] __attribute__((always_inline)) (U32x4 rw, int j, bool sync_first) {
      U32x4 in_v[groups];
      const int plane = t >> 4;
      const int r_i = t & 15;
      in_v[0] = reinterpret_cast<const U32x4*>(x)[(j / 8 + plane) * w.slots + w.base + min(r_i, span - 1)];
      if constexpr (M == 32) {
        in_v[1] = reinterpret_cast<const U32x4*>(x)[(j / 8 + plane) * w.slots + w.base + min(r_i + 16, span - 1)];
      }
      const format::BfTable lut(expert_scales::FromWord<false>(codes, words[j >= 384], col * 24 + (j >> 5)));
      if (sync_first) linear::PanelSync();
      stage.a[plane][r_i] = in_v[0];
      if constexpr (M == 32) stage.a[plane][r_i + 16] = in_v[1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        unsigned v[4];
        lut.Unpack(rw[p], v);
        stage.b[p][t] = __builtin_bit_cast(U32x4, v);
      }
      linear::PanelSync();
#pragma unroll
      for (int p = 0; p < 4; p += 2) {
        const linear::Short16 b0 = linear::Join(stage.b, c0, p);
        const linear::Short16 b1 = linear::Join(stage.b, c0 + 16, p);
#pragma unroll
        for (int m = 0; m < groups; ++m) {
          const linear::Short16 a = linear::Join(stage.a, 16 * m + (t & 15), p);
          acc[m][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, acc[m][0]);
          acc[m][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, acc[m][1]);
        }
      }
    };
    run_strip(r0, k0 + 0, k0 != 0);
    run_strip(r1, k0 + 32, true);
    run_strip(r2, k0 + 64, true);
    run_strip(r3, k0 + 96, true);
    run_strip(r4, k0 + 128, true);
    run_strip(r5, k0 + 160, true);
    run_strip(r6, k0 + 192, true);
    run_strip(r7, k0 + 224, true);
  }
#pragma unroll
  for (int m = 0; m < groups; ++m) {
    const int r = 16 * m + ((t >> 4) & 1);
    const int c = first + c0;
    if (r >= span) break;
    linear::StoreGroup(y + (size_t(c / 64) * w.slots + w.base + r) * 64 + (c & 63),
                       acc[m], r, span, t & 15, w.activation);
  }
}

template <int M>
static __global__ void __launch_bounds__(64) NarrowW1Kernel(
    ExpertTable table, const Tile* tiles, const uint16_t* x, uint16_t* y,
    const uint16_t* activation, int slots, int min_span) {
  const Tile tile = tiles[blockIdx.y];
  if (tile.span <= min_span || tile.span > M || tile.expert == linear::kExperts) return;
  __shared__ NarrowW1Stage<M> stage;
  linear::PanelExpert w{table[tile.expert], table[tile.expert + linear::kExperts], activation, slots, tile.first};
  NarrowW1Body<M>(stage, w, x, y, tile.span);
}

// Design A: PackedW2 writing BF16 directly in stored W2 order for medium tiles (span <= 64).
// Dropping M=96,128 from this kernel keeps VGPR pressure low (8 waves/SIMD vs 5).
template <int M>
__device__ __forceinline__ void PackedBodyBf16(ExpertTable table, Tile tile, const int* perm,
                                               const uint16_t* x, uint16_t* y, int slots,
                                               linear::W2Stage& stage) {
  constexpr int aLoads = M / 16;
  constexpr int groups = M / 16;
  const int t = threadIdx.x, lane = t & 31, first = blockIdx.x * 64;
  const int c0 = (t / 32) * 16 + (lane & 15);
  const int index = 2 * linear::kExperts + tile.expert;
  linear::W2Block block{
      StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]), w2::kBytes),
      reinterpret_cast<const uint32_t*>(table[index + linear::kExperts]),
      first / w2::kLineRows, first, {}, 0};
  linear::Float8 acc[groups] = {};
  U32x4 input[aLoads];
  auto read = [&](int j) {
    block.Read(j);
#pragma unroll
    for (int l = 0; l < aLoads; ++l) {
      const int r = 16 * l + t / 8;
      const int grouped = tile.first + min(r, tile.span - 1);
      const int at = ((j / 64) * slots + grouped) * 8 + (t & 7);
      input[l] = reinterpret_cast<const U32x4*>(x)[at];
    }
  };
  read(0);
#pragma unroll 1
  for (int j = 0; j < 4096; j += 64) {
    if (j) linear::PackedSync();
#pragma unroll
    for (int l = 0; l < aLoads; ++l) stage.a[t & 7][(16 * l + t / 8) ^ (t & 7)] = input[l];
    block.Expand(j, [&](int plane, int row, U32x4 v) { stage.b[plane][linear::W2Stage::Slot(row)] = v; });
    if (j + 64 < 4096) read(j + 64);
    linear::PackedSync();
#pragma unroll
    for (int p = 0; p < 8; p += 2) {
      const int col = linear::W2Stage::Slot(c0);
      const U32x4 b[2] = {stage.b[p][col], stage.b[p + 1][col]};
      const linear::Short16 rhs = __builtin_bit_cast(linear::Short16, b);
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        const int row = m * 16 + (lane & 15);
        const U32x4 a[2] = {stage.a[p][row ^ p], stage.a[p + 1][row ^ (p + 1)]};
        const linear::Short16 lhs = __builtin_bit_cast(linear::Short16, a);
        acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lhs, rhs, acc[m]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8 * groups; ++i) {
    const int row = 2 * i + (lane >> 4);
    if (row >= tile.span) continue;
    const size_t out = size_t(perm[tile.first + row]) * w2::kOut + size_t(first + c0);
    y[out] = format::Bfloat(acc[i / 8][i % 8]);
  }
}

static __global__ void __launch_bounds__(128) PackedW2Bf16SmallKernel(
    ExpertTable table, const Tile* tiles, const int* perm,
    const uint16_t* x, uint16_t* y, int slots, int min_span) {
  const Tile tile = tiles[blockIdx.y];
  if (tile.span <= min_span || tile.span > 64) return;
  if (tile.expert == linear::kExperts) {
    if (min_span == 0) {
      for (int i = threadIdx.x; i < tile.span * 64; i += 128)
        y[size_t(perm[tile.first + i / 64]) * w2::kOut + blockIdx.x * 64 + (i & 63)] = 0;
    }
    return;
  }
  __shared__ linear::W2Stage stage;
  auto call = [&]<int M>() { PackedBodyBf16<M>(table, tile, perm, x, y, slots, stage); };
  if (tile.span <= 16) call.template operator()<16>();
  else if (tile.span <= 32) call.template operator()<32>();
  else if (tile.span <= 48) call.template operator()<48>();
  else call.template operator()<64>();
}

// Design C: WideW2Bf16_LowReg128 for span in [65, 128] (256 stored output rows/WG, grid.x = 3,
// 24 KB LDS, 223 VGPRs = 6 waves/SIMD, 4x fewer mid reads and 100% 128B W2 line reuse).
struct W2WideStage {
  U32x4 a[4][128];  //  8 KB: 4 planes x 128 rows (32 K)
  U32x4 b[4][256];  // 16 KB: 4 planes x 256 stored rows (32 K)
  __device__ __forceinline__ static int BSlot(int row) { return row ^ ((row >> 3) & 7); }
};

__device__ __forceinline__ void DecodeW2Scales(
    const uint32_t* codes, uint32_t code, int half, sparse::RowScales& sc, bool& subn) {
  sc = sparse::PaletteScales(code, half);
  subn = false;
  if (__ballot(code >= expert_scales::kEscape)) {
    bool low = false;
    if (code >= expert_scales::kEscape) {
      const uint32_t* quad = codes + (code & 65535u) + 2 * half;
      const uint32_t q0 = quad[0], q1 = quad[1];
      sc = {__builtin_amdgcn_perm(q1, q0, 0x06040200u), __builtin_amdgcn_perm(q1, q0, 0x07050301u)};
#pragma unroll
      for (int i = 0; i < 4; ++i)
        low |= ((q0 >> (8 * i)) & 255u) < 2 || ((q1 >> (8 * i)) & 255u) < 2;
    }
    subn = __ballot(low) != 0;
  }
}

static __global__ void __launch_bounds__(256) WideW2Bf16_LowReg128Kernel(
    ExpertTable table, const Tile* tiles, const int* perm,
    const uint16_t* x, uint16_t* y, int slots, int min_span) {
  const Tile tile = tiles[blockIdx.y];
  if (tile.span <= min_span || tile.span > 128) return;
  const int t = threadIdx.x;
  const int line = blockIdx.x;
  if (tile.expert == linear::kExperts) {
    if (min_span == 0) {
      for (int i = t; i < tile.span * 256; i += 256)
        y[size_t(perm[tile.first + i / 256]) * w2::kOut + line * 256 + (i & 255)] = 0;
    }
    return;
  }
  __shared__ W2WideStage stage;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int lane = t & 31;
  const int wr = wave >> 2;
  const int wc = wave & 3;
  const int r0 = wr * 64;
  const int c0 = wc * 64 + (lane & 15);
  const int index = sparse::kIndex + tile.expert;
  const auto weights = StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]), w2::kBytes);
  const auto* codes = reinterpret_cast<const uint32_t*>(table[index + linear::kExperts]);
  const auto code_rows = StreamRsrc(codes, 2 * w2::kScaleCodes);

  linear::Float8 acc[4][4] = {};
  auto* smem_b_u64 = reinterpret_cast<uint64_t*>(stage.b);
  const int a_r64 = t >> 2;
  const int a_p4 = t & 3;
  const int b_plane = wave >> 1;
  const int b_half = wave & 1;

  U32x4 a_reg[2];
  uint32_t w_raw[4];
  uint32_t code;

  auto fetch = [&](int sb) {
    const int strip = sb >> 1;
    const int p_off = (sb & 1) * 4 + a_p4;
    const int g0 = tile.first + min(a_r64, tile.span - 1);
    const int g1 = tile.first + min(a_r64 + 64, tile.span - 1);
    a_reg[0] = reinterpret_cast<const U32x4*>(x)[(size_t(strip) * slots + g0) * 8u + p_off];
    a_reg[1] = reinterpret_cast<const U32x4*>(x)[(size_t(strip) * slots + g1) * 8u + p_off];
    code = __builtin_amdgcn_raw_buffer_load_b32(
        code_rows, lane * 32, ((line * 8 + (sb & 7)) * 256 + (sb >> 4)) * 4, 0);
    const unsigned base_off = w2::Offset(line, sb * 32 + wave * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      w_raw[i] = __builtin_amdgcn_raw_buffer_load_b32(
          weights, lane * 4, base_off + unsigned(i) * w2::kLineBytes, kCacheDefault);
  };

  fetch(0);
#pragma unroll 1
  for (int sb = 0; sb < 128; ++sb) {
    if (sb) linear::PackedSync();
    stage.a[a_p4][a_r64 ^ a_p4] = a_reg[0];
    stage.a[a_p4][(a_r64 + 64) ^ a_p4] = a_reg[1];
    {
      sparse::RowScales sc;
      bool subn;
      DecodeW2Scales(codes, code, (sb >> 3) & 1, sc, subn);
      uint32_t p0[8], p1[8];
      if (subn) {
        sparse::ScalePairsAny(w_raw[0], w_raw[1], sc, p0);
        sparse::ScalePairsAny(w_raw[2], w_raw[3], sc, p1);
      } else {
        sparse::ScalePairs(w_raw[0], w_raw[1], sc, p0);
        sparse::ScalePairs(w_raw[2], w_raw[3], sc, p1);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = W2WideStage::BSlot(lane * 8 + i);
        smem_b_u64[(b_plane * 256 + row) * 2 + b_half] = uint64_t(p0[i]) | (uint64_t(p1[i]) << 32);
      }
    }
    if (sb + 1 < 128) fetch(sb + 1);
    linear::PackedSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        linear::Short16 bb[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = W2WideStage::BSlot(c0 + 16 * (2 * g + h));
          const U32x4 pair[2] = {stage.b[p][col], stage.b[p + 1][col]};
          bb[h] = __builtin_bit_cast(linear::Short16, pair);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int row = r0 + m * 16 + (lane & 15);
          const U32x4 pair[2] = {stage.a[p][row ^ p], stage.a[p + 1][row ^ (p + 1)]};
          const linear::Short16 aa = __builtin_bit_cast(linear::Short16, pair);
          acc[m][2 * g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[0], acc[m][2 * g]);
          acc[m][2 * g + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[1], acc[m][2 * g + 1]);
        }
      }
    }
  }
  const int c_out = line * 256 + c0;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int row = r0 + 2 * i + (lane >> 4);
    if (row >= tile.span) continue;
    const size_t out = size_t(perm[tile.first + row]) * w2::kOut + size_t(c_out);
#pragma unroll
    for (int h = 0; h < 4; ++h)
      y[out + 16 * h] = format::Bfloat(acc[i / 8][h][i % 8]);
  }
}

// Sparse W2 for span <= 8 tiles (used at all prompt lengths, including 16K prefill) writing
// BF16 in stored order via 16B coalesced U32x4 wave stores (512B/wave, zero scatter).
template <int Routes, int Depth>
__device__ __forceinline__ void PromptLineBf16(ExpertTable table, const Tile& tile, const int* perm,
                                               const uint16_t* x, uint16_t* y, int slots, int line) {
  constexpr int strips = w2::kIn / linear::kStrip;
  const int lane = threadIdx.x & 31, index = sparse::kIndex + tile.expert;
  const auto weights = StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]), w2::kBytes);
  const auto* codes = reinterpret_cast<const uint32_t*>(table[index + linear::kExperts]);
  const auto code_rows = StreamRsrc(codes, 2 * w2::kScaleCodes);
  const auto inputs = StreamRsrc(reinterpret_cast<const uint32_t*>(x), unsigned(slots) * w2::kIn * 2);
  struct Strip { uint32_t x[Routes], code[2]; };
  Strip now = {}, ahead;
  auto fetch = [&](int s) {
    if (s >= strips) return;
#pragma unroll
    for (int r = 0; r < Routes; ++r)
      ahead.x[r] = __builtin_amdgcn_raw_buffer_load_b32(
          inputs, lane * 4, (s * slots + tile.first + min(r, tile.span - 1)) * 128, 0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int block = 2 * s + h;
      ahead.code[h] = __builtin_amdgcn_raw_buffer_load_b32(
          code_rows, lane * 32, ((line * 8 + block % 8) * 256 + block / 16) * 4, 0);
    }
  };
  sparse::RowScales scales[2] = {};
  bool subnormal = false;
  int strip = -1;
  uint32_t mask = 0;
  auto next = [&]() -> int {
    while (!mask) {
      if (++strip >= strips) return -1;
      now = ahead;
      fetch(strip + 1);
      uint32_t any = 0;
#pragma unroll
      for (int r = 0; r < Routes; ++r) any |= now.x[r];
      mask = __ballot((any & 0x7fff7fffu) != 0);
      if (!mask) continue;
      const int half = strip / 4 % 2;
      bool escape = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        scales[h] = sparse::PaletteScales(now.code[h], half);
        escape |= now.code[h] >= expert_scales::kEscape;
      }
      subnormal = false;
      if (__ballot(escape)) {
        bool low = false;
#pragma unroll
        for (int h = 0; h < 2; ++h) if (now.code[h] >= expert_scales::kEscape) {
          const uint32_t* quad = codes + (now.code[h] & 65535u) + 2 * half;
          const uint32_t q0 = quad[0], q1 = quad[1];
          scales[h] = {__builtin_amdgcn_perm(q1, q0, 0x06040200u),
                       __builtin_amdgcn_perm(q1, q0, 0x07050301u)};
#pragma unroll
          for (int i = 0; i < 4; ++i)
            low |= ((q0 >> (8 * i)) & 255u) < 2 || ((q1 >> (8 * i)) & 255u) < 2;
        }
        subnormal = __ballot(low) != 0;
      }
    }
    const int pair = __builtin_ctz(mask);
    mask &= mask - 1;
    return pair;
  };
  struct Load { uint32_t a, b, x[Routes]; sparse::RowScales scales; bool live, subnormal; };
  Load ring[Depth];
  auto load = [&](Load& l) {
    const int pair = next();
    l.live = pair >= 0;
    if (!l.live) return;
    const unsigned column = w2::Offset(line, strip * linear::kStrip + 2 * pair);
    l.a = __builtin_amdgcn_raw_buffer_load_b32(weights, lane * 4, column, sparse::kSparseCache);
    l.b = __builtin_amdgcn_raw_buffer_load_b32(weights, lane * 4, column + w2::kLineBytes, sparse::kSparseCache);
#pragma unroll
    for (int r = 0; r < Routes; ++r) {
      l.x[r] = __builtin_amdgcn_readlane(now.x[r], pair);
      asm volatile("" : "+v"(l.x[r]));
    }
    l.scales = scales[pair / 16];
    l.subnormal = subnormal;
  };
  float sum[Routes][8] = {};
  fetch(0);
#pragma unroll
  for (int d = 0; d < Depth; ++d) load(ring[d]);
  for (bool more = true; more;) {
#pragma unroll
    for (int d = 0; d < Depth; ++d) {
      if (!ring[d].live) { more = false; break; }
      const Load& l = ring[d];
      uint32_t w[8];
      if (l.subnormal) sparse::ScalePairsAny(l.a, l.b, l.scales, w);
      else sparse::ScalePairs(l.a, l.b, l.scales, w);
#pragma unroll
      for (int r = 0; r < Routes; ++r)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sum[r][i] = __builtin_amdgcn_fdot2_f32_bf16(
              __builtin_bit_cast(sparse::BfPair, l.x[r]),
              __builtin_bit_cast(sparse::BfPair, w[i]), sum[r][i], false);
      load(ring[d]);
    }
  }
#pragma unroll
  for (int r = 0; r < Routes; ++r) {
    if (r >= tile.span) break;
    uint16_t* out = y + size_t(perm[tile.first + r]) * w2::kOut + line * w2::kLineRows + lane * 8;
    U32x4 packed;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      packed[i] = uint32_t(format::Bfloat(sum[r][2 * i])) |
                  (uint32_t(format::Bfloat(sum[r][2 * i + 1])) << 16);
    }
    *reinterpret_cast<U32x4*>(out) = packed;
  }
}

template <int Depth = 4>
static __global__ void __launch_bounds__(32) PromptW2Bf16Kernel(
    ExpertTable table, const Tile* tiles, const int* perm,
    const uint16_t* x, uint16_t* y, int slots) {
  const Tile tile = tiles[blockIdx.y];
  const int line = blockIdx.x;
  if (tile.expert == linear::kExperts) {
    for (int i = threadIdx.x; i < tile.span * w2::kLineRows; i += 32)
      y[size_t(perm[tile.first + i / w2::kLineRows]) * w2::kOut + line * w2::kLineRows + i % w2::kLineRows] = 0;
    return;
  }
  if (!tile.span || tile.span > sparse::kPromptRoutes) return;
  if (tile.span == 1) PromptLineBf16<1, Depth>(table, tile, perm, x, y, slots, line);
  else if (tile.span == 2) PromptLineBf16<2, Depth>(table, tile, perm, x, y, slots, line);
  else if (tile.span <= 4) PromptLineBf16<4, Depth>(table, tile, perm, x, y, slots, line);
  else PromptLineBf16<8, Depth>(table, tile, perm, x, y, slots, line);
}

// Prefill MixNorm reading BF16 expert_out in stored W2 order (coalesced), permuting via
// w2::Row in LDS to keep the exact scalar mix order and 256-thread RMS tree of MixNorm,
// and writing the K=768 BF16 TileProduct panel directly (128B coalesced stores, 8 rows/WG).
static __global__ void __launch_bounds__(256) PrefillMixNormPanelKernel(
    const uint16_t* __restrict__ x, const float* __restrict__ weights,
    const uint16_t* __restrict__ gain, uint16_t* __restrict__ packed_out, int rows) {
  constexpr int step = 256;
  constexpr int kLatent = w2::kOut;
  constexpr int kTop = linear::kTop;
  static_assert(step == 256 && kLatent == 768 && kTop == 10);
  alignas(16) __shared__ uint16_t smem_out[8][776];  // +8 u16 pad avoids 8-way transpose bank conflict
  __shared__ float smem_mix[kLatent];

  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * 8;
  const unsigned r_out = unsigned(lane) & 7u;
  const unsigned c8_base = unsigned(lane) >> 3;
  const size_t panel_base = (size_t(row0 / 128) * 96u) * 128u + size_t(row0 & 127) + r_out;
  auto* dst = reinterpret_cast<U32x4*>(packed_out);

  if (row0 >= rows) {
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
      dst[panel_base + size_t(c8_base + j * 32u) * 128u] = U32x4{};
    }
    return;
  }

  const uint16_t g0 = gain[lane], g1 = gain[lane + 256], g2 = gain[lane + 512];
  const int dst0 = w2::Row(lane), dst1 = w2::Row(lane + 256), dst2 = w2::Row(lane + 512);

#pragma unroll 1
  for (int r = 0; r < 8; ++r) {
    const int row = row0 + r;
    if (row >= rows) {
      smem_out[r][lane] = 0;
      smem_out[r][lane + 256] = 0;
      smem_out[r][lane + 512] = 0;
      continue;
    }
    const uint16_t* xr = x + size_t(row) * kTop * kLatent + lane;
    const float* wr = weights + size_t(row) * kTop;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f;
#pragma unroll
    for (int e = 0; e < kTop; ++e) {
      const float we = wr[e];
      const uint16_t* xe = xr + e * kLatent;
      m0 = fmaf(format::Expand(xe[0]), we, m0);
      m1 = fmaf(format::Expand(xe[256]), we, m1);
      m2 = fmaf(format::Expand(xe[512]), we, m2);
    }
    smem_mix[dst0] = RoundBfExact(m0);
    smem_mix[dst1] = RoundBfExact(m1);
    smem_mix[dst2] = RoundBfExact(m2);
    __syncthreads();
    const float l0 = smem_mix[lane];
    const float l1 = smem_mix[lane + 256];
    const float l2 = smem_mix[lane + 512];
    float sum = fmaf(l0, l0, 0.f);
    sum = fmaf(l1, l1, sum);
    sum = fmaf(l2, l2, sum);
    const float inv = 1.f / sqrtf(NormSum256(sum) / kLatent + 1e-5f);
    const float o0 = RoundBfExact(fmaf(RoundBfExact(l0 * inv), format::Expand(g0), 0.f));
    const float o1 = RoundBfExact(fmaf(RoundBfExact(l1 * inv), format::Expand(g1), 0.f));
    const float o2 = RoundBfExact(fmaf(RoundBfExact(l2 * inv), format::Expand(g2), 0.f));
    smem_out[r][lane] = uint16_t(__float_as_uint(o0) >> 16);
    smem_out[r][lane + 256] = uint16_t(__float_as_uint(o1) >> 16);
    smem_out[r][lane + 512] = uint16_t(__float_as_uint(o2) >> 16);
  }
  __syncthreads();
#pragma unroll
  for (unsigned j = 0; j < 3; ++j) {
    const unsigned c8 = c8_base + j * 32u;
    dst[panel_base + size_t(c8) * 128u] = reinterpret_cast<const U32x4*>(smem_out[r_out])[c8];
  }
}

inline hipError_t GroupInputTiledLaunch(const float* x, uint16_t* dst, const int* perm,
                                        int slots, hipStream_t stream = nullptr) {
  if (!x || !dst || !perm || slots < 1) return hipErrorInvalidValue;
  const dim3 grid(w2::kOut / 256, (slots + 7) / 8);
  GroupInputTiledKernel<<<grid, 256, 0, stream>>>(x, dst, perm, slots);
  return hipGetLastError();
}

inline hipError_t PrefillW1Launch(ExpertTable table, const Tile* tiles, const uint16_t* x,
                                  uint16_t* y, const uint16_t* activation, int slots,
                                  hipStream_t stream = nullptr) {
  const int bound = TileBound<128>(slots);
  if (!table || !tiles || !x || !y || !activation || !bound) return hipErrorInvalidValue;
  NarrowW1Kernel<16><<<dim3(w2::kIn / 64, bound), 64, 0, stream>>>(
      table, tiles, x, y, activation, slots, 0);
  auto status = hipGetLastError();
  if (status != hipSuccess || slots <= 16) return status;
  NarrowW1Kernel<32><<<dim3(w2::kIn / 64, bound), 64, 0, stream>>>(
      table, tiles, x, y, activation, slots, 16);
  status = hipGetLastError();
  if (status != hipSuccess || slots <= 32) return status;
  linear::PackedW1<true><<<dim3(w2::kIn / 128, bound), 128, 0, stream>>>(
      table, tiles, x, y, activation, slots, 32);
  return hipGetLastError();
}

inline hipError_t PrefillW2Bf16Launch(ExpertTable table, const Tile* tiles, const int* perm,
                                      const uint16_t* x, uint16_t* y, int slots,
                                      hipStream_t stream = nullptr) {
  const int bound = TileBound<128>(slots);
  if (!table || !tiles || !perm || !x || !y || !bound) return hipErrorInvalidValue;
  PromptW2Bf16Kernel<4><<<dim3(w2::kLines, bound), 32, 0, stream>>>(table, tiles, perm, x, y, slots);
  auto status = hipGetLastError();
  if (status != hipSuccess || slots <= sparse::kPromptRoutes) return status;
  PackedW2Bf16SmallKernel<<<dim3(w2::kOut / 64, bound), 128, 0, stream>>>(
      table, tiles, perm, x, y, slots, sparse::kPromptRoutes);
  status = hipGetLastError();
  if (status != hipSuccess || slots <= 64) return status;
  WideW2Bf16_LowReg128Kernel<<<dim3(w2::kLines, bound), 256, 0, stream>>>(
      table, tiles, perm, x, y, slots, 64);
  return hipGetLastError();
}

inline hipError_t PrefillMixNormPanelLaunch(const uint16_t* x, const float* weights,
                                            const uint16_t* gain, uint16_t* packed_out, int rows,
                                            hipStream_t stream = nullptr) {
  if (!x || !weights || !gain || !packed_out || rows < 1) return hipErrorInvalidValue;
  const int blocks = g64::PanelRows(rows) / 8;
  PrefillMixNormPanelKernel<<<blocks, 256, 0, stream>>>(x, weights, gain, packed_out, rows);
  return hipGetLastError();
}

inline hipError_t PrefillExpertsAndMixPanel(ExpertTable table, const int* ids, const float* weights,
                                            const uint16_t* gain, const float* down,
                                            uint16_t* mid_bf16, uint16_t* expert_out_bf16,
                                            uint16_t* panel_out, const uint16_t* activation,
                                            Tile* tiles, int* perm, int* ordinal, int rows,
                                            hipStream_t stream = nullptr) {
  if (!table || !ids || !weights || !gain || !down || !mid_bf16 || !expert_out_bf16 ||
      !panel_out || !activation || !tiles || !perm || !ordinal || rows < 1) {
    return hipErrorInvalidValue;
  }
  const int slots = rows * linear::kTop;
  auto status = GroupRoutes<false, 128>(ids, slots, tiles, perm, ordinal, stream);
  if (status != hipSuccess) return status;
  status = GroupInputTiledLaunch(down, expert_out_bf16, perm, slots, stream);
  if (status != hipSuccess) return status;
  status = PrefillW1Launch(table, tiles, expert_out_bf16, mid_bf16, activation, slots, stream);
  if (status != hipSuccess) return status;
  status = PrefillW2Bf16Launch(table, tiles, perm, mid_bf16, expert_out_bf16, slots, stream);
  if (status != hipSuccess) return status;
  return PrefillMixNormPanelLaunch(expert_out_bf16, weights, gain, panel_out, rows, stream);
}

}  // namespace crucible::nemochonk::kernels::native_experts
