// SPDX-License-Identifier: Apache-2.0
// Native prefill expert kernels (Wave 1 Arm 1): BF16 stored-order W2, fused MixNorm panel,
// narrow-tile and wide-tile expert kernels. Stock decode kernels remain untouched.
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

// Design A: PackedW2 writing BF16 directly in stored W2 order (128B-aligned strips,
// zero scatter, half the byte volume of FP32 expert_out).
template <int M>
__device__ __forceinline__ void PackedBodyBf16(ExpertTable table, Tile tile, const int* perm,
                                               const uint16_t* x, uint16_t* y, int slots,
                                               linear::W2Stage& stage) {
  constexpr int aLoads = M / 16;
  constexpr int groups = M <= 64 ? M / 16 : M / 32;
  constexpr int outputs = M <= 64 ? 1 : 2;
  const int t = threadIdx.x, lane = t & 31, first = blockIdx.x * 64;
  const int r0 = M <= 64 ? 0 : (t / 64) * groups * 16;
  const int c0 = M <= 64 ? (t / 32) * 16 + (lane & 15) : ((t / 32) & 1) * 32 + (lane & 15);
  const int index = 2 * linear::kExperts + tile.expert;
  linear::W2Block block{
      StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]), w2::kBytes),
      reinterpret_cast<const uint32_t*>(table[index + linear::kExperts]),
      first / w2::kLineRows, first, {}, 0};
  linear::Float8 acc[groups][outputs] = {};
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
      linear::Short16 rhs[outputs];
#pragma unroll
      for (int h = 0; h < outputs; ++h) {
        const int col = linear::W2Stage::Slot(c0 + 16 * h);
        const U32x4 b[2] = {stage.b[p][col], stage.b[p + 1][col]};
        rhs[h] = __builtin_bit_cast(linear::Short16, b);
      }
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        const int row = r0 + m * 16 + (lane & 15);
        const U32x4 a[2] = {stage.a[p][row ^ p], stage.a[p + 1][row ^ (p + 1)]};
        const linear::Short16 lhs = __builtin_bit_cast(linear::Short16, a);
#pragma unroll
        for (int h = 0; h < outputs; ++h)
          acc[m][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lhs, rhs[h], acc[m][h]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8 * groups; ++i) {
    const int row = r0 + 2 * i + (lane >> 4);
    if (row >= tile.span) continue;
    const size_t out = size_t(perm[tile.first + row]) * w2::kOut + size_t(first + c0);
#pragma unroll
    for (int h = 0; h < outputs; ++h)
      y[out + 16 * h] = format::Bfloat(acc[i / 8][h][i % 8]);
  }
}

static __global__ void __launch_bounds__(128) PackedW2Bf16Kernel(
    ExpertTable table, const Tile* tiles, const int* perm,
    const uint16_t* x, uint16_t* y, int slots, int skip) {
  const Tile tile = tiles[blockIdx.y];
  if (tile.span <= skip) return;
  if (tile.expert == linear::kExperts) {
    for (int i = threadIdx.x; i < tile.span * 64; i += 128)
      y[size_t(perm[tile.first + i / 64]) * w2::kOut + blockIdx.x * 64 + (i & 63)] = 0;
    return;
  }
  __shared__ linear::W2Stage stage;
  auto call = [&]<int M>() { PackedBodyBf16<M>(table, tile, perm, x, y, slots, stage); };
  if (tile.span <= 16) call.template operator()<16>();
  else if (tile.span <= 32) call.template operator()<32>();
  else if (tile.span <= 48) call.template operator()<48>();
  else if (tile.span <= 64) call.template operator()<64>();
  else if (tile.span <= 96) call.template operator()<96>();
  else call.template operator()<128>();
}

// Sparse W2 for short prompts (rows <= kShortPass, span <= 8) writing BF16 in stored order
// via 16B coalesced U32x4 wave stores (512B/wave, zero scatter).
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

inline hipError_t PackedW2Bf16Launch(ExpertTable table, const Tile* tiles, const int* perm,
                                     const uint16_t* x, uint16_t* y, int slots, int skip,
                                     hipStream_t stream = nullptr) {
  const int bound = TileBound<128>(slots);
  if (!table || !tiles || !perm || !x || !y || !bound) return hipErrorInvalidValue;
  PackedW2Bf16Kernel<<<dim3(w2::kOut / 64, bound), 128, 0, stream>>>(table, tiles, perm, x, y, slots, skip);
  return hipGetLastError();
}

inline hipError_t PromptW2Bf16Launch(ExpertTable table, const Tile* tiles, const int* perm,
                                     const uint16_t* x, uint16_t* y, int slots, int rows,
                                     hipStream_t stream = nullptr) {
  const int bound = TileBound<128>(slots);
  if (!table || !tiles || !perm || !x || !y || !bound || rows < 1) return hipErrorInvalidValue;
  if (rows > linear::kShortPass) {
    return PackedW2Bf16Launch(table, tiles, perm, x, y, slots, 0, stream);
  }
  PromptW2Bf16Kernel<4><<<dim3(w2::kLines, bound), 32, 0, stream>>>(table, tiles, perm, x, y, slots);
  const auto status = hipGetLastError();
  if (status != hipSuccess || rows <= sparse::kPromptRoutes) return status;
  return PackedW2Bf16Launch(table, tiles, perm, x, y, slots, sparse::kPromptRoutes, stream);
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
  const int gblocks = (slots * (w2::kOut / 8) + 255) / 256;
  linear::GroupInput<<<gblocks, 256, 0, stream>>>(down, expert_out_bf16, perm, slots);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  status = brief::First(table, tiles, expert_out_bf16, mid_bf16, activation, slots, rows);
  if (status != hipSuccess) return status;
  status = PromptW2Bf16Launch(table, tiles, perm, mid_bf16, expert_out_bf16, slots, rows, stream);
  if (status != hipSuccess) return status;
  return PrefillMixNormPanelLaunch(expert_out_bf16, weights, gain, panel_out, rows, stream);
}

}  // namespace crucible::nemochonk::kernels::native_experts
