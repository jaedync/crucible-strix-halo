// SPDX-License-Identifier: Apache-2.0
// The second expert projection (W2) of a prompt pass, without the products of zero activations (gfx1151).
//
// On real prompts 9 of 100 activated values are not zero, but a WMMA multiplies all of them. A row of 768 outputs
// takes 24,576 clocks of WMMA. Here a wave owns eight rows and visits only the pairs of inputs that are live in one
// of them. V_DOT2_F32_BF16 adds one pair to 32 outputs of one row, and rounds as one step of
// V_WMMA_F32_BF16_16X16X16 does. The steps stay in their order and a pair of zeros adds nothing, so every output bit
// is that of PackedW2Bf16Kernel. The rounding can depend on the weight of a zero input, so a wave always reads both
// weights of a pair.
#pragma once

#include "native_expert_pair.h"

namespace crucible::nemochonk::kernels::native_experts {

// Two buffers of BF16 weights: 32 inputs by 384 outputs, as words of two inputs. While the waves use one buffer they
// fill the other one. A WGP holds two workgroups of 512 threads.
struct SparseStage {
  static constexpr int kInputs = 32, kPairs = kInputs / 2, kOutputs = 384;
  uint32_t weights[2][kPairs * kOutputs / 4][4];
  PairTable pairs;

  __device__ __forceinline__ U32x4& At(int buffer, int word) {
    return *reinterpret_cast<U32x4*>(reinterpret_cast<uint32_t*>(weights) + buffer * kPairs * kOutputs + word);
  }
};
static_assert(sizeof(SparseStage) <= 53248);

__device__ __forceinline__ float AddPair(uint32_t weights, uint32_t values, float acc) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(sparse::BfPair, values),
                                         __builtin_bit_cast(sparse::BfPair, weights), acc, false);
}

// The weights of one step for a wave: 32 lanes by 4 inputs by 8 stored outputs.
template <int Waves>
struct SparseWeights {
  static constexpr int kSlots = 12;  // Four waves for each strip of 128 outputs. The other waves have no slot.
  __amdgpu_buffer_rsrc_t weight, scale;
  const uint32_t* codes;
  int wave, first, half, group;
  uint32_t raw[4], code;

  // Waves without a slot rest. The turn spreads the decode steps of a wave: 0, 2 and 5 of 8 steps for 32 waves.
  __device__ __forceinline__ int Slot(int step) const {
    constexpr int kTurn = Waves == 32 ? 20 : 4;
    return (wave + kTurn * step) & (Waves - 1);
  }

  __device__ __forceinline__ void Read(int step) {
    const int slot = Slot(step);
    if (slot >= kSlots) return;
    const int at = first + slot / 4 * 128, line = at / w2::kLineRows, column = at % w2::kLineRows;
    const uint32_t lane = half * 4 * w2::kLineBytes + group * 4;
    const uint32_t from = w2::Offset(line, step * 32 + slot % 4 * 8) + column / 2;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      raw[i] = __builtin_amdgcn_raw_buffer_load_b32(weight, lane + i * w2::kLineBytes, from, kCacheDefault);
    code = __builtin_amdgcn_raw_buffer_load_b32(
        scale, group * 32, (((line * 8 + step % 8) * 32 + column / 8) * 8 + step / 16) * 4, kCacheDefault);
  }

  __device__ __forceinline__ void Decode(int step, SparseStage& lds) const {
    const int slot = Slot(step);
    if (slot >= kSlots) return;
    const int upper = step / 8 % 2;  // The code word holds two blocks of 32 inputs, 256 inputs apart.
    constexpr uint32_t low = 0x0f0f0f0fu;
    // Byte r / 2 of zip[i][r % 2] holds the codes of row r for inputs 2i and 2i + 1.
    uint32_t zip[2][2], out[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      zip[i][0] = (raw[2 * i] & low) | ((raw[2 * i + 1] << 4) & ~low);
      zip[i][1] = ((raw[2 * i] >> 4) & low) | (raw[2 * i + 1] & ~low);
    }
    if (!__ballot(code >= expert_scales::kEscape)) {
      const uint32_t own = upper ? code >> 16 : code;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t exponent = (r < 5 ? own << (10 - 2 * r) : own >> (2 * r - 10)) & 0xc00u;
        out[0][r] = lds.pairs.Pair(zip[0][r % 2], r / 2, exponent);
        out[1][r] = lds.pairs.Pair(zip[1][r % 2], r / 2, exponent);
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const format::BfTable lut(expert_scales::FromWord<true>(codes, code, upper * 8 + r));
        uint32_t p[4], q[4];
        lut.Unpack((zip[0][r % 2] >> (r / 2 * 8)) & 255u, p);
        lut.Unpack((zip[1][r % 2] >> (r / 2 * 8)) & 255u, q);
        out[0][r] = p[0];
        out[1][r] = q[0];
      }
    }
    const int word = (slot % 4 * 4 + half * 2) * SparseStage::kOutputs + slot / 4 * 128 + group * 8;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int r = 0; r < 8; r += 4)
        lds.At(step & 1, word + i * SparseStage::kOutputs + r) = {out[i][r], out[i][r + 1], out[i][r + 2], out[i][r + 3]};
  }
};

// Two adjacent tiles of an expert share the weights in one workgroup of 32 waves, a whole WGP. A last tile without a
// partner takes a workgroup of 16 waves.
template <int Waves>
__attribute__((amdgpu_waves_per_eu(8))) static __global__ void __launch_bounds__(Waves * 32) SparseSecondKernel(Experts a) {
  constexpr bool kPair = Waves == 32;
  constexpr int kRows = 8, kWords = SparseStage::kOutputs / 32, kSteps = w2::kIn / SparseStage::kInputs;
  const int idx = a.tile_begin + int(blockIdx.y);
  const int total = a.total_tiles ? a.total_tiles : int(gridDim.y);
  const Tile tile = a.tiles[idx];
  if (!tile.span) return;
  const int t = threadIdx.x, lane = t & 31, first = blockIdx.x * SparseStage::kOutputs;
  if (tile.expert == linear::kExperts) {
    if (kPair) return;
    // Zeros for the padding routes. Nothing reads their activations.
    if (t < SparseStage::kOutputs)
      for (int i = 0; i < tile.span; ++i) a.y[size_t(a.perm[tile.first + i]) * w2::kOut + first + t] = 0;
    return;
  }
  const int span = PairRows(a.tiles, idx, total);
  if (!span || (span > 128) != kPair) return;
  __shared__ SparseStage lds;
  lds.pairs.Fill<Waves * 32>();
  linear::PanelSync();

  const int wave = __builtin_amdgcn_readfirstlane(t >> 5), index = 2 * linear::kExperts + tile.expert;
  const int row0 = tile.first + wave * kRows, live = span - wave * kRows;
  const int mid_cap = a.mid_slots ? a.mid_slots : a.slots;
  const int local_row0 = (a.mid_slots ? (idx - a.tile_begin) * 128 : tile.first) + wave * kRows;
  const auto* codes = reinterpret_cast<const uint32_t*>(a.table[index + linear::kExperts]);
  SparseWeights<Waves> weights{StreamRsrc(reinterpret_cast<const uint32_t*>(a.table[index]), w2::kBytes),
                        StreamRsrc(codes, w2::kScaleCodes / 4), codes, wave, first, t & 1, lane / 2, {}, 0};
  // Lanes 0 to 15 hold the 16 pairs of an even row, the others those of the next row.
  using native_activation::Bytes;
  const Bytes mid = Bytes::At(a.mid, mid_cap);
  const uint32_t strip = uint32_t(mid_cap) * Bytes::kStrip;  // 64 inputs of every route.
  const auto input = StreamRsrc(reinterpret_cast<const uint32_t*>(mid.values), strip * (w2::kIn / Bytes::kStrip));
  const auto scales = StreamRsrc(reinterpret_cast<const uint32_t*>(mid.scales), uint32_t(mid_cap) * Bytes::kGroups);
  const uint32_t input_lane = uint32_t(local_row0 + lane / 16) * Bytes::kStrip + lane % 16 * 2;
  const uint32_t scale_lane = uint32_t(local_row0 + lane / 16) * Bytes::kGroups;
  uint32_t keep[kRows / 2], in[kRows / 2] = {}, scale[kRows / 2] = {};
#pragma unroll
  for (int q = 0; q < kRows / 2; ++q) keep[q] = (live > 2 * q ? 0xffffu : 0) | (live > 2 * q + 1 ? 0xffff0000u : 0);
  auto read = [&](int step) {
    if (live <= 0) return;
#pragma unroll
    for (int q = 0; q < kRows / 2; ++q) {
      in[q] = __builtin_amdgcn_raw_buffer_load_b16(input, input_lane + q * 2 * Bytes::kStrip,
                                                   step / 2 * strip + step % 2 * 32, kCacheDefault);
      scale[q] = __builtin_amdgcn_raw_buffer_load_b8(scales, scale_lane + q * 2 * Bytes::kGroups, step, kCacheDefault);
    }
  };
  float acc[kRows][kWords] = {};
  weights.Read(0);
  weights.Decode(0, lds);
  weights.Read(1);
  read(0);
  linear::PanelSync();
#pragma unroll 1
  for (int step = 0; step < kSteps; ++step) {
    uint32_t now[kRows / 2], mask[kRows / 2], any = 0;
#pragma unroll
    for (int q = 0; q < kRows / 2; ++q) now[q] = native_activation::DecodePair(in[q], scale[q]);
    if (step + 1 < kSteps) {
      read(step + 1);
      weights.Decode(step + 1, lds);
      if (step + 2 < kSteps) weights.Read(step + 2);
    }
    if (live > 0) {
#pragma unroll
      for (int q = 0; q < kRows / 2; ++q) {
        mask[q] = uint32_t(__ballot(now[q] != 0)) & keep[q];
        any |= mask[q];
      }
      any = (any | any >> 16) & 0xffffu;
      while (any) {
        const int pair = __builtin_ctz(any);
        any &= any - 1;
        const int word = pair * SparseStage::kOutputs + lane * 4;
        U32x4 w[kWords / 4];
#pragma unroll
        for (int g = 0; g < kWords / 4; ++g) w[g] = lds.At(step & 1, word + g * 128);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int from = pair + r % 2 * 16;
          if (!(mask[r / 2] >> from & 1)) continue;
          const uint32_t values = __builtin_amdgcn_readlane(now[r / 2], from);
#pragma unroll
          for (int k = 0; k < kWords; ++k) acc[r][k] = AddPair(w[k / 4][k % 4], values, acc[r][k]);
        }
      }
    }
    if (step + 1 < kSteps) linear::PanelSync();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (r >= live) break;
    uint16_t* const y = a.y + size_t(a.perm[row0 + r]) * w2::kOut + first + lane * 4;
#pragma unroll
    for (int g = 0; g < kWords / 4; ++g) {
      uint32_t v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = format::Bfloat(acc[r][g * 4 + k]);
      *reinterpret_cast<uint64_t*>(y + g * 128) = uint64_t(v[2] | v[3] << 16) << 32 | (v[0] | v[1] << 16);
    }
  }
}

inline hipError_t SparseSecondLaunch(const Experts& a, hipStream_t stream = nullptr, int batch_tiles = 0) {
  const int bound = a.total_tiles ? a.total_tiles : TileBound<128>(a.slots);
  const int y_blocks = batch_tiles > 0 ? batch_tiles : (bound - a.tile_begin);
  if (!a.table || !a.tiles || !a.perm || !a.mid || !a.y || !bound || y_blocks <= 0) return hipErrorInvalidValue;
  const dim3 grid(w2::kOut / SparseStage::kOutputs, y_blocks);
  SparseSecondKernel<32><<<grid, 1024, 0, stream>>>(a);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  SparseSecondKernel<16><<<grid, 512, 0, stream>>>(a);
  return hipGetLastError();
}

// A long pass (rows > linear::kShortPass) reads its BF16 inputs in token order from `expert_rows_bf16`
// (or the start of `expert_out_bf16` for legacy single-batch callers), then W2 writes outputs to `expert_out_bf16`.
// When `mid_slot_cap > 0` and `slots > mid_slot_cap`, tiles run in batches of `tile_step` (256 tiles <= 32,896 slots)
// without splitting any expert pair and with zero host synchronization.
inline hipError_t PrefillExpertsAndMixPanel(ExpertTable table, const int* ids, const float* weights,
                                            const uint16_t* gain, const float* down,
                                            uint16_t* mid_bf16, uint16_t* expert_out_bf16,
                                            uint16_t* panel_out, const uint16_t* activation,
                                            Tile* tiles, int* perm, int* ordinal, int rows,
                                            hipStream_t stream = nullptr,
                                            const uint16_t* expert_rows_bf16 = nullptr,
                                            int mid_slot_cap = 0, int tile_step = 256) {
  if (!table || !ids || !weights || !gain || !down || !mid_bf16 || !expert_out_bf16 ||
      !panel_out || !activation || !tiles || !perm || !ordinal || rows < 1) {
    return hipErrorInvalidValue;
  }
  const int slots = rows * linear::kTop;
  auto status = GroupRoutes<false, 128>(ids, slots, tiles, perm, ordinal, stream);
  if (status != hipSuccess) return status;
  if (rows > linear::kShortPass) {
    const uint16_t* rows_in = expert_rows_bf16 ? expert_rows_bf16 : expert_out_bf16;
    const int bound = TileBound<128>(slots);
    const bool batch = mid_slot_cap > 0 && slots > mid_slot_cap;
    if (batch) {
      if (rows_in == expert_out_bf16 || tile_step < 1 || (tile_step + 1) * 128 > mid_slot_cap)
        return hipErrorInvalidValue;
      for (int tb = 0; tb < bound; tb += tile_step) {
        const int count = std::min(tile_step, bound - tb);
        const Experts a{table, tiles, perm, rows_in, mid_bf16, expert_out_bf16, activation, slots,
                        tb, bound, mid_slot_cap};
        status = ExpertFirstLaunch(a, stream, count);
        if (status != hipSuccess) return status;
        status = SparseSecondLaunch(a, stream, count);
        if (status != hipSuccess) return status;
      }
    } else {
      const Experts a{table, tiles, perm, rows_in, mid_bf16, expert_out_bf16, activation, slots};
      status = ExpertFirstLaunch(a, stream);
      if (status != hipSuccess) return status;
      status = SparseSecondLaunch(a, stream);
    }
  } else {
    const int gblocks = (slots * (w2::kOut / 8) + 255) / 256;
    linear::GroupInput<<<gblocks, 256, 0, stream>>>(down, expert_out_bf16, perm, slots);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    status = brief::First(table, tiles, expert_out_bf16, mid_bf16, activation, slots, rows);
    if (status != hipSuccess) return status;
    status = PromptW2Bf16Launch(table, tiles, perm, mid_bf16, expert_out_bf16, slots, rows, stream);
  }
  if (status != hipSuccess) return status;
  return PrefillMixNormPanelLaunch(expert_out_bf16, weights, gain, panel_out, rows, stream);
}

}  // namespace crucible::nemochonk::kernels::native_experts
