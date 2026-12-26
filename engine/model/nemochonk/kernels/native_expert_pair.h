// SPDX-License-Identifier: Apache-2.0
// The first expert projection (W1) of a prompt pass with a table decode and bank-aware operands (gfx1151).
//
// Decode: a byte of two MXFP4 codes becomes two BF16 weights with one LDS load. A pass of 32 WMMAs then has 37
// other vector operations, where the byte permutations took 115.
// Banks: a WMMA that reads two operands from one VGPR bank takes 34 clocks, not 32. The operands of a pass
// have one register tuple, so the accumulator, the inputs and the weights use three banks.
// The products, their order and every output bit are those of PackedW1.
#pragma once

#include "native_activation.h"
#include "native_experts.h"

namespace crucible::nemochonk::kernels::native_experts {

// Two BF16 weights for each byte of codes and each exponent of the W2 palette, 119 to 122. These
// exponents also hold more than 99.9% of the W1 scales. Other scales take the slow path.
struct PairWords {
  static constexpr int kExponents = 4, kWords = kExponents * 256;
  alignas(16) uint32_t words[kWords];

  // The magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 times the scale. Bit 3 of the code is the sign.
  static constexpr uint32_t Weight(unsigned code, unsigned exponent) {
    const unsigned c = code & 7, raise = c < 2 ? 0 : c / 2, half = c > 2 ? c & 1 : 0;
    return (code >> 3 << 15) | (c ? (exponent + raise - 1) << 7 | half << 6 : 0);
  }
  constexpr PairWords() : words{} {
    for (int i = 0; i < kWords; ++i) {
      const unsigned exponent = unsigned(expert_scales::kBase) + i / 256;
      words[i] = Weight(i & 15, exponent) | Weight(i >> 4 & 15, exponent) << 16;
    }
  }
};
inline constexpr PairWords kPairWords;
static __device__ const PairWords kPairWordsDevice = kPairWords;

struct PairTable {
  static constexpr int kExponents = PairWords::kExponents, kWords = PairWords::kWords;
  U32x4 rows[kWords / 4];

  // The threads of a workgroup fill the table, and each row has one writer. A barrier must follow.
  template <int Threads>
  __device__ __forceinline__ void Fill() {
#pragma unroll
    for (int i = threadIdx.x; i < kWords / 4; i += Threads)
      rows[i] = reinterpret_cast<const U32x4*>(kPairWordsDevice.words)[i];
  }
  __device__ __forceinline__ uint32_t Load(uint32_t offset) const {
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(rows) + offset);
  }
  // The word that holds byte i of codes. base is the byte offset of the 256 words of one exponent.
  __device__ __forceinline__ uint32_t Pair(uint32_t codes, int i, uint32_t base) const {
    return Load(((i ? codes >> (8 * i - 2) : codes << 2) & 0x3fcu) | base);
  }
};

struct Experts {
  ExpertTable table;
  const Tile* tiles;
  const int* perm;
  const uint16_t* rows;        // BF16 inputs of each token, in token order: native_route.h writes them.
  uint16_t* mid;               // Activations in one byte each: see native_activation::Bytes.
  uint16_t* y;                 // BF16 outputs of each route, in the stored order of W2.
  const uint16_t* activation;
  int slots;
  int tile_begin = 0;          // First tile index in this batch (0 for single-batch launches).
  int total_tiles = 0;         // Total tile count across all batches (0 => gridDim.y).
  int mid_slots = 0;           // Slot stride/capacity of `mid` (0 => slots).
};

// The local memory of a workgroup: 20,528 bytes for one tile, so a WGP holds six workgroups, or 28,768 bytes for two
// tiles, and it holds three. The planes of the inputs are 129 rows apart. The lanes of a store then use different
// banks, and every address is one register and a constant.
template <int Tiles>
struct PairStage {
  static constexpr int kInputs = 3 * 129 + 128;
  U32x4 inputs[Tiles][kInputs], weights[4][128];
  PairTable pairs;

  __device__ __forceinline__ U32x4& Input(int tile, int plane, int row) { return inputs[tile][plane * 129 + row]; }
};
static_assert(sizeof(PairStage<1>) <= 21504 && sizeof(PairStage<2>) <= 32768);

// Adjacent tiles of an expert make pairs from the first one on, so that two tiles share one read and one decode of the
// weights. Only the last tile of an expert has fewer than 128 rows. Returns the rows of the pair that starts here (a
// last tile without a partner has at most 128), or 0 for the second tile of a pair.
__device__ __forceinline__ int PairRows(const Tile* tiles, int at, int count) {
  const Tile tile = tiles[at];
  int before = 0;
  while (before < at && tiles[at - 1 - before].expert == tile.expert) ++before;
  if (before % 2) return 0;
  const Tile next = at + 1 < count ? tiles[at + 1] : Tile{};
  return tile.span + (next.span && next.expert == tile.expert ? next.span : 0);
}

// The operands of the WMMAs of one pass: 16 rows or columns by the 16 inputs of two planes each. The tuple starts
// in the bank of the accumulators. From register 1, the activations use the next bank, and from 11 and 19 both
// weight operands use the one after the next.
struct Operands {
  static constexpr int kActivations = 1, kLow = 11, kHigh = 19;
  typedef unsigned U32x32 __attribute__((ext_vector_type(32)));
  U32x32 r;

  template <int At>
  __device__ __forceinline__ void Set(const U32x4& low, const U32x4& high) {
    const U32x4 lo = low, hi = high;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r[At + i] = lo[i];
      r[At + 4 + i] = hi[i];
    }
  }
  // Keep the parts together: without this the compiler gives each part its own registers.
  __device__ __forceinline__ void Pin() { asm volatile("" : "+v"(r)); }
  template <int At>
  __device__ __forceinline__ linear::Short16 Get() const {
    return __builtin_bit_cast(linear::Short16, __builtin_shufflevector(r, r, At, At + 1, At + 2, At + 3, At + 4,
                                                                       At + 5, At + 6, At + 7));
  }
};

// The products of four waves: the M rows of one tile by 128 columns. at: the tile. part: its place in the pair.
template <int M, int Tiles>
__device__ __forceinline__ void PairFirst(const Experts& a, int index, int part, PairStage<Tiles>& lds) {
  constexpr int groups = M / 16, loads = (M + 31) / 32, planes = 4 / Tiles;
  const Tile tile = a.tiles[index];
  const int t = threadIdx.x % 128, wave = t / 32, first = blockIdx.x * 128, span = tile.span;
  const int col = first + t, c0 = wave * 32 + (t & 15);
  const auto* codes = reinterpret_cast<const uint32_t*>(a.table[tile.expert + linear::kExperts]);
  const auto weight = StreamRsrc(reinterpret_cast<const uint32_t*>(a.table[tile.expert]), w2::kBytes);
  const auto input = StreamRsrc(reinterpret_cast<const uint32_t*>(a.rows),
                                uint32_t(a.slots / linear::kTop) * (w2::kOut * 2));
  const uint32_t weight_lane = uint32_t(col) * (w2::kOut / 2) + part * 8;
  // Four lanes read 64 adjacent bytes, the 32 inputs of one row in a pass.
  const int plane = t & 3, line = t / 4;
  uint32_t row_lane[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int r = i * 32 + line < span ? i * 32 + line : 0;  // The products of rows past the span are not stored.
    row_lane[i] = uint32_t(a.perm[tile.first + r]) / linear::kTop * (w2::kOut * 2) + plane * 16;
  }
  uint32_t words[2];
  __builtin_memcpy(words, codes + col * 2, sizeof(words));
  linear::Float8 acc[groups][2] = {};
  Operands ops = {};
  using Codes = uint32_t __attribute__((ext_vector_type(planes)));
  U32x4 in[loads];
  Codes raw;
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < loads; ++i) in[i] = LoadB128<0>(input, row_lane[i], j * 2);
    if constexpr (Tiles == 1) raw = LoadB128<0>(weight, weight_lane, j / 2);
    else raw = __builtin_bit_cast(Codes, __builtin_amdgcn_raw_buffer_load_b64(weight, weight_lane, j / 2, 0));
  };
  read(0);
#pragma unroll 1
  for (int j = 0; j < w2::kOut; j += 32) {
    const uint32_t word = words[j >= 384];
    const int at = j / 32 % 12;
    if (j) linear::PanelSync();
#pragma unroll
    for (int i = 0; i < loads; ++i) lds.Input(part, plane, i * 32 + line) = in[i];
    const uint32_t exponent = (word >> 24) - expert_scales::kBase + ((word >> (2 * at)) & 3u);
    if (!__ballot(exponent >= PairTable::kExponents)) {
#pragma unroll
      for (int p = 0; p < planes; ++p) {
        U32x4 v;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = lds.pairs.Pair(raw[p], i, exponent * 1024);
        lds.weights[part * 2 + p][t] = v;
      }
    } else {
      const format::BfTable lut(expert_scales::FromWord<false>(codes, word, at));
#pragma unroll
      for (int p = 0; p < planes; ++p) {
        unsigned v[4];
        lut.Unpack(raw[p], v);
        lds.weights[part * 2 + p][t] = __builtin_bit_cast(U32x4, v);
      }
    }
    if (j + 32 < w2::kOut) read(j + 32);
    linear::PanelSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      ops.Set<Operands::kLow>(lds.weights[p][c0], lds.weights[p + 1][c0]);
      ops.Set<Operands::kHigh>(lds.weights[p][c0 + 16], lds.weights[p + 1][c0 + 16]);
#pragma unroll
      for (int m = 0; m < groups; ++m) {
        const int row = 16 * m + (t & 15);
        ops.Set<Operands::kActivations>(lds.Input(part, p, row), lds.Input(part, p + 1, row));
        ops.Pin();
        const auto v = ops.Get<Operands::kActivations>();
        acc[m][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v, ops.Get<Operands::kLow>(), acc[m][0]);
        acc[m][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v, ops.Get<Operands::kHigh>(), acc[m][1]);
      }
    }
  }
  const native_activation::Table activation(a.activation);
  const int mid_cap = a.mid_slots ? a.mid_slots : a.slots;
  // Index mid by tile ordinal within this batch (each tile <= 128 rows); GroupKernel's atomicAdd
  // assigns tile.first per expert independently of task order, so tile.first is not monotonic across experts.
  const int local_first = a.mid_slots ? (index - a.tile_begin) * 128 : tile.first;
  const auto mid = native_activation::Bytes::At(a.mid, mid_cap);
#pragma unroll
  for (int m = 0; m < groups; ++m) {
    const int r = 16 * m + t / 16 % 2, c = first + c0;
    if (r >= span) break;
    auto at = mid;
    at.values += (size_t(c / 64) * mid_cap + local_first + r) * 64 + c % 64;
    at.scales += size_t(local_first + r) * native_activation::Bytes::kGroups + c / 32;
    native_activation::StoreGroup(at, acc[m], r, span, t & 15, activation);
  }
}

// Tiles: 2 for the pairs, 1 for the tiles without a partner. Each launch skips the work of the other one. The waves of
// the two tiles have the same number of barriers for each M.
template <int Tiles>
__attribute__((amdgpu_waves_per_eu(6))) static __global__ void __launch_bounds__(128 * Tiles)
    ExpertFirstKernel(Experts a) {
  const int idx = a.tile_begin + int(blockIdx.y);
  const int total = a.total_tiles ? a.total_tiles : int(gridDim.y);
  const Tile tile = a.tiles[idx];
  if (!tile.span || tile.expert == linear::kExperts) return;
  const int rows = PairRows(a.tiles, idx, total);
  if (!rows || (rows > 128) != (Tiles == 2)) return;
  __shared__ PairStage<Tiles> stage;
  stage.pairs.template Fill<128 * Tiles>();
  linear::PanelSync();
  const int part = Tiles == 2 ? __builtin_amdgcn_readfirstlane(threadIdx.x / 128) : 0, span = rows - part * 128;
  auto run = [&]<int M>() { PairFirst<M>(a, idx + part, part, stage); };
  if (span <= 16) run.template operator()<16>();
  else if (span <= 32) run.template operator()<32>();
  else if (span <= 48) run.template operator()<48>();
  else if (span <= 64) run.template operator()<64>();
  else if (span <= 80) run.template operator()<80>();
  else if (span <= 96) run.template operator()<96>();
  else if (span <= 112) run.template operator()<112>();
  else run.template operator()<128>();
}

inline hipError_t ExpertFirstLaunch(const Experts& a, hipStream_t stream = nullptr, int batch_tiles = 0) {
  const int bound = a.total_tiles ? a.total_tiles : TileBound<128>(a.slots);
  const int y_blocks = batch_tiles > 0 ? batch_tiles : (bound - a.tile_begin);
  if (!a.table || !a.tiles || !a.perm || !a.rows || !a.mid || !a.activation || !bound || y_blocks <= 0)
    return hipErrorInvalidValue;
  const dim3 grid(w2::kIn / 128, y_blocks);
  ExpertFirstKernel<2><<<grid, 256, 0, stream>>>(a);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  ExpertFirstKernel<1><<<grid, 128, 0, stream>>>(a);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_experts
