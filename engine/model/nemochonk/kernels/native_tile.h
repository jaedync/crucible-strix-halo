// SPDX-License-Identifier: Apache-2.0
// Bank-aware 256-row BF16 tile product for every native prompt projection (gfx1151).
//
// A WMMA that reads two operands from one VGPR bank and depends on the WMMA before it takes 34 clocks,
// not 32. g64::TileProduct has that conflict on all 32 products of a K step. Here the four accumulators,
// the input and the weights start in three different banks: 212 to 216 VGPRs, so a SIMD still holds seven
// waves. The arithmetic and its order are those of g64::TileProduct. That kernel stays unchanged.
#pragma once

#include "g64.h"

namespace crucible::nemochonk::kernels::native_tile {

enum class Out {
  kFloat,           // Row-major FP32.
  kRounded,         // Row-major FP32 that holds BF16 values.
  kBf16,            // Row-major BF16.
  kAttention,       // Q, K and V rows of a stacked projection, as FP32 that holds BF16 values.
  kActivatedPanel,  // Transposed 128-row MX-prepared BF16 panel after dense activation (W1 -> W2).
  kDownGate,        // Stacked MoE down (768) + gate (512) projections, as unrounded FP32.
};

// The order of the workgroups decides what they share in the L2 cache. About 60 run at a time, and they
// step through K together. In a cluster of 8 row tiles and 8 column tiles, eight of them read each strip of
// the input and eight read each strip of the weights. The order of g64::ProductTile shares a strip of the
// input between 144 workgroups that do not run together, and a strip of the weights between two.
struct Cluster {
  int rows = 8, columns = 8;

  __host__ __device__ __forceinline__ constexpr g64::ProductCoord At(int block, int n, int m) const {
    const int band = block / (rows * n), height = rows < m - band * rows ? rows : m - band * rows;
    block -= band * rows * n;
    const int group = block / (height * columns), left = n - group * columns, width = columns < left ? columns : left;
    block -= group * height * columns;
    return {group * columns + block % width, band * rows + block / width};
  }
};

namespace detail {
using U32x9 = unsigned __attribute__((ext_vector_type(9)));

// Nine consecutive registers with one that is not used. The eight that hold the operand then start one
// register later (Lead) or stay in place, so rows i and i + 1 start in different banks.
template <bool Lead>
__device__ __forceinline__ linear::Short16 JoinShift(const U32x4 (&plane)[4][128], int row, int p) {
  const U32x4 lo = plane[p][row], hi = plane[p + 1][row];
  U32x9 wide = Lead ? U32x9{0u, lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]}
                    : U32x9{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3], 0u};
  asm volatile("" : "+v"(wide));
  constexpr int at = Lead ? 1 : 0;
  unsigned words[8] = {wide[at], wide[at + 1], wide[at + 2], wide[at + 3],
                       wide[at + 4], wide[at + 5], wide[at + 6], wide[at + 7]};
  return __builtin_bit_cast(linear::Short16, words);
}
}  // namespace detail

template <Out Kind, bool Partial, class Output>
static __global__ void __launch_bounds__(256)
    TileProduct(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, Output* __restrict__ y, int n,
                int k, int rows, float* key, float* value, Cluster order,
                const uint16_t* activation = nullptr) {
  using namespace linear;
  constexpr int Rows = 256, group = 2;
  __shared__ U32x4 a[2][4][128], b[4][128];
  const auto [cx, ry] = order.At(blockIdx.x, n / 128, gridDim.x / (n / 128));
  const int t = threadIdx.x, lane = t & 31;
  const int r0 = (t / 64) * 64, c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const auto* in = reinterpret_cast<const uint32_t*>(x + size_t(ry) * Rows * k);
  const auto x0 = StreamRsrc(in, 128 * k * 2);
  // A missing upper panel must not fetch past the packed allocation.
  const auto x1 = StreamRsrc(in + 128 * k / 2, Partial && ry * Rows + 128 >= rows ? 0 : 128 * k * 2);
  const auto wt = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(cx) * 128 * k), 128 * k * 2);
  U32x4 ra[4], rb[group];
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ra[i] = LoadB128<0>(i < group ? x0 : x1, (j * 512 + i % group * Rows + t) * 16, 0);
#pragma unroll
    for (int i = 0; i < group; ++i) rb[i] = LoadB128<0>(wt, (j * 512 + i * Rows + t) * 16, 0);
  };
  Float8 acc[4][4] = {};
  read(0);
#pragma unroll 1
  for (int j = 0; j < k / 32; ++j) {
    PanelSync();
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i / group][(t + i * Rows) % 512 / 128][t % 128] = ra[i];
#pragma unroll
    for (int i = 0; i < group; ++i) b[(t + i * Rows) / 128][t % 128] = rb[i];
    read(j + 1);
    PanelSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      Short16 bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) bb[h] = Join(b, c0 + 16 * h, p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = r0 % 128 + 16 * i + (lane & 15);
        const auto aa = (i & 1) ? detail::JoinShift<false>(a[r0 / 128], row, p)
                                : detail::JoinShift<true>(a[r0 / 128], row, p);
#pragma unroll
        for (int h = 0; h < 4; ++h)
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
      }
    }
  }
  const int first = ry * Rows + r0;  // The first of the 64 rows of this wave.
  if constexpr (Kind == Out::kActivatedPanel) {
    static_assert(std::is_same_v<Output, uint16_t>);
    // W2 consumes complete 128-row transposed panels. Skip an unused upper 128-row panel on partial strips.
    if (!Partial || (first & ~127) < g64::PanelRows(rows)) {
      const size_t panel_base = size_t(first >> 7) * 128u * size_t(n);
      const size_t r_base = size_t(first & 127);
#pragma unroll
      for (int h = 0; h < 4; h += 2) {
        const size_t col = size_t(cx) * 128u + size_t(c0) + size_t(h) * 16u;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const size_t r = r_base + size_t(2 * i + (lane >> 4));
          const size_t off = panel_base + ((col / 8u) * 128u + r) * 8u + (col % 8u);
          StoreActivated<16 * 128>(y + off, acc[i / 8][h][i % 8], acc[i / 8][h + 1][i % 8], activation);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    return;
  }
  Output* dst = y + cx * 128;
  int pitch = n;
  if constexpr (Kind == Out::kAttention) {
    constexpr int query = 4096 / 128, narrow = 256 / 128;
    pitch = cx < query ? 4096 : 256;
    if (cx >= query) dst = (cx < query + narrow ? key : value) + (cx - query) % narrow * 128;
  } else if constexpr (Kind == Out::kDownGate) {
    constexpr int down_tiles = 768 / 128;
    pitch = cx < down_tiles ? 768 : 512;
    if (cx >= down_tiles) dst = key + (cx - down_tiles) * 128;
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int r = first + 2 * i + (lane >> 4);
    if (Partial && r >= rows) continue;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float v = acc[i / 8][h][i % 8];
      auto& out = dst[size_t(r) * pitch + c0 + h * 16];
      if constexpr (Kind == Out::kBf16) out = format::Bfloat(v);
      else out = (Kind == Out::kFloat || Kind == Out::kDownGate) ? v : format::Expand(format::Bfloat(v));
    }
  }
}

template <Out Kind, class Output>
inline hipError_t Launch(const uint16_t* x, const uint16_t* w, Output* y, int n, int k, int rows,
                         float* key = nullptr, float* value = nullptr,
                         Cluster order = {}, const uint16_t* activation = nullptr) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !x || !w || !y) return hipErrorInvalidValue;
  const int blocks = (rows + 255) / 256 * (n / 128);
  if (rows % 512 == 0)
    TileProduct<Kind, false><<<blocks, 256>>>(x, w, y, n, k, 0, key, value, order, activation);
  else
    TileProduct<Kind, true><<<blocks, 256>>>(x, w, y, n, k, rows, key, value, order, activation);
  return hipGetLastError();
}

// A 256-row launch needs enough workgroups to keep 20 WGPs busy to the end. Narrow or short products
// stay on the 128-row kernel. Both give the same bits.
inline bool Wide(int n, int rows) { return n >= 3072 && rows >= 4096; }

inline hipError_t MultiplyBf16(const uint16_t* packed, const uint16_t* tile, uint16_t* y, int n, int k, int rows) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !packed || !tile || !y) return hipErrorInvalidValue;
  if (n <= 4096 && k <= 3072 && !Wide(n, rows))
    return g64::MultiplyTiles<128, true, true>(packed, tile, y, n, k, rows);
  return Launch<Out::kBf16>(packed, tile, y, n, k, rows);
}

// Dense and shared W1 -> packed MX-prepared BF16 intermediate for W2.
inline hipError_t MultiplyActivatedPanel(const uint16_t* packed, const uint16_t* tile, uint16_t* mid,
                                         int n, int k, int rows, const uint16_t* activation) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !packed || !tile || !mid || !activation)
    return hipErrorInvalidValue;
  if (rows < 256) return g64::MultiplyTiles<128, true>(packed, tile, mid, n, k, rows, activation);
  return Launch<Out::kActivatedPanel>(packed, tile, mid, n, k, rows, nullptr, nullptr, {}, activation);
}

// Q, K and V share the packed input: one grid of 36 column tiles.
inline hipError_t MultiplyAttention(const uint16_t* packed, const uint16_t* tile, float* q, float* key,
                                    float* value, int rows) {
  if (!key || !value) return hipErrorInvalidValue;
  return Launch<Out::kAttention>(packed, tile, q, 4608, 3072, rows, key, value);
}

// MoE down (768) and gate (512) share the packed shortcut input: one grid of 10 column tiles.
inline hipError_t MultiplyDownGate(const uint16_t* packed, const uint16_t* tile, float* down,
                                   float* routing, int rows) {
  if (!down || !routing) return hipErrorInvalidValue;
  return Launch<Out::kDownGate>(packed, tile, down, 1280, 3072, rows, routing);
}

}  // namespace crucible::nemochonk::kernels::native_tile
