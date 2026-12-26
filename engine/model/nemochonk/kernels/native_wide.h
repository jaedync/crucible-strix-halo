// SPDX-License-Identifier: Apache-2.0
// Native prefill wide residual and BF16/panel fusion kernels for NemoChonk Nano (gfx1151).
#pragma once

#include "gdp.h"
#include "native_prefill.h"
#include "native_tile.h"

namespace crucible::nemochonk::kernels::native_wide {

// Shared buffer format tag between Wide and layer producers/consumers.
enum class BufFormat : uint8_t {
  kFp32 = 0,
  kBf16 = 1,
  kPanelRaw = 2,
  kPanelPrepared = 3,
};

struct WideOutLayout {
  BufFormat x = BufFormat::kFp32;
  BufFormat shortcut = BufFormat::kFp32;
  bool dsa_fused = false;
  bool dsa_q_norm = false;
};

struct DsaPanelOutputs {
  uint16_t* x_prep = nullptr;
  uint16_t* x_raw = nullptr;
  uint16_t* shortcut_raw = nullptr;
  uint16_t* q_norm_prep = nullptr;
  const uint16_t* q_norm_weight = nullptr;
  const uint16_t* q_norm_bias = nullptr;
};

// The update of a wide pass that did not write the residual streams. The next pass applies both updates.
struct HeldUpdate {
  const uint16_t* update = nullptr;  // BF16, [rows][3072]
  WideFactors factors{};
};

template <unsigned K>
inline hipError_t ProjectHuffmanTilesBf16(huffman::View view, const uint16_t* packed, uint16_t* y,
                                          int rows, int n, uint16_t* tile, bool preexpanded = false) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  if (rows <= 0 || n <= 0 || n % 128 != 0 || size_t(n) * K != size_t(view.rows) * huffman::kCols ||
      !packed || !y || !tile) {
    return hipErrorInvalidValue;
  }
  if (!preexpanded) {
    const auto status = native_prefill::ExpandHuffman<K>(view, tile);
    if (status != hipSuccess) return status;
  }
  return native_tile::MultiplyBf16(packed, tile, y, n, int(K), rows);
}

inline hipError_t ProjectMx8TilesBf16(Mx8Matrix matrix, const uint16_t* packed, uint16_t* y, int rows,
                                      uint16_t* tile, bool preexpanded = false) {
  if (rows <= 0 || !packed || !y || !tile) return hipErrorInvalidValue;
  if (!preexpanded) {
    const auto status = native_prefill::ExpandMx8(matrix, tile);
    if (status != hipSuccess) return status;
  }
  return native_tile::MultiplyBf16(packed, tile, y, matrix.n, matrix.k, rows);
}

inline hipError_t ProjectMx8DensePairBf16(Mx8Matrix w1, Mx8Matrix w2, const float* x, uint16_t* y,
                                          int rows, uint16_t* packed, uint16_t* mid, uint16_t* tile_w1,
                                          uint16_t* tile_w2, const uint16_t* activation,
                                          bool w1_preexpanded = false, bool w2_preexpanded = false) {
  if (rows <= 0 || w1.k != 3072 || w2.n != 3072 || w1.n != w2.k ||
      (w1.n != 4096 && w1.n != linear::kMaxDenseK) || !x || !y || !packed || !mid ||
      !tile_w1 || !tile_w2 || !activation) {
    return hipErrorInvalidValue;
  }
  auto status = g64::PackInput<3072, true>(x, packed, rows);
  if (status != hipSuccess) return status;
  if (!w1_preexpanded) {
    status = native_prefill::ExpandMx8(w1, tile_w1);
    if (status != hipSuccess) return status;
  }
  status = native_tile::MultiplyActivatedPanel(packed, tile_w1, mid, w1.n, w1.k, rows, activation);
  if (status != hipSuccess) return status;
  if (!w2_preexpanded) {
    status = native_prefill::ExpandMx8(w2, tile_w2);
    if (status != hipSuccess) return status;
  }
  return native_tile::MultiplyBf16(mid, tile_w2, y, w2.n, w2.k, rows);
}

// Dense or Shared W1 -> W2 consuming an MX-prepared K=3072 BF16 panel directly (no PackInput).
inline hipError_t ProjectMx8DensePairPrepared(Mx8Matrix w1, Mx8Matrix w2, const uint16_t* x_panel,
                                              void* y, bool out_bf16, int rows, uint16_t* mid,
                                              uint16_t* tile_w1, uint16_t* tile_w2,
                                              const uint16_t* activation,
                                              bool w1_preexpanded = false,
                                              bool w2_preexpanded = false) {
  if (rows <= 0 || w1.k != 3072 || w2.n != 3072 || w1.n != w2.k ||
      (w1.n != 4096 && w1.n != linear::kMaxDenseK) || !x_panel || !y || !mid ||
      !tile_w1 || !tile_w2 || !activation) {
    return hipErrorInvalidValue;
  }
  hipError_t status = hipSuccess;
  if (!w1_preexpanded) {
    status = native_prefill::ExpandMx8(w1, tile_w1);
    if (status != hipSuccess) return status;
  }
  status = native_tile::MultiplyActivatedPanel(x_panel, tile_w1, mid, w1.n, w1.k, rows, activation);
  if (status != hipSuccess) return status;
  if (!w2_preexpanded) {
    status = native_prefill::ExpandMx8(w2, tile_w2);
    if (status != hipSuccess) return status;
  }
  if (out_bf16) return native_tile::MultiplyBf16(mid, tile_w2, reinterpret_cast<uint16_t*>(y), w2.n, w2.k, rows);
  if (rows >= 256)
    return native_tile::Launch<native_tile::Out::kRounded>(mid, tile_w2, reinterpret_cast<float*>(y), w2.n, w2.k, rows);
  return g64::MultiplyPanel<true>(mid, tile_w2, reinterpret_cast<float*>(y), w2.n, w2.k, rows);
}

// Fused DSA Q + K + V consuming an MX-prepared K=3072 BF16 panel directly (no PackInput).
inline hipError_t ProjectMx8AttentionPrepared(Mx8Matrix q, Mx8Matrix k, Mx8Matrix v,
                                              const uint16_t* x_prep_panel, float* yq, float* yk,
                                              float* yv, int rows, uint16_t* tile) {
  if (rows <= 0 || q.n != 4096 || k.n != 256 || v.n != 256 || q.k != 3072 || k.k != 3072 || v.k != 3072 ||
      !x_prep_panel || !yq || !yk || !yv || !tile) {
    return hipErrorInvalidValue;
  }
  constexpr size_t query = size_t(4096) * 3072, narrow = size_t(256) * 3072;
  auto status = native_prefill::ExpandMx8(q, tile);
  if (status != hipSuccess) return status;
  status = native_prefill::ExpandMx8(k, tile + query);
  if (status != hipSuccess) return status;
  status = native_prefill::ExpandMx8(v, tile + query + narrow);
  if (status != hipSuccess) return status;
  return native_tile::MultiplyAttention(x_prep_panel, tile, yq, yk, yv, rows);
}

namespace detail {

// Stride 3080 uint16_t (6160 B = 1540 dwords; 1540 % 32 == 4) eliminates 8-way LDS bank conflicts
// when adjacent lanes read U32x4 vectors across rows z = 0..7.
constexpr int kPanelTileStride = kWideWidth + 8;

template <int GroupRows, int BlockThreads>
__device__ __forceinline__ void FlushPanelTile(const uint16_t (&tile)[GroupRows][kPanelTileStride],
                                               uint16_t* __restrict__ dst, size_t block_row_base,
                                               int linear_tid) {
  constexpr int vectors = kWideWidth / 8;
  auto* dst_vec = reinterpret_cast<U32x4*>(dst);
  for (int i = linear_tid; i < vectors * GroupRows; i += BlockThreads) {
    const int z = i % GroupRows;
    const int col = i / GroupRows;
    const size_t index = block_row_base + size_t(z);
    const size_t offset = (index / 128 * vectors + size_t(col)) * 128 + index % 128;
    dst_vec[offset] = *reinterpret_cast<const U32x4*>(&tile[z][8 * col]);
  }
}

template <int GroupRows, int BlockThreads>
__device__ __forceinline__ void FlushPanelTileZero(uint16_t* __restrict__ dst, size_t block_row_base,
                                                   int linear_tid) {
  constexpr int vectors = kWideWidth / 8;
  auto* dst_vec = reinterpret_cast<U32x4*>(dst);
  for (int i = linear_tid; i < vectors * GroupRows; i += BlockThreads) {
    const int z = i % GroupRows;
    const int col = i / GroupRows;
    const size_t index = block_row_base + size_t(z);
    const size_t offset = (index / 128 * vectors + size_t(col)) * 128 + index % 128;
    dst_vec[offset] = U32x4{};
  }
}

template <bool Bf16Write, bool Extra>
__device__ __forceinline__ float LoadUpdate(const void* __restrict__ update_ptr,
                                            const void* __restrict__ extra_ptr, size_t idx) {
  if constexpr (Bf16Write) {
    float u = format::Expand(reinterpret_cast<const uint16_t*>(update_ptr)[idx]);
    if constexpr (Extra) u += format::Expand(reinterpret_cast<const uint16_t*>(extra_ptr)[idx]);
    return u;
  } else {
    float u = reinterpret_cast<const float*>(update_ptr)[idx];
    if constexpr (Extra) u += reinterpret_cast<const float*>(extra_ptr)[idx];
    return u;
  }
}

// Narrow BF16 Huffman projection (e.g. DSA indexer weights_proj: 4 x 3072) from a raw BF16 panel.
// Uses the exact same PanelBody WMMA loop as DensePanelKernel<DenseBf, true>.
__global__ void __launch_bounds__(256) NarrowPanelBf16Kernel(const uint16_t* __restrict__ w,
                                                             const uint16_t* __restrict__ x_panel,
                                                             float* __restrict__ y, int rows, int n) {
  __shared__ linear::PanelStage stages[2];
  const int first = blockIdx.y * 128;
  linear::PanelBody<128, 0, true, false>(stages, linear::PanelDense<linear::DenseBf>{{w}}, nullptr,
                                         x_panel + size_t(first) * kWideWidth, y + size_t(first) * n,
                                         min(rows - first, 128), n, kWideWidth, n, false);
}

// Design A: Bit-exact BF16-update/routed Wide residual kernel over packed BF16 residual streams.
// Supports row-major FP32 output (Panel=false) and raw BF16 panel output (Panel=true, GroupRows=2 or 4).
// Held is empty, or one HeldUpdate: apply the update that the pass before this one kept back, then the update of this
// pass.
template <bool Two, bool Extra, bool Panel, int GroupRows = (Panel ? 2 : 1), bool Full = true, class... Held>
__global__ void __launch_bounds__(GroupRows * 256) WideBf16Kernel(
    uint16_t* __restrict__ streams, WideRead a, WideRead b,
    const uint16_t* __restrict__ update_bf16, const uint16_t* __restrict__ extra_bf16,
    WideFactors factors, int rows, Held... held) {
  static_assert(GroupRows >= 1 && GroupRows <= 4);
  constexpr int Threads = 256;
  constexpr int reads = Two ? 2 : 1;
  constexpr int count = kWideWidth / Threads;
  const int tid = threadIdx.x;
  const int rank = GroupRows > 1 ? int(threadIdx.y) : 0;
  const size_t block_row_base = size_t(blockIdx.x) * GroupRows;
  if constexpr (Panel && !Full) {
    if (block_row_base >= size_t(rows)) {
      const int linear_tid = tid + rank * Threads;
      FlushPanelTileZero<GroupRows, GroupRows * Threads>(reinterpret_cast<uint16_t*>(a.output), block_row_base,
                                                         linear_tid);
      if constexpr (Two) {
        FlushPanelTileZero<GroupRows, GroupRows * Threads>(reinterpret_cast<uint16_t*>(b.output), block_row_base,
                                                           linear_tid);
      }
      return;
    }
  }
  const size_t row_idx = block_row_base + size_t(rank);
  const bool live = Full || (row_idx < size_t(rows));
  const size_t row = row_idx * kWideWidth;

  float mixed[reads][count], input[3][count], update[count];
  [[maybe_unused]] float before[count];
  __shared__ float partial[GroupRows][reads][Threads / 32];
  __shared__ uint16_t tile[GroupRows][Panel ? kPanelTileStride : 1];

  if (live) {
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const int col = tid + i * Threads;
      update[i] = LoadUpdate<true, Extra>(update_bf16, extra_bf16, row + size_t(col));
      ((before[i] = format::Expand(held.update[row + size_t(col)])), ...);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        input[s][i] = format::Expand(streams[3 * row + size_t(s) * kWideWidth + size_t(col)]);
      }
    }
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const int col = tid + i * Threads;
      float sum[reads] = {};
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        ((input[s][i] = gdp_detail::RoundBf(
              fmaf(before[i], held.factors.values[2][s], input[s][i] * held.factors.values[3][s]))),
         ...);
        const float x = gdp_detail::RoundBf(fmaf(update[i], factors.values[2][s], input[s][i] * factors.values[3][s]));
        streams[3 * row + size_t(s) * kWideWidth + size_t(col)] = uint16_t(__float_as_uint(x) >> 16);
#pragma unroll
        for (int r = 0; r < reads; ++r) sum[r] = fmaf(x, factors.values[r][s], sum[r]);
      }
#pragma unroll
      for (int r = 0; r < reads; ++r) mixed[r][i] = gdp_detail::RoundBf(sum[r]);
    }
#pragma unroll
    for (int r = 0; r < reads; ++r) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < count; ++i) sum = fmaf(mixed[r][i], mixed[r][i], sum);
      sum = gdp_detail::residual_sum<true>(sum);
      if (!(tid % 32)) partial[rank][r][tid / 32] = sum;
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < reads; ++r) {
    float inv = 0.f;
    if (live) {
      float sum = 0.f;
#pragma unroll
      for (int wave = 0; wave < Threads / 32; ++wave) sum += partial[rank][r][wave];
      inv = 1.f / sqrtf(sum / kWideWidth + gdp_detail::kEps);
    }
    const uint16_t* nptr = (r ? b : a).norm;
    float* out_ptr = (r ? b : a).output;
    if constexpr (Panel) {
      if (r > 0) __syncthreads();
      if (live) {
#pragma unroll
        for (int i = 0; i < count; ++i) {
          const int col = tid + i * Threads;
          const float value = gdp_detail::RoundBf(mixed[r][i] * inv * format::Expand(nptr[col]));
          tile[rank][col] = uint16_t(__float_as_uint(value) >> 16);
        }
      } else {
#pragma unroll
        for (int i = 0; i < count; ++i) tile[rank][tid + i * Threads] = 0u;
      }
      __syncthreads();
      FlushPanelTile<GroupRows, GroupRows * Threads>(
          tile, reinterpret_cast<uint16_t*>(out_ptr), block_row_base, tid + rank * Threads);
    } else if (live) {
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        out_ptr[row + size_t(col)] = gdp_detail::RoundBf(mixed[r][i] * inv * format::Expand(nptr[col]));
      }
    }
  }
}

// Write a held update to the streams, for a pass that cannot apply two.
__global__ void __launch_bounds__(256) WriteHeldKernel(uint16_t* __restrict__ streams, HeldUpdate held) {
  const size_t row = blockIdx.x;
#pragma unroll
  for (int col = threadIdx.x; col < kWideWidth; col += 256) {
    const float update = format::Expand(held.update[row * kWideWidth + col]);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      uint16_t* const at = streams + (3 * row + s) * kWideWidth + col;
      const float x = gdp_detail::RoundBf(
          fmaf(update, held.factors.values[2][s], format::Expand(*at) * held.factors.values[3][s]));
      *at = uint16_t(__float_as_uint(x) >> 16);
    }
  }
}

// Designs B & C (and single-output raw panels with Prepare=false):
// Processes GroupRows (2, 4, or 8) rows per workgroup across BlockRows (2 or 4) concurrent row warps,
// writing full coalesced 32B / 64B / 128B panel stores with zero LDS bank conflicts.
// WriteStreams = false: the next pass applies this update again and writes the streams.
template <bool Bf16Write, bool Extra, bool Prepare, int GroupRows, int BlockRows, bool WriteStreams, bool Full = true>
__device__ __forceinline__ void WideSinglePanelRows(
    uint16_t* __restrict__ streams, WideRead a, const void* __restrict__ update_ptr,
    const void* __restrict__ extra_ptr, WideFactors factors, int rows) {
  static_assert(GroupRows == 2 || GroupRows == 4 || GroupRows == 8);
  static_assert(BlockRows >= 1 && BlockRows <= 4 && GroupRows % BlockRows == 0);
  constexpr int Threads = 256;
  constexpr int count = kWideWidth / Threads;
  constexpr int passes = GroupRows / BlockRows;
  const int tid = threadIdx.x;
  const int rank = BlockRows > 1 ? int(threadIdx.y) : 0;
  const size_t block_row_base = size_t(blockIdx.x) * GroupRows;
  if constexpr (!Full) {
    if (block_row_base >= size_t(rows)) {
      FlushPanelTileZero<GroupRows, BlockRows * Threads>(reinterpret_cast<uint16_t*>(a.output), block_row_base,
                                                         tid + rank * Threads);
      return;
    }
  }

  __shared__ float partial[GroupRows][Threads / 32];
  __shared__ uint16_t tile[GroupRows][kPanelTileStride];

#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int r_local = pass * BlockRows + rank;
    const size_t row_idx = block_row_base + size_t(r_local);
    const bool live = Full || (row_idx < size_t(rows));
    const size_t row = row_idx * kWideWidth;
    float mixed[count], input[3][count], update[count];
    if (live) {
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        update[i] = LoadUpdate<Bf16Write, Extra>(update_ptr, extra_ptr, row + size_t(col));
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          input[s][i] = format::Expand(streams[3 * row + size_t(s) * kWideWidth + size_t(col)]);
        }
      }
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          const float x = gdp_detail::RoundBf(fmaf(update[i], factors.values[2][s], input[s][i] * factors.values[3][s]));
          if constexpr (WriteStreams)
            streams[3 * row + size_t(s) * kWideWidth + size_t(col)] = uint16_t(__float_as_uint(x) >> 16);
          sum = fmaf(x, factors.values[0][s], sum);
        }
        const float m = gdp_detail::RoundBf(sum);
        mixed[i] = m;
        sq = fmaf(m, m, sq);
      }
      sq = gdp_detail::residual_sum<true>(sq);
      if (!(tid % 32)) partial[r_local][tid / 32] = sq;
    }
    __syncthreads();
    if (live) {
      float total = 0.f;
#pragma unroll
      for (int wave = 0; wave < Threads / 32; ++wave) total += partial[r_local][wave];
      const float inv = 1.f / sqrtf(total / kWideWidth + gdp_detail::kEps);
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        const float value = gdp_detail::RoundBf(mixed[i] * inv * format::Expand(a.norm[col]));
        uint16_t bits = uint16_t(__float_as_uint(value) >> 16);
        if constexpr (Prepare) bits = linear::InputBits<false>(bits, true);
        tile[r_local][col] = bits;
      }
    } else {
#pragma unroll
      for (int i = 0; i < count; ++i) tile[r_local][tid + i * Threads] = 0u;
    }
  }
  __syncthreads();
  FlushPanelTile<GroupRows, BlockRows * Threads>(
      tile, reinterpret_cast<uint16_t*>(a.output), block_row_base, tid + rank * Threads);
}

template <bool Bf16Write, bool Extra, bool Prepare, int GroupRows, int BlockRows, bool Full = true>
__global__ void __launch_bounds__(BlockRows * 256) WideSinglePanelKernel(
    uint16_t* __restrict__ streams, WideRead a, const void* __restrict__ update_ptr,
    const void* __restrict__ extra_ptr, WideFactors factors, int rows) {
  WideSinglePanelRows<Bf16Write, Extra, Prepare, GroupRows, BlockRows, true, Full>(
      streams, a, update_ptr, extra_ptr, factors, rows);
}

template <int GroupRows, int BlockRows, bool Full = true>
__global__ void __launch_bounds__(BlockRows * 256) WideHoldPanelKernel(
    uint16_t* __restrict__ streams, WideRead a, const void* __restrict__ update_ptr, WideFactors factors, int rows) {
  WideSinglePanelRows<true, false, true, GroupRows, BlockRows, false, Full>(
      streams, a, update_ptr, nullptr, factors, rows);
}

// Design D1: a (x) writes row-major FP32 directly, b (shortcut) writes raw BF16 panel via GroupRows LDS tile.
template <bool Bf16Write, bool Extra, int GroupRows, int BlockRows, bool Full = true>
__global__ void __launch_bounds__(BlockRows * 256) WideShortcutPanelKernel(
    uint16_t* __restrict__ streams, WideRead a, WideRead b, const void* __restrict__ update_ptr,
    const void* __restrict__ extra_ptr, WideFactors factors, int rows) {
  static_assert(GroupRows == 2 || GroupRows == 4 || GroupRows == 8);
  static_assert(BlockRows >= 1 && BlockRows <= 4 && GroupRows % BlockRows == 0);
  constexpr int Threads = 256;
  constexpr int count = kWideWidth / Threads;
  constexpr int passes = GroupRows / BlockRows;
  const int tid = threadIdx.x;
  const int rank = BlockRows > 1 ? int(threadIdx.y) : 0;
  const size_t block_row_base = size_t(blockIdx.x) * GroupRows;
  if constexpr (!Full) {
    if (block_row_base >= size_t(rows)) {
      FlushPanelTileZero<GroupRows, BlockRows * Threads>(reinterpret_cast<uint16_t*>(b.output), block_row_base,
                                                         tid + rank * Threads);
      return;
    }
  }

  __shared__ float partial[GroupRows][2][Threads / 32];
  __shared__ uint16_t tile[GroupRows][kPanelTileStride];

#pragma unroll 1
  for (int pass = 0; pass < passes; ++pass) {
    const int r_local = pass * BlockRows + rank;
    const size_t row_idx = block_row_base + size_t(r_local);
    const bool live = Full || (row_idx < size_t(rows));
    const size_t row = row_idx * kWideWidth;
    float mixed_a[count], mixed_b[count], input[3][count], update[count];
    if (live) {
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        update[i] = LoadUpdate<Bf16Write, Extra>(update_ptr, extra_ptr, row + size_t(col));
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          input[s][i] = format::Expand(streams[3 * row + size_t(s) * kWideWidth + size_t(col)]);
        }
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        float suma = 0.f, sumb = 0.f;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          const float x = gdp_detail::RoundBf(fmaf(update[i], factors.values[2][s], input[s][i] * factors.values[3][s]));
          streams[3 * row + size_t(s) * kWideWidth + size_t(col)] = uint16_t(__float_as_uint(x) >> 16);
          suma = fmaf(x, factors.values[0][s], suma);
          sumb = fmaf(x, factors.values[1][s], sumb);
        }
        const float ma = gdp_detail::RoundBf(suma);
        const float mb = gdp_detail::RoundBf(sumb);
        mixed_a[i] = ma;
        mixed_b[i] = mb;
        sa = fmaf(ma, ma, sa);
        sb = fmaf(mb, mb, sb);
      }
      sa = gdp_detail::residual_sum<true>(sa);
      sb = gdp_detail::residual_sum<true>(sb);
      if (!(tid % 32)) {
        partial[r_local][0][tid / 32] = sa;
        partial[r_local][1][tid / 32] = sb;
      }
    }
    __syncthreads();
    if (live) {
      float ta = 0.f, tb = 0.f;
#pragma unroll
      for (int wave = 0; wave < Threads / 32; ++wave) {
        ta += partial[r_local][0][wave];
        tb += partial[r_local][1][wave];
      }
      const float inv_a = 1.f / sqrtf(ta / kWideWidth + gdp_detail::kEps);
      const float inv_b = 1.f / sqrtf(tb / kWideWidth + gdp_detail::kEps);
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        a.output[row + size_t(col)] = gdp_detail::RoundBf(mixed_a[i] * inv_a * format::Expand(a.norm[col]));
        const float vb = gdp_detail::RoundBf(mixed_b[i] * inv_b * format::Expand(b.norm[col]));
        tile[r_local][col] = uint16_t(__float_as_uint(vb) >> 16);
      }
    } else {
#pragma unroll
      for (int i = 0; i < count; ++i) tile[r_local][tid + i * Threads] = 0u;
    }
  }
  __syncthreads();
  FlushPanelTile<GroupRows, BlockRows * Threads>(
      tile, reinterpret_cast<uint16_t*>(b.output), block_row_base, tid + rank * Threads);
}

// Design D2: One Wide pass emits up to four BF16 panels for DSA layers:
// shortcut_raw, x_raw, x_prep, and (when QNorm=true) LayerNormed + MX-prepared q_norm_prep.
// Reuses one tile[GroupRows][3080] LDS buffer sequentially to keep peak LDS <= 24 KiB and VGPR <= ~120.
template <bool Bf16Write, bool Extra, bool QNorm, int GroupRows, bool Full = true>
__global__ void __launch_bounds__(GroupRows * 256) WideDsaPanelKernel(
    uint16_t* __restrict__ streams, WideRead a, WideRead b, const void* __restrict__ update_ptr,
    const void* __restrict__ extra_ptr, WideFactors factors, DsaPanelOutputs out, int rows) {
  static_assert(GroupRows == 2 || GroupRows == 4);
  constexpr int Threads = 256;
  constexpr int count = kWideWidth / Threads;
  const int tid = threadIdx.x;
  const int rank = int(threadIdx.y);
  const int linear_tid = tid + rank * Threads;
  const size_t block_row_base = size_t(blockIdx.x) * GroupRows;
  if constexpr (!Full) {
    if (block_row_base >= size_t(rows)) {
      FlushPanelTileZero<GroupRows, GroupRows * Threads>(out.shortcut_raw, block_row_base, linear_tid);
      FlushPanelTileZero<GroupRows, GroupRows * Threads>(out.x_raw, block_row_base, linear_tid);
      FlushPanelTileZero<GroupRows, GroupRows * Threads>(out.x_prep, block_row_base, linear_tid);
      if constexpr (QNorm) {
        FlushPanelTileZero<GroupRows, GroupRows * Threads>(out.q_norm_prep, block_row_base, linear_tid);
      }
      return;
    }
  }
  const size_t row_idx = block_row_base + size_t(rank);
  const bool live = Full || (row_idx < size_t(rows));
  const size_t row = row_idx * kWideWidth;

  __shared__ float partial[GroupRows][2][Threads / 32];
  __shared__ uint16_t tile[GroupRows][kPanelTileStride];

  float mixed_a[count], mixed_b[count], input[3][count], update[count];
  if (live) {
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const int col = tid + i * Threads;
      update[i] = LoadUpdate<Bf16Write, Extra>(update_ptr, extra_ptr, row + size_t(col));
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        input[s][i] = format::Expand(streams[3 * row + size_t(s) * kWideWidth + size_t(col)]);
      }
    }
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const int col = tid + i * Threads;
      float suma = 0.f, sumb = 0.f;
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const float x = gdp_detail::RoundBf(fmaf(update[i], factors.values[2][s], input[s][i] * factors.values[3][s]));
        streams[3 * row + size_t(s) * kWideWidth + size_t(col)] = uint16_t(__float_as_uint(x) >> 16);
        suma = fmaf(x, factors.values[0][s], suma);
        sumb = fmaf(x, factors.values[1][s], sumb);
      }
      const float ma = gdp_detail::RoundBf(suma);
      const float mb = gdp_detail::RoundBf(sumb);
      mixed_a[i] = ma;
      mixed_b[i] = mb;
      sa = fmaf(ma, ma, sa);
      sb = fmaf(mb, mb, sb);
    }
    sa = gdp_detail::residual_sum<true>(sa);
    sb = gdp_detail::residual_sum<true>(sb);
    if (!(tid % 32)) {
      partial[rank][0][tid / 32] = sa;
      partial[rank][1][tid / 32] = sb;
    }
  }
  __syncthreads();
  float inv_a = 0.f, inv_b = 0.f;
  if (live) {
    float ta = 0.f, tb = 0.f;
#pragma unroll
    for (int wave = 0; wave < Threads / 32; ++wave) {
      ta += partial[rank][0][wave];
      tb += partial[rank][1][wave];
    }
    inv_a = 1.f / sqrtf(ta / kWideWidth + gdp_detail::kEps);
    inv_b = 1.f / sqrtf(tb / kWideWidth + gdp_detail::kEps);
  }

  // 1. shortcut raw BF16 panel (frees mixed_b registers).
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = tid + i * Threads;
    tile[rank][col] = live ? uint16_t(__float_as_uint(gdp_detail::RoundBf(mixed_b[i] * inv_b * format::Expand(b.norm[col]))) >> 16) : 0u;
  }
  __syncthreads();
  FlushPanelTile<GroupRows, GroupRows * Threads>(tile, out.shortcut_raw, block_row_base, linear_tid);
  __syncthreads();

  // 2. x raw BF16 panel (keeps x_val in registers for x_prep and optional LayerNorm q_norm).
  float x_val[count];
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = tid + i * Threads;
    const float vx = live ? gdp_detail::RoundBf(mixed_a[i] * inv_a * format::Expand(a.norm[col])) : 0.f;
    x_val[i] = vx;
    tile[rank][col] = live ? uint16_t(__float_as_uint(vx) >> 16) : 0u;
  }
  __syncthreads();
  FlushPanelTile<GroupRows, GroupRows * Threads>(tile, out.x_raw, block_row_base, linear_tid);
  __syncthreads();

  // 3. x MX-prepared BF16 panel.
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = tid + i * Threads;
    tile[rank][col] = live ? linear::InputBits<false>(uint16_t(__float_as_uint(x_val[i]) >> 16), true) : 0u;
  }
  __syncthreads();
  FlushPanelTile<GroupRows, GroupRows * Threads>(tile, out.x_prep, block_row_base, linear_tid);

  // 4. Optional q_input_norm (LayerNorm with mean, eps=1e-6, bias, native=false) + MX-prepared panel.
  if constexpr (QNorm) {
    if (live) {
      float mean_acc = 0.f;
#pragma unroll
      for (int i = 0; i < count; ++i) mean_acc += x_val[i];
      mean_acc = gdp_detail::residual_sum<true>(mean_acc);
      if (!(tid % 32)) partial[rank][0][tid / 32] = mean_acc;
    }
    __syncthreads();
    float mean = 0.f;
    if (live) {
#pragma unroll
      for (int wave = 0; wave < Threads / 32; ++wave) mean += partial[rank][0][wave];
      mean /= float(kWideWidth);
      float var_acc = 0.f;
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const float d = x_val[i] - mean;
        var_acc = fmaf(d, d, var_acc);
      }
      var_acc = gdp_detail::residual_sum<true>(var_acc);
      if (!(tid % 32)) partial[rank][1][tid / 32] = var_acc;
    }
    __syncthreads();
    if (live) {
      float var = 0.f;
#pragma unroll
      for (int wave = 0; wave < Threads / 32; ++wave) var += partial[rank][1][wave];
      const float inv_q = 1.f / sqrtf(var / float(kWideWidth) + 1e-6f);
#pragma unroll
      for (int i = 0; i < count; ++i) {
        const int col = tid + i * Threads;
        const float qv = gdp_detail::RoundBf(
            fmaf((x_val[i] - mean) * inv_q, format::Expand(out.q_norm_weight[col]), format::Expand(out.q_norm_bias[col])));
        tile[rank][col] = linear::InputBits<false>(uint16_t(__float_as_uint(qv) >> 16), true);
      }
    } else {
#pragma unroll
      for (int i = 0; i < count; ++i) tile[rank][tid + i * Threads] = 0u;
    }
    __syncthreads();
    FlushPanelTile<GroupRows, GroupRows * Threads>(tile, out.q_norm_prep, block_row_base, linear_tid);
  }
}

}  // namespace detail

inline hipError_t ProjectHuffmanNarrowPanel(huffman::View view, const uint16_t* x_panel, float* y,
                                            int rows, int n, uint16_t* tile) {
  if (rows <= 0 || n <= 0 || int(view.rows) != n || !x_panel || !y || !tile) return hipErrorInvalidValue;
  const auto status = huffman::ExpandRows(view, 0, view.rows, tile, nullptr);
  if (status != hipSuccess) return status;
  const dim3 grid((n + 127) / 128, (rows + 127) / 128);
  detail::NarrowPanelBf16Kernel<<<grid, 256>>>(tile, x_panel, y, rows, n);
  return hipGetLastError();
}

inline hipError_t ProjectQ8NarrowPanel(g64::Matrix matrix, const uint16_t* x_panel, float* y,
                                       int rows, uint16_t* tile) {
  if (rows <= 0 || matrix.n <= 0 || matrix.k != kWideWidth || !x_panel || !y || !tile)
    return hipErrorInvalidValue;
  const auto status = native_prefill::ExpandQ8Rows(matrix, tile, nullptr);
  if (status != hipSuccess) return status;
  const dim3 grid((matrix.n + 127) / 128, (rows + 127) / 128);
  detail::NarrowPanelBf16Kernel<<<grid, 256>>>(tile, x_panel, y, rows, matrix.n);
  return hipGetLastError();
}

template <bool Panel = false, int GroupRows = (Panel ? 2 : 1)>
inline hipError_t ApplyWideBf16(hipStream_t stream, int rows, uint16_t* streams, WideRead a, WideRead b,
                                const uint16_t* update_bf16, const uint16_t* extra_bf16,
                                WideFactors factors, WideAblate ablate = {}) {
  if (rows <= 0 || !streams || !a.output || !a.norm || !update_bf16 || ablate.rank != 0)
    return hipErrorInvalidValue;
  if (b.output && !b.norm) return hipErrorInvalidValue;
  constexpr int batch = Panel ? GroupRows : 1;
  const int padded = Panel ? g64::PanelRows(rows) : rows;
  const bool full = !Panel || (rows % 128 == 0);
  auto launch = [&]<bool Two, bool Extra>() {
    if (full) {
      detail::WideBf16Kernel<Two, Extra, Panel, batch, true><<<padded / batch, dim3(256, batch), 0, stream>>>(
          streams, a, b, update_bf16, extra_bf16, factors, rows);
    } else {
      detail::WideBf16Kernel<Two, Extra, Panel, batch, false><<<padded / batch, dim3(256, batch), 0, stream>>>(
          streams, a, b, update_bf16, extra_bf16, factors, rows);
    }
  };
  if (b.output) {
    if (extra_bf16) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else if (extra_bf16) {
    launch.template operator()<false, true>();
  } else {
    launch.template operator()<false, false>();
  }
  return hipGetLastError();
}

template <bool Bf16Write = true, bool Prepare = true, int GroupRows = 8, int BlockRows = 2>
inline hipError_t ApplyWideSinglePanel(hipStream_t stream, int rows, uint16_t* streams, WideRead a,
                                       const void* update_ptr, const void* extra_ptr,
                                       WideFactors factors, WideAblate ablate = {}) {
  if (rows <= 0 || !streams || !a.output || !a.norm || !update_ptr || ablate.rank != 0) return hipErrorInvalidValue;
  const int padded = g64::PanelRows(rows);
  const bool full = (rows % 128 == 0);
  auto launch = [&]<bool Extra>() {
    if (full) {
      detail::WideSinglePanelKernel<Bf16Write, Extra, Prepare, GroupRows, BlockRows, true>
          <<<padded / GroupRows, dim3(256, BlockRows), 0, stream>>>(streams, a, update_ptr, extra_ptr, factors, rows);
    } else {
      detail::WideSinglePanelKernel<Bf16Write, Extra, Prepare, GroupRows, BlockRows, false>
          <<<padded / GroupRows, dim3(256, BlockRows), 0, stream>>>(streams, a, update_ptr, extra_ptr, factors, rows);
    }
  };
  if (extra_ptr) launch.template operator()<true>();
  else launch.template operator()<false>();
  return hipGetLastError();
}

// The prepared panel of ApplyWideSinglePanel for a pass that keeps its update back: it does not write the streams.
// Give {update, factors} to ApplyWideTwoUpdates, or to ApplyHeld before any other pass that reads the streams.
inline hipError_t ApplyWideHoldPanel(hipStream_t stream, int rows, uint16_t* streams, WideRead a,
                                     const uint16_t* update, WideFactors factors) {
  if (rows <= 0 || !streams || !a.output || !a.norm || !update) return hipErrorInvalidValue;
  const int padded = g64::PanelRows(rows);
  if (rows % 128 == 0) {
    detail::WideHoldPanelKernel<2, 2, true><<<padded / 2, dim3(256, 2), 0, stream>>>(streams, a, update, factors, rows);
  } else {
    detail::WideHoldPanelKernel<2, 2, false><<<padded / 2, dim3(256, 2), 0, stream>>>(
        streams, a, update, factors, rows);
  }
  return hipGetLastError();
}

// ApplyWideBf16<true> after a held update.
inline hipError_t ApplyWideTwoUpdates(hipStream_t stream, int rows, uint16_t* streams, WideRead a, WideRead b,
                                      const uint16_t* update, const uint16_t* extra, WideFactors factors,
                                      HeldUpdate held) {
  if (rows <= 0 || !streams || !a.output || !a.norm || (b.output && !b.norm) || !update || !held.update)
    return hipErrorInvalidValue;
  const int padded = g64::PanelRows(rows);
  const bool full = (rows % 128 == 0);
  const auto launch = [&]<bool Two, bool Extra>() {
    if (full) {
      detail::WideBf16Kernel<Two, Extra, true, 2, true, HeldUpdate><<<padded / 2, dim3(256, 2), 0, stream>>>(
          streams, a, b, update, extra, factors, rows, held);
    } else {
      detail::WideBf16Kernel<Two, Extra, true, 2, false, HeldUpdate><<<padded / 2, dim3(256, 2), 0, stream>>>(
          streams, a, b, update, extra, factors, rows, held);
    }
  };
  if (b.output) {
    if (extra) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (extra) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  return hipGetLastError();
}

inline hipError_t ApplyHeld(hipStream_t stream, int rows, uint16_t* streams, HeldUpdate held) {
  if (rows <= 0 || !streams || !held.update) return hipErrorInvalidValue;
  detail::WriteHeldKernel<<<rows, 256, 0, stream>>>(streams, held);
  return hipGetLastError();
}

template <bool Bf16Write = true, int GroupRows = 8, int BlockRows = 2>
inline hipError_t ApplyWideShortcutPanel(hipStream_t stream, int rows, uint16_t* streams, WideRead a,
                                         WideRead b, const void* update_ptr, const void* extra_ptr,
                                         WideFactors factors, WideAblate ablate = {}) {
  if (rows <= 0 || !streams || !a.output || !a.norm || !b.output || !b.norm || !update_ptr || ablate.rank != 0) {
    return hipErrorInvalidValue;
  }
  const int padded = g64::PanelRows(rows);
  const bool full = (rows % 128 == 0);
  auto launch = [&]<bool Extra>() {
    if (full) {
      detail::WideShortcutPanelKernel<Bf16Write, Extra, GroupRows, BlockRows, true>
          <<<padded / GroupRows, dim3(256, BlockRows), 0, stream>>>(streams, a, b, update_ptr, extra_ptr, factors,
                                                                    rows);
    } else {
      detail::WideShortcutPanelKernel<Bf16Write, Extra, GroupRows, BlockRows, false>
          <<<padded / GroupRows, dim3(256, BlockRows), 0, stream>>>(streams, a, b, update_ptr, extra_ptr, factors,
                                                                    rows);
    }
  };
  if (extra_ptr) launch.template operator()<true>();
  else launch.template operator()<false>();
  return hipGetLastError();
}

template <bool Bf16Write = true, int GroupRows = 4>
inline hipError_t ApplyWideDsaPanels(hipStream_t stream, int rows, uint16_t* streams, WideRead a,
                                     WideRead b, const void* update_ptr, const void* extra_ptr,
                                     WideFactors factors, DsaPanelOutputs out, bool q_norm,
                                     WideAblate ablate = {}) {
  if (rows <= 0 || !streams || !a.norm || !b.norm || !update_ptr || !out.x_prep || !out.x_raw || !out.shortcut_raw ||
      ablate.rank != 0) {
    return hipErrorInvalidValue;
  }
  if (q_norm && (!out.q_norm_prep || !out.q_norm_weight || !out.q_norm_bias))
    return hipErrorInvalidValue;
  const int padded = g64::PanelRows(rows);
  const bool full = (rows % 128 == 0);
  auto launch = [&]<bool Extra, bool DoQNorm>() {
    if (full) {
      detail::WideDsaPanelKernel<Bf16Write, Extra, DoQNorm, GroupRows, true>
          <<<padded / GroupRows, dim3(256, GroupRows), 0, stream>>>(streams, a, b, update_ptr, extra_ptr, factors, out,
                                                                    rows);
    } else {
      detail::WideDsaPanelKernel<Bf16Write, Extra, DoQNorm, GroupRows, false>
          <<<padded / GroupRows, dim3(256, GroupRows), 0, stream>>>(streams, a, b, update_ptr, extra_ptr, factors, out,
                                                                    rows);
    }
  };
  if (extra_ptr) {
    if (q_norm) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (q_norm) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_wide
