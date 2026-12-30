// DSV4.1 selects sparse keys using the order of FP32 scores. Keep the lane,
// wave and head reductions intact while reusing each query load across 8 keys.
#pragma once
#include "gpu_kernels.h"

namespace crucible::deepseekv41 {

__global__ void __launch_bounds__(256) Dsv41TiledIndexKernel(
    const float* __restrict__ q, const float* __restrict__ weights, Dsv41KvBank keys,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int cols, float scale,
    float* __restrict__ scores, const int* fallback = nullptr, int score_stride = 0, int mask_stride = 0) {
  if (fallback && !fallback[blockIdx.x] && !fallback[(cols + 7) / 8 + blockIdx.y]) return;
  constexpr int keys_per_tile = 8;
  const int row = blockIdx.y, first = blockIdx.x * keys_per_tile;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rem = min(cols, lengths[row]) - first;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  const size_t s_offset = static_cast<size_t>(row) * s_stride + first;
  const size_t m_offset = static_cast<size_t>(row) * m_stride + first;
  if (!Dsv41IndexTileActive(mask ? mask + m_offset : nullptr, rem)) {
    if (threadIdx.x < keys_per_tile && first + threadIdx.x < cols) scores[s_offset + threadIdx.x] = -INFINITY;
    return;
  }
  __shared__ float sums[8][keys_per_tile];
  float kv[keys_per_tile][4];
  float acc[keys_per_tile] = {};
  const auto* tile = keys.IndexTileBase(first);
#pragma unroll
  for (int i = 0; i < keys_per_tile; ++i) {
    const auto* key = i < rem ? keys.IndexTileRow(tile, first, i) : nullptr;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      kv[i][d] = i < rem ? keys.Load<true>(key, 128, d * 32 + lane) : 0.0f;
    }
  }
#pragma unroll
  for (int h = wave; h < 32; h += 8) {
    const float* src = q + (row * 32 + h) * 128 + lane;
    const float w = weights[row * 32 + h] * scale;
#pragma unroll
    for (int i = 0; i < keys_per_tile; ++i) {
      float dot = 0.0f;
#pragma unroll
      for (int d = 0; d < 4; ++d) dot = fmaf(src[d * 32], kv[i][d], dot);
      dot = Dsv41WaveSum(dot);
      if (dot > 0.0f) acc[i] = fmaf(dot, w, acc[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < keys_per_tile; ++i) {
    if (lane == 0) sums[wave][i] = acc[i];
  }
  __syncthreads();
  const int i = threadIdx.x;
  if (i >= keys_per_tile || first + i >= cols) return;
  // Dsv41BlockSum256 reduces the eight lane-zero values with XOR 4, 2, 1.
  const float even = (sums[0][i] + sums[4][i]) + (sums[2][i] + sums[6][i]);
  const float odd = (sums[1][i] + sums[5][i]) + (sums[3][i] + sums[7][i]);
  scores[s_offset + i] = (i < rem && (!mask || mask[m_offset + i])) ? even + odd : -INFINITY;
}

// Row-reusing tiled FP32 indexer (W2-20): loads each 8-key tile ONCE into registers and
// scores up to 8 query rows per workgroup, with row-group fastest grid order.
// 0-ULP bitwise identical to Dsv41TiledIndexKernel.
// Grid: (ceil(rows / 8), ClampGridDimY((cols + 7) / 8)), Block: 256.
__global__ void __launch_bounds__(256) Dsv41TiledIndexReuseKernel(
    const float* __restrict__ q, const float* __restrict__ weights, Dsv41KvBank keys,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int rows, int cols, float scale,
    float* __restrict__ scores, int score_stride = 0, int mask_stride = 0) {
  constexpr int keys_per_tile = 8;
  const int r0 = static_cast<int>(blockIdx.x) * 8;
  if (r0 >= rows) return;
  const int nq = min(8, rows - r0);
  const int key_blocks = (cols + 7) / 8;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  __shared__ float sums[8][keys_per_tile];

  for (int tile_idx = static_cast<int>(blockIdx.y); tile_idx < key_blocks; tile_idx += static_cast<int>(gridDim.y)) {
    const int first = tile_idx * keys_per_tile;
    int max_rem = 0;
    uint32_t active_rows = 0u;
    for (int ir = 0; ir < nq; ++ir) {
      const int row = r0 + ir;
      const int rem = min(cols, lengths[row]) - first;
      const size_t m_off = static_cast<size_t>(row) * m_stride + static_cast<size_t>(first);
      if (Dsv41IndexTileActive(mask ? mask + m_off : nullptr, rem)) {
        active_rows |= (1u << ir);
        if (rem > max_rem) max_rem = rem;
      } else if (threadIdx.x < keys_per_tile && first + static_cast<int>(threadIdx.x) < cols) {
        scores[static_cast<size_t>(row) * s_stride + static_cast<size_t>(first + threadIdx.x)] = -INFINITY;
      }
    }
    if (active_rows == 0u) continue;
    if (max_rem > keys_per_tile) max_rem = keys_per_tile;

    float kv[keys_per_tile][4];
    const auto* tile = keys.IndexTileBase(first);
#pragma unroll
    for (int i = 0; i < keys_per_tile; ++i) {
      const auto* key = i < max_rem ? keys.IndexTileRow(tile, first, i) : nullptr;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        kv[i][d] = i < max_rem ? keys.Load<true>(key, 128, d * 32 + lane) : 0.0f;
      }
    }

    for (int ir = 0; ir < nq; ++ir) {
      if ((active_rows & (1u << ir)) == 0u) continue;
      const int row = r0 + ir;
      const int rem = min(cols, lengths[row]) - first;
      const size_t s_offset = static_cast<size_t>(row) * s_stride + static_cast<size_t>(first);
      const size_t m_offset = static_cast<size_t>(row) * m_stride + static_cast<size_t>(first);
      float acc[keys_per_tile] = {};
#pragma unroll
      for (int h = wave; h < 32; h += 8) {
        const float* src = q + (static_cast<size_t>(row) * 32u + static_cast<size_t>(h)) * 128u + lane;
        const float w = weights[static_cast<size_t>(row) * 32u + static_cast<size_t>(h)] * scale;
#pragma unroll
        for (int i = 0; i < keys_per_tile; ++i) {
          float dot = 0.0f;
#pragma unroll
          for (int d = 0; d < 4; ++d) dot = fmaf(src[d * 32], kv[i][d], dot);
          dot = Dsv41WaveSum(dot);
          if (dot > 0.0f) acc[i] = fmaf(dot, w, acc[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < keys_per_tile; ++i) {
        if (lane == 0) sums[wave][i] = acc[i];
      }
      __syncthreads();
      if (threadIdx.x < keys_per_tile) {
        const int i = static_cast<int>(threadIdx.x);
        if (first + i < cols) {
          const float even = (sums[0][i] + sums[4][i]) + (sums[2][i] + sums[6][i]);
          const float odd = (sums[1][i] + sums[5][i]) + (sums[3][i] + sums[7][i]);
          scores[s_offset + i] = (i < rem && (!mask || mask[m_offset + i])) ? (even + odd) : -INFINITY;
        }
      }
      __syncthreads();
    }
  }
}

// Persistent compacted fallback for IU4/Byte indexers (W5-29): launches <= 160 CTAs instead of
// key_blocks * rows empty CTAs. Exits immediately when both key_any and query_any are 0.
// 0-ULP bitwise identical to Dsv41TiledIndexKernel(..., fallback).
// Grid: min(key_blocks, 160), Block: 256.
__global__ void __launch_bounds__(256) Dsv41TiledIndexFallbackPersistentKernel(
    const float* __restrict__ q, const float* __restrict__ weights, Dsv41KvBank keys,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int rows, int cols, float scale,
    float* __restrict__ scores, const int* __restrict__ fallback, int score_stride = 0, int mask_stride = 0,
    const int* __restrict__ key_any = nullptr, const int* __restrict__ query_any = nullptr) {
  if (key_any != nullptr && query_any != nullptr && ((*key_any | *query_any) == 0)) return;
  constexpr int keys_per_tile = 8;
  const int key_blocks = (cols + 7) / 8;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  __shared__ float sums[8][keys_per_tile];

  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < key_blocks; tile_idx += static_cast<int>(gridDim.x)) {
    const bool tile_bad = (fallback[tile_idx] != 0);
    const int first = tile_idx * keys_per_tile;
    int max_rem = 0;
    bool any_active = false;
    for (int row = 0; row < rows; ++row) {
      if (!tile_bad && fallback[key_blocks + row] == 0) continue;
      const int rem = min(cols, lengths[row]) - first;
      const size_t m_off = static_cast<size_t>(row) * m_stride + static_cast<size_t>(first);
      if (Dsv41IndexTileActive(mask ? mask + m_off : nullptr, rem)) {
        any_active = true;
        if (rem > max_rem) max_rem = rem;
      } else if (threadIdx.x < keys_per_tile && first + static_cast<int>(threadIdx.x) < cols) {
        scores[static_cast<size_t>(row) * s_stride + static_cast<size_t>(first + threadIdx.x)] = -INFINITY;
      }
    }
    if (!any_active) continue;
    if (max_rem > keys_per_tile) max_rem = keys_per_tile;

    float kv[keys_per_tile][4];
    const auto* tile = keys.IndexTileBase(first);
#pragma unroll
    for (int i = 0; i < keys_per_tile; ++i) {
      const auto* key = i < max_rem ? keys.IndexTileRow(tile, first, i) : nullptr;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        kv[i][d] = i < max_rem ? keys.Load<true>(key, 128, d * 32 + lane) : 0.0f;
      }
    }

    for (int row = 0; row < rows; ++row) {
      if (!tile_bad && fallback[key_blocks + row] == 0) continue;
      const int rem = min(cols, lengths[row]) - first;
      const size_t s_offset = static_cast<size_t>(row) * s_stride + static_cast<size_t>(first);
      const size_t m_offset = static_cast<size_t>(row) * m_stride + static_cast<size_t>(first);
      if (!Dsv41IndexTileActive(mask ? mask + m_offset : nullptr, rem)) continue;
      float acc[keys_per_tile] = {};
#pragma unroll
      for (int h = wave; h < 32; h += 8) {
        const float* src = q + (static_cast<size_t>(row) * 32u + static_cast<size_t>(h)) * 128u + lane;
        const float w = weights[static_cast<size_t>(row) * 32u + static_cast<size_t>(h)] * scale;
#pragma unroll
        for (int i = 0; i < keys_per_tile; ++i) {
          float dot = 0.0f;
#pragma unroll
          for (int d = 0; d < 4; ++d) dot = fmaf(src[d * 32], kv[i][d], dot);
          dot = Dsv41WaveSum(dot);
          if (dot > 0.0f) acc[i] = fmaf(dot, w, acc[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < keys_per_tile; ++i) {
        if (lane == 0) sums[wave][i] = acc[i];
      }
      __syncthreads();
      if (threadIdx.x < keys_per_tile) {
        const int i = static_cast<int>(threadIdx.x);
        if (first + i < cols) {
          const float even = (sums[0][i] + sums[4][i]) + (sums[2][i] + sums[6][i]);
          const float odd = (sums[1][i] + sums[5][i]) + (sums[3][i] + sums[7][i]);
          scores[s_offset + i] = (i < rem && (!mask || mask[m_offset + i])) ? (even + odd) : -INFINITY;
        }
      }
      __syncthreads();
    }
  }
}

// Candidate-only exact FP32 indexer for Level-2 consumer layers (24/28/32/36, block_size == 8).
// Scores only each row's <= 2048 candidate blocks into a compact score buffer (<= 16,384 keys/row)
// in row-fastest order (blockIdx.x = row, blockIdx.y = candidate block slot). 0-ULP exact.
// Grid: (rows, ClampGridDimY(max_cand_blocks)), Block: 256.
__global__ void __launch_bounds__(256) Dsv41CandTiledIndexKernel(
    const float* __restrict__ q, const float* __restrict__ weights, Dsv41KvBank keys,
    const int* __restrict__ lengths, const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
    int cand_stride, int r0, int rows, int max_cand_blocks, int end_comp, float scale,
    float* __restrict__ compact_scores, int compact_stride) {
  constexpr int keys_per_tile = 8;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int cnt = cand_counts[r0 + row];
  const int* cblks = cand_blocks + static_cast<size_t>(r0 + row) * static_cast<size_t>(cand_stride);
  const int row_len = min(end_comp, lengths[row]);
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t s_row = static_cast<size_t>(row) * static_cast<size_t>(compact_stride);
  __shared__ float sums[8][keys_per_tile];

  for (int bi = static_cast<int>(blockIdx.y); bi < max_cand_blocks; bi += static_cast<int>(gridDim.y)) {
    const size_t s_off = s_row + static_cast<size_t>(bi) * 8u;
    if (bi >= cnt) {
      if (threadIdx.x < keys_per_tile) compact_scores[s_off + threadIdx.x] = -INFINITY;
      continue;
    }
    const int first = cblks[bi] * keys_per_tile;
    const int rem = row_len - first;
    if (rem <= 0) {
      if (threadIdx.x < keys_per_tile) compact_scores[s_off + threadIdx.x] = -INFINITY;
      continue;
    }
    float kv[keys_per_tile][4];
    float acc[keys_per_tile] = {};
    const auto* tile = keys.IndexTileBase(first);
#pragma unroll
    for (int i = 0; i < keys_per_tile; ++i) {
      const auto* key = i < rem ? keys.IndexTileRow(tile, first, i) : nullptr;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        kv[i][d] = i < rem ? keys.Load<true>(key, 128, d * 32 + lane) : 0.0f;
      }
    }
#pragma unroll
    for (int h = wave; h < 32; h += 8) {
      const float* src = q + (static_cast<size_t>(row) * 32u + static_cast<size_t>(h)) * 128u + lane;
      const float w = weights[static_cast<size_t>(row) * 32u + static_cast<size_t>(h)] * scale;
#pragma unroll
      for (int i = 0; i < keys_per_tile; ++i) {
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) dot = fmaf(src[d * 32], kv[i][d], dot);
        dot = Dsv41WaveSum(dot);
        if (dot > 0.0f) acc[i] = fmaf(dot, w, acc[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < keys_per_tile; ++i) {
      if (lane == 0) sums[wave][i] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x < keys_per_tile) {
      const int i = static_cast<int>(threadIdx.x);
      const float even = (sums[0][i] + sums[4][i]) + (sums[2][i] + sums[6][i]);
      const float odd = (sums[1][i] + sums[5][i]) + (sums[3][i] + sums[7][i]);
      compact_scores[s_off + i] = (i < rem) ? (even + odd) : -INFINITY;
    }
    __syncthreads();
  }
}

// Fit each 128-value vector to an exact signed-byte lattice. Unrepresentable
// rows and key tiles use the tiled FP32 dot product instead of rounding.
__global__ void __launch_bounds__(256) Dsv41PackIndexKernel(
    const float* q, Dsv41KvBank k, int cols, signed char* bytes, float* scales, int* bad,
    int tile_offset = 0, int* fallback_any = nullptr) {
  const int tile = static_cast<int>(blockIdx.x) + tile_offset, key_blocks = (cols + 7) / 8;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __shared__ int invalid[8];
  const bool query = tile >= key_blocks;
  const int start = query ? (tile - key_blocks) * 32 : tile * 8;
  int fail = 0;
  for (int n = wave; n < (query ? 32 : 8); n += 8) {
    const int row = start + n;
    if (!query && row >= cols) break;
    const int dst = query ? row + cols : row;
    const auto* key = query ? nullptr : k.Row<true>(row, 128);
    float value[4], amax = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = row * 128 + i * 32 + lane;
      value[i] = query ? q[j] : k.Load<true>(key, 128, i * 32 + lane);
      amax = fmaxf(amax, fabsf(value[i]));
    }
    amax = Dsv41WaveMax(amax);
    const int exp = amax == 0 ? 0 : int(__float_as_uint(amax) >> 23) - 127;
    const int shift = min(50, max(-50, exp)) - 6;
    const float scale = __uint_as_float((127 + shift) << 23);
    const float inv = __uint_as_float((127 - shift) << 23);
    // Bound products of two scales away from overflow and subnormal values.
    fail |= exp > 50 || exp < -50;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = value[i] * inv;
      const signed char code = static_cast<signed char>(fmaxf(-127.f, fminf(127.f, v)));
      fail |= code * scale != value[i];
      bytes[dst * 128 + i * 32 + lane] = code;
    }
    if (!lane) scales[dst] = scale;
  }
  const int v = __any(fail);
  if (!lane) invalid[wave] = v;
  __syncthreads();
  if (!threadIdx.x) {
    int result = 0;
    for (int i = 0; i < 8; ++i) result |= invalid[i];
    bad[tile] = result;
    if (result && fallback_any != nullptr) atomicOr(fallback_any, 1);
  }
}

// Each term is an integer times a shared power of two. Every partial sum
// fits in 21 bits (128 * 127 * 127), independent of the reduction order.
__global__ void __launch_bounds__(256) Dsv41ByteIndexKernel(
    const signed char* __restrict__ data, const float* __restrict__ weights, const float* __restrict__ scales,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int cols, float scale,
    float* __restrict__ scores, int score_stride = 0, int mask_stride = 0) {
  using I4 = int __attribute__((ext_vector_type(4)));
  using I8 = int __attribute__((ext_vector_type(8)));
  const int row = blockIdx.y, lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int first = blockIdx.x * 128 + (threadIdx.x >> 5) * 16;
  const int c = first + lane;
  if (first >= cols) return;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  const size_t s_offset = static_cast<size_t>(row) * s_stride + c;
  const size_t m_offset = static_cast<size_t>(row) * m_stride + c;
  if (first >= lengths[row]) {
    if (!parity && c < cols) scores[s_offset] = -INFINITY;
    return;
  }
  const int key = min(c, cols - 1);
  I8 dot[2] = {};
#pragma unroll
  for (int d = 0; d < 128; d += 16) {
    const auto b = *reinterpret_cast<const I4*>(data + key * 128 + d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const auto a = *reinterpret_cast<const I4*>(data + (cols + row * 32 + 16 * h + lane) * 128 + d);
      dot[h] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, dot[h], false);
    }
  }
  float partial[4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int head = row * 32 + h * 16 + 2 * j + parity;
      const float w = weights[head] * scale;
      const float val = float(dot[h][j]) * (scales[key] * scales[cols + head]);
      const float next = fmaf(val, w, partial[j & 3]);
      partial[j & 3] = val > 0.0f ? next : partial[j & 3];
    }
  }
  const float s = (partial[0] + partial[2]) + (partial[1] + partial[3]);
  const float total = s + __shfl_xor(s, 16);
  if (!parity && c < cols) scores[s_offset] = c < lengths[row] && (!mask || mask[m_offset]) ? total : -INFINITY;
}

// Row-fastest ByteIndex kernel (W2-20): blockIdx.x = row, blockIdx.y = 128-key tile (grid-strided).
// 0-ULP bitwise identical to Dsv41ByteIndexKernel while keeping packed keys hot in L2/MALL across rows.
// Grid: (rows, ClampGridDimY((cols + 127) / 128)), Block: 256.
__global__ void __launch_bounds__(256) Dsv41ByteIndexReuseKernel(
    const signed char* __restrict__ data, const float* __restrict__ weights, const float* __restrict__ scales,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int rows, int cols, float scale,
    float* __restrict__ scores, int score_stride = 0, int mask_stride = 0) {
  using I4 = int __attribute__((ext_vector_type(4)));
  using I8 = int __attribute__((ext_vector_type(8)));
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int wave = threadIdx.x >> 5;
  const int key_tiles = (cols + 127) / 128;
  const int len = lengths[row];
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  const size_t s_row_off = static_cast<size_t>(row) * s_stride;
  const size_t m_row_off = static_cast<size_t>(row) * m_stride;

  for (int kt = static_cast<int>(blockIdx.y); kt < key_tiles; kt += static_cast<int>(gridDim.y)) {
    const int first = kt * 128 + wave * 16;
    const int c = first + lane;
    if (first >= cols) continue;
    const size_t s_offset = s_row_off + static_cast<size_t>(c);
    const size_t m_offset = m_row_off + static_cast<size_t>(c);
    if (first >= len) {
      if (!parity && c < cols) scores[s_offset] = -INFINITY;
      continue;
    }
    const int key = min(c, cols - 1);
    I8 dot[2] = {};
#pragma unroll
    for (int d = 0; d < 128; d += 16) {
      const auto b = *reinterpret_cast<const I4*>(data + static_cast<size_t>(key) * 128u + d);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const auto a =
            *reinterpret_cast<const I4*>(data + (static_cast<size_t>(cols) + static_cast<size_t>(row) * 32u + 16u * h + lane) * 128u + d);
        dot[h] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, dot[h], false);
      }
    }
    float partial[4] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int head = row * 32 + h * 16 + 2 * j + parity;
        const float w = weights[head] * scale;
        const float val = float(dot[h][j]) * (scales[key] * scales[static_cast<size_t>(cols) + static_cast<size_t>(head)]);
        const float next = fmaf(val, w, partial[j & 3]);
        partial[j & 3] = val > 0.0f ? next : partial[j & 3];
      }
    }
    const float s = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    const float total = s + __shfl_xor(s, 16);
    if (!parity && c < cols) scores[s_offset] = c < len && (!mask || mask[m_offset]) ? total : -INFINITY;
  }
}

}  // namespace crucible::deepseekv41
