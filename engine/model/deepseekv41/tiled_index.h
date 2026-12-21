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

// Fit each 128-value vector to an exact signed-byte lattice. Unrepresentable
// rows and key tiles use the tiled FP32 dot product instead of rounding.
__global__ void __launch_bounds__(256) Dsv41PackIndexKernel(
    const float* q, Dsv41KvBank k, int cols, signed char* bytes, float* scales, int* bad) {
  const int tile = blockIdx.x, key_blocks = (cols + 7) / 8;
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

}  // namespace crucible::deepseekv41
