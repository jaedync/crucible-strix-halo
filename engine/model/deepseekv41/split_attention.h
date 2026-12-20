// Split the selected keys without changing the online softmax order. In particular,
// merging independently normalized blocks would change BF16 probability rounding.
#pragma once
#include "gpu_kernels.h"

namespace crucible::deepseekv41 {

using Dsv41B16 = short __attribute__((ext_vector_type(16)));
using Dsv41Acc8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Dsv41B16 Dsv41ReadBf16(const float* x) {
  Dsv41B16 vec;
#pragma unroll
  for (int i = 0; i < 16; ++i) vec[i] = static_cast<short>(Dsv41F32ToBf16Bits(x[i]));
  return vec;
}

// One workgroup computes a 16-head by 32-key block. As in the flash kernel,
// four wave pairs reduce 128 dimensions each. The head blocks share the V transpose.
__global__ void __launch_bounds__(256) Dsv41SplitScoreKernel(
    const float* __restrict__ q, const float* __restrict__ win, int win_len, Dsv41KvBank comp,
    const int* __restrict__ indices, int heads, int count, float scale, float* __restrict__ scores,
    uint16_t* __restrict__ values, const int* live_count) {
  // Graph replay can shorten the packed index stride. Keep the launch stride for
  // scores and transposed values, but mask all keys beyond the current list.
  if (live_count) count = *live_count;
  const int row = blockIdx.z, group = blockIdx.y, tile = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int part = warp >> 1, col = (warp & 1) * 16 + (lane & 15);
  const int j = tile * 32 + col;
  const int key = j < count ? indices[row * count + j] : -1;
  // Each half-wave selects 16 independent keys, including window and padding lanes.
  const auto* comp_row = key >= win_len ? comp.Row<false>(key - win_len, 512) : nullptr;
  const int qt = (row * heads + group * 16 + (lane & 15)) * 512 + part * 128;
  Dsv41Acc8 acc = {};
  __shared__ float partial[4][16][32];
#pragma unroll
  for (int k = 0; k < 128; k += 16) {
    const auto a = Dsv41ReadBf16(q + qt + k);
    const int d = part * 128 + k;
    Dsv41B16 b = {};
    if (key >= 0 && key < win_len) b = Dsv41ReadBf16(win + key * 512 + d);
    if (key >= win_len) {
      const uint4 lo = comp.Load8From(comp_row, d);
      const uint4 hi = comp.Load8From(comp_row, d + 8);
      __builtin_memcpy(&b, &lo, sizeof(lo));
      __builtin_memcpy(reinterpret_cast<char*>(&b) + sizeof(lo), &hi, sizeof(hi));
    }
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    // Every head group sees the same key. Assign disjoint columns to groups.
    const int v = ((row * gridDim.x + tile) * 2 + (warp & 1)) * 512 + d;
    if (lane < 16) {
      for (int i = group; i < 16; i += gridDim.y) values[(v + i) * 16 + lane] = b[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) partial[part][2 * i + (lane >> 4)][col] = acc[i];
  __syncthreads();
  const int h = tid >> 5;
  const int pos = tile * 32 + lane;
  const bool valid = pos < count && indices[row * count + pos] >= 0;
#pragma unroll
  for (int i = h; i < 16; i += 8) {
    const float s = partial[0][i][lane] + partial[1][i][lane] + partial[2][i][lane] + partial[3][i][lane];
    scores[((row * heads + group * 16 + i) * gridDim.x + tile) * 32 + lane] = valid ? s * scale : -INFINITY;
  }
}

// Multi-slot batched split-score kernel feeding unchanged Dsv41SplitSoftmaxKernel and Dsv41SplitValueKernel.
__global__ void __launch_bounds__(256) Dsv41BatchedSplitScoreKernel(
    const float* __restrict__ q, const float* __restrict__ win_base, Dsv41BatchedAttnArgs args, bool native,
    const int* __restrict__ indices, int heads, int idx_stride, float scale, float* __restrict__ scores,
    uint16_t* __restrict__ values) {
  const int row = blockIdx.z, group = blockIdx.y, tile = blockIdx.x;
  const int b = static_cast<int>(args.row_slot[row]);
  const float* win = win_base + static_cast<size_t>(args.win_bank_off[b]) * 512u;
  const int win_len = args.win_bank_len[b];
  const Dsv41KvBank comp(args.comp_data[b], native, args.comp_pg[b]);
  const int row_count = args.win_k[b] + args.comp_k[b];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int part = warp >> 1, col = (warp & 1) * 16 + (lane & 15);
  const int j = tile * 32 + col;
  const int key = j < row_count ? indices[row * idx_stride + j] : -1;
  // Each half-wave selects 16 independent keys, including window and padding lanes.
  const auto* comp_row = key >= win_len ? comp.Row<false>(key - win_len, 512) : nullptr;
  const int qt = (row * heads + group * 16 + (lane & 15)) * 512 + part * 128;
  Dsv41Acc8 acc = {};
  __shared__ float partial[4][16][32];
#pragma unroll
  for (int k = 0; k < 128; k += 16) {
    const auto a = Dsv41ReadBf16(q + qt + k);
    const int d = part * 128 + k;
    Dsv41B16 bv = {};
    if (key >= 0 && key < win_len) bv = Dsv41ReadBf16(win + key * 512 + d);
    if (key >= win_len) {
      const uint4 lo = comp.Load8From(comp_row, d);
      const uint4 hi = comp.Load8From(comp_row, d + 8);
      __builtin_memcpy(&bv, &lo, sizeof(lo));
      __builtin_memcpy(reinterpret_cast<char*>(&bv) + sizeof(lo), &hi, sizeof(hi));
    }
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bv, acc);
    const int v = ((row * gridDim.x + tile) * 2 + (warp & 1)) * 512 + d;
    if (lane < 16) {
      for (int i = group; i < 16; i += gridDim.y) values[(v + i) * 16 + lane] = bv[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) partial[part][2 * i + (lane >> 4)][col] = acc[i];
  __syncthreads();
  const int h = tid >> 5;
  const int pos = tile * 32 + lane;
  const bool valid = pos < row_count && indices[row * idx_stride + pos] >= 0;
#pragma unroll
  for (int i = h; i < 16; i += 8) {
    const float s = partial[0][i][lane] + partial[1][i][lane] + partial[2][i][lane] + partial[3][i][lane];
    scores[((row * heads + group * 16 + i) * gridDim.x + tile) * 32 + lane] = valid ? s * scale : -INFINITY;
  }
}

// Per-head state stays in registers. The sink contributes once, before the first tile.
__global__ void __launch_bounds__(128) Dsv41SplitSoftmaxKernel(
    const float* __restrict__ scores, const float* __restrict__ sink, int heads, int tiles,
    uint16_t* __restrict__ prob, float* __restrict__ factors) {
  constexpr float log2e = 1.4426950408889634f;
  const int h = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int lane = threadIdx.x & 15;
  float m = sink[h % heads], sum = 1.0f;
  for (int t = 0; t < tiles; ++t) {
    const int i = (h * tiles + t) * 32 + lane;
    const float a = scores[i], b = scores[i + 16];
    float mx = fmaxf(a, b);
#pragma unroll
    for (int s = 8; s; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 16));
    const float next = fmaxf(m, mx);
    const float alpha = exp2f((m - next) * log2e);
    const float p = a == -INFINITY ? 0.0f : exp2f((a - next) * log2e);
    const float q = b == -INFINITY ? 0.0f : exp2f((b - next) * log2e);
    prob[i] = Dsv41F32ToBf16Bits(p);
    prob[i + 16] = Dsv41F32ToBf16Bits(q);
    float add = p + q;
#pragma unroll
    for (int s = 8; s; s >>= 1) add += __shfl_xor(add, s, 16);
    if (!lane) factors[h * (tiles + 1) + t] = alpha;
    sum = fmaf(sum, alpha, add);
    m = next;
  }
  if (!lane) factors[h * (tiles + 1) + tiles] = 1.0f / sum;
}

// One wave owns a 16-head by 16-value tile. No block barriers or shared memory.
__global__ void __launch_bounds__(32) Dsv41SplitValueKernel(
    const uint16_t* __restrict__ prob, const uint16_t* __restrict__ values, const float* __restrict__ factors,
    int heads, int tiles, float* __restrict__ dst) {
  const int row = blockIdx.z, h0 = row * heads + blockIdx.y * 16;
  const int lane = threadIdx.x & 15, parity = threadIdx.x >> 4;
  const int col = blockIdx.x * 16 + lane;
  Dsv41Acc8 acc = {};
  for (int t = 0; t < tiles; ++t) {
    const float alpha = factors[(h0 + lane) * (tiles + 1) + t];
#pragma unroll
    for (int z = 0; z < 8; ++z) acc[z] *= __shfl(alpha, 2 * z + parity);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = ((h0 + lane) * tiles + t) * 32 + k * 16;
      const int v = (((row * tiles + t) * 2 + k) * 512 + col) * 16;
      const auto a = *reinterpret_cast<const Dsv41B16*>(prob + p);
      const auto b = *reinterpret_cast<const Dsv41B16*>(values + v);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    }
  }
  const float inv = factors[(h0 + lane) * (tiles + 1) + tiles];
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int h = 2 * z + parity;
    dst[(h0 + h) * 512 + col] = Dsv41RoundBf16(acc[z] * __shfl(inv, h));
  }
}

}  // namespace crucible::deepseekv41
