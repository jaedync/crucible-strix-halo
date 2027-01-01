// Deterministic selection of the best Q2 head-screen blocks. One workgroup of 256 threads serves one row.
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace crucible::glm5next {

// The larger key is the better block: the larger maximum, then the smaller block ID. Both zeros are equal.
// Nonfinite values rank with -infinity. The key of a block is never 0.
using Glm5BlockKey = unsigned long long;

__device__ __forceinline__ Glm5BlockKey MakeGlm5BlockKey(float value, int block) {
  const uint32_t bits = __float_as_uint(!isfinite(value) ? -INFINITY : (value == 0.f ? 0.f : value));
  const uint32_t rank = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<Glm5BlockKey>(rank) << 32) | ~static_cast<uint32_t>(block);
}

__device__ __forceinline__ Glm5BlockKey MaxGlm5BlockKey(Glm5BlockKey a, Glm5BlockKey b) { return a > b ? a : b; }

// Writes the top_b best of n blocks in order. The IDs after the last block are -1. The keys stay in registers, so
// each round costs one maximum over the workgroup.
template <int MaxBlocks>
__device__ __forceinline__ void SelectGlm5TopBlocks(const float* __restrict__ maxima, int n, int top_b,
                                                    int* __restrict__ chosen) {
  constexpr int kPerThread = (MaxBlocks + 255) / 256;
  __shared__ Glm5BlockKey wave_best[8], winner;
  const int t = static_cast<int>(threadIdx.x);
  Glm5BlockKey keys[kPerThread] = {};
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = t + j * 256;
    if (i < n) keys[j] = MakeGlm5BlockKey(maxima[i], i);
  }
  for (int slot = 0; slot < top_b; ++slot) {
    Glm5BlockKey best = 0;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) best = MaxGlm5BlockKey(best, keys[j]);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) best = MaxGlm5BlockKey(best, __shfl_xor(best, d));
    if ((t & 31) == 0) wave_best[t >> 5] = best;
    __syncthreads();
    if (t < 32) {
      best = t < 8 ? wave_best[t] : 0;
#pragma unroll
      for (int d = 4; d > 0; d /= 2) best = MaxGlm5BlockKey(best, __shfl_xor(best, d));
      if (t == 0) {
        winner = best;
        chosen[slot] = best ? static_cast<int>(~static_cast<uint32_t>(best)) : -1;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      if (keys[j] == winner) keys[j] = 0;
    }
  }
}

}  // namespace crucible::glm5next
