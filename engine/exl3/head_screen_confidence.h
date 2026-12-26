// Optional Qwen4 confidence statistics. Reuse the dead input tile for the
// per-wave moments, and the dormant full-logit buffer for the block results.
#pragma once
#include "head_screen_policy.h"
#include "../runtime/deepconf_device.h"

namespace crucible {
struct HeadScreenStats {
  const float* blk_mse;
  float* x_norm_sq;
  deepconf::Moments<float>* coarse;
};

// Each half wave owns 16 different output tokens for one input row.
// GEMV duplicates these tokens in the other half. WMMA uses a different row.
__device__ inline void HeadScreenHalfStats(float value, int r, deepconf::Moments<float>* waves) {
  float m = value;
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) m = fmaxf(m, __shfl_xor(m, d));
  float z = 0, w = 0;
  deepconf::Accumulate(value, m, z, w);
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) {
    z += __shfl_xor(z, d);
    w += __shfl_xor(w, d);
  }
  if (!(threadIdx.x & 15)) waves[(threadIdx.x >> 5) * kHeadScreenMaxRows + r] = {m, z, w};
}

__device__ inline void HeadScreenBlockStats(const deepconf::Moments<float>* waves, int n, int blocks,
                                            float* maxima, HeadScreenStats stats) {
  __syncthreads();
  const int r = threadIdx.x;
  if (r >= n) return;
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, waves[i * kHeadScreenMaxRows + r].m);
  const int g = blockIdx.x, dst = r * blocks + g;
  maxima[dst] = m;
  float z = 0, w = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto a = waves[i * kHeadScreenMaxRows + r].At(m);
    z += a.z;
    w += a.w;
  }
  const float var = stats.blk_mse[g] * stats.x_norm_sq[r] / (128 * kHeadScreenDimQwen4);
  stats.coarse[dst] = deepconf::Moments<float>{m, z, w}.Stein(var);
}
}  // namespace crucible
