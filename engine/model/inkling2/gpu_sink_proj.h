// Token- and head-grouped sink projection kernel for inkling2_loop (0-ULP exact with BlockSum<256>).
#pragma once

#include "../../gfx1151/common.h"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace crucible::inkling2 {

// Grid: (ceil(q_heads / H), ceil(n_tokens / T)), Block: 256.
// Keeps the exact ascending i = tid; i < hidden; i += 256 order, WaveSum, and 8-wave sum of BlockSum<256>.
template <int T = 4, int H = 6>
__global__ void __launch_bounds__(256) InklingSinkProjKernel(
    const float* __restrict__ q_in, const float* __restrict__ sink_proj,
    int n_tokens, int q_heads, int hidden, float* __restrict__ sinks) {
  const int h0 = int(blockIdx.x) * H;
  const int t0 = int(blockIdx.y) * T;
  const int tid = int(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;

  float acc[T][H]{};
  for (int i = tid; i < hidden; i += 256) {
    float qv[T];
#pragma unroll
    for (int dt = 0; dt < T; ++dt) {
      qv[dt] = (t0 + dt < n_tokens) ? q_in[size_t(t0 + dt) * size_t(hidden) + size_t(i)] : 0.0f;
    }
    float sv[H];
#pragma unroll
    for (int dh = 0; dh < H; ++dh) {
      sv[dh] = (h0 + dh < q_heads) ? sink_proj[size_t(h0 + dh) * size_t(hidden) + size_t(i)] : 0.0f;
    }
#pragma unroll
    for (int dt = 0; dt < T; ++dt) {
#pragma unroll
      for (int dh = 0; dh < H; ++dh) {
        acc[dt][dh] += qv[dt] * sv[dh];
      }
    }
  }

  __shared__ float s_red[T * H][8];
#pragma unroll
  for (int dt = 0; dt < T; ++dt) {
#pragma unroll
    for (int dh = 0; dh < H; ++dh) {
      const float wv = crucible::WaveSum(acc[dt][dh]);
      if (lane == 0) s_red[dt * H + dh][wave] = wv;
    }
  }
  __syncthreads();

  if (tid < T * H) {
    const int dt = tid / H;
    const int dh = tid - dt * H;
    if (t0 + dt < n_tokens && h0 + dh < q_heads) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total += s_red[tid][w];
      sinks[size_t(t0 + dt) * size_t(q_heads) + size_t(h0 + dh)] = total;
    }
  }
}

inline void LaunchInklingSinkProj(const float* q_in, const float* sink_proj,
                                  int n_tokens, int q_heads, int hidden,
                                  float* sinks, hipStream_t stream) {
  constexpr int kT = 4, kH = 6;
  const dim3 grid((q_heads + kH - 1) / kH, (n_tokens + kT - 1) / kT);
  InklingSinkProjKernel<kT, kH><<<grid, 256, 0, stream>>>(q_in, sink_proj, n_tokens, q_heads, hidden, sinks);
}

}  // namespace crucible::inkling2
