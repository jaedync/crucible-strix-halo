// Hyper-connection kernels for decode rows.
#pragma once

#include "gpu_kernels.h"

namespace crucible::deepseekv41 {

inline constexpr int kDsv41HcStreams = 4;
inline constexpr int kDsv41HcWidth = 5120;

inline bool Dsv41HcPreMixAheadFits(int hc, int dim) { return hc == kDsv41HcStreams && dim == kDsv41HcWidth; }

// Dsv41HcPreMixRmsNormKernel for four streams of 5120 values. The loads of ten steps are always on their way, and the
// mixed values stay in registers for the norm. The generic loop waits for memory in each of its 40 steps. The sums have
// the same order, so the bits are equal. Grid: rows, Block: 256.
__global__ void __launch_bounds__(256)
Dsv41HcPreMixNormAheadKernel(const float* __restrict__ streams, const float* __restrict__ pre_mix,
                             const float* __restrict__ norm_w, int rows, float eps, int round_bf16,
                             float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kSteps = kDsv41HcWidth / 256, kAhead = kSteps / 2;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float s_red[8];
  const int tid = static_cast<int>(threadIdx.x);
  const float* sr = streams + static_cast<size_t>(row) * (kDsv41HcStreams * kDsv41HcWidth) + tid;
  const float* pm = pre_mix + static_cast<size_t>(row) * kDsv41HcStreams;
  float* dst = out + static_cast<size_t>(row) * kDsv41HcWidth + tid;
  float part[kAhead][kDsv41HcStreams], weight[kSteps], value[kSteps];
  auto load = [&](int d) {
#pragma unroll
    for (int s = 0; s < kDsv41HcStreams; ++s) part[d % kAhead][s] = sr[s * kDsv41HcWidth + d * 256];
  };
#pragma unroll
  for (int d = 0; d < kAhead; ++d) load(d);
#pragma unroll
  for (int d = 0; d < kSteps; ++d) weight[d] = norm_w[d * 256 + tid];
  const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
  float sq = 0.0f;
#pragma unroll
  for (int d = 0; d < kSteps; ++d) {
    const float* v = part[d % kAhead];
    const float acc = fmaf(p3, v[3], fmaf(p2, v[2], fmaf(p1, v[1], p0 * v[0])));
    value[d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
    sq = fmaf(value[d], value[d], sq);
    __builtin_amdgcn_sched_barrier(0);
    if (d + kAhead < kSteps) load(d + kAhead);
    __builtin_amdgcn_sched_barrier(0);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(kDsv41HcWidth) + eps);
#pragma unroll
  for (int d = 0; d < kSteps; ++d) {
    const float v = value[d] * rstd * weight[d];
    dst[d * 256] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
#endif
}

}  // namespace crucible::deepseekv41
