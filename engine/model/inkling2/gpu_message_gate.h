// Message projections preserve the serial wave and channel reduction orders.
#pragma once

#include "gpu_state.h"

namespace crucible::inkling2 {

__device__ __forceinline__ float PrepValue(DevicePrepMatrix m, size_t i) {
  if (m.type == PrepType::kF32) return static_cast<const float*>(m.data)[i];
  const uint16_t bits = static_cast<const uint16_t*>(m.data)[i];
  return m.type == PrepType::kBf16 ? __uint_as_float(unsigned(bits) << 16) : __half2float(__ushort_as_half(bits));
}

// The three projections run concurrently. Each row holds m, inv_h, inv_m and z.
__device__ __forceinline__ float* GateRow(const InklingAttnPrepParams& p, int b, int t) {
  return p.scratch + (size_t(b) * p.n_tokens + t) * (p.hidden + 2 + p.rank);
}

__device__ __forceinline__ void StageGate(const InklingAttnPrepParams& p, int b, int t,
                                         const float* h, const float* m, float* red) {
  const int d = p.hidden;
  float* row = GateRow(p, b, t);
  float* out = p.out[b] + size_t(t) * d;
  float sq_h = 0, sq_m = 0;
  for (int i = threadIdx.x; i < d; i += 256) {
    const float hv = h[i], mv = m[i];
    sq_h += hv * hv;
    sq_m += mv * mv;
    out[i] = hv;
    row[i] = mv;
  }
  const float inv_h = rsqrtf(crucible::BlockSum<256>(sq_h, red) / float(d) + p.eps);
  const float inv_m = rsqrtf(crucible::BlockSum<256>(sq_m, red) / float(d) + p.eps);
  if (!threadIdx.x) {
    row[d] = inv_h;
    row[d + 1] = inv_m;
  }
}

template <int Rows>
__global__ void __launch_bounds__(64) InklingMsgGateDownKernel(InklingAttnPrepParams p) {
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 2 + threadIdx.x / 32;
  if (r >= p.rank) return;
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  const auto down = p.ctrl[b].down;
  float acc[Rows] = {};
  for (int i = lane; i < d; i += 32) {
    const size_t j = size_t(r) * 2 * d + i;
    const float wh = PrepValue(down, j), wm = PrepValue(down, j + d);
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      const int t = first + a;
      if (t >= p.n_tokens) break;
      const float* row = GateRow(p, b, t);
      const float h = p.out[b][size_t(t) * d + i];
      acc[a] += (h * row[d]) * wh + (row[i] * row[d + 1]) * wm;
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (first + a >= p.n_tokens) break;
    const float z = crucible::WaveSum(acc[a]);
    if (!lane) GateRow(p, b, first + a)[d + 2 + r] = z;
  }
}

template <int Rows>
__global__ void __launch_bounds__(64) InklingMsgGateApplyKernel(InklingAttnPrepParams p) {
  const int i = blockIdx.x * 64 + threadIdx.x;
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  if (i >= d) return;
  const auto ctrl = p.ctrl[b];
  float fg[Rows] = {}, gm[Rows] = {};
  for (int r = 0; r < p.rank; ++r) {
    const size_t j = size_t(r) * d + i;
    const float wf = PrepValue(ctrl.forget, j), wg = PrepValue(ctrl.gain, j);
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (first + a >= p.n_tokens) break;
      const float z = GateRow(p, b, first + a)[d + 2 + r];
      fg[a] += wf * z;
      gm[a] += wg * z;
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    const int t = first + a;
    if (t >= p.n_tokens) break;
    float& h = p.out[b][size_t(t) * d + i];
    h = (1.0f - tanhf(fg[a])) * h + tanhf(gm[a]) * GateRow(p, b, t)[i];
  }
}

template <int Rows>
inline void LaunchMessageGate(const InklingAttnPrepParams& p, int branches, hipStream_t stream) {
  const int tiles = (p.n_tokens + Rows - 1) / Rows;
  InklingMsgGateDownKernel<Rows><<<dim3((p.rank + 1) / 2, branches, tiles), 64, 0, stream>>>(p);
  HIP_OK(hipGetLastError());
  InklingMsgGateApplyKernel<Rows><<<dim3((p.hidden + 63) / 64, branches, tiles), 64, 0, stream>>>(p);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
