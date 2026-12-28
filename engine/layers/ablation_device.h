// Device half of the opt-in abliteration (ablation.h has the host half and
// the CPU reference AblateWriteRef, which this kernel matches bit for bit).
#pragma once

#include <cstdint>
#include "../model/flashnext/geometry.h"
#include "ablation.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_LAYERS_TU)
#include "../gfx1151/common.h"
#endif

namespace crucible {

#if defined(MODULAR_BUILD) && !defined(MODULAR_LAYERS_TU)
void LaunchAblateWrite(int R, const float* y, const float* ab, const float* post, float* H, int ldh,
                       uint32_t stock = 0);
void LaunchAblateWriteRank2(int R, const float* y, const float* ab, const float* post, float* H, int ldh,
                            uint32_t stock = 0);
void LaunchAblateWriteFp16(int R, const float* y, const float* ab, const float* post, uint16_t* H, int ldh);
#else
// One block per row: c = dot(y, a) in a fixed order, then the
// hyper-connection write-back H[s] += post[s] * (y - c * b). The order depends
// only on the row, never on R, so ablated runs keep row-count exactness.
// ab: a, then b, each [kHidden]. y: [R][kHidden]. H rows have stride ldh.
__global__ void __launch_bounds__(kAblateThreads) AblateWriteKernel(const float* __restrict__ y,
                                                                    const float* __restrict__ ab,
                                                                    const float* __restrict__ post,
                                                                    float* __restrict__ H, int ldh,
                                                                    uint32_t stock = 0) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* yr = y + (size_t)r * kHidden;
  // CRUCIBLE_ABLATE_MODE=request: bit r marks a stock row of a mixed step (AblateWriteStockRef). Rows >= 32 are never
  // stock here: a pass of more than 32 rows is one stream's prefill, all stock (no ablated launch) or all ablated.
  if (r < 32 && (stock >> r & 1u)) {
    float g[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
    float* hr = H + (size_t)r * ldh;
#pragma unroll
    for (int k = 0; k < kAblatePer; ++k) {
      const int d = t + kAblateThreads * k;
#pragma unroll
      for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], yr[d], hr[s * kHidden + d]);
    }
    return;
  }
  const float* a = ab;
  const float* b = ab + kHidden;
  __shared__ float part[kAblateThreads];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) acc = __fmaf_rn(yr[t + kAblateThreads * k], a[t + kAblateThreads * k], acc);
  part[t] = acc;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c = part[0];
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
  float* hr = H + (size_t)r * ldh;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
    const float v = __fmaf_rn(-c, b[d], yr[d]);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], v, hr[s * kHidden + d]);
  }
}

// AblateWriteKernel on the fp16 residual stream of a bulk prefill (UseFp16PrefillH): the same dot in the same order,
// then the write-back of the stock fp16 kernels (Fp16ResidualAdd4: fma in fp32, clamped store that rounds to nearest
// even). Process-wide ablation only, so every row is ablated. H rows have stride ldh in uint16_t.
__global__ void __launch_bounds__(kAblateThreads) AblateWriteFp16Kernel(const float* __restrict__ y,
                                                                        const float* __restrict__ ab,
                                                                        const float* __restrict__ post,
                                                                        uint16_t* __restrict__ H, int ldh) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* yr = y + (size_t)r * kHidden;
  const float* a = ab;
  const float* b = ab + kHidden;
  __shared__ float part[kAblateThreads];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) acc = __fmaf_rn(yr[t + kAblateThreads * k], a[t + kAblateThreads * k], acc);
  part[t] = acc;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c = part[0];
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
  // Groups of 4 elements: thread t owns groups t, t + 256, ... of the row's kHidden / 4.
  static_assert(kHidden % 4 == 0);
  for (int q = t; q < kHidden / 4; q += kAblateThreads) {
    const int d = 4 * q;
    const float4 y4 = *reinterpret_cast<const float4*>(yr + d), b4 = *reinterpret_cast<const float4*>(b + d);
    const float v[4] = {__fmaf_rn(-c, b4.x, y4.x), __fmaf_rn(-c, b4.y, y4.y), __fmaf_rn(-c, b4.z, y4.z),
                        __fmaf_rn(-c, b4.w, y4.w)};
    uint16_t* hr = H + (size_t)r * ldh + d;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) Fp16ResidualAdd4(hr + s * kHidden, v, g[s]);
  }
}

// Rank-2 counterpart of AblateWriteKernel: ab layout is [a0, b0, a1, b1], each [kHidden].
// Matches crucible::AblateWriteRankRef(..., rank=2, ...) bit for bit.
__global__ void __launch_bounds__(kAblateThreads) AblateWriteRank2Kernel(const float* __restrict__ y,
                                                                         const float* __restrict__ ab,
                                                                         const float* __restrict__ post,
                                                                         float* __restrict__ H, int ldh,
                                                                         uint32_t stock = 0) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* yr = y + (size_t)r * kHidden;
  if (r < 32 && (stock >> r & 1u)) {
    float g[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
    float* hr = H + (size_t)r * ldh;
#pragma unroll
    for (int k = 0; k < kAblatePer; ++k) {
      const int d = t + kAblateThreads * k;
#pragma unroll
      for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], yr[d], hr[s * kHidden + d]);
    }
    return;
  }
  const float* a0 = ab;
  const float* b0 = ab + kHidden;
  const float* a1 = ab + 2 * kHidden;
  const float* b1 = ab + 3 * kHidden;
  __shared__ float part[kAblateThreads];
  float acc0 = 0.f;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) acc0 = __fmaf_rn(yr[t + kAblateThreads * k], a0[t + kAblateThreads * k], acc0);
  part[t] = acc0;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c0 = part[0];
  __syncthreads();
  float acc1 = 0.f;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) acc1 = __fmaf_rn(yr[t + kAblateThreads * k], a1[t + kAblateThreads * k], acc1);
  part[t] = acc1;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c1 = part[0];
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
  float* hr = H + (size_t)r * ldh;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
    const float v0 = __fmaf_rn(-c0, b0[d], yr[d]);
    const float v = __fmaf_rn(-c1, b1[d], v0);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], v, hr[s * kHidden + d]);
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchAblateWrite(int R, const float* y, const float* ab, const float* post, float* H, int ldh,
                       uint32_t stock) {
  AblateWriteKernel<<<R, kAblateThreads>>>(y, ab, post, H, ldh, stock);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchAblateWriteRank2(int R, const float* y, const float* ab, const float* post, float* H, int ldh,
                            uint32_t stock) {
  AblateWriteRank2Kernel<<<R, kAblateThreads>>>(y, ab, post, H, ldh, stock);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchAblateWriteFp16(int R, const float* y, const float* ab, const float* post, uint16_t* H, int ldh) {
  AblateWriteFp16Kernel<<<R, kAblateThreads>>>(y, ab, post, H, ldh);
}
#endif

}  // namespace crucible
