// Only native scores enter these packets. The producer retains every row for fallback.
#pragma once

#include "../gfx1151/common.h"
#include "head_support.h"
#include <stdexcept>
#include <vector>

namespace crucible::sampling {

namespace support_detail {
constexpr int kThreads = 256;

template<bool Peak>
__device__ inline double Reduce(double x) {
  __shared__ double waves[kThreads / 32];
  const int lane = threadIdx.x & 31;
  for (int d = 16; d; d /= 2) {
    const double other = __shfl_xor(x, d);
    x = Peak ? fmax(x, other) : x + other;
  }
  if (!lane) waves[threadIdx.x / 32] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    x = waves[0];
    for (int i = 1; i < kThreads / 32; ++i) x = Peak ? fmax(x, waves[i]) : x + waves[i];
  }
  return x;
}

__global__ void __launch_bounds__(kThreads) Peaks(const float* logits, int width, HeadSupport* out) {
  const auto* row = logits + size_t(blockIdx.y) * width;
  auto& p = out[blockIdx.y];
  float best = -INFINITY;
  for (unsigned id = blockIdx.x * kThreads + threadIdx.x; id < unsigned(width); id += kSupportBlocks * kThreads) {
    const float x = row[id];
    // Reject subnormal inputs as well: device FTZ must not change a retained weight.
    const unsigned bits = __float_as_uint(x) & 0x7fffffff;
    if (!(x < INFINITY) || (bits && bits < 0x00800000)) atomicExch(&p.invalid, 1u);
    best = fmaxf(best, x);
  }
  const double peak = Reduce<true>(best);
  if (!threadIdx.x) p.tail[blockIdx.x] = peak;
}

__global__ void __launch_bounds__(kThreads) FinishPeaks(HeadSupport* out, double temperature) {
  auto& p = out[blockIdx.x];
  const double peak = Reduce<true>(threadIdx.x < kSupportBlocks ? p.tail[threadIdx.x] : -INFINITY);
  if (!threadIdx.x) {
    p.peak = float(peak);
    p.temperature = temperature;
    if (!isfinite(peak)) p.invalid = 1;
  }
}

__global__ void __launch_bounds__(kThreads) Gather(const float* logits, int width, HeadSupport* out) {
  const float* row = logits + size_t(blockIdx.y) * width;
  auto& p = out[blockIdx.y];
  if (p.invalid) return;
  const double peak = p.peak;
  const double inverse = 1 / p.temperature;
  double mass = 0;
  for (unsigned id = blockIdx.x * kThreads + threadIdx.x; id < unsigned(width); id += kSupportBlocks * kThreads) {
    const float x = row[id];
    const double gap = (peak - x) * inverse;
    if (gap < kSupportGap) {
      const unsigned i = atomicAdd(&p.count, 1u);
      if (i < kSupportCapacity) p.items[i] = {int(id), x};
    } else if (gap < kSupportEnd) {
      mass += SupportTailWeight(gap);
    }
  }
  const double total = Reduce<false>(mass);
  if (!threadIdx.x) p.tail[blockIdx.x] = total;
}
}  // namespace support_detail

inline std::vector<HeadSupport> CollectHeadSupport(const float* logits, int rows, int width, double temperature,
                                                   HeadSupport* device, hipStream_t stream) {
  if (!logits || !device || rows < 1 || rows > kPackedRows || width < 1 || width > 262144 ||
      !(temperature >= 0x1p-20 && temperature <= 0x1p20))
    throw std::invalid_argument("invalid head support request");
  std::vector<HeadSupport> host(rows);
  const size_t bytes = sizeof(HeadSupport) * rows;
  HIP_OK(hipMemsetAsync(device, 0, bytes, stream));
  const dim3 grid(kSupportBlocks, rows);
  support_detail::Peaks<<<grid, support_detail::kThreads, 0, stream>>>(logits, width, device);
  support_detail::FinishPeaks<<<rows, support_detail::kThreads, 0, stream>>>(device, temperature);
  support_detail::Gather<<<grid, support_detail::kThreads, 0, stream>>>(logits, width, device);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpyWithStream(host.data(), device, bytes, hipMemcpyDeviceToHost, stream));
  return host;
}

}  // namespace crucible::sampling
