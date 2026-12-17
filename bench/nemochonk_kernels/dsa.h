// Cold ABBA harness for tests/nemochonk/kernel_dsa.hip --bench.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace dsa_bench {

inline void require(hipError_t status) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "DSA benchmark: %s\n", hipGetErrorString(status));
    std::exit(1);
  }
}

inline constexpr size_t flush_bytes = 64u << 20;

template <class = void>
__global__ void __launch_bounds__(256) flush(uint4* data) {
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  const uint4 x = data[i];
  data[i] = make_uint4(x.x + 1, x.y + 3, x.z + 5, x.w + 7);
}

template <size_t N>
inline double median(std::array<double, N> values) {
  static_assert(N > 0 && N % 2 == 0);
  std::sort(values.begin(), values.end());
  return 0.5 * (values[N / 2 - 1] + values[N / 2]);
}

class ColdAbba {
 public:
  explicit ColdAbba(hipStream_t stream) : stream_(stream) {
    require(hipMalloc(&buffer_, flush_bytes));
    require(hipMemsetAsync(buffer_, 0, flush_bytes, stream_));
    require(hipEventCreate(&start_));
    require(hipEventCreate(&finish_));
  }
  ~ColdAbba() {
    require(hipEventDestroy(start_));
    require(hipEventDestroy(finish_));
    require(hipFree(buffer_));
  }
  ColdAbba(const ColdAbba&) = delete;
  ColdAbba& operator=(const ColdAbba&) = delete;

  // A and B are the same operation with different launch configurations.
  // Count only unique cache bytes as useful traffic, not Q, outputs or split buffers.
  template <class Launch>
  void run(const char* name, size_t payload_bytes, Launch launch) {
    require(launch(false));
    require(launch(true));
    require(hipStreamSynchronize(stream_));
    std::array<double, 16> a{}, b{};
    std::array<double, 8> delta{};
    for (int round = 0; round < 8; ++round) {
      const int i = 2 * round;
      a[i] = sample(launch, false);
      b[i] = sample(launch, true);
      b[i + 1] = sample(launch, true);
      a[i + 1] = sample(launch, false);
      delta[round] = (a[i] + a[i + 1] - b[i] - b[i + 1]) * 0.5;
      std::printf("%s round=%d ABBA_us=%.3f,%.3f,%.3f,%.3f\n", name, round, a[i], b[i], b[i + 1], a[i + 1]);
    }
    const double ma = median(a), mb = median(b);
    std::printf("%s cold_64MiB pairs=8 A_us=%.3f B_us=%.3f paired_A_minus_B_us=%.3f", name, ma, mb, median(delta));
    if (payload_bytes) {
      std::printf(" A_useful_GBs=%.3f B_useful_GBs=%.3f", payload_bytes / (ma * 1000), payload_bytes / (mb * 1000));
    }
    std::putchar('\n');
  }

 private:
  template <class Launch>
  double sample(Launch launch, bool candidate) {
    flush<><<<flush_bytes / sizeof(uint4) / 256, 256, 0, stream_>>>(buffer_);
    require(hipGetLastError());
    require(hipEventRecord(start_, stream_));  // Flush completes before the first timestamp.
    require(launch(candidate));
    require(hipEventRecord(finish_, stream_));
    require(hipEventSynchronize(finish_));
    float ms = 0;
    require(hipEventElapsedTime(&ms, start_, finish_));
    if (!(ms > 0 && std::isfinite(ms))) {
      std::fputs("DSA benchmark: invalid event duration\n", stderr);
      std::exit(1);
    }
    return double(ms) * 1000;
  }

  hipStream_t stream_;
  uint4* buffer_ = nullptr;
  hipEvent_t start_{}, finish_{};
};

}  // namespace dsa_bench
