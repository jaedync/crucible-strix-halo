#pragma once

// The entry point is tests/nemochonk/kernel_gdp.hip --bench.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace gdp_bench {

inline void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

constexpr int kWords = (64 << 20) / sizeof(uint4);

static __global__ void evict(uint4* buffer) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kWords; i += blockDim.x * gridDim.x) {
    uint4 x = buffer[i];
    buffer[i] = make_uint4(x.y + 3, x.z + 5, x.w + 7, x.x + 11);
  }
}

struct Abba {
  hipStream_t stream;
  hipEvent_t start{}, stop{};
  uint4* buffer{};

  explicit Abba(hipStream_t s) : stream(s) {
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    check(hipMalloc(&buffer, kWords * sizeof(uint4)));
    check(hipMemsetAsync(buffer, 0x73, kWords * sizeof(uint4), stream));
  }
  Abba(const Abba&) = delete;
  Abba& operator=(const Abba&) = delete;
  ~Abba() {
    (void)hipFree(buffer);
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
  }

  template <class Reset, class Launch>
  void run(const char* label, int rows, Reset reset, Launch launch) {
    // Four ABBA quartets give eight pairs. Every sample starts with a full
    // 64 MiB read/write pass. Neither reset nor eviction is inside the events.
    std::array<float, 8> a{}, b{}, ratio{};
    for (int p = 0; p < 8; ++p) {
      for (int turn = 0; turn < 2; ++turn) {
        bool use_b = (turn ^ (p & 1)) != 0;
        reset();
        evict<<<320, 256, 0, stream>>>(buffer);
        check(hipGetLastError());
        check(hipEventRecord(start, stream));
        launch(use_b);
        check(hipEventRecord(stop, stream));
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        if (!(ms > 0.f)) throw std::runtime_error("invalid HIP event interval");
        (use_b ? b : a)[p] = ms * 1000;
      }
      ratio[p] = a[p] / b[p];
    }
    std::printf("%s rows=%d warmup=both cold_pairs_us(A256,B512)=", label, rows);
    for (int i = 0; i < 8; ++i) std::printf(" %.3f/%.3f", a[i], b[i]);
    auto median = [](std::array<float, 8> times) {
      std::sort(times.begin(), times.end());
      return (times[3] + times[4]) * .5f;
    };
    std::printf(" median_A_us=%.3f median_B_us=%.3f paired_A_over_B=%.4f\n", median(a), median(b), median(ratio));
  }
};

}  // namespace gdp_bench
