// Verify packets on a non-default stream, including tail boundaries and a forced full-row fallback.
#include "../engine/exl3/head_support_gpu.h"
#include "../engine/runtime/head_support.h"
#include <cassert>
#include <cstdio>
#include <random>

using namespace crucible::sampling;

static void Check(int width, hipStream_t stream) {
  constexpr int rows = 8;
  float* logits = nullptr;
  HeadSupport* packets = nullptr;
  std::vector<float> src(size_t(rows) * width);
  HIP_OK(hipMalloc(&logits, src.size() * sizeof(float)));
  HIP_OK(hipMalloc(&packets, rows * sizeof(HeadSupport)));
  std::mt19937 gen(7253);
  for (double temp : {.7, 1.}) {
    for (float& v : src) v = -20.f - float(gen() % 3000) / 100;
    for (int r = 0; r < rows; ++r) {
      auto row = std::span(src).subspan(size_t(r) * width, width);
      row.back() = 1;
      row[0] = row[1] = 0;
      row[3] = float(1 - temp * kSupportGap);
      row[4] = std::nextafter(row[3], INFINITY);
      row[5] = float(1 - temp * kSupportEnd);
      if (r == 1) std::fill(row.begin(), row.end(), 0.f);
      if (r == 2) row[101] = NAN;
      if (r == 3) row[101] = INFINITY;
      if (r == 4) std::fill(row.begin(), row.end(), -INFINITY);
      if (r == 5) row.back() = -INFINITY;
      if (r == 6) std::fill(row.begin() + 2, row.end() - 1, float(1 - 12 * temp));
    }
    HIP_OK(hipMemcpyAsync(logits, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    const auto host = CollectHeadSupport(logits, rows, width, temp, packets, stream);
    assert(host.size() == rows);
    for (int r = 0; r < rows; ++r) {
      auto row = std::span(src).subspan(size_t(r) * width, width);
      const int prompt[] = {0, 1, width - 1};
      PenaltyHistory hist(prompt, 3, width);
      for (double top_p : {.95, 1.}) {
        Options o{.temperature = temp, .top_p = top_p, .min_p = top_p == 1 ? .01 : 0.};
        if (r == 7) o.repetition_penalty = 1.25;
        const auto dist = VerifyHeadSupport(host[r], width, o, hist);
        const bool fallback = (r >= 1 && r <= 4) || (r == 6 && top_p < 1);
        assert(bool(dist) != fallback);
        if (r >= 2 && r <= 4) continue;
        auto expected = PenalizedDistribution(row, o, hist);
        if (dist) {
          assert(dist->Ids() == expected.Ids());
          assert(dist->Probabilities() == expected.Probabilities());
        } else {
          std::vector<float> full(width);
          HIP_OK(hipMemcpyWithStream(full.data(), logits + r * width, width * sizeof(float),
                                     hipMemcpyDeviceToHost, stream));
          assert(full == std::vector<float>(row.begin(), row.end()));
          assert(Draw(full, o, hist, 31) == expected.KeyedSample(0, 31));
        }
      }
    }
  }
  HIP_OK(hipFree(packets));
  HIP_OK(hipFree(logits));
}

int main() {
  hipStream_t stream;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int width : {129280, 248320}) Check(width, stream);
  HIP_OK(hipStreamDestroy(stream));
  std::puts("head_support_gpu_test: PASS");
}
