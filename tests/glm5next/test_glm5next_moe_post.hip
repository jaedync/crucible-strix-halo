// Compare the grouped MoE + mHC prefill epilogue with the two separate production launches.
// hipcc -std=c++20 -O3 --offload-arch=gfx1151 tests/glm5next/test_glm5next_moe_post.hip -o test_moe_post
#define MODULAR_BUILD 1
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/glm5next/gpu_model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace crucible::glm5next;

template <class T>
struct Device {
  T* p = nullptr;
  explicit Device(size_t n) { HIP_OK(hipMalloc(&p, n * sizeof(T))); }
  explicit Device(const std::vector<T>& v) : Device(v.size()) {
    HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { HIP_OK(hipFree(p)); }
};

void Check(int rows, int width, int k, int chunk, bool shared, std::mt19937& rng) {
  const size_t n = size_t(rows) * width;
  auto random = [&](size_t count) {
    std::vector<float> v(count);
    for (auto& x : v) x = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
    return v;
  };
  auto halves = [&](size_t count) {
    std::vector<__half> v(count);
    for (auto& x : v) x = __float2half(std::uniform_real_distribution<float>(-4.0f, 4.0f)(rng));
    return v;
  };
  Device<float> weights(random(rows * k)), res(random(rows * 16)), post(random(rows * 4)), sub(n);
  auto branch = random(n);
  branch[0] = 1.0e7f;
  branch[n - 1] = -1.0e7f;
  Device<float> extra(branch);
  Device<__half> streams(halves(n * 4)), down(halves(n * k)), separate(n * 4), fused(n * 4);
  HIP_OK(hipMemset(fused.p, 0xff, n * 4 * sizeof(__half)));
  std::vector<int> map(rows * k);
  for (int start = 0; start < rows; start += chunk) {
    const int count = std::min(chunk, rows - start);
    auto first = map.begin() + start * k;
    std::iota(first, first + count * k, 0);
    std::shuffle(first, first + count * k, rng);
  }
  Device<int> indices(map);
  for (int start = 0; start < rows; start += chunk) {
    const int count = std::min(chunk, rows - start);
    const size_t offset = size_t(start) * width;
    const float* sh = shared ? extra.p + offset : nullptr;
    const float* wt = weights.p + start * k;
    const int* row = indices.p + start * k;
    const __half* value = down.p + offset * k;
    hipLaunchKernelGGL(Glm5NextMoeGroupedCombineKernel, dim3((count * (width / 128) + 7) / 8), dim3(256), 0,
                       nullptr, nullptr, nullptr, wt, row, value, sh, count, k, width, sub.p + offset);
    HIP_OK(hipGetLastError());
    detail::LaunchMoeGroupedPostF16(wt, row, value, sh, count, k, width, start, res.p, post.p,
                                    {streams.p, fused.p}, nullptr);
    HIP_OK(hipGetLastError());
  }
  detail::LaunchMhcPostResUpdateFastF16Streams(streams.p, sub.p, res.p, post.p, rows, width, separate.p, nullptr);
  HIP_OK(hipGetLastError());
  std::vector<uint16_t> a(n * 4), b(n * 4);
  HIP_OK(hipMemcpy(a.data(), separate.p, a.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(b.data(), fused.p, b.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  const auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
  if (mismatch.first != a.end()) {
    std::fprintf(stderr, "FAIL T=%d H=%d K=%d chunk=%d shared=%d index=%td expected=%04x got=%04x\n",
                 rows, width, k, chunk, int(shared), mismatch.first - a.begin(), *mismatch.first, *mismatch.second);
    std::exit(1);
  }
  std::printf("PASS T=%d H=%d K=%d chunk=%d shared=%d: %zu matching half words\n",
              rows, width, k, chunk, int(shared), a.size());
}
}  // namespace

int main() {
  std::mt19937 rng(20261211);
  Check(16, 128, 1, 16, false, rng);
  Check(33, 1152, 3, 16, true, rng);
  Check(65, 4096, 8, 32, false, rng);
  Check(1031, 2176, 8, 512, false, rng);
  Check(2048, 4096, 8, 2048, true, rng);
  Check(4097, 4096, 8, 4096, true, rng);
}
