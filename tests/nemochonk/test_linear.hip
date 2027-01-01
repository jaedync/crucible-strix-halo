// hipcc -O3 -std=c++20 --offload-arch=gfx1151 -I. tests/nemochonk/test_linear.hip \
//   engine/model/nemochonk/linear.hip -o test_linear_gpu
#include "../../engine/model/nemochonk/linear.h"

#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace crucible::nemochonk;

void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template <class T>
struct Device {
  T* p = nullptr;
  size_t count;
  explicit Device(size_t n) : count(n) { check(hipMalloc(&p, count * sizeof(T))); }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    check(hipMemcpy(p, host.data(), count * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() {
    if (hipFree(p) != hipSuccess) std::abort();
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> read() const {
    std::vector<T> result(count);
    check(hipMemcpy(result.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
    return result;
  }
};

// Test both requirements separately: numerical agreement with the direct
// scalar dot, and bitwise equality between GPU prefill and single-row decode.
void compare(const char* format, int m, int n, int k, const std::vector<float>& reference,
             const Device<float>& batch, const Device<float>& single, bool exact = false) {
  const auto y = batch.read(), z = single.read();
  float error = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    const float d = std::abs(y[i] - reference[i]);
    if (!(d <= (exact ? 0.f : 1.e-5f)) ||
        std::bit_cast<uint32_t>(y[i]) != std::bit_cast<uint32_t>(z[i])) {
      std::fprintf(stderr, "%s %dx%dx%d [%zu] CPU=%a batch=%a single=%a\n",
                   format, m, n, k, i, reference[i], y[i], z[i]);
      throw std::runtime_error("Projection mismatch");
    }
    error = std::max(error, d);
  }
  std::printf("%s %dx%dx%d max_abs=%g batch_ulp=0\n", format, m, n, k, error);
}

std::mt19937 random_bits(1301);
float sample() { return std::uniform_real_distribution<float>(-1.f, 1.f)(random_bits); }

void dense(int m, int n, int k, bool mx, bool diagonal = false) {
  std::vector<float> x(m * k), scales(mx ? n * k / 32 : 1), expected(m * n);
  std::vector<uint16_t> w(n * k);
  for (auto& v : x) v = sample();
  for (auto& v : w) v = std::bit_cast<uint32_t>(sample() / std::sqrt(float(k))) >> 16;
  for (auto& v : scales) v = std::ldexp(1.f, int(random_bits() % 5) - 16);
  if (diagonal) {
    // A diagonal matrix isolates scaling, saturation and RNE from the dot.
    std::fill(w.begin(), w.end(), 0);
    std::fill(x.begin(), x.end(), 0.f);
    for (int i = 0; i < n; ++i) {
      w[i * k + i] = std::bit_cast<uint32_t>(i % 2 ? -1.1875f : 2.f) >> 16;
      x[i] = (i % 11 - 5) * 0x1p-10f;
    }
    x[0] = 448.f; x[32] = 450.f; x[34] = 1.00390625f;
    std::fill(scales.begin(), scales.end(), 1.f);
    scales[0] = 0x1p-10f;
  }
  cpu_linear(expected.data(), x.data(), w.data(), mx ? scales.data() : nullptr, m, n, k);
  Device<float> a(x), s(scales), batch(m * n), single(m * n);
  Device<uint16_t> b(w);
  gpu_linear(batch.p, a.p, b.p, mx ? s.p : nullptr, m, n, k);
  for (int i = 0; i < m; ++i)
    gpu_linear(single.p + i * n, a.p + i * k, b.p, mx ? s.p : nullptr, 1, n, k);
  compare(mx ? "MXFP8" : "BF16", m, n, k, expected, batch, single, diagonal);
}

void fp8_rounding() {
  // Read every finite BF16 bit pattern through a unit projection. The
  // matrix covers each FP8 tie, saturation, and the subnormal boundary.
  constexpr int k = 32, n = 2048;
  std::vector<float> x(k * k), scales(n, 1.f), expected(k * n);
  std::vector<uint16_t> w(n * k);
  for (int i = 0; i < k; ++i) x[i * k + i] = 1.f;
  for (int i = 0; i < n * k; ++i) w[i] = (i & 0x7fff) < 0x7f80 ? i : 0;
  cpu_linear(expected.data(), x.data(), w.data(), scales.data(), k, n, k);
  Device<float> a(x), s(scales), batch(k * n), single(k * n);
  Device<uint16_t> b(w);
  gpu_linear(batch.p, a.p, b.p, s.p, k, n, k);
  for (int i = 0; i < k; ++i) gpu_linear(single.p + i * n, a.p + i * k, b.p, s.p, 1, n, k);
  compare("MXFP8 rounding", k, n, k, expected, batch, single, true);
}

// routes holds one group size for each expert in place of the interleaved pattern.
void experts(int m, int n, int k, bool broadcast, const std::vector<int>& routes = {}) {
  std::vector<float> x((broadcast ? 1 : m) * k), expected(m * n);
  std::vector<uint8_t> packed(3 * n * k / 2), scales(3 * n * k / 32);
  std::vector<int> ids(m);
  for (auto& v : x) v = sample();
  for (auto& v : packed) v = random_bits() & 255;
  for (auto& v : scales) v = 117 + random_bits() % 4;
  Device<uint8_t> p(packed), s(scales);
  std::vector<const uint8_t*> host_w(512), host_s(512), device_w(512), device_s(512);
  constexpr int chosen[]{511, 0, 337};
  for (int j = 0; j < 3; ++j) {
    host_w[chosen[j]] = packed.data() + j * n * k / 2;
    host_s[chosen[j]] = scales.data() + j * n * k / 32;
    device_w[chosen[j]] = p.p + j * n * k / 2;
    device_s[chosen[j]] = s.p + j * n * k / 32;
  }
  // Interleaved routes, a full tile of equal IDs, then a partial tile.
  for (int i = 0; i < m; ++i) ids[i] = chosen[(i >= 16 && i < 32) ? 0 : i % 3];
  for (size_t e = 0, i = 0; e < routes.size(); ++e)
    for (int r = 0; r < routes[e]; ++r) ids[i++] = chosen[e];
  cpu_experts(expected.data(), x.data(), host_w.data(), host_s.data(), ids.data(), m, n, k, broadcast);
  Device<const uint8_t*> w(device_w), scale(device_s);
  Device<int> selected(ids);
  Device<float> a(x), batch(m * n), single(m * n);
  gpu_experts(batch.p, a.p, w.p, scale.p, selected.p, m, n, k, broadcast);
  for (int i = 0; i < m; ++i)
    gpu_experts(single.p + i * n, broadcast ? a.p : a.p + i * k, w.p, scale.p,
                selected.p + i, 1, n, k, false);
  compare(broadcast ? "MXFP4 broadcast" : "MXFP4", m, n, k, expected, batch, single);
}
}  // namespace

int main() {
  gpu_linear(nullptr, nullptr, nullptr, nullptr, 0, 1, 32);
  gpu_experts(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, 32, false);
  fp8_rounding();
  dense(3, 19, 41, false);
  dense(17, 64, 64, true, true);
  for (bool mx : {false, true}) {
    dense(1, 5, 32, mx);
    dense(2, 32, 3072, mx);
    dense(3, 33, 4096, mx);
    dense(4, 17, 96, mx);
    dense(13, 35, 768, mx);
    dense(33, 47, 3072, mx);
    dense(5, 16, 12288, mx);
  }
  for (bool broadcast : {false, true}) {
    experts(10, 33, 768, broadcast);
    experts(35, 17, 96, broadcast);
    experts(39, 33, 4096, broadcast);
  }
  // Keep the original random sequence and cover both sides of the strip boundary.
  for (bool mx : {false, true}) {
    dense(4, 17, 128, mx);
    dense(4, 17, 160, mx);
  }
  // Grouped routes with one row, two to four rows and a full tile plus one row.
  experts(16, 33, 768, false, {11, 1, 4});
  experts(20, 17, 4096, false, {17, 2, 1});
  experts(21, 33, 768, false, {16, 3, 2});
  std::puts("NemoChonk linear GPU tests passed");
}
