// Bit parity of the dense FP16 and hyper-connection input kernels against simple references, and a timing mode.
// Run with no argument for the parity cases, or with "bench" for the model sizes.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/deepseekv41/hc_decode.h"
#include "../../engine/model/deepseekv41/prefill_f16.h"
#include "../../engine/exl3/host_exl3.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::deepseekv41;

namespace {

int failures = 0;
constexpr size_t kGuard = 4096;
constexpr uint32_t kPoison = 0xa5a5a5a5u;

template <class T>
struct Device {
  T* p = nullptr;
  size_t n = 0;
  explicit Device(size_t count) : n(count) { HIP_OK(hipMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
  explicit Device(const std::vector<T>& v) : Device(v.size()) { HIP_OK(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p); }
  std::vector<T> Read() const {
    std::vector<T> v(n);
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

// Reference: each wave loads its own fragments for 128 rows by 32 columns.
__global__ void __launch_bounds__(128) F16WaveKernel(const __half* x, const __half* weights, int rows, int width, int cols,
                                                     bool round, float* dst) {
  constexpr int RM = 8;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int col = (blockIdx.y * 4 + wave) * 32 + (lane & 15), first = blockIdx.x * 128;
  const auto a = StreamRsrc(reinterpret_cast<const uint32_t*>(x), rows * width * 2u);
  const auto b = StreamRsrc(reinterpret_cast<const uint32_t*>(weights), cols * width * 2u);
  GemmF8 acc[2][RM] = {};
  for (int k = 0; k < width / 16; ++k) {
    const auto b0 = GemmAFragment<false>(b, col * width * 2u, k, nullptr, 0);
    const auto b1 = GemmAFragment<false>(b, (col + 16) * width * 2u, k, nullptr, 0);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      const auto af = GemmAFragment<false>(a, (first + 16 * r + (lane & 15)) * 32, k, nullptr, 0, rows * 32);
      acc[0][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b0, acc[0][r]);
      acc[1][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b1, acc[1][r]);
    }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = first + 16 * r + 2 * z + (lane >> 4);
      if (row >= rows) continue;
      float* p = dst + size_t(row) * cols + col;
      p[0] = round ? Dsv41RoundBf16(acc[0][r][z]) : acc[0][r][z];
      p[16] = round ? Dsv41RoundBf16(acc[1][r][z]) : acc[1][r][z];
    }
  }
}

void Project(bool reference, const __half* x, const __half* w, int rows, int width, int cols, bool round, float* dst) {
  const dim3 grid((rows + 127) / 128, cols / 128);
  if (reference) hipLaunchKernelGGL(F16WaveKernel, grid, dim3(128), 0, nullptr, x, w, rows, width, cols, round, dst);
  else hipLaunchKernelGGL(Dsv41F16ProjectKernel, grid, dim3(128), 0, nullptr, x, w, rows, width, cols, round, dst);
  HIP_OK(hipGetLastError());
}

// Mixes the four streams of a row and applies the RMS norm. The reference is the generic kernel.
void PreMix(bool reference, const float* streams, const float* mix, const float* norm, int rows, int round, float* dst) {
  constexpr int hc = kDsv41HcStreams, dim = kDsv41HcWidth;
  constexpr float eps = 1e-6f;
  if (reference) hipLaunchKernelGGL(Dsv41HcPreMixRmsNormKernel, dim3(rows), dim3(256), 0, nullptr, streams, mix, norm, rows, hc, dim, eps, round, dst);
  else hipLaunchKernelGGL(Dsv41HcPreMixNormAheadKernel, dim3(rows), dim3(256), 0, nullptr, streams, mix, norm, rows, eps, round, dst);
  HIP_OK(hipGetLastError());
}

// Counts different bits. Both buffers have kGuard poison values at each end, and no kernel may write there.
void Compare(const std::string& name, const std::vector<float>& ref, const std::vector<float>& got) {
  size_t diffs = 0, guards = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const auto a = __builtin_bit_cast(uint32_t, ref[i]), b = __builtin_bit_cast(uint32_t, got[i]);
    const bool guard = i < kGuard || i >= ref.size() - kGuard;
    diffs += a != b || (!guard && b == kPoison);
    guards += guard && b != kPoison;
  }
  if (diffs || guards) {
    ++failures;
    std::printf("FAIL %s values=%zu bit_diffs=%zu guard_writes=%zu\n", name.c_str(), ref.size() - 2 * kGuard, diffs, guards);
  }
}

int ParityProject(std::mt19937& rng) {
  int cases = 0;
  std::normal_distribution<float> normal;
  auto half = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& h : v) h = exl3_host::F32ToHalfBits(normal(rng));
    return v;
  };
  for (int rows : {1, 16, 31, 127, 128, 129, 300}) {
    for (const auto& [width, cols] : {std::pair{128, 128}, {256, 384}, {2048, 640}}) {
      Device<uint16_t> x(half(size_t(rows) * width)), w(half(size_t(cols) * width));
      for (bool round : {false, true}) {
        const std::vector<float> poison(2 * kGuard + size_t(rows) * cols, __builtin_bit_cast(float, kPoison));
        Device<float> ref(poison), got(poison);
        const auto *xp = reinterpret_cast<const __half*>(x.p), *wp = reinterpret_cast<const __half*>(w.p);
        Project(true, xp, wp, rows, width, cols, round, ref.p + kGuard);
        Project(false, xp, wp, rows, width, cols, round, got.p + kGuard);
        Compare("f16 rows=" + std::to_string(rows) + " width=" + std::to_string(width), ref.Read(), got.Read());
        ++cases;
      }
    }
  }
  return cases;
}

int ParityPreMix(std::mt19937& rng) {
  int cases = 0;
  std::normal_distribution<float> normal;
  auto fill = [&](size_t n) {
    std::vector<float> v(n);
    for (float& f : v) f = normal(rng);
    return v;
  };
  for (int rows : {1, 16, 31, 127, 128, 129}) {
    const Device<float> streams(fill(size_t(rows) * kDsv41HcStreams * kDsv41HcWidth)), mix(fill(size_t(rows) * kDsv41HcStreams)), norm(fill(kDsv41HcWidth));
    for (int round : {0, 1}) {
      const std::vector<float> poison(2 * kGuard + size_t(rows) * kDsv41HcWidth, __builtin_bit_cast(float, kPoison));
      Device<float> ref(poison), got(poison);
      PreMix(true, streams.p, mix.p, norm.p, rows, round, ref.p + kGuard);
      PreMix(false, streams.p, mix.p, norm.p, rows, round, got.p + kGuard);
      Compare("premix rows=" + std::to_string(rows), ref.Read(), got.Read());
      ++cases;
    }
  }
  return cases;
}

template <class F>
void Time(const char* name, F&& run) {
  std::vector<double> t[2];
  for (int rep = 0; rep < 6; ++rep) {
    for (int arm : {0, 1, 1, 0}) {
      hipEvent_t e0, e1;
      HIP_OK(hipEventCreate(&e0));
      HIP_OK(hipEventCreate(&e1));
      HIP_OK(hipEventRecord(e0));
      run(arm == 0);
      HIP_OK(hipEventRecord(e1));
      HIP_OK(hipEventSynchronize(e1));
      float ms = 0;
      HIP_OK(hipEventElapsedTime(&ms, e0, e1));
      HIP_OK(hipEventDestroy(e0));
      HIP_OK(hipEventDestroy(e1));
      if (rep) t[arm].push_back(ms);
    }
  }
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  std::printf("bench %-28s reference %8.3f ms  new %8.3f ms  %.2fx\n", name, med(t[0]), med(t[1]), med(t[0]) / med(t[1]));
}

void Bench() {
  constexpr int rows = 2048, width = 8192, cols = 20480;
  const Device<float> dst(size_t(rows) * cols);
  Device<uint16_t> x(std::vector<uint16_t>(size_t(rows) * width, 0x3400)), w(std::vector<uint16_t>(size_t(cols) * width, 0x3400));
  const Device<float> streams(std::vector<float>(size_t(rows) * kDsv41HcStreams * kDsv41HcWidth, 1.0f)),
      ones(std::vector<float>(size_t(rows) * kDsv41HcWidth, 1.0f));
  for (int n : {1, 8, 48, rows}) {
    const std::string name = "premix " + std::to_string(n) + " rows";
    Time(name.c_str(), [&](bool ref) { PreMix(ref, streams.p, ones.p, ones.p, n, 1, dst.p); });
  }
  Time("f16 8192 to 20480", [&](bool ref) {
    Project(ref, reinterpret_cast<const __half*>(x.p), reinterpret_cast<const __half*>(w.p), rows, width, cols, true, dst.p);
  });
}

}  // namespace

int main(int argc, char** argv) {
  std::mt19937 rng(20261224);
  if (argc > 1 && std::string(argv[1]) == "bench") {
    Bench();
    return 0;
  }
  const int project = ParityProject(rng), mix = ParityPreMix(rng);
  std::printf("%s: %d FP16 cases, %d mix cases, %d failures\n", failures ? "FAIL" : "PASS", project, mix, failures);
  return failures != 0;
}
