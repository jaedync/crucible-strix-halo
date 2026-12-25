// Bit parity of the GLM decode projections with F16 weights against a kernel that computes one output of one row for
// each workgroup, and a timing mode. Run with no argument for the parity cases, or with "bench" for the model sizes.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/glm5next/gpu_kda_kernels.h"
#include "../../engine/model/glm5next/gpu_moe_kernels.h"
#include "../../engine/exl3/host_exl3.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::glm5next;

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

// Reference: one wave adds the 256-column tiles of one output of one row. Grid: (outputs, rows), Block: 32.
__global__ void __launch_bounds__(32) RowOutputKernel(const __half* w, const float* bias, const float* x, int outputs,
                                                      int width, float* out) {
  const int o = blockIdx.x, t = blockIdx.y, lane = threadIdx.x, tiles = width >> 8;
  const __half* row = w + size_t(o) * width;
  const float* in = x + size_t(t) * width;
  float acc = 0.0f;
  for (int tile = 0; tile < tiles; ++tile) {
    for (int half = 0; half < 2; ++half) {
      const int at = tile * 256 + lane * 8 + half * 4;
      for (int c = 3; c >= 0; --c) acc = fmaf(__half2float(row[at + c]), in[at + c], acc);
    }
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  if (lane == 0) out[size_t(t) * outputs + o] = acc + (bias ? bias[o] : 0.0f);
}

std::vector<float> Poison(size_t n) { return std::vector<float>(n + 2 * kGuard, __builtin_bit_cast(float, kPoison)); }

// Counts different bits. Both buffers have kGuard poison values at each end, and no kernel may write there.
void Compare(const std::string& name, const Device<float>& ref_buffer, const Device<float>& got_buffer) {
  const auto ref = ref_buffer.Read(), got = got_buffer.Read();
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

void Reference(const __half* w, const float* bias, const float* x, int rows, int outputs, int width, float* out) {
  hipLaunchKernelGGL(RowOutputKernel, dim3(outputs, rows), dim3(32), 0, nullptr, w, bias, x, outputs, width, out);
  HIP_OK(hipGetLastError());
}

template <class F>
void WithRowCap(int rows, F&& f) {
  if (rows == 1) f.template operator()<1>();
  else if (rows <= 4) f.template operator()<4>();
  else if (rows <= 8) f.template operator()<8>();
  else f.template operator()<16>();
}

void Router(const __half* w, const float* bias, const float* x, int rows, int outputs, int width, float* out) {
  WithRowCap(rows, [&]<int CAP>() {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16LdsKernel<CAP>, dim3((outputs + 3) / 4, (rows + CAP - 1) / CAP), dim3(128),
                       0, nullptr, w, bias, x, rows, outputs, width, out);
  });
  HIP_OK(hipGetLastError());
}

struct Random {
  std::mt19937 rng{20261224};
  std::normal_distribution<float> normal;
  std::vector<float> Floats(size_t n) {
    std::vector<float> v(n);
    for (float& f : v) f = normal(rng);
    return v;
  }
  std::vector<uint16_t> Halves(size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& h : v) h = exl3_host::F32ToHalfBits(normal(rng) * 0.1f);
    return v;
  }
};

int Parity() {
  Random random;
  int cases = 0;
  for (int rows : {1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 127, 128, 129}) {
    const std::string tag = " rows=" + std::to_string(rows);
    for (int width : {256, 768, 1280, 4096}) {
      const Device<float> x(random.Floats(size_t(rows) * width));
      for (int outputs : {1, 6, 288}) {
        const Device<uint16_t> w(random.Halves(size_t(outputs) * width));
        const Device<float> bias(random.Floats(outputs)), ref(Poison(size_t(rows) * outputs)), got(Poison(size_t(rows) * outputs));
        const auto* wp = reinterpret_cast<const __half*>(w.p);
        const float* b = outputs == 6 ? nullptr : bias.p;
        Reference(wp, b, x.p, rows, outputs, width, ref.p + kGuard);
        Router(wp, b, x.p, rows, outputs, width, got.p + kGuard);
        Compare("router" + tag + " width=" + std::to_string(width) + " outputs=" + std::to_string(outputs), ref, got);
        ++cases;
      }
      // Three matrices of 0 or 64, 128 and 96 outputs in one launch.
      for (int heads : {0, 64}) {
        const int sizes[3] = {heads, 128, 96};
        const Device<uint16_t> w0(random.Halves(size_t(std::max(heads, 1)) * width)), w1(random.Halves(size_t(128) * width)),
            w2(random.Halves(size_t(96) * width));
        const __half* w[3] = {reinterpret_cast<const __half*>(w0.p), reinterpret_cast<const __half*>(w1.p),
                              reinterpret_cast<const __half*>(w2.p)};
        const Device<float> r0(Poison(size_t(rows) * sizes[0])), r1(Poison(size_t(rows) * 128)), r2(Poison(size_t(rows) * 96));
        const Device<float> g0(Poison(size_t(rows) * sizes[0])), g1(Poison(size_t(rows) * 128)), g2(Poison(size_t(rows) * 96));
        const Device<float>* ref[3] = {&r0, &r1, &r2};
        for (int m = heads ? 0 : 1; m < 3; ++m) Reference(w[m], nullptr, x.p, rows, sizes[m], width, ref[m]->p + kGuard);
        LaunchGlm5NextTripleF16Lds(heads ? w[0] : nullptr, w[1], w[2], x.p, rows, width, heads, 128, 96, g0.p + kGuard,
                                   g1.p + kGuard, g2.p + kGuard, nullptr);
        HIP_OK(hipGetLastError());
        const std::string name = "triple" + tag + " width=" + std::to_string(width) + " heads=" + std::to_string(heads);
        if (heads) Compare(name + " b", r0, g0);
        Compare(name + " f_a", r1, g1);
        Compare(name + " g_a", r2, g2);
        ++cases;
      }
    }
  }
  return cases;
}

template <class F>
void Time(const std::string& name, double bytes, F&& run) {
  std::vector<double> us;
  for (int rep = 0; rep < 12; ++rep) {
    constexpr int kLaunches = 32;
    hipEvent_t e0, e1;
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));
    HIP_OK(hipEventRecord(e0));
    for (int i = 0; i < kLaunches; ++i) run(i);
    HIP_OK(hipEventRecord(e1));
    HIP_OK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
    HIP_OK(hipEventDestroy(e0));
    HIP_OK(hipEventDestroy(e1));
    if (rep > 1) us.push_back(1000.0 * ms / kLaunches);
  }
  std::sort(us.begin(), us.end());
  std::printf("bench %-22s %8.2f us %8.1f GB/s\n", name.c_str(), us[us.size() / 2], bytes / us[us.size() / 2] / 1000.0);
}

// Each launch reads other weights, as the layers of the model do.
void Bench() {
  constexpr int width = 4096, copies = 32;
  Random random;
  const std::vector<uint16_t> block = random.Halves(size_t(320) * width);
  Device<uint16_t> w(size_t(copies) * block.size());
  for (int i = 0; i < copies; ++i) HIP_OK(hipMemcpy(w.p + i * block.size(), block.data(), block.size() * 2, hipMemcpyHostToDevice));
  const Device<float> x(random.Floats(size_t(16) * width)), out(size_t(16) * 320);
  auto at = [&](int i) { return reinterpret_cast<const __half*>(w.p + i * block.size()); };
  for (int rows : {1, 4, 8, 16}) {
    const std::string tag = " rows=" + std::to_string(rows);
    Time("router" + tag, 288.0 * width * 2, [&](int i) { Router(at(i), nullptr, x.p, rows, 288, width, out.p); });
    Time("triple" + tag, 320.0 * width * 2, [&](int i) {
      LaunchGlm5NextTripleF16Lds(at(i), at(i) + 64 * width, at(i) + 192 * width, x.p, rows, width, 64, 128, 128, out.p,
                                 out.p + 1024, out.p + 4096, nullptr);
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "bench") {
    Bench();
    return 0;
  }
  const int cases = Parity();
  std::printf("%s: %d cases, %d failures\n", failures ? "FAIL" : "PASS", cases, failures);
  return failures != 0;
}
