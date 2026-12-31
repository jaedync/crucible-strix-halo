// Bit parity of the multi-row glm5_next decode kernels with one weight read for each row.
// Run in default mode and with CRUCIBLE_EXACT=1.
#define MODULAR_BUILD 1
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/glm5next/gpu_model.h"

#include "dsa_long_cases.h"
#include "dsa_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace crucible::glm5next;

constexpr size_t kGuard = 4096;
std::mt19937 rng(20261224);

// Device memory with poison in the payload and in a guard area on each side.
template <class T>
struct Device {
  T* base = nullptr;
  T* p = nullptr;
  size_t n = 0;
  explicit Device(size_t count) : n(count) {
    HIP_OK(hipMalloc(&base, (n + 2 * kGuard) * sizeof(T)));
    HIP_OK(hipMemset(base, 0xa5, (n + 2 * kGuard) * sizeof(T)));
    p = base + kGuard;
  }
  explicit Device(const std::vector<T>& v) : Device(v.size()) {
    HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { HIP_OK_CLEANUP(hipFree(base)); }
  std::vector<T> All() const {
    std::vector<T> v(n + 2 * kGuard);
    HIP_OK(hipMemcpy(v.data(), base, v.size() * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

[[noreturn]] void Fail(const std::string& what) {
  std::printf("FAIL %s\n", what.c_str());
  std::exit(1);
}

// Compares payload, unwritten poison and both guard areas.
template <class T>
void Same(const Device<T>& a, const Device<T>& b, const std::string& what) {
  const auto x = a.All(), y = b.All();
  if (std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0) return;
  size_t bad = 0;
  for (size_t i = 0; i < x.size(); ++i) bad += std::memcmp(&x[i], &y[i], sizeof(T)) != 0;
  Fail(what + ": " + std::to_string(bad) + " of " + std::to_string(x.size()) + " values differ");
}

template <class T, class F>
std::vector<T> Make(size_t n, F f) {
  std::vector<T> v(n);
  for (auto& x : v) x = f();
  return v;
}
std::vector<uint32_t> Words(size_t n) { return Make<uint32_t>(n, [] { return uint32_t(rng()); }); }
std::vector<float> Floats(size_t n) {
  std::normal_distribution<float> d(0.0f, 1.0f);
  return Make<float>(n, [&] { return d(rng); });
}
std::vector<__half> Halves(size_t n) {
  std::normal_distribution<float> d(0.0f, 1.0f);
  return Make<__half>(n, [&] { return __float2half(d(rng)); });
}

void CheckGroups() {
  for (const int slots : {1, 7, 8, 16, 31, 127, 128, 129, 255, 256}) {
    for (const int spread : {1, 3, 40, kMoeMaxExperts}) {
      const auto ids = Make<int>(slots, [&] { return rng() % 13 == 0 ? -1 : int(rng() % spread); });
      std::vector<std::pair<int, int>> order;
      for (int s = 0; s < slots; ++s) {
        if (ids[s] >= 0) order.emplace_back(ids[s], s);
      }
      std::sort(order.begin(), order.end());
      Device<int> d_ids(ids);
      Device<Glm5NextMoeRowGroups> got(1);
      hipLaunchKernelGGL(Glm5NextMoeRowGroupsKernel, dim3(1), dim3(256), 0, nullptr, d_ids.p, slots, got.p);
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      const auto g = got.All()[kGuard];
      const std::string what = "groups " + std::to_string(slots) + " spread " + std::to_string(spread);
      int count = 0, run = 0;
      for (size_t i = 0; i < order.size(); ++i) {
        run = i && order[i].first == order[i - 1].first ? run + 1 : 0;
        if (g.slot[i] != order[i].second) Fail(what + " slot");
        if (run % kGlm5NextMoeRowsPerRead != 0) continue;
        if (g.expert[count] != order[i].first || g.start[count] != int(i)) Fail(what + " group");
        ++count;
      }
      if (g.count != count || g.start[count] != int(order.size())) Fail(what + " count");
    }
  }
}

template <int K>
void CheckExperts(int in, int out) {
  constexpr int kExperts = 40;
  const size_t words = size_t(in / 16) * (out / 16) * 8 * K;
  Device<uint32_t> tiles(Words(words * 3 * kExperts));
  std::vector<Glm5NextDeviceExpert> ex(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    auto linear = [&](int which, int a, int b) {
      Glm5NextLinearRef r;
      r.in_dim = a;
      r.out_dim = b;
      r.k = e % 7 == 6 ? K + 1 : K;  // Another kernel owns this bit width, so its rows must stay unwritten.
      r.tiles = tiles.p + words * (3 * e + which);
      return r;
    };
    ex[e].gate = linear(0, in, out);
    ex[e].up = linear(1, in, out);
    ex[e].down = linear(2, out, in);
  }
  Device<Glm5NextDeviceExpert> experts(ex);
  for (const int slots : {1, 8, 16, 31, 64, 127, 128, 129, 256}) {
    for (const int spread : {1, 5, kExperts}) {
      Device<int> ids(Make<int>(slots, [&] { return int(rng() % spread); }));
      Device<Glm5NextMoeRowGroups> groups(1);
      hipLaunchKernelGGL(Glm5NextMoeRowGroupsKernel, dim3(1), dim3(256), 0, nullptr, ids.p, slots, groups.p);
      for (const bool down : {false, true}) {
        const int a = down ? out : in, b = down ? in : out;
        Device<__half> xa(Halves(size_t(slots) * a)), xb(Halves(size_t(slots) * a));
        const size_t n = size_t(slots) * b;
        Device<float> ra(n), rb(n), ga(n), gb(n);
        hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<K>, dim3(40), dim3(256), 0, nullptr, experts.p, ids.p, slots, xa.p,
                           xb.p, ra.p, rb.p, a, b, down, false);
        LaunchGlm5NextMoeRows(1u << K, experts.p, groups.p, slots, xa.p, xb.p, ga.p, gb.p, a, b, down, nullptr);
        HIP_OK(hipDeviceSynchronize());
        const std::string what = "experts K " + std::to_string(K) + " slots " + std::to_string(slots) + " spread " +
                                 std::to_string(spread) + (down ? " down" : " up");
        Same(ra, ga, what + " a");
        Same(rb, gb, what + " b");
      }
    }
  }
}

// The launcher reads the weights once for up to 32 rows. The reference sends passes of at most 16 rows.
void CheckProjection(int in, int out, bool bias) {
  constexpr int kRows = 129, kCap = 64;
  Device<uint32_t> tiles(Words(size_t(in) * out * 6 / 32));
  Device<__half> suh(Halves(in)), svh(Halves(out)), xh(size_t(in) * kCap), packed(size_t(in) * kCap);
  Device<float> bias_o(Floats(out)), partial(size_t(out) * kCap * 4);
  Device<unsigned> done(std::vector<unsigned>(out / 128, 0u));
  Glm5NextLinearRef m;
  m.in_dim = in;
  m.out_dim = out;
  m.k = 6;
  m.tiles = tiles.p;
  m.suh = suh.p;
  m.svh = svh.p;
  m.bias = bias ? bias_o.p : nullptr;
  Glm5NextExl3Scratch sc;
  sc.max_io = out;
  sc.max_in_io = in;
  sc.partial_elems = partial.n;
  sc.xh_packed_elems = packed.n;
  sc.exl3_r = kCap;
  sc.xh = xh.p;
  sc.xh_packed = packed.p;
  sc.partial = partial.p;
  sc.done = done.p;
  Device<float> x(Floats(size_t(kRows) * in));
  for (const int rows : {1, 5, 16, 17, 20, 21, 31, 32, 33, 40, 48, 64, 127, 128, 129}) {
    Device<float> ref(size_t(rows) * out), got(size_t(rows) * out);
    LaunchGlm5NextLinear(m, x.p, rows, out, got.p, sc, nullptr, true);
    // Projects rows [end - n, end) and keeps the last ones.
    auto run = [&](int end, int n, int keep) {
      Device<float> part(size_t(n) * out);
      LaunchGlm5NextLinear(m, x.p + size_t(end - n) * in, n, out, part.p, sc, nullptr, true);
      HIP_OK(hipMemcpy(ref.p + size_t(end - keep) * out, part.p + size_t(n - keep) * out, size_t(keep) * out * sizeof(float),
                       hipMemcpyDeviceToDevice));
    };
    for (int r = 0; r < rows; r += 32) {
      const int pass = std::min(32, rows - r), head = std::min(16, pass), rest = pass - head;
      run(r + head, head, head);
      // One to four rows alone use the GEMV order. In a wide pass they use the WMMA order of 16 rows.
      if (rest > 0) run(r + pass, rest < 5 ? 16 : rest, rest);
    }
    HIP_OK(hipDeviceSynchronize());
    Same(ref, got, "projection " + std::to_string(in) + "->" + std::to_string(out) + " rows " + std::to_string(rows));
  }
}

#include "decode_attention_cases.h"

}  // namespace

int main() {
  CheckDecodeAttention();
  CheckGroups();
  CheckExperts<2>(512, 256);
  CheckExperts<3>(512, 256);
  CheckExperts<4>(256, 768);
  CheckExperts<2>(2048, 1024);
  CheckExperts<3>(1024, 512);
  CheckProjection(4096, 1024, true);
  CheckProjection(1024, 512, false);
  CheckProjection(1536, 5120, false);
  CheckProjection(8192, 1024, false);
  CheckProjection(12288, 512, true);
  CheckProjection(512, 640, false);
  std::printf("PASS glm5next decode rows, exact=%d\n", int(crucible::NumericsExact()));
  return 0;
}
