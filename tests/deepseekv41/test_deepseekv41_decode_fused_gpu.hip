// Bit parity of Dsv41DecodeLinearKernel against the separate input, GEMV and output launches, and a timing mode.
// Run with no argument for the parity cases, or with "bench" for cold-DRAM timings of the launch chains.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/deepseekv41/decode_fused.h"
#include "../../engine/exl3/host_exl3.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace crucible::deepseekv41;

namespace {

int failures = 0;
constexpr size_t kGuard = 4096;
constexpr float kLimit = 7.0f;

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
    HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

// Matrices of one launch. With `grouped` the inputs and outputs interleave within each row (wo_a).
struct Shape {
  const char* name;
  std::vector<std::pair<int, int>> dims;
  std::vector<int> splits;
  Dsv41DecodeIn input = Dsv41DecodeIn::kRows;
  bool grouped = false;
  bool round_bf16 = true;
};

struct Matrices {
  std::vector<std::unique_ptr<Device<uint32_t>>> tiles;
  std::vector<std::unique_ptr<Device<uint16_t>>> scales;
  std::vector<Dsv41DeviceLinear> lin;
  std::unique_ptr<Device<Dsv41DeviceLinear>> table;

  Matrices(const Shape& s, int k, std::mt19937& rng) {
    for (const auto& [in, out] : s.dims) {
      std::vector<uint32_t> w(size_t(in / 16) * (out / 16) * crucible::TileDwords(k));
      for (auto& x : w) x = rng();
      tiles.push_back(std::make_unique<Device<uint32_t>>(w));
      std::vector<uint16_t> f(in + out);
      for (auto& x : f) x = crucible::exl3_host::F32ToHalfBits((0.25f + (rng() % 1000) / 1000.0f) * (rng() % 2 ? 1 : -1));
      scales.push_back(std::make_unique<Device<uint16_t>>(f));
      Dsv41DeviceLinear l;
      l.tiles = tiles.back()->p;
      l.in_scale = reinterpret_cast<const __half*>(scales.back()->p);
      l.out_scale = l.in_scale + in;
      l.in_dim = in;
      l.out_dim = out;
      l.exl3_k = k;
      lin.push_back(l);
    }
    table = std::make_unique<Device<Dsv41DeviceLinear>>(lin);
  }
};

struct Buffers {
  float *src, *up, *scratch;
  __half* xh;
  float* partial;
  size_t partial_cap;
};

template <int K, bool Whole>
void Gemv(const Dsv41DeviceLinear& l, const __half* xh, int rows, int splits, bool round, float* out, hipStream_t q) {
  const int groups = l.out_dim / 128;
  const dim3 grid = Whole ? dim3(groups) : dim3(groups, splits);
  if (rows == 1) {
    hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<K, 1, Whole>), grid, dim3(256), 0, q, l.tiles, l.out_scale, xh, l.in_dim,
                       l.out_dim, 1, splits, 1, round, out);
  } else {
    hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<K, 6, Whole>), grid, dim3(256), 0, q, l.tiles, l.out_scale, xh, l.in_dim,
                       l.out_dim, rows, splits, 1, round, out);
  }
}

// The production launches of the general path.
template <int K>
void Chain(const Shape& s, const Matrices& m, int rows, const Buffers& b, float* dst, hipStream_t q) {
  const auto& first = m.lin.front();
  const float* src = b.src;
  const int n = static_cast<int>(m.lin.size());
  if (s.input == Dsv41DecodeIn::kSwiGlu) {
    hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3((first.in_dim + 255) / 256, rows), dim3(256), 0, q, b.src, b.up,
                       nullptr, rows, first.in_dim, kLimit, 1, b.scratch);
    src = b.scratch;
  } else if (s.input == Dsv41DecodeIn::kFp8) {
    const int blocks = rows * n * first.in_dim / 32;
    HIP_OK(hipMemcpyAsync(b.scratch, b.src, size_t(blocks) * 32 * sizeof(float), hipMemcpyDeviceToDevice, q));
    hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3((blocks + 7) / 8), dim3(256), 0, q, b.scratch, blocks);
    src = b.scratch;
  }
  if (s.grouped) {
    const int in = first.in_dim, out = first.out_dim, splits = s.splits.front(), blocks = n * rows * (in / 128);
    hipLaunchKernelGGL(Dsv41WoABatchedInTransformKernel, dim3((blocks + 7) / 8), dim3(256), 0, q, m.table->p, src, rows, n,
                       in, b.xh);
    auto gemv = [&]<int R>() {
      hipLaunchKernelGGL((Dsv41WoABatchedFastGemvKernel<K, R, false>), dim3(out / 128, n, splits), dim3(256), 0, q,
                         m.table->p, b.xh, rows, n, in, out, splits, 1, 1, b.partial);
    };
    if (rows == 1) gemv.template operator()<1>();
    else gemv.template operator()<6>();
    hipLaunchKernelGGL(Dsv41WoABatchedOutTransformKernel, dim3((n * rows * (out / 128) + 7) / 8), dim3(256), 0, q,
                       m.table->p, b.partial, rows, n, out, splits, 1, dst);
  } else {
    for (int i = 0; i < n; ++i) {
      const auto& l = m.lin[i];
      const int blocks = rows * (l.in_dim / 128), splits = s.splits[i];
      hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3((blocks + 7) / 8), dim3(256), 0, q, src, l.in_scale, rows,
                         l.in_dim, b.xh);
      if (splits == 1) {
        Gemv<K, true>(l, b.xh, rows, 1, s.round_bf16, dst, q);
      } else {
        Gemv<K, false>(l, b.xh, rows, splits, s.round_bf16, b.partial, q);
        hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3((rows * (l.out_dim / 128) + 7) / 8), dim3(256), 0, q,
                           b.partial, l.out_scale, rows, l.out_dim, splits, s.round_bf16, dst);
      }
      dst += size_t(rows) * l.out_dim;
    }
  }
  HIP_OK(hipGetLastError());
}

bool Fused(const Shape& s, const Matrices& m, int rows, const Buffers& b, float* dst, hipStream_t q,
           int workgroups = kDsv41DecodeAllTasks) {
  Dsv41DecodeLaunch launch(m.lin.front().exl3_k, rows, b.partial, b.partial_cap);
  const int n = static_cast<int>(m.lin.size());
  for (int i = 0; i < n; ++i) {
    const auto& l = m.lin[i];
    if (s.grouped) {
      launch.Add(l, s.splits[0], b.src + size_t(i) * l.in_dim, n * l.in_dim, dst + size_t(i) * l.out_dim, n * l.out_dim, s.input);
    } else {
      launch.Add(l, s.splits[i], b.src, l.in_dim, dst, l.out_dim, s.input, b.up);
      dst += size_t(rows) * l.out_dim;
    }
  }
  return launch.Launch(s.round_bf16, kLimit, q, workgroups);
}

std::vector<Shape> Shapes(bool bench) {
  std::vector<Shape> v = {
      {"wq_a+wkv", {{5120, 1280}, {5120, 512}}, {20, 20}},
      {"wq_b", {{1280, 32768}}, {1}},
      {"idx wq_b", {{1280, 4096}}, {5}},
      {"wo_a fp8", std::vector<std::pair<int, int>>(8, {4096, 1024}), {4}, Dsv41DecodeIn::kFp8, true},
      {"wo_b", {{8192, 5120}}, {8}},
      {"shared up", {{5120, 2304}, {5120, 2304}}, {8, 8}},
      {"shared down", {{2304, 5120}}, {9}, Dsv41DecodeIn::kSwiGlu},
  };
  if (!bench) {
    v.push_back({"small", {{128, 128}}, {1}});
    v.push_back({"no rounding", {{640, 768}}, {5}, Dsv41DecodeIn::kRows, false, false});
    v.push_back({"one chunk", {{1024, 256}, {512, 128}, {256, 384}}, {8, 2, 1}});
  }
  return v;
}

// Input values and scratch space for up to `rows` rows of the largest shape.
struct Arena {
  Device<float> src, up, scratch, partial;
  Device<uint16_t> xh;
  Arena(int rows, std::mt19937& rng)
      : src(Values(rows, rng)), up(Values(rows, rng)), scratch(size_t(rows) * 32768), partial(size_t(32) * rows * 32768),
        xh(size_t(rows) * 32768) {}
  static std::vector<float> Values(int rows, std::mt19937& rng) {
    std::vector<float> v(size_t(rows) * 32768);
    for (auto& x : v) x = (int(rng() % 65536) - 32768) / 4096.0f;
    return v;
  }
  Buffers View() const {
    return {src.p, up.p, scratch.p, reinterpret_cast<__half*>(xh.p), partial.p, partial.n};
  }
};

// A matrix that is too wide for six rows must decline for every row count.
void DeclineByShape(const Arena& arena) {
  Dsv41DeviceLinear wide;
  wide.exl3_k = 6;
  wide.in_dim = 25600;
  wide.out_dim = 5120;
  for (int rows = 1; rows <= kDsv41DecodeRows; ++rows) {
    Dsv41DecodeLaunch launch(6, rows, arena.partial.p, arena.partial.n);
    failures += launch.Add(wide, 8, arena.src.p, wide.in_dim, arena.scratch.p, wide.out_dim);
  }
}

template <int K>
void Parity(const Arena& arena, std::mt19937& rng) {
  for (const auto& s : Shapes(false)) {
    Matrices m(s, K, rng);
    size_t width = 0;
    for (const auto& l : m.lin) width += l.out_dim;
    size_t values = 0, diffs = 0, guards = 0, declined = 0;
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 16, 31, 127, 128, 129}) {
      const size_t n = width * std::min(rows, kDsv41DecodeRows);
      Device<float> ref(n + 2 * kGuard), got(n + 2 * kGuard);
      HIP_OK(hipMemset(ref.p, 0xa5, ref.n * sizeof(float)));
      HIP_OK(hipMemset(got.p, 0xa5, got.n * sizeof(float)));
      if (rows > kDsv41DecodeRows) {
        const bool launched = Fused(s, m, rows, arena.View(), got.p + kGuard, nullptr);
        HIP_OK(hipDeviceSynchronize());
        const auto g = got.Read();
        declined += !launched && std::all_of(g.begin(), g.end(), [](float x) { return __builtin_bit_cast(uint32_t, x) == 0xa5a5a5a5u; });
        continue;
      }
      // Each fused launch needs the split counters that the launch before it left at zero.
      for (int workgroups : {kDsv41DecodeAllTasks, 1, 7, 100000}) {
        Chain<K>(s, m, rows, arena.View(), ref.p + kGuard, nullptr);
        if (!Fused(s, m, rows, arena.View(), got.p + kGuard, nullptr, workgroups)) ++failures;
        HIP_OK(hipDeviceSynchronize());
        const auto r = ref.Read(), g = got.Read();
        for (size_t i = 0; i < r.size(); ++i) {
          const auto rb = __builtin_bit_cast(uint32_t, r[i]), gb = __builtin_bit_cast(uint32_t, g[i]);
          const bool guard = i < kGuard || i >= kGuard + n;
          diffs += rb != gb || (!guard && gb == 0xa5a5a5a5u);
          guards += guard && gb != 0xa5a5a5a5u;
        }
        values += n;
        HIP_OK(hipMemset(got.p, 0xa5, got.n * sizeof(float)));
      }
    }
    std::printf("K=%d %-12s values=%zu bit_diffs=%zu guard_writes=%zu declined=%zu/6\n", K, s.name, values, diffs, guards, declined);
    failures += diffs != 0 || guards != 0 || declined != 6;
  }
}

// Enough copies of the matrices to exceed the 32 MiB cache. Each sample runs all copies in one stream.
// Arm 0 is the chain. The other arms are fused launches with the given numbers of workgroups.
template <int K>
void Bench(const Arena& arena, const std::vector<int>& workgroups, std::mt19937& rng) {
  const int arms = static_cast<int>(workgroups.size()) + 1;
  for (const auto& s : Shapes(true)) {
    size_t bytes = 0;
    for (const auto& [in, out] : s.dims) bytes += size_t(in) * out * K / 8;
    const int copies = std::max<int>(4, int((size_t(160) << 20) / bytes));
    std::vector<std::unique_ptr<Matrices>> m;
    for (int i = 0; i < std::min(copies, 48); ++i) m.push_back(std::make_unique<Matrices>(s, K, rng));
    size_t width = 0;
    for (const auto& l : m[0]->lin) width += l.out_dim;
    Device<float> out(width * kDsv41DecodeRows);
    for (int rows : {1, 3, 6}) {
      std::vector<std::vector<double>> t(arms);
      for (int rep = 0; rep < 5; ++rep) {
        for (int turn = 0; turn < 2 * arms; ++turn) {
          const int arm = std::min(turn, 2 * arms - 1 - turn);
          hipEvent_t e0, e1;
          HIP_OK(hipEventCreate(&e0));
          HIP_OK(hipEventCreate(&e1));
          HIP_OK(hipEventRecord(e0));
          for (const auto& x : m) {
            if (arm) Fused(s, *x, rows, arena.View(), out.p, nullptr, workgroups[arm - 1]);
            else Chain<K>(s, *x, rows, arena.View(), out.p, nullptr);
          }
          HIP_OK(hipEventRecord(e1));
          HIP_OK(hipEventSynchronize(e1));
          float ms = 0;
          HIP_OK(hipEventElapsedTime(&ms, e0, e1));
          HIP_OK(hipEventDestroy(e0));
          HIP_OK(hipEventDestroy(e1));
          t[arm].push_back(ms * 1e3 / m.size());
        }
      }
      auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
      const double a = med(t[0]);
      std::printf("bench K=%d %-12s rows=%d %6.2f MB chain %7.1f us %6.1f GB/s", K, s.name, rows, bytes / 1e6, a, bytes / a / 1e3);
      for (int arm = 1; arm < arms; ++arm) {
        const double b = med(t[arm]);
        std::printf(" | fused %d: %7.1f us %6.1f GB/s", workgroups[arm - 1], b, bytes / b / 1e3);
      }
      std::printf("\n");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::mt19937 rng(20261225);
  const Arena arena(kDsv41DecodeRows, rng);
  if (argc > 1 && std::string(argv[1]) == "bench") {
    std::vector<int> workgroups;
    for (int i = 2; i < argc; ++i) workgroups.push_back(std::atoi(argv[i]));
    if (workgroups.empty()) workgroups.push_back(kDsv41DecodeAllTasks);
    Bench<6>(arena, workgroups, rng);
    Bench<5>(arena, workgroups, rng);
    return 0;
  }
  DeclineByShape(arena);
  Parity<5>(arena, rng);
  Parity<6>(arena, rng);
  std::printf(failures ? "FAIL: %d groups\n" : "PASS\n", failures);
  return failures != 0;
}
