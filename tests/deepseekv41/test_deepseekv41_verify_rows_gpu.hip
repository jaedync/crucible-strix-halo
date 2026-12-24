// Bit parity of Dsv41VerifyRowsKernel against the generic multi-row expert kernel, and a cold-DRAM timing mode.
// Run with no argument for the parity cases, or with "bench" for timings.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/model/deepseekv41/verify_rows.h"
#include "../../engine/exl3/host_exl3.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace crucible::deepseekv41;

namespace {

int failures = 0;
constexpr size_t kGuard = 4096;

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

struct Pack {
  std::vector<uint32_t> words;
  Device<uint32_t> tiles;
  Device<uint16_t> scale;
  std::vector<Dsv41DeviceExpert> experts;
  Pack(int k, int in, int out, int n, bool striped, std::mt19937& rng)
      : words(Fill(size_t(n) * 3 * (in / 16) * (out / 16) * crucible::TileDwords(k), rng)), tiles(words),
        scale(Scales(std::max(in, out), rng)) {
    const size_t each = words.size() / (size_t(n) * 3);
    auto linear = [&](size_t i, int a, int b) {
      Dsv41DeviceLinear l;
      l.tiles = tiles.p + i * each;
      l.in_scale = l.out_scale = reinterpret_cast<const __half*>(scale.p);
      l.in_dim = a;
      l.out_dim = b;
      l.exl3_k = k;
      l.striped = striped;
      return l;
    };
    for (int e = 0; e < n; ++e) {
      experts.push_back({linear(3 * e, in, out), linear(3 * e + 1, out, in), linear(3 * e + 2, in, out)});
    }
  }
  static std::vector<uint32_t> Fill(size_t n, std::mt19937& rng) {
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = rng();
    return v;
  }
  static std::vector<uint16_t> Scales(int n, std::mt19937& rng) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = crucible::exl3_host::F32ToHalfBits((0.25f + (rng() % 1000) / 1000.0f) * (rng() % 2 ? 1 : -1));
    return v;
  }
};

// Each bucket holds the slots of one expert in ascending order, at most six, as Dsv41MoeGroupSmallRowsKernel writes them.
std::vector<Dsv41MoeSmallBucket> Buckets(const std::vector<int>& ids) {
  std::vector<Dsv41MoeSmallBucket> out;
  for (int s = 0; s < int(ids.size()); ++s) {
    if (ids[s] < 0) continue;
    auto it = std::find_if(out.begin(), out.end(), [&](const auto& b) { return b.expert_id == ids[s] && b.count < 6; });
    if (it == out.end()) it = out.insert(out.end(), Dsv41MoeSmallBucket{ids[s], 0, {}});
    it->slots[it->count++] = s;
  }
  return out;
}

struct Run {
  const Dsv41DeviceExpert* experts;
  const Dsv41MoeSmallBucket* buckets;
  const int* n_unique;
  const int* ids;
  int slots;
  const __half *xa, *xb;
  int in, out, down;
  float *a, *b;
  int blocks;
};

template <int K>
void Launch(const Run& r, bool candidate) {
  if (candidate) {
    hipLaunchKernelGGL(Dsv41VerifyRowsKernel<K>, dim3(r.blocks), dim3(256), 0, nullptr, r.experts, r.buckets,
                       r.n_unique, r.slots, r.xa, r.xb, r.in, r.out, r.down, r.a, r.b);
  } else {
    hipLaunchKernelGGL((Dsv41VerifyExpertKernel<K, false>), dim3(r.blocks), dim3(256), 0, nullptr, r.experts,
                       r.buckets, r.n_unique, r.ids, r.slots, r.xa, r.xb, r.in, r.out, r.down, r.a, r.b);
  }
  HIP_OK(hipGetLastError());
}

template <int K>
void Parity(int in, int out, bool striped, std::mt19937& rng) {
  constexpr int kExperts = 24;
  Pack pack(K, in, out, kExperts, striped, rng);
  Device<Dsv41DeviceExpert> experts(pack.experts);
  size_t values = 0, diffs = 0, guards = 0;
  for (int slots : {1, 2, 5, 16, 31, 36, 127, 128, 129, 378}) {
    for (int spread : {1, 3, kExperts}) {
      std::vector<int> ids(slots);
      for (auto& e : ids) e = rng() % 11 == 0 ? -1 : int(rng() % spread);
      auto buckets = Buckets(ids);
      Device<int> n_unique(std::vector<int>{int(buckets.size())});
      buckets.push_back({7, 6, {}});  // A stale descriptor after the live count must stay unread.
      Device<Dsv41MoeSmallBucket> d_buckets(buckets);
      Device<int> d_ids(ids);
      for (int down : {0, 1}) {
        const int a = down ? out : in, b = down ? in : out;
        std::vector<uint16_t> x(size_t(slots) * a * 2);
        for (auto& v : x) v = crucible::exl3_host::F32ToHalfBits((int(rng() % 4096) - 2048) / 1024.0f);
        Device<uint16_t> xh(x);
        const size_t n = size_t(slots) * b;
        Device<float> ref(2 * n + 3 * kGuard), got(2 * n + 3 * kGuard);
        for (int blocks : {std::min(512, slots * (down ? 1 : 2) * (b / 128)), 7}) {
          for (bool candidate : {false, true}) {
            auto& o = candidate ? got : ref;
            HIP_OK(hipMemset(o.p, 0xa5, o.n * sizeof(float)));
            const auto* xa = reinterpret_cast<const __half*>(xh.p);
            Launch<K>({experts.p, d_buckets.p, n_unique.p, d_ids.p, slots, xa, xa + size_t(slots) * a, a, b, down,
                       o.p + kGuard, o.p + 2 * kGuard + n, blocks}, candidate);
            HIP_OK(hipDeviceSynchronize());
          }
          const auto r = ref.Read(), g = got.Read();
          // The missing slots and the three guard areas keep the poison in both buffers.
          for (size_t i = 0; i < r.size(); ++i) {
            const bool guard = i < kGuard || (i >= kGuard + n && i < 2 * kGuard + n) || i >= 2 * kGuard + 2 * n;
            uint32_t rb, gb;
            std::memcpy(&rb, &r[i], 4);
            std::memcpy(&gb, &g[i], 4);
            diffs += rb != gb;
            guards += guard && gb != 0xa5a5a5a5u;
          }
          values += 2 * n;
        }
      }
    }
  }
  std::printf("K=%-2d %4dx%-4d striped=%d values=%zu bit_diffs=%zu guard_writes=%zu\n", K, in, out, striped, values, diffs, guards);
  failures += diffs != 0 || guards != 0;
}

// Real matrix sizes, weights far above the 32 MiB cache, and a bucket mix from the number of rows.
template <int K>
void Bench(int rows, double share, std::mt19937& rng) {
  constexpr int in = 5120, out = 2304, kExperts = 192, topk = 6;
  static Pack pack(K, in, out, kExperts, Dsv41ExpertColumn::Supports(K), rng);
  Device<Dsv41DeviceExpert> experts(pack.experts);
  const int slots = rows * topk;
  Device<uint16_t> xh(std::vector<uint16_t>(size_t(slots) * in * 2, 0x3400));
  Device<float> ab(size_t(slots) * in * 2);
  std::vector<double> t[2][2];
  double bytes = 0, unique = 0;
  constexpr int kRoutes = 24;
  for (int rep = 0; rep < 4; ++rep) {
    for (int arm : {0, 1, 1, 0}) {
      std::mt19937 routes(91 + rep);
      for (int down : {0, 1}) {
        double ms = 0;
        for (int i = 0; i < kRoutes; ++i) {
          std::vector<int> ids(slots);
          for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < topk; ++j) {
              ids[r * topk + j] = r && (routes() % 1000) < share * 1000 ? ids[(r - 1) * topk + j] : int(routes() % kExperts);
            }
          }
          const auto buckets = Buckets(ids);
          Device<Dsv41MoeSmallBucket> d_buckets(buckets);
          Device<int> n_unique(std::vector<int>{int(buckets.size())});
          Device<int> d_ids(ids);
          const int a = down ? out : in, b = down ? in : out;
          const auto* xa = reinterpret_cast<const __half*>(xh.p);
          hipEvent_t e0, e1;
          HIP_OK(hipEventCreate(&e0));
          HIP_OK(hipEventCreate(&e1));
          HIP_OK(hipEventRecord(e0));
          Launch<K>({experts.p, d_buckets.p, n_unique.p, d_ids.p, slots, xa, xa + size_t(slots) * a, a, b, down, ab.p,
                     ab.p + size_t(slots) * b, std::min(512, slots * (down ? 1 : 2) * (b / 128))}, arm);
          HIP_OK(hipEventRecord(e1));
          HIP_OK(hipEventSynchronize(e1));
          float dt = 0;
          HIP_OK(hipEventElapsedTime(&dt, e0, e1));
          HIP_OK(hipEventDestroy(e0));
          HIP_OK(hipEventDestroy(e1));
          ms += dt;
          if (rep == 0 && arm == 0 && down == 0) unique += buckets.size();
        }
        t[arm][down].push_back(ms / kRoutes);
      }
    }
  }
  unique /= 2 * kRoutes;  // Arm 0 runs twice in each repetition.
  bytes = unique * in * out * crucible::TileDwords(K) * 4 / 256.0;
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  for (int down : {0, 1}) {
    const double o = med(t[0][down]), n = med(t[1][down]), b = bytes * (down ? 1 : 2);
    std::printf("bench K=%-2d rows=%-2d buckets=%5.1f %-4s old %.4f ms %6.1f GB/s  new %.4f ms %6.1f GB/s  %+.1f%%\n", K, rows,
                unique, down ? "down" : "up", o, b / o / 1e6, n, b / n / 1e6, 100 * (o / n - 1));
  }
}

template <int K>
void All(std::mt19937& rng) {
  for (bool striped : {false, true}) {
    if (striped && !Dsv41ExpertColumn::Supports(K)) continue;
    Parity<K>(256, 128, striped, rng);
    Parity<K>(640, 768, striped, rng);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::mt19937 rng(20261224);
  if (argc > 1 && std::string(argv[1]) == "bench") {
    for (int rows : {2, 4, 6, 12, 24}) {
      Bench<1>(rows, 0.35, rng);
      Bench<15>(rows, 0.35, rng);
      Bench<2>(rows, 0.35, rng);
    }
    return 0;
  }
  All<1>(rng);
  All<15>(rng);
  All<2>(rng);
  All<25>(rng);
  All<3>(rng);
  All<35>(rng);
  All<4>(rng);
  std::printf(failures ? "FAIL: %d groups\n" : "PASS\n", failures);
  return failures != 0;
}
