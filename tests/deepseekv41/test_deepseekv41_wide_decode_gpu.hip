// GPU checks for the wide decode kernels (wide_decode.h) and the linear expert grouping. Each projection of 7 to 63
// rows must match the one-row decode kernel within FP32 rounding, must give a row the same bits in every batch, and
// must write only its own rows.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/model/deepseekv41/gpu_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible::deepseekv41;

namespace crucible::deepseekv41 {
// The vision unit calls this test's dispatch in place of the full kernel unit.
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream, size_t part_cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round_bf16, exact_mode, xh_scratch, part_scratch, dst, stream, part_cap);
}
}  // namespace crucible::deepseekv41

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr int kMaxRows = 63;
constexpr float kGuard = 12345.0f;

template <class T>
std::vector<T> Download(const T* src, size_t n, hipStream_t stream) {
  std::vector<T> host(n);
  HIP_OK(hipMemcpyWithStream(host.data(), src, n * sizeof(T), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  return host;
}

// Embedding-like inputs: three-bit fractions times a power of two, so the FP16 input copy is exact.
std::vector<float> Inputs(int rows, int width, std::mt19937& rng, int exponent = 0) {
  std::vector<float> x(static_cast<size_t>(rows) * width);
  for (auto& v : x) {
    const int fraction = static_cast<int>(rng() % 31) - 15;
    v = std::ldexp(static_cast<float>(fraction), exponent - 4 - static_cast<int>(rng() % 3));
  }
  return x;
}

Dsv41DeviceLinear RandomExl3(Dsv41DeviceArena& a, int in, int out, int k, std::mt19937& rng) {
  std::vector<uint32_t> tiles(static_cast<size_t>(in / 16) * (out / 16) * crucible::TileDwords(k));
  for (auto& v : tiles) v = rng();
  std::vector<__half> is(in), os(out);
  std::uniform_real_distribution<float> scale(0.05f, 0.25f);
  for (auto& v : is) v = __float2half(scale(rng));
  for (auto& v : os) v = __float2half(scale(rng));
  Dsv41DeviceLinear lin;
  lin.in_dim = in;
  lin.out_dim = out;
  lin.exl3_k = k;
  lin.tiles = a.UploadVector(tiles);
  lin.in_scale = a.UploadVector(is);
  lin.out_scale = a.UploadVector(os);
  return lin;
}

// Root mean square difference over the root mean square of the reference, for each row.
double WorstRowError(const std::vector<float>& ref, const std::vector<float>& got, int rows, int width) {
  double worst = 0;
  for (int r = 0; r < rows; ++r) {
    double num = 0, den = 0;
    for (int c = 0; c < width; ++c) {
      const size_t i = static_cast<size_t>(r) * width + c;
      const double d = static_cast<double>(got[i]) - ref[i];
      num += d * d;
      den += static_cast<double>(ref[i]) * ref[i];
    }
    worst = std::max(worst, std::sqrt(num / den));
  }
  return worst;
}

// Runs project(src, rows, dst) at many row counts against the one-row result and a shifted batch.
template <class Project>
void CheckRows(const char* name, int in, int out, std::mt19937& rng, Dsv41DeviceArena& a, hipStream_t stream,
               std::initializer_list<int> counts, Project&& project, int exponent = 0) {
  const float* x = a.UploadVector(Inputs(kMaxRows, in, rng, exponent));
  float* y = a.UploadVector(std::vector<float>(static_cast<size_t>(kMaxRows + 1) * out));
  for (int r = 0; r < kMaxRows; ++r) project(x + static_cast<size_t>(r) * in, 1, y + static_cast<size_t>(r) * out);
  const auto ref = Download(y, static_cast<size_t>(kMaxRows) * out, stream);
  std::vector<float> wide;
  for (int rows : counts) {
    const std::vector<float> guard(static_cast<size_t>(kMaxRows + 1) * out, kGuard);
    HIP_OK(hipMemcpyWithStream(y, guard.data(), guard.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    project(x, rows, y);
    const auto got = Download(y, guard.size(), stream);
    const double err = WorstRowError(ref, got, rows, out);
    if (!(err < 3e-5)) std::fprintf(stderr, "  %s rows=%d error %.3e\n", name, rows, err);
    CHECK(err < 3e-5);
    CHECK(std::all_of(got.begin() + static_cast<ptrdiff_t>(rows) * out, got.end(), [](float v) { return v == kGuard; }));
    if (wide.empty()) wide = got;  // The first count is the largest.
    CHECK(std::memcmp(got.data(), wide.data(), static_cast<size_t>(rows) * out * sizeof(float)) == 0);
  }
  // Rows 5 to 15 of the batch become rows 0 to 10: the bits must not depend on the position.
  project(x + static_cast<size_t>(5) * in, 11, y);
  const auto moved = Download(y, static_cast<size_t>(11) * out, stream);
  CHECK(std::memcmp(moved.data(), wide.data() + static_cast<size_t>(5) * out, moved.size() * sizeof(float)) == 0);
}

void TestWideExl3(hipStream_t stream) {
  struct Shape { int in, out; };
  std::mt19937 rng(1222);
  for (int k : {4, 5, 6}) {
    for (const Shape s : {Shape{5120, 1280}, Shape{2304, 5120}, Shape{8192, 5120}, Shape{1280, 32768}, Shape{5120, 512}}) {
      Dsv41DeviceArena a(256u << 20);
      const auto lin = RandomExl3(a, s.in, s.out, k, rng);
      __half* xh = a.UploadVector(std::vector<__half>(static_cast<size_t>(kMaxRows) * s.in));
      const size_t cap = 20u * 32u * 5120u;
      float* part = a.UploadVector(std::vector<float>(std::max(cap, static_cast<size_t>(32) * s.out)));
      for (size_t part_cap : {std::max(cap, static_cast<size_t>(32) * s.out), size_t{0}}) {
        CheckRows("exl3", s.in, s.out, rng, a, stream, {63, 48, 38, 35, 33, 32, 31, 24, 17, 16, 15, 8, 7},
                  [&](const float* x, int rows, float* y) {
                    gpu_detail::RunDeviceLinear(lin, x, rows, false, false, xh, part, y, stream, part_cap);
                  });
      }
    }
  }
}

void TestWideWoA(hipStream_t stream) {
  constexpr auto g = kDeepseekV41Flash;
  std::mt19937 rng(1223);
  for (int k : {5, 6}) {
    Dsv41DeviceArena a(256u << 20);
    std::vector<Dsv41DeviceLinear> groups;
    for (int i = 0; i < g.o_groups; ++i) groups.push_back(RandomExl3(a, g.OGroupInDim(), g.o_lora_rank, k, rng));
    const auto* d_groups = a.UploadVector(groups);
    const int in = g.OGroupInDim() * g.o_groups, out = g.o_lora_rank * g.o_groups;
    float* xh = a.UploadVector(std::vector<float>(static_cast<size_t>(kMaxRows) * in / 2));
    const size_t cap = static_cast<size_t>(4) * 32 * out;
    float* part = a.UploadVector(std::vector<float>(cap));
    for (size_t part_cap : {cap, size_t{0}}) {
      // wo_a rounds to BF16, so compare the bits of batches and allow one BF16 step against the one-row result.
      const float* x = a.UploadVector(Inputs(kMaxRows, in, rng));
      float* y = a.UploadVector(std::vector<float>(static_cast<size_t>(kMaxRows) * out));
      auto run = [&](int first, int rows) {
        gpu_detail::RunWoAGroupsGpu(groups, d_groups, k, g, rows, false, const_cast<float*>(x) + static_cast<size_t>(first) * in,
                                    xh, part, part_cap, y, stream);
        return Download(y, static_cast<size_t>(rows) * out, stream);
      };
      std::vector<float> ref;
      for (int r = 0; r < 32; ++r) {
        const auto one = run(r, 1);
        ref.insert(ref.end(), one.begin(), one.end());
      }
      const auto wide = run(0, kMaxRows);
      const double err = WorstRowError(ref, wide, 32, out);
      if (!(err < 1e-3)) std::fprintf(stderr, "  wo_a K=%d error %.3e\n", k, err);
      CHECK(err < 1e-3);
      for (int rows : {7, 16, 17, 24, 32, 33, 35, 48}) {
        const auto got = run(0, rows);
        CHECK(std::memcmp(got.data(), wide.data(), static_cast<size_t>(rows) * out * sizeof(float)) == 0);
      }
      const auto moved = run(5, 11);
      CHECK(std::memcmp(moved.data(), wide.data() + static_cast<size_t>(5) * out, moved.size() * sizeof(float)) == 0);
    }
  }
}

void TestWideF16(hipStream_t stream) {
  constexpr int in = 6144, out = 5120;
  std::mt19937 rng(1224);
  Dsv41DeviceArena a(256u << 20);
  std::vector<__half> w(static_cast<size_t>(in) * out);
  std::normal_distribution<float> dist(0.0f, 0.02f);
  for (auto& v : w) v = __float2half(dist(rng));
  Dsv41DeviceLinear lin;
  lin.in_dim = in;
  lin.out_dim = out;
  lin.exl3_k = -1;  // Dense F16.
  lin.weight_f16 = a.UploadVector(w);
  __half* xh = a.UploadVector(std::vector<__half>(static_cast<size_t>(kMaxRows) * in));
  // The second pass has inputs from 2^-19 to 2^-13. Most of them are subnormal in FP16.
  for (int exponent : {0, -13}) {
    CheckRows("f16", in, out, rng, a, stream, {63, 48, 34, 33, 32, 24, 17, 16, 8, 7, 6, 2},
              [&](const float* x, int rows, float* y) {
                gpu_detail::RunDeviceLinear(lin, x, rows, false, false, xh, nullptr, y, stream, 0, /*fp16_input=*/true);
              }, exponent);
  }
}

struct HostBucket {
  int expert;
  std::vector<int> slots;
  bool operator==(const HostBucket&) const = default;
};

// The definition: a slot joins the first bucket of its expert that has room.
std::vector<HostBucket> GroupSlots(const std::vector<int>& ids, int cap) {
  std::vector<HostBucket> out;
  for (int s = 0; s < static_cast<int>(ids.size()); ++s) {
    if (ids[s] < 0) continue;
    auto it = std::find_if(out.begin(), out.end(), [&](const HostBucket& b) {
      return b.expert == ids[s] && static_cast<int>(b.slots.size()) < cap;
    });
    if (it == out.end()) it = out.insert(out.end(), HostBucket{ids[s], {}});
    it->slots.push_back(s);
  }
  return out;
}

void TestGrouping(hipStream_t stream) {
  std::mt19937 rng(1225);
  Dsv41DeviceArena a(16u << 20);
  auto* ids = a.UploadVector(std::vector<int>(kDsv41GroupSlots));
  auto* buckets = a.UploadVector(std::vector<Dsv41MoeSmallBucket>(kDsv41GroupSlots));
  auto* count = a.UploadVector(std::vector<int>(1));
  for (int trial = 0; trial < 300; ++trial) {
    const int slots = trial < 4 ? kDsv41GroupSlots : 1 + static_cast<int>(rng() % kDsv41GroupSlots);
    const int experts = trial == 0 ? 1 : trial == 1 ? kDsv41GroupExperts : 1 + static_cast<int>(rng() % 384);
    const int cap = trial % 2 ? 6 : 8;
    std::vector<int> host(slots);
    for (auto& e : host) e = rng() % 16 == 0 ? -1 : static_cast<int>(rng() % experts);
    HIP_OK(hipMemcpyWithStream(ids, host.data(), host.size() * sizeof(int), hipMemcpyHostToDevice, stream));
    hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, ids, slots, buckets, count, cap);
    gpu_detail::CheckLaunch("Group");
    const int n = Download(count, 1, stream)[0];
    const auto raw = Download(buckets, kDsv41GroupSlots, stream);
    std::vector<HostBucket> got;
    for (int b = 0; b < n; ++b) got.push_back({raw[b].expert_id, {raw[b].slots, raw[b].slots + raw[b].count}});
    CHECK(got == GroupSlots(host, cap));
  }
}

// 64 rows of six experts: the shared-read kernel must equal the per-slot kernel bit for bit.
void TestWideExperts(hipStream_t stream) {
  constexpr int slots = kDsv41GroupSlots, in = 1536, out = 768, experts = 24;
  std::mt19937 rng(1226);
  Dsv41DeviceArena a(256u << 20);
  auto run = [&]<int K>() {
    std::vector<Dsv41DeviceExpert> host;
    for (int e = 0; e < experts; ++e) {
      host.push_back({RandomExl3(a, in, out, K, rng), RandomExl3(a, in, out, K, rng), RandomExl3(a, in, out, K, rng)});
    }
    const auto* d_experts = a.UploadVector(host);
    std::vector<int> route(slots);
    for (auto& e : route) e = static_cast<int>(rng() % experts);
    auto* ids = a.UploadVector(route);
    auto* buckets = a.UploadVector(std::vector<Dsv41MoeSmallBucket>(slots));
    auto* count = a.UploadVector(std::vector<int>(1));
    std::vector<__half> x(static_cast<size_t>(slots) * in);
    for (auto& v : x) v = __float2half((static_cast<int>(rng() % 1024) - 512) / 1024.0f);
    const auto* xh = a.UploadVector(x);
    const size_t n = static_cast<size_t>(2) * slots * out;
    float* pa = a.UploadVector(std::vector<float>(n));
    float* pb = a.UploadVector(std::vector<float>(n));
    const dim3 grid(out / 128, 4, slots);
    hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<K>, grid, dim3(256), 0, stream, d_experts, ids, slots, xh, xh, in, out,
                       2, 0, pa, pb);
    const auto ra = Download(pa, n, stream), rb = Download(pb, n, stream);
    HIP_OK(hipMemsetAsync(pa, 0xff, n * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(pb, 0xff, n * sizeof(float), stream));
    hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, ids, slots, buckets, count);
    hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<K>, grid, dim3(256), 0, stream, d_experts, buckets, count, slots, xh,
                       xh, in, out, 2, 0, pa, pb);
    gpu_detail::CheckLaunch("WideExperts");
    CHECK(std::memcmp(ra.data(), Download(pa, n, stream).data(), n * sizeof(float)) == 0);
    CHECK(std::memcmp(rb.data(), Download(pb, n, stream).data(), n * sizeof(float)) == 0);
  };
  for (int k : {1, 15, 2, 25, 3}) gpu_detail::DispatchFastMoe(k, run);
}

// The routed layer at the Flash shape, which selects the production expert kernels. The router reads one input
// column for each expert, so its logits are exact in every batch.
void TestFlashRoutes(hipStream_t stream) {
  constexpr int experts = 16, max_rows = 63;
  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Flash;
  const auto& g = cfg.geom;
  const int H = g.hidden_size, I = g.moe_intermediate_size;
  std::mt19937 rng(1227);
  Dsv41DeviceWorkspace ws;
  ws.Init(cfg, 64, 128);
  for (int k : {1, 15, 2, 25, 3}) {  // 15 and 25 are K=1.5 and K=2.5.
    Dsv41DeviceArena a(512u << 20);
    std::vector<Dsv41DeviceExpert> host;
    for (int e = 0; e < experts; ++e) {
      host.push_back({RandomExl3(a, H, I, k, rng), RandomExl3(a, I, H, k, rng), RandomExl3(a, H, I, k, rng)});
    }
    const auto* device = a.UploadVector(host);
    std::vector<float> router(static_cast<size_t>(experts) * H);
    for (int e = 0; e < experts; ++e) router[static_cast<size_t>(e) * H + e] = 1.0f;
    Dsv41DeviceLinear gate;
    gate.in_dim = H;
    gate.out_dim = experts;
    gate.weight_f32 = a.UploadVector(router);
    const float* bias = a.UploadVector(std::vector<float>(experts));
    const float* x = a.UploadVector(Inputs(max_rows, H, rng));
    const auto widths = Dsv41MoeWidths::Detect(host);
    auto run = [&](int first, int rows, int skip) {
      gpu_detail::RunDeviceMoeSublayer(gate, bias, nullptr, device, host, true, false, widths, {}, experts,
                                       g.num_experts_per_tok, false, g, 0, x + static_cast<size_t>(first) * H, nullptr,
                                       rows, false, ws, ws.sub_out, stream, nullptr, skip);
      return Download(ws.sub_out, static_cast<size_t>(rows - skip) * H, stream);
    };
    std::vector<float> ref;
    for (int r = 0; r < max_rows; ++r) {
      const auto one = run(r, 1, 0);
      ref.insert(ref.end(), one.begin(), one.end());
    }
    const auto wide = run(0, max_rows, 0);
    const double err = WorstRowError(ref, wide, max_rows, H);
    // Each stage rounds to BF16, so allow a few BF16 steps against the one-row kernels.
    if (!(err < 1e-2)) std::fprintf(stderr, "  routes K=%d error %.3e\n", k, err);
    CHECK(err < 1e-2);
    CHECK(std::any_of(wide.begin(), wide.end(), [](float v) { return v != 0.0f; }));
    for (int rows : {2, 6, 8, 9, 20, 32, 48, max_rows}) {
      const auto got = run(0, rows, 0);
      CHECK(std::memcmp(got.data(), wide.data(), got.size() * sizeof(float)) == 0);
      // The compact last route of a short append must keep the bits of its full batch.
      const auto last = run(0, rows, rows - 1);
      CHECK(std::memcmp(last.data(), wide.data() + static_cast<size_t>(rows - 1) * H, last.size() * sizeof(float)) == 0);
    }
  }
}

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  TestGrouping(stream);
  TestWideExperts(stream);
  TestFlashRoutes(stream);
  TestWideF16(stream);
  TestWideWoA(stream);
  TestWideExl3(stream);
  HIP_OK(hipStreamDestroy(stream));
  if (g_failures != 0) {
    std::fprintf(stderr, "test_deepseekv41_wide_decode_gpu: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_wide_decode_gpu: PASS\n");
  return 0;
}
