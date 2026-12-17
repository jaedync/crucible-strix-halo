// Standalone gfx1151 EXL3 decode comparison. See bench/kernels/exl3_sub2_gemv.h for kernel contracts.
#include "common.h"
#include "kernels/exl3_sub2_gemv.h"

#include <bit>
#include <cmath>
#include <string_view>
#include <random>

namespace {
using namespace crucible::sub2;
constexpr int kRows = 65536, kInputs = 16384;
constexpr int kFlushBytes = 64 << 20;
constexpr int kThreads = 256;

__global__ void Flush(uint4* p) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto v = p[i];
  p[i] = make_uint4(v.x + 1, v.y + 2, v.z + 3, v.w + 4);
}

void Evict(uint4* p) {
  constexpr int blocks = kFlushBytes / (sizeof(uint4) * kThreads);
  hipLaunchKernelGGL(Flush, dim3(blocks), dim3(kThreads), 0, nullptr, p);
  HIP_CHECK(hipGetLastError());
}

struct Problem {
  uint32_t* tiles;
  uint32_t* striped;
  uint32_t* wide;
  __half2* x;
  float* y;
  uint4* flush;
  int rows, inputs;

  void Init() {
    HIP_CHECK(hipMalloc(&tiles, size_t(kRows) * kInputs / 4));
    HIP_CHECK(hipMalloc(&striped, size_t(kRows) * kInputs / 4));
    HIP_CHECK(hipMalloc(&wide, size_t(kRows) * kInputs / 4));
    HIP_CHECK(hipMalloc(&x, kInputs * sizeof(__half)));
    HIP_CHECK(hipMalloc(&y, kRows * sizeof(float)));
    HIP_CHECK(hipMalloc(&flush, kFlushBytes));
    HIP_CHECK(hipMemset(flush, 0, kFlushBytes));
  }

  void Fill(int o, int i, unsigned seed) {
    rows = o;
    inputs = i;
    std::mt19937 rng(seed);
    std::vector<uint32_t> data(size_t(o) * i / 16);
    for (auto& word : data) word = rng();
    if (o < kRows) {
      std::fill_n(data.begin(), data.size() / 8, 0u);
      std::fill_n(data.begin() + data.size() / 8, data.size() / 8, ~0u);
    }
    HIP_CHECK(hipMemcpy(tiles, data.data(), data.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    std::vector<__half> act(i);
    for (auto& h : act) h = __float2half((int(rng() % 65536) - 32768) / 32768.f);
    HIP_CHECK(hipMemcpy(x, act.data(), act.size() * sizeof(__half), hipMemcpyHostToDevice));
  }

  void Free() const {
    HIP_CHECK(hipFree(flush));
    HIP_CHECK(hipFree(y));
    HIP_CHECK(hipFree(x));
    HIP_CHECK(hipFree(wide));
    HIP_CHECK(hipFree(striped));
    HIP_CHECK(hipFree(tiles));
  }
};

// Transpose packets once outside the timed decode. The reference always reads the
// original allocation. The three physical layouts have identical byte counts.
template <int K, Mode M>
__global__ void StripePackets(const uint32_t* src, uint32_t* dst, int count) {
  constexpr int words = kChunk * crucible::TileDwords(K);
  const int b = blockIdx.x, c = blockIdx.y, i = threadIdx.x;
  const auto packet = StripeBase(b, count, kWidth<K, M>) + c * StripeWidth(b, gridDim.x, kWidth<K, M>);
  dst[packet * words + i] = src[(size_t(b) * count + c) * words + i];
}

double Elapsed(bench::EventTimer& timer) {
  const double ms = timer.EndMs();
  if (!(ms > 0) || !std::isfinite(ms)) {
    std::fprintf(stderr, "Invalid GPU event time: %g ms\n", ms);
    std::exit(1);
  }
  return ms;
}

template <int K, Mode M>
void Pack(const Problem& p, bool timing) {
  if (p.rows % (16 * kWaves) || p.inputs % (16 * kChunk)) {
    std::fprintf(stderr, "A stripe requires complete waves and packets.\n");
    std::exit(1);
  }
  const int count = p.inputs / (16 * kChunk);
  const dim3 grid(p.rows / 16, count), block(kChunk * crucible::TileDwords(K));
  bench::EventTimer timer;
  std::vector<double> times;
  for (int i = 0; i < (timing ? 9 : 1); ++i) {
    Evict(p.flush);
    timer.Begin();
    hipLaunchKernelGGL((StripePackets<K, M>), grid, block, 0, nullptr, p.tiles,
                       M == Mode::Ahead ? p.wide : p.striped, count);
    HIP_CHECK(hipGetLastError());
    times.push_back(Elapsed(timer));
  }
  if (timing) std::printf("PACK K=%d ms=%.6f\n", K, bench::Median(times));
}

template <int K, Mode M>
void Launch(const Problem& p) {
  const dim3 grid(p.rows / (16 * kWaves));
  const dim3 block(32 * kWaves);
  if constexpr (M == Mode::Probe)
    hipLaunchKernelGGL(Sub2Probe<K>, grid, block, 0, nullptr, p.tiles, p.x, p.y, p.rows, p.inputs);
  else
    hipLaunchKernelGGL((Sub2Chunk<K, M>), grid, block, 0, nullptr,
                       M == Mode::Ahead ? p.wide : Striped(M) ? p.striped : p.tiles, p.x, p.y, p.inputs);
  HIP_CHECK(hipGetLastError());
}

template <int K, Mode M>
std::vector<uint32_t> Output(const Problem& p) {
  HIP_CHECK(hipMemset(p.y, 0xff, p.rows * sizeof(float)));
  Evict(p.flush);
  Launch<K, M>(p);
  std::vector<uint32_t> out(p.rows);
  HIP_CHECK(hipMemcpy(out.data(), p.y, out.size() * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

template <int K, Mode M>
void Check(const Problem& p, const std::vector<uint32_t>& ref, const char* label) {
  const auto out = Output<K, M>(p);
  for (int i = 0; i < p.rows; ++i) {
    if (!std::isfinite(std::bit_cast<float>(ref[i])) || ref[i] != out[i]) {
      std::fprintf(stderr, "FAIL K=%d %s I=%d row=%d ref=%08x got=%08x\n",
                   K, label, p.inputs, i, ref[i], out[i]);
      std::exit(1);
    }
  }
  std::printf("PASS K=%d mode=%s I=%d O=%d bitdiff=0\n", K, label, p.inputs, p.rows);
}

template <int K, Mode M>
void Measure(const Problem& p, const char* label, int pair) {
  constexpr int kSamples = 21;
  const double bytes = double(p.rows) * p.inputs * crucible::TileDwords(K) / 64;
  std::vector<double> times;
  bench::Sampler sampler(4);
  bench::EventTimer timer;
  sampler.Start();
  for (int i = 0; i < kSamples; ++i) {
    Evict(p.flush);
    timer.Begin();
    Launch<K, M>(p);
    times.push_back(Elapsed(timer));
  }
  sampler.Stop();
  // Hardware telemetry spans each whole arm, including the eviction passes.
  if (!(sampler.MeanMhz() > 0 && sampler.MeanWatts() > 0)) {
    std::fprintf(stderr, "Missing GPU telemetry. Check the amdgpu hwmon path in bench/common.h.\n");
    std::exit(1);
  }
  const double ms = bench::Median(times);
  std::printf("RUN K=%d mode=%s pair=%d ms=%.6f GBs=%.3f MHz=%.0f W=%.1f n=%zu\n",
              K, label, pair, ms, bytes / (ms * 1e6), sampler.MeanMhz(), sampler.MeanWatts(), sampler.Count());
}

template <int K, Mode M, Mode Ref>
void Compare(const Problem& p, const char* label) {
  constexpr const char* ref = Ref == Mode::Stripe ? "stripe" : Ref == Mode::Probe ? "probe" :
                              Ref == Mode::Chunk ? "chunk" : "scheduled";
  for (int warm = 0; warm < 40; ++warm) {
    Launch<K, Ref>(p);
    Launch<K, M>(p);
  }
  HIP_CHECK(hipDeviceSynchronize());
  for (int i = 0; i < 8; ++i) {
    if (!(i & 1)) Measure<K, Ref>(p, ref, i);
    Measure<K, M>(p, label, i);
    if (i & 1) Measure<K, Ref>(p, ref, i);
  }
}

template <int K>
void Run(const Problem& p, std::string_view mode, std::string_view option = {}) {
  const bool check = mode == "--check" || mode == "--pmc";
  const auto ref = Output<K, Mode::Probe>(p);
  if (option == "--vs-chunk") Check<K, Mode::Chunk>(p, ref, "chunk");
  if (option == "--vs-scheduled") Check<K, Mode::Scheduled>(p, ref, "scheduled");
  if (option == "--vs-stripe") {
    Pack<K, Mode::Stripe>(p, false);
    Check<K, Mode::Stripe>(p, ref, "stripe");
  }
  auto test = [&]<Mode M>(const char* name) {
    if (!check && mode != name) return;
    if constexpr (M == Mode::Stripe || M == Mode::Ahead) Pack<K, M>(p, !check);
    if constexpr (M == Mode::Fused) {
      if (!check && option != "--vs-stripe") Pack<K, Mode::Stripe>(p, true);
    }
    Check<K, M>(p, ref, name);
    if (check) return;
    if (option == "--vs-stripe") Compare<K, M, Mode::Stripe>(p, name);
    else if (option == "--vs-chunk") Compare<K, M, Mode::Chunk>(p, name);
    else if (option == "--vs-scheduled") Compare<K, M, Mode::Scheduled>(p, name);
    else Compare<K, M, Mode::Probe>(p, name);
  };
  test.template operator()<Mode::Chunk>("chunk");
  test.template operator()<Mode::Paired>("paired");
  test.template operator()<Mode::Dual>("dual");
  test.template operator()<Mode::High>("high");
  test.template operator()<Mode::Table>("table");
  test.template operator()<Mode::Scheduled>("scheduled");
  test.template operator()<Mode::Stripe>("stripe");
  test.template operator()<Mode::Fused>("fused");
  test.template operator()<Mode::Ahead>("ahead");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  const std::string_view option = argc > 2 ? argv[2] : "";
  const bool ablate = argc == 3 && option == "--vs-chunk";
  const bool layout = argc == 3 && option == "--vs-scheduled" && mode == "stripe";
  const bool paired = argc == 3 && option == "--vs-stripe" && (mode == "fused" || mode == "ahead");
  const bool timing = mode == "paired" || mode == "dual" || mode == "high" || mode == "table" ||
                      mode == "scheduled" || mode == "stripe" || mode == "fused" || mode == "ahead";
  const bool control = argc == 2 && (mode == "--check" || mode == "--pmc" || mode == "chunk");
  if (!control && !(timing && (argc == 2 || ablate || layout || paired))) {
    std::fprintf(stderr, "usage: exl3_sub2 --check|--pmc|chunk\n"
                         "       exl3_sub2 paired|dual|high|table|scheduled|stripe|fused|ahead [--vs-chunk]\n"
                         "       exl3_sub2 stripe --vs-scheduled\n"
                         "       exl3_sub2 fused|ahead --vs-stripe\n");
    return 2;
  }
  Problem p{};
  p.Init();
  if (mode == "--check") {
    for (int inputs : {128, 384, 2304, 5120}) {
      p.Fill(2048, inputs, 137 + inputs);
      Run<1>(p, argv[1]);
      Run<15>(p, argv[1]);
      Run<2>(p, argv[1]);
    }
    p.Fill(2304, 5120, 2512);
    Run<1>(p, mode);
    Run<15>(p, mode);
    Run<2>(p, mode);
  }
  p.Fill(kRows, kInputs, 0x21ac);
  Run<1>(p, mode, option);
  Run<15>(p, mode, option);
  Run<2>(p, mode, option);
  p.Free();
}
