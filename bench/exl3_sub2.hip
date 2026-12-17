// Standalone gfx1151 EXL3 decode comparison. See bench/kernels/exl3_sub2_gemv.h for kernel contracts.
#include "common.h"
#include "kernels/exl3_sub2_gemv.h"

#include <bit>
#include <cmath>
#include <cstring>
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
  __half2* x;
  float* y;
  uint4* flush;
  int rows, inputs;

  void Init() {
    HIP_CHECK(hipMalloc(&tiles, size_t(kRows) * kInputs / 4));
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
    HIP_CHECK(hipFree(tiles));
  }
};

template <int K, Mode M>
void Launch(const Problem& p) {
  const dim3 grid(p.rows / (16 * kWaves));
  const dim3 block(32 * kWaves);
  if constexpr (M == Mode::Probe)
    hipLaunchKernelGGL(Sub2Probe<K>, grid, block, 0, nullptr, p.tiles, p.x, p.y, p.rows, p.inputs);
  else
    hipLaunchKernelGGL((Sub2Chunk<K, M>), grid, block, 0, nullptr, p.tiles, p.x, p.y, p.inputs);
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
    const double elapsed = timer.EndMs();
    if (!(elapsed > 0) || !std::isfinite(elapsed)) {
      std::fprintf(stderr, "Invalid GPU event time: %g ms\n", elapsed);
      std::exit(1);
    }
    times.push_back(elapsed);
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
  constexpr const char* ref = Ref == Mode::Probe ? "probe" : "chunk";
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
void Run(const Problem& p, const char* mode, bool vs_chunk = false) {
  const bool pmc = std::strcmp(mode, "--pmc") == 0;
  const bool check = std::strcmp(mode, "--check") == 0;
  const auto ref = Output<K, Mode::Probe>(p);
  if (vs_chunk) Check<K, Mode::Chunk>(p, ref, "chunk");
  auto test = [&]<Mode M>(const char* name) {
    if (check || pmc || std::strcmp(name, mode) == 0) Check<K, M>(p, ref, name);
    if (!check && !pmc && std::strcmp(name, mode) == 0) {
      if (vs_chunk) Compare<K, M, Mode::Chunk>(p, name);
      else Compare<K, M, Mode::Probe>(p, name);
    }
  };
  test.template operator()<Mode::Chunk>("chunk");
  test.template operator()<Mode::Paired>("paired");
  test.template operator()<Mode::Dual>("dual");
  test.template operator()<Mode::High>("high");
  test.template operator()<Mode::Table>("table");
}
}  // namespace

int main(int argc, char** argv) {
  const bool ablate = argc == 3 && !std::strcmp(argv[2], "--vs-chunk");
  const bool timing = argc >= 2 && (!std::strcmp(argv[1], "paired") || !std::strcmp(argv[1], "dual") ||
                                    !std::strcmp(argv[1], "high") || !std::strcmp(argv[1], "table"));
  const bool control = argc == 2 && (!std::strcmp(argv[1], "--check") || !std::strcmp(argv[1], "--pmc") ||
                                     !std::strcmp(argv[1], "chunk"));
  if (!control && !(timing && (argc == 2 || ablate))) {
    std::fprintf(stderr, "usage: exl3_sub2 --check|--pmc|chunk or exl3_sub2 paired|dual|high|table [--vs-chunk]\n");
    return 2;
  }
  Problem p{};
  p.Init();
  if (std::strcmp(argv[1], "--check") == 0) {
    for (int inputs : {128, 384, 2304, 5120}) {
      p.Fill(2048, inputs, 137 + inputs);
      Run<1>(p, argv[1]);
      Run<15>(p, argv[1]);
      Run<2>(p, argv[1]);
    }
  }
  p.Fill(kRows, kInputs, 0x21ac);
  Run<1>(p, argv[1], ablate);
  Run<15>(p, argv[1], ablate);
  Run<2>(p, argv[1], ablate);
  p.Free();
}
