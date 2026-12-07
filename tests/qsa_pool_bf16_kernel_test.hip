// GPU check of the QSA indexer pool storage (engine/layers/cache_storage.h, CRUCIBLE_QSA_POOL_BF16).
// Built with BF16 on by default; -DCRUCIBLE_QSA_POOL_BF16=0 builds the FP32 arm of the same checks.
//   1. QsaPoolStore writes the round-to-nearest-even value of every (block, dim) at QsaPoolOffset (the pool kernels'
//      only store), and QsaWritePoolCapture gives those values in the FP32 capture layout.
//   2. Every score kernel that reads the pool gives the bits of a CPU reference with the kernels' arithmetic (serial
//      dimension-order fmaf chain per head in FP32, ReLU, head sum, scale) over the stored keys: LaunchQsaScore
//      (QsaScoreRowsKernel R = 1..8, QsaScoreKernel R = 9), the prefill exact kernels (plain loads and buffer loads),
//      the SGPR kernel and the fused score-top kernel (captured scores).
//   --bench CTX R REPS: median time of LaunchQsaScore at context CTX with R rows (ABAB against the other build).
//   --variants CTX R REPS (R 1, 2, 4 or 8): load-schedule variants of the score kernel (ScoreRowsVariant), each checked
//      bit-equal to LaunchQsaScore, then timed interleaved (VARIANT lines).
// Build: hipcc -O3 -std=c++20 --offload-arch=gfx1151 -o build/tests/qsa_pool_bf16_kernel_test tests/qsa_pool_bf16_kernel_test.hip
#ifndef CRUCIBLE_QSA_POOL_BF16
#define CRUCIBLE_QSA_POOL_BF16 1
#endif
#include "../engine/layers/kernels/prefill_qsa_select.h"
#include "../engine/layers/qsa_capture.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace crucible;
using namespace crucible::prefill;

namespace {

int failures = 0;
void Check(bool ok, const std::string& what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

template <class T> struct Dev {
  T* p = nullptr; size_t n;
  explicit Dev(size_t count) : n(count) { HIP_OK(hipMalloc(&p, n * sizeof(T))); HIP_OK(hipMemset(p, 0, n * sizeof(T))); }
  ~Dev() { HIP_OK(hipFree(p)); }
  Dev(const Dev&) = delete;
  void Put(const std::vector<T>& v) { HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

uint16_t HostBits(float x) { return FloatToBf16Rne(x); }
float HostValue(QsaPoolElem e) {
#if CRUCIBLE_QSA_POOL_BF16
  return Bf16ToFloat(e.bits);
#else
  return e;
#endif
}
QsaPoolElem HostElem(float x) {
#if CRUCIBLE_QSA_POOL_BF16
  return QsaPoolBf16{HostBits(x)};
#else
  return x;
#endif
}

// Keys: unit Gaussians, with a few large values (2^20 scale, beyond FP16) and exact BF16 ties.
std::vector<float> Keys(int blocks, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> k((size_t)blocks * 128);
  for (auto& x : k) x = g(rng);
  for (size_t i = 0; i < k.size(); i += 4099) k[i] *= 1048576.f;
  for (size_t i = 7; i < k.size(); i += 8191) k[i] = 1.f + 1.f / 256;  // halfway between two BF16 values
  return k;
}

__global__ void StoreKernel(QsaPoolElem* pool, const float* keys, int blocks) {
  const int b = blockIdx.x, d = threadIdx.x;
  if (b < blocks && d < 128) QsaPoolStore(pool, b, d, keys[(size_t)b * 128 + d]);
}

void StoreTest() {
  const int blocks = 4096 + 17, ctx = blocks * 4;
  const auto keys = Keys(blocks, 1);
  Dev<float> k(keys.size());
  k.Put(keys);
  Dev<QsaPoolElem> pool(QsaPoolElems(ctx));
  StoreKernel<<<blocks, 128>>>(pool.p, k.p, blocks);
  HIP_OK(hipGetLastError());
  const auto got = pool.Get();
  size_t bad = 0;
  for (int b = 0; b < blocks; ++b)
    for (int d = 0; d < 128; ++d) {
      const float want = HostValue(HostElem(keys[(size_t)b * 128 + d]));
      bad += std::memcmp(&want, &(const float&)HostValue(got[QsaPoolOffset(b, d)]), 4) != 0;
    }
  Check(bad == 0, "QsaPoolStore: " + std::to_string(bad) + " elements differ from the host rounding");
  char dir[] = "/tmp/qsa_pool_capture_XXXXXX";
  Check(mkdtemp(dir) != nullptr, "capture temp dir");
  const std::string path = std::string(dir) + "/pool.f32";
  QsaWritePoolCapture(path, pool.p, ctx);
  std::ifstream f(path, std::ios::binary);
  std::vector<float> cap(QsaPoolElems(ctx));
  Check(bool(f.read(reinterpret_cast<char*>(cap.data()), cap.size() * 4)), "capture size");
  bad = 0;
  for (int b = 0; b < blocks; ++b)
    for (int d = 0; d < 128; ++d) bad += cap[QsaPoolOffsetOf<false>(b, d)] != HostValue(got[QsaPoolOffset(b, d)]);
  Check(bad == 0, "QsaWritePoolCapture: " + std::to_string(bad) + " values differ");
  std::remove(path.c_str());
  rmdir(dir);
  std::printf("store and capture: %d blocks checked\n", blocks);
}

struct Case {
  int pos0, R;
  std::vector<QsaPoolElem> pool;
  std::vector<float> idx;
  int nb() const { return (pos0 + R) / 4; }
};

Case MakeCase(int pos0, int R, uint32_t seed) {
  Case c{pos0, R, {}, {}};
  const int blocks = c.nb();
  const auto keys = Keys(blocks, seed);
  c.pool.assign(QsaPoolElems(pos0 + R), HostElem(0.f));
  for (int b = 0; b < blocks; ++b)
    for (int d = 0; d < 128; ++d) c.pool[QsaPoolOffset(b, d)] = HostElem(keys[(size_t)b * 128 + d]);
  std::mt19937 rng(seed + 99);
  std::normal_distribution<float> g(0.f, 1.f);
  c.idx.resize((size_t)R * kQsaIdxWidth);
  for (auto& x : c.idx) x = g(rng);
  return c;
}

// The reference score of row r, block b: the kernels' arithmetic over the stored key values.
float RefScore(const Case& c, int r, int b) {
  float d[4] = {};
  const float* q = c.idx.data() + (size_t)r * kQsaIdxWidth;
  for (int i = 0; i < 128; ++i) {
    const float k = HostValue(c.pool[QsaPoolOffset(b, i)]);
    for (int h = 0; h < 4; ++h) d[h] = std::fma(q[h * 128 + i], k, d[h]);
  }
  float s = std::max(d[0], 0.f);
  s += std::max(d[1], 0.f); s += std::max(d[2], 0.f); s += std::max(d[3], 0.f);
  return s * 0.08838834764831845f;
}

// The selection outputs (sel, nsel) are bound too: the score-top path writes them after the scores.
struct Bound {
  Dev<QsaPoolElem> pool; Dev<float> idx, scores; Dev<int> sel, nsel; QsaArgs a{};
  explicit Bound(const Case& c)
      : pool(c.pool.size()), idx(c.idx.size()), scores((size_t)c.R * std::max(c.nb(), 1)),
        sel((size_t)c.R * kSelBlocks), nsel(c.R) {
    pool.Put(c.pool); idx.Put(c.idx);
    a.idx = idx.p; a.c.ik_pool = pool.p; a.scores = scores.p; a.sstride = std::max(c.nb(), 1);
    a.sel = sel.p; a.nsel = nsel.p;
    a.pos0 = c.pos0; a.R = c.R;
  }
};

void Compare(const Case& c, const std::vector<float>& got, int sstride, const std::string& name) {
  size_t bad = 0, checked = 0;
  for (int r = 0; r < c.R; ++r) {
    const int nb = (c.pos0 + r + 1) / 4;
    if (nb <= kSelBlocks) continue;
    for (int b = 0; b < nb; ++b) {
      const float want = RefScore(c, r, b), have = got[(size_t)r * sstride + b];
      bad += std::memcmp(&want, &have, 4) != 0;
      ++checked;
    }
  }
  Check(checked > 0, name + ": nothing checked");
  Check(bad == 0, name + ": " + std::to_string(bad) + " of " + std::to_string(checked) + " scores differ from the reference");
  std::printf("%-44s pos0 %7d R %3d: %zu scores bit-equal\n", name.c_str(), c.pos0, c.R, checked - bad);
}

void DecodeTest() {
  for (int R = 1; R <= 9; ++R) {
    const int pos0 = R == 1 || R == 8 ? 1048576 - R : 65536 + 3 * R;
    const auto c = MakeCase(pos0, R, 10 + R);
    Bound d(c);
    LaunchQsaScore(d.a);
    HIP_OK(hipGetLastError());
    Compare(c, d.scores.Get(), d.a.sstride, R <= 8 ? "QsaScoreRowsKernel" : "QsaScoreKernel");
  }
}

void PrefillTest() {
  const auto c = MakeCase(40960 + 5, 67, 31);  // R not a multiple of any row tile; nb above kQsaCandidates
  {
    Bound d(c);
    LaunchQsaPrefillScores(d.a);
    Compare(c, d.scores.Get(), d.a.sstride, "QsaPrefillExactScoreKernel<4,4,8>");
  }
  {
    Bound d(c);
    LaunchQsaPrefillScores<4, 8, 2, true, true>(d.a);
    Compare(c, d.scores.Get(), d.a.sstride, "QsaPrefillExactScoreKernel<4,8,2,buf,rows>");
  }
  {
    Bound d(c);
    Dev<float> qt(QsaQueryTileFloats(c.R));
    LaunchQsaPrefillSgprScores<8, 4>(d.a, qt.p);
    Compare(c, d.scores.Get(), d.a.sstride, "QsaPrefillSgprScoreKernel<8,4>");
  }
  {
    Bound d(c);
    Check(c.nb() > kQsaCandidates && c.nb() <= kQsaTopMaxBlocks, "score-top case shape");
    Dev<float> scratch((size_t)c.R * kQsaCandidates * 2 + 1024);
    LaunchQsaPrefillScoreTop<2, 4, true, true>(d.a, scratch.p);
    Compare(c, d.scores.Get(), d.a.sstride, "QsaPrefillScoreTopKernel<2,4,capture,buf>");
  }
  HIP_OK(hipGetLastError());
}

int Bench(int ctx, int R, int reps) {
  const auto c = MakeCase(ctx - R, R, 77);
  Bound d(c);
  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&stop));
  std::vector<float> samples;
  for (int t = 0; t < 7; ++t) {
    HIP_OK(hipEventRecord(start));
    for (int i = 0; i < reps; ++i) LaunchQsaScore(d.a);
    HIP_OK(hipEventRecord(stop)); HIP_OK(hipEventSynchronize(stop));
    float ms = 0;
    HIP_OK(hipEventElapsedTime(&ms, start, stop));
    if (t) samples.push_back(ms * 1000.f / reps);  // the first trial warms clocks and caches
  }
  std::sort(samples.begin(), samples.end());
  const double us = samples[samples.size() / 2];
  const double gbps = double(QsaPoolBytes(ctx)) / (us * 1e3);
  std::printf("BENCH pool=%s ctx=%d R=%d us=%.2f pool_GBps=%.1f\n", kQsaPoolBf16 ? "bf16" : "fp32", ctx, R, us, gbps);
  return 0;
}

// Score-kernel variants for the BF16 bandwidth follow-up (agy-advise, 2026-12-06): the arithmetic of
// QsaScoreRowsKernel (serial dimension-order fmaf chain per row and head, ReLU, head sum, scale), with other load
// schedules. PF: dims per prefetch stage (the engine uses 32; BF16 then has 16 words in flight per thread, FP32 32).
// Early: issue the first stage before the LDS fill of the query. BPT: blocks per thread (the grid shrinks by BPT).
// Each variant must give the bits of LaunchQsaScore.
template <int R, int PF, bool Early, int BPT>
__global__ void __launch_bounds__(256) ScoreRowsVariant(QsaArgs a) {
  constexpr int DW = kQsaPoolDimsPerWord, NW = PF / DW;
  static_assert(128 % PF == 0 && PF % DW == 0 && BPT >= 1);
  const int nb_max = (a.pos0 + R) / 4;
  if (nb_max <= kSelBlocks) return;
  const int b0 = blockIdx.x * 256 * BPT + threadIdx.x;
  __shared__ float iq[R][512];
  QsaPoolWord cur[BPT][NW], nxt[BPT][NW];
  // A block past the end loads the last block (inside the pool) and stores nothing.
  auto load = [&](QsaPoolWord (&w)[BPT][NW], int dim) {
#pragma unroll
    for (int t = 0; t < BPT; ++t)
#pragma unroll
      for (int j = 0; j < NW; ++j) w[t][j] = QsaPoolLoadWord(a.c.ik_pool, min(b0 + t * 256, nb_max - 1), dim + j * DW);
  };
  if constexpr (Early) if (b0 < nb_max) load(cur, 0);
  for (int i = threadIdx.x; i < R * 512; i += 256) iq[i / 512][i % 512] = a.idx[(size_t)(i / 512) * kQsaIdxWidth + i % 512];
  __syncthreads();
  if (b0 >= nb_max) return;
  if constexpr (!Early) load(cur, 0);
  float d[BPT][R][4] = {};
#pragma unroll 1
  for (int tile = 0; tile < 128; tile += PF) {
    if (tile + PF < 128) load(nxt, tile + PF);
#pragma unroll
    for (int j = 0; j < PF; ++j) {
      const int i = tile + j;
#pragma unroll
      for (int t = 0; t < BPT; ++t) {
        const float k = QsaPoolWordDim(cur[t][j / DW], j % DW);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          d[t][r][0] = fmaf(iq[r][i], k, d[t][r][0]); d[t][r][1] = fmaf(iq[r][128 + i], k, d[t][r][1]);
          d[t][r][2] = fmaf(iq[r][256 + i], k, d[t][r][2]); d[t][r][3] = fmaf(iq[r][384 + i], k, d[t][r][3]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < BPT; ++t)
#pragma unroll
      for (int j = 0; j < NW; ++j) cur[t][j] = nxt[t][j];
  }
#pragma unroll
  for (int t = 0; t < BPT; ++t)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int b = b0 + t * 256, nb = (a.pos0 + r + 1) / 4;
      if (nb <= kSelBlocks || b >= nb) continue;
      float s = fmaxf(d[t][r][0], 0.f);
      s += fmaxf(d[t][r][1], 0.f); s += fmaxf(d[t][r][2], 0.f); s += fmaxf(d[t][r][3], 0.f);
      a.scores[(size_t)r * a.sstride + b] = s * 0.08838834764831845f;
    }
}

struct Variant { const char* name; void (*launch)(QsaArgs); };
template <int R, int PF, bool Early, int BPT> void LaunchVariant(QsaArgs a) {
  const int nb = (a.pos0 + a.R) / 4, grid = (nb + 256 * BPT - 1) / (256 * BPT);
  ScoreRowsVariant<R, PF, Early, BPT><<<grid, 256>>>(a);
}
template <int R> std::vector<Variant> Variants() {
  std::vector<Variant> v{{"engine", [](QsaArgs a) { LaunchQsaScore(a); }},
                         {"pf32", LaunchVariant<R, 32, false, 1>},   // the engine schedule in this template (control)
                         {"pf64", LaunchVariant<R, 64, false, 1>},
                         {"pf32-early", LaunchVariant<R, 32, true, 1>},
                         {"pf64-early", LaunchVariant<R, 64, true, 1>},
                         {"pf16-bpt2-early", LaunchVariant<R, 16, true, 2>}};
  // R = 8 with 2 blocks of 32 dims per thread needs more than 256 VGPR (15 spilled on ROCm 7.2.4): not a candidate.
  if constexpr (R < 8) {
    v.push_back({"pf32-bpt2", LaunchVariant<R, 32, false, 2>});
    v.push_back({"pf32-bpt2-early", LaunchVariant<R, 32, true, 2>});
  }
  return v;
}

// --variants CTX R REPS: each variant's scores against LaunchQsaScore (bit-equal), then the median time of each,
// interleaved per trial so clock drift hits all variants alike.
int VariantBench(int ctx, int R, int reps) {
  const auto vs = R == 1 ? Variants<1>() : R == 2 ? Variants<2>() : R == 4 ? Variants<4>() : R == 8 ? Variants<8>()
                                                                                          : std::vector<Variant>{};
  if (vs.empty()) { std::fprintf(stderr, "--variants: R must be 1, 2, 4 or 8\n"); return 2; }
  const auto c = MakeCase(ctx - R, R, 77);
  Bound d(c);
  LaunchQsaScore(d.a);
  const auto want = d.scores.Get();
  std::vector<std::vector<float>> samples(vs.size());
  for (size_t v = 0; v < vs.size(); ++v) {
    HIP_OK(hipMemset(d.scores.p, 0xff, d.scores.n * sizeof(float)));
    vs[v].launch(d.a);
    HIP_OK(hipGetLastError());
    const auto got = d.scores.Get();
    size_t bad = 0;
    for (int r = 0; r < R; ++r) {
      const int nb = (c.pos0 + r + 1) / 4;
      for (int b = 0; b < nb; ++b) bad += std::memcmp(&want[(size_t)r * d.a.sstride + b], &got[(size_t)r * d.a.sstride + b], 4) != 0;
    }
    Check(bad == 0, std::string("variant ") + vs[v].name + ": " + std::to_string(bad) + " scores differ from LaunchQsaScore");
    std::printf("VARIANT_EQ %s ctx=%d R=%d bad=%zu\n", vs[v].name, ctx, R, bad);
  }
  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&stop));
  for (int t = 0; t < 9; ++t)
    for (size_t v = 0; v < vs.size(); ++v) {
      HIP_OK(hipEventRecord(start));
      for (int i = 0; i < reps; ++i) vs[v].launch(d.a);
      HIP_OK(hipEventRecord(stop)); HIP_OK(hipEventSynchronize(stop));
      float ms = 0;
      HIP_OK(hipEventElapsedTime(&ms, start, stop));
      if (t) samples[v].push_back(ms * 1000.f / reps);
    }
  for (size_t v = 0; v < vs.size(); ++v) {
    auto s = samples[v];
    std::sort(s.begin(), s.end());
    const double us = s[s.size() / 2];
    std::printf("VARIANT pool=%s name=%s ctx=%d R=%d us=%.2f min=%.2f max=%.2f pool_GBps=%.1f\n",
                kQsaPoolBf16 ? "bf16" : "fp32", vs[v].name, ctx, R, us, s.front(), s.back(),
                double(QsaPoolBytes(ctx)) / (us * 1e3));
  }
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 5 && std::string(argv[1]) == "--bench") return Bench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
  if (argc == 5 && std::string(argv[1]) == "--variants")
    return VariantBench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
  std::printf("pool layout: %s\n", kQsaPoolBf16 ? "BF16" : "FP32");
  StoreTest();
  DecodeTest();
  PrefillTest();
  if (failures) { std::fprintf(stderr, "qsa_pool_bf16_kernel_test: %d FAILED\n", failures); return 1; }
  std::puts("qsa_pool_bf16_kernel_test: PASS");
  return 0;
}
