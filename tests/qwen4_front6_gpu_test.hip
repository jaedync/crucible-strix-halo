// Compare the output with the one-row ring at each row offset.
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif

#include "../engine/exl3/exl3_ring.h"
#include "../engine/exl3/front_order.h"
#include "../engine/exl3/ring_rows.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace crucible;

namespace {

template <class T>
T* DevAlloc(size_t n) {
  T* p = nullptr;
  HIP_OK(hipMalloc(&p, n * sizeof(T)));
  return p;
}

template <class T>
T* DevUpload(const std::vector<T>& v) {
  T* p = DevAlloc<T>(v.size());
  HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

struct SynthGroup {
  int R = 1;
  int max_k = 6;
  int max_span = 0;
  bool wide = false;
  std::vector<LinJob> jobs;
  std::vector<GemvItem> items8;
  std::vector<XfItem> xf_in;
  std::vector<XfItem> xf_out;
  LinJob* d_jobs = nullptr;
  GemvItem* d_items8 = nullptr;
  XfItem* d_in = nullptr;
  XfItem* d_out = nullptr;
  std::vector<void*> owned;
  std::vector<float*> dsts;
  std::vector<size_t> dst_floats;

  ~SynthGroup() {
    for (void* p : owned) HIP_OK_CLEANUP(hipFree(p));
    if (d_jobs) HIP_OK_CLEANUP(hipFree(d_jobs));
    if (d_items8) HIP_OK_CLEANUP(hipFree(d_items8));
    if (d_in) HIP_OK_CLEANUP(hipFree(d_in));
    if (d_out) HIP_OK_CLEANUP(hipFree(d_out));
  }

  void ClearOutputsAndDone() {
    for (size_t i = 0; i < jobs.size(); ++i) {
      HIP_OK(hipMemset(dsts[i], 0, dst_floats[i] * sizeof(float)));
      HIP_OK(hipMemset(jobs[i].done, 0, (jobs[i].O / 128) * sizeof(unsigned)));
    }
  }
};

struct JobSpec {
  int I;
  int O;
  int K;
  int S;
  int epi;
};

void BuildSynthGroup(const std::vector<JobSpec>& specs, int R, uint32_t seed, SynthGroup& g) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  std::uniform_int_distribution<uint32_t> udist(0u, 0xffffffffu);
  g.R = R;
  g.max_k = 0;
  g.max_span = 0;
  g.wide = false;

  for (size_t ji = 0; ji < specs.size(); ++ji) {
    const JobSpec& sp = specs[ji];
    const int A = sp.I / 16, B = sp.O / 16, T = 8 * sp.K;
    g.max_k = std::max(g.max_k, sp.K);
    g.max_span = std::max(g.max_span, A / sp.S);
    if (WideDecodeK(sp.K)) g.wide = true;

    std::vector<uint32_t> h_front(size_t(A) * B * T);
    for (int b = 0; b < B; ++b) {
      for (int a = 0; a < A; ++a) {
        const size_t ft = FrontTile(b, a, A, B, sp.S) * T;
        for (int w = 0; w < T; ++w) h_front[ft + w] = udist(rng);
      }
    }
    uint32_t* d_front = DevUpload(h_front);
    g.owned.push_back(d_front);

    std::vector<__half> h_suh(sp.I), h_svh(sp.O);
    for (__half& h : h_suh) h = __float2half(fdist(rng));
    for (__half& h : h_svh) h = __float2half(fdist(rng));
    __half* d_suh = DevUpload(h_suh);
    __half* d_svh = DevUpload(h_svh);
    g.owned.push_back(d_suh);
    g.owned.push_back(d_svh);

    std::vector<float> h_src(size_t(R) * sp.I);
    for (float& v : h_src) v = fdist(rng);
    float* d_src = DevUpload(h_src);
    g.owned.push_back(d_src);

    float* d_aux = nullptr;
    if (sp.epi == kEpiResidual) {
      std::vector<float> h_aux(size_t(R) * kStreams);
      for (float& v : h_aux) v = fdist(rng);
      d_aux = DevUpload(h_aux);
      g.owned.push_back(d_aux);
    }

    const int ldd = sp.epi == kEpiResidual ? kWide : sp.O;
    const size_t dst_n = size_t(R) * ldd;
    float* d_dst = DevAlloc<float>(dst_n);
    g.owned.push_back(d_dst);
    g.dsts.push_back(d_dst);
    g.dst_floats.push_back(dst_n);

    __half* d_xh = DevAlloc<__half>(size_t(R) * sp.I);
    float* d_partial = DevAlloc<float>(size_t(sp.S) * R * sp.O);
    unsigned* d_done = DevAlloc<unsigned>(sp.O / 128);
    g.owned.push_back(d_xh);
    g.owned.push_back(d_partial);
    g.owned.push_back(d_done);

    LinJob j{};
    j.tiles = d_front;
    j.suh = d_suh;
    j.svh = d_svh;
    j.src = d_src;
    j.xh = d_xh;
    j.partial = d_partial;
    j.dst = d_dst;
    j.aux = d_aux;
    j.done = d_done;
    j.I = sp.I;
    j.O = sp.O;
    j.K = sp.K;
    j.S = sp.S;
    j.R = R;
    j.lds = sp.I;
    j.ldd = ldd;
    j.epi = sp.epi;
    g.jobs.push_back(j);

    for (int s = 0; s < sp.S; ++s)
      for (int b0 = 0; b0 < B; b0 += 8) g.items8.push_back({int(ji), s, b0, 8});
    for (int r = 0; r < R; ++r) {
      for (int b = 0; b < sp.I / 128; ++b) g.xf_in.push_back({int(ji), r, b});
      for (int b = 0; b < sp.O / 128; ++b) g.xf_out.push_back({int(ji), r, b});
    }
  }
  g.d_jobs = DevUpload(g.jobs);
  g.d_items8 = DevUpload(g.items8);
  g.d_in = DevUpload(g.xf_in);
  g.d_out = DevUpload(g.xf_out);
}

std::vector<std::vector<float>> ReadOutputs(const SynthGroup& g) {
  HIP_OK(hipDeviceSynchronize());
  std::vector<std::vector<float>> out(g.dsts.size());
  for (size_t i = 0; i < g.dsts.size(); ++i) {
    out[i].resize(g.dst_floats[i]);
    HIP_OK(hipMemcpy(out[i].data(), g.dsts[i], g.dst_floats[i] * sizeof(float), hipMemcpyDeviceToHost));
  }
  return out;
}

void AssertBitExact(const char* label, const std::vector<std::vector<float>>& a,
                    const std::vector<std::vector<float>>& b) {
  assert(a.size() == b.size());
  for (size_t ji = 0; ji < a.size(); ++ji) {
    assert(a[ji].size() == b[ji].size());
    if (std::memcmp(a[ji].data(), b[ji].data(), a[ji].size() * sizeof(float)) != 0) {
      float max_diff = 0.f;
      size_t bad_idx = 0;
      for (size_t i = 0; i < a[ji].size(); ++i) {
        const float d = std::fabs(a[ji][i] - b[ji][i]);
        if (d > max_diff) { max_diff = d; bad_idx = i; }
      }
      std::fprintf(stderr, "FAIL %s job=%zu idx=%zu a=%g b=%g max_diff=%.9g\n", label, ji, bad_idx, a[ji][bad_idx],
                   b[ji][bad_idx], max_diff);
      std::exit(1);
    }
  }
}

}  // namespace

#include "../engine/exl3/front6.h"

namespace {
void TestFront6(int rows, const std::vector<JobSpec>& specs, uint32_t seed) {
  SynthGroup g;
  BuildSynthGroup(specs, rows, seed, g);
  assert(Front6Fits(g.jobs.front(), rows));
  g.ClearOutputsAndDone();
  LinInKernel<<<(g.xf_in.size() + 7) / 8, 256>>>(g.d_jobs, g.d_in, (int)g.xf_in.size());
  const int grid = std::min(80, (int)g.items8.size());
  for (int row = 0; row < rows; ++row)
    LinRingRowsKernel<1, true><<<grid, 320>>>(g.d_jobs, g.d_items8, (int)g.items8.size(), true, row);
  const auto ref = ReadOutputs(g);
  hipStream_t stream;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int rep = 0; rep < 2; ++rep) {
    for (size_t i = 0; i < g.jobs.size(); ++i) {
      HIP_OK(hipMemsetAsync(g.dsts[i], 0, g.dst_floats[i] * sizeof(float), stream));
      const auto& j = g.jobs[i];
      HIP_OK(hipMemsetAsync(j.partial, 0xff, size_t(j.R) * j.S * j.O * sizeof(float), stream));
    }
    LaunchFront6(rows, g.d_jobs, g.d_items8, (int)g.items8.size(), size_t(rows) * g.max_span * 32, stream);
    HIP_OK(hipStreamSynchronize(stream));
    AssertBitExact("K6 wave", ref, ReadOutputs(g));
    for (auto& j : g.jobs) {
      std::vector<unsigned> done(j.O / 128);
      HIP_OK(hipMemcpy(done.data(), j.done, done.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
      for (unsigned value : done) assert(!value);
    }
  }
  HIP_OK(hipStreamDestroy(stream));
}

}  // namespace

int main() {
  for (int rows = 1; rows <= 4; ++rows)
    TestFront6(rows, {{kMixerOutWidth, kHidden, 6, 8, kEpiResidual}}, 480 + rows);
  std::puts("qwen4_front6_gpu_test: PASS (4 cases, two launches per case)");
}
