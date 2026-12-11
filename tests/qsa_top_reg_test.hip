// Standalone GPU bit-exactness test for single-pass QsaTopRegKernel vs 2-pass QsaTopPassKernel<1>+<2>
// across R=1..8, nb in (8192, 65536], and adversarial score distributions (zeros, ties, normals, subnormals, +Inf).
// Compiles cleanly for both Qwen4 (-DQWEN4_MODEL_TARGET=1) and Flash-Next (!QWEN4_MODEL_TARGET).
#include <hip/hip_runtime.h>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../engine/layers/qsa_long.h"

#define HIP_CHECK(x) do { \
  hipError_t e__ = (x); \
  if (e__ != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e__), __FILE__, __LINE__); \
    std::exit(1); \
  } \
} while (0)

using namespace crucible;

namespace {

std::vector<float> MakeScores(int R, int stride, int nb, int mode) {
  std::vector<float> scores(size_t(R) * size_t(stride), 0.f);
  for (int r = 0; r < R; ++r) {
    float* row = scores.data() + size_t(r) * size_t(stride);
    for (int b = 0; b < nb; ++b) {
      const unsigned p = unsigned(((uint64_t(b) + uint64_t(r) * 131u) * 65521u) % uint64_t(nb));
      if (mode == 0) row[b] = 0.f;
      else if (mode == 1) row[b] = p < 511 ? 2.f : 1.f;
      else if (mode == 2) row[b] = std::bit_cast<float>(0x3f800000u + p);
      else if (mode == 3) row[b] = std::bit_cast<float>(p + 1u);
      else row[b] = (p % 7 == 0) ? INFINITY : float(p % 97);
    }
  }
  return scores;
}

}  // namespace

int main() {
  constexpr int kMaxR = 8;
  constexpr int kMaxNb = kQsaTopMaxBlocks;
  float* d_scores = nullptr;
  float* d_scratch = nullptr;
  int* d_sel_launch = nullptr;
  int* d_nsel_launch = nullptr;
  int* d_sel_ref = nullptr;
  int* d_nsel_ref = nullptr;

  HIP_CHECK(hipMalloc(&d_scores, size_t(kMaxR) * kMaxNb * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_scratch, QsaSelectScratchFloats(kMaxR) * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_sel_launch, size_t(kMaxR) * kSelBlocks * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_nsel_launch, size_t(kMaxR) * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_sel_ref, size_t(kMaxR) * kSelBlocks * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_nsel_ref, size_t(kMaxR) * sizeof(int)));

  const int nbs[] = {8193, 10860, 16384, 32768, 32769, 43883, 49152, 65536};
  const int rs[] = {1, 2, 3, 4, 6, 8};
  int cases = 0;

  for (int nb : nbs) {
    for (int R : rs) {
      // Straddle a 4-token block boundary so rows have distinct effective nb_r.
      const int pos0 = nb * 4 - R + 2;
      const int max_nb_r = (pos0 + R) / 4;
      if (max_nb_r > kMaxNb) continue;
      for (int mode = 0; mode < 5; ++mode) {
        const auto h_scores = MakeScores(R, max_nb_r, max_nb_r, mode);
        HIP_CHECK(hipMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_sel_launch, 0xff, size_t(R) * kSelBlocks * sizeof(int)));
        HIP_CHECK(hipMemset(d_nsel_launch, 0xff, size_t(R) * sizeof(int)));
        HIP_CHECK(hipMemset(d_sel_ref, 0xff, size_t(R) * kSelBlocks * sizeof(int)));
        HIP_CHECK(hipMemset(d_nsel_ref, 0xff, size_t(R) * sizeof(int)));

        QsaArgs a{};
        a.scores = d_scores;
        a.sel = d_sel_launch;
        a.nsel = d_nsel_launch;
        a.R = R;
        a.pos0 = pos0;
        a.sstride = max_nb_r;
        LaunchQsaTop(a, d_scratch, nullptr);

        QsaArgs ref = a;
        ref.sel = d_sel_ref;
        ref.nsel = d_nsel_ref;
        int* ids = reinterpret_cast<int*>(d_scratch + size_t(R) * kQsaCandidates);
        QsaTopPassKernel<1><<<dim3((max_nb_r + kQsaTopTile - 1) / kQsaTopTile, R), 1024, 0, nullptr>>>(
            ref, d_scratch, ids);
        QsaTopPassKernel<2><<<R, 1024, 0, nullptr>>>(ref, d_scratch, ids);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int> h_sel_l(size_t(R) * kSelBlocks), h_sel_r(size_t(R) * kSelBlocks);
        std::vector<int> h_nsel_l(static_cast<size_t>(R)), h_nsel_r(static_cast<size_t>(R));
        HIP_CHECK(hipMemcpy(h_sel_l.data(), d_sel_launch, h_sel_l.size() * sizeof(int), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sel_r.data(), d_sel_ref, h_sel_r.size() * sizeof(int), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_nsel_l.data(), d_nsel_launch, h_nsel_l.size() * sizeof(int), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_nsel_r.data(), d_nsel_ref, h_nsel_r.size() * sizeof(int), hipMemcpyDeviceToHost));

        if (std::memcmp(h_nsel_l.data(), h_nsel_r.data(), h_nsel_l.size() * sizeof(int)) != 0 ||
            std::memcmp(h_sel_l.data(), h_sel_r.data(), h_sel_l.size() * sizeof(int)) != 0) {
          std::fprintf(stderr, "FAIL: mismatch at nb=%d R=%d mode=%d\n", max_nb_r, R, mode);
          return 1;
        }
        ++cases;
      }
    }
  }

  HIP_CHECK(hipFree(d_scores));
  HIP_CHECK(hipFree(d_scratch));
  HIP_CHECK(hipFree(d_sel_launch));
  HIP_CHECK(hipFree(d_nsel_launch));
  HIP_CHECK(hipFree(d_sel_ref));
  HIP_CHECK(hipFree(d_nsel_ref));
#ifdef QWEN4_MODEL_TARGET
  std::printf("PASS: qsa_top_reg_test (Qwen4, %d bit-exact cases)\n", cases);
#else
  std::printf("PASS: qsa_top_reg_test (Flash-Next, %d bit-exact cases)\n", cases);
#endif
  return 0;
}
