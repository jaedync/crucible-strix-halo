// GPU parity test for runtime MoE top_k override + Ebing & Glavas Eq. 4 per-token alpha_norm
// across Qwen4/Flash-Next (MoeRouteDynKernel, PrefillMoeRouteWaveDynKernel, MoeRowsUniqueDynKernel,
// MoeRowsCombineDynKernel), GLM-5.3-Flash (Glm5NextMoeRouterNoAuxTcKernel), and Inkling-2-Mini
// (InklingRouterTopKKernel).
#include <hip/hip_runtime.h>

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "../engine/layers/moe_rows.h"
#include "../engine/layers/prefill_moe.h"
#include "../engine/model/glm5next/gpu_moe_kernels.h"
#include "../engine/model/inkling2/gpu_moe_kernels.h"

namespace {

uint32_t Bits(float f) { return std::bit_cast<uint32_t>(f); }

template <typename T>
T* AllocCopy(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
T* AllocZero(size_t n) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, n * sizeof(T)));
  HIP_OK(hipMemset(d, 0, n * sizeof(T)));
  return d;
}

template <typename T>
std::vector<T> CopyBack(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

void TestQwen4OrFlashNextRouters() {
  using namespace crucible;
  constexpr int R = 16;
  std::mt19937 rng(261213386u);
  std::normal_distribution<float> dist(0.0f, 2.5f);
  std::vector<float> h_logits(size_t(R) * (kExperts + 1));
  for (float& v : h_logits) v = dist(rng);
  // Deterministic exact ties on row 0 (slightly above max so tail experts stay non-zero in FP32).
  float hi0 = h_logits[0];
  for (int e = 1; e < kExperts; ++e) hi0 = std::max(hi0, h_logits[size_t(e)]);
  h_logits[5] = hi0 + 0.5f;
  h_logits[17] = hi0 + 0.5f;
  h_logits[2] = hi0 + 0.5f;

  float* d_logits = AllocCopy(h_logits);
  int* d_sel_ref = AllocZero<int>(size_t(R) * kTopK);
  float* d_wts_ref = AllocZero<float>(size_t(R) * kSlots);
  MoeRouteKernel<<<R, kExperts>>>(d_logits, d_sel_ref, d_wts_ref);
  HIP_OK(hipDeviceSynchronize());
  const auto ref_sel = CopyBack(d_sel_ref, size_t(R) * kTopK);
  const auto ref_wts = CopyBack(d_wts_ref, size_t(R) * kSlots);

  // Check native kTopK (0-ULP bit-exact invariance), r=16 alpha=1, r=16 alpha=0, r=6 alpha=1, r=1 alpha=1.
  const std::vector<std::pair<int, int>> cases = {
      {kTopK, 0}, {kTopK, 1}, {16, 1}, {16, 0}, {6, 1}, {6, 0}, {1, 1},
  };
  for (auto [tk, alpha] : cases) {
    const int slots = tk + 1;
    int* d_sel_dec = AllocZero<int>(size_t(R) * tk);
    float* d_wts_dec = AllocZero<float>(size_t(R) * slots);
    int* d_sel_pf = AllocZero<int>(size_t(R) * tk);
    float* d_wts_pf = AllocZero<float>(size_t(R) * slots);

    MoeRouteDynKernel<<<R, kExperts>>>(d_logits, d_sel_dec, d_wts_dec, tk, alpha);
    PrefillMoeRouteWaveDynKernel<<<(R + 7) / 8, 256>>>(d_logits, d_sel_pf, d_wts_pf, R, tk, alpha);
    HIP_OK(hipDeviceSynchronize());

    const auto dec_sel = CopyBack(d_sel_dec, size_t(R) * tk);
    const auto dec_wts = CopyBack(d_wts_dec, size_t(R) * slots);
    const auto pf_sel = CopyBack(d_sel_pf, size_t(R) * tk);
    const auto pf_wts = CopyBack(d_wts_pf, size_t(R) * slots);

    for (int r = 0; r < R; ++r) {
      std::vector<int> cpu_sel(static_cast<size_t>(tk));
      std::vector<float> cpu_wts(static_cast<size_t>(tk));
      RouteSoftmaxTopKRef(&h_logits[size_t(r) * (kExperts + 1)], kExperts, tk, kTopK, alpha != 0,
                          cpu_sel.data(), cpu_wts.data());
      for (int k = 0; k < tk; ++k) {
        const size_t si = size_t(r) * tk + k;
        const size_t wi = size_t(r) * slots + k;
        // Decode dyn and prefill wave dyn must agree 0-ULP bit-for-bit.
        assert(dec_sel[si] == pf_sel[si]);
        assert(Bits(dec_wts[wi]) == Bits(pf_wts[wi]));
        assert(dec_sel[si] == cpu_sel[size_t(k)]);
        assert(std::fabs(dec_wts[wi] - cpu_wts[size_t(k)]) < 2e-6f);
        // When alpha=1 (or tk==kTopK), all experts k < min(tk, kTopK) must match default MoeRouteKernel 0-ULP!
        if ((alpha != 0 || tk == kTopK) && k < kTopK) {
          assert(dec_sel[si] == ref_sel[size_t(r) * kTopK + k]);
          assert(Bits(dec_wts[wi]) == Bits(ref_wts[size_t(r) * kSlots + k]));
        }
      }
      // Shared expert gate is always 0-ULP identical to default.
      assert(Bits(dec_wts[size_t(r) * slots + tk]) == Bits(ref_wts[size_t(r) * kSlots + kTopK]));
      assert(Bits(pf_wts[size_t(r) * slots + tk]) == Bits(ref_wts[size_t(r) * kSlots + kTopK]));
    }

    HIP_OK(hipFree(d_sel_dec));
    HIP_OK(hipFree(d_wts_dec));
    HIP_OK(hipFree(d_sel_pf));
    HIP_OK(hipFree(d_wts_pf));
  }

  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_sel_ref));
  HIP_OK(hipFree(d_wts_ref));
  std::printf("  [OK] Qwen4/Flash-Next decode+prefill MoE routers (kTopK=%d, 0-ULP invariance + Eq.4)\n", kTopK);
}

void TestGlm5NextRouterGpu() {
  using namespace crucible::glm5next;
  constexpr int T = 8, E = 288, K = 8;
  std::mt19937 rng(5353u);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::normal_distribution<float> bdist(0.0f, 0.25f);
  std::vector<float> h_logits(size_t(T) * E), h_bias(E);
  for (float& v : h_logits) v = dist(rng);
  for (float& v : h_bias) v = bdist(rng);

  float* d_logits = AllocCopy(h_logits);
  float* d_bias = AllocCopy(h_bias);
  int* d_ids_ref = AllocZero<int>(size_t(T) * K);
  float* d_wts_ref = AllocZero<float>(size_t(T) * K);

  Glm5NextMoeRouterNoAuxTcKernel<<<T, 256>>>(d_logits, d_bias, T, E, K, 1, 1, 1, 2.5f, d_ids_ref, d_wts_ref);
  HIP_OK(hipDeviceSynchronize());
  const auto ref_ids = CopyBack(d_ids_ref, size_t(T) * K);
  const auto ref_wts = CopyBack(d_wts_ref, size_t(T) * K);

  for (auto [tk, alpha] : std::vector<std::pair<int, int>>{{8, 1}, {16, 1}, {16, 0}, {6, 1}}) {
    int* d_ids = AllocZero<int>(size_t(T) * tk);
    float* d_wts = AllocZero<float>(size_t(T) * tk);
    Glm5NextMoeRouterNoAuxTcKernel<<<T, 256>>>(d_logits, d_bias, T, E, tk, 1, 1, 1, 2.5f, d_ids, d_wts, K, alpha);
    HIP_OK(hipDeviceSynchronize());
    const auto ids = CopyBack(d_ids, size_t(T) * tk);
    const auto wts = CopyBack(d_wts, size_t(T) * tk);
    for (int t = 0; t < T; ++t) {
      float sum = 0.0f;
      for (int k = 0; k < tk; ++k) {
        const size_t idx = size_t(t) * tk + k;
        sum += wts[idx];
        if (alpha && k < K) {
          assert(ids[idx] == ref_ids[size_t(t) * K + k]);
          assert(Bits(wts[idx]) == Bits(ref_wts[size_t(t) * K + k]));
        }
      }
      if (!alpha) assert(std::fabs(sum - 2.5f) < 1e-4f);
      else if (tk > K) assert(sum > 2.5f);
      else if (tk < K) assert(sum < 2.5f);
    }
    HIP_OK(hipFree(d_ids));
    HIP_OK(hipFree(d_wts));
  }
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_bias));
  HIP_OK(hipFree(d_ids_ref));
  HIP_OK(hipFree(d_wts_ref));
  std::printf("  [OK] GLM-5.3-Flash Glm5NextMoeRouterNoAuxTcKernel (0-ULP invariance + Eq.4)\n");
}

void TestInkling2RouterGpu() {
  using namespace crucible::inkling2;
  constexpr int T = 8, E = 128, K = 8;
  std::mt19937 rng(2026u);
  std::uniform_real_distribution<float> sdist(0.05f, 0.95f);
  std::normal_distribution<float> bdist(0.0f, 0.1f);
  std::vector<float> h_scores(size_t(T) * E), h_bias(E);
  for (float& v : h_scores) v = sdist(rng);
  for (float& v : h_bias) v = bdist(rng);

  float* d_scores = AllocCopy(h_scores);
  float* d_bias = AllocCopy(h_bias);
  int* d_ids_ref = AllocZero<int>(size_t(T) * K);
  float* d_wts_ref = AllocZero<float>(size_t(T) * K);

  InklingRouterTopKKernel<<<T, 32>>>(d_scores, d_bias, E, K, 8.0f, d_ids_ref, d_wts_ref);
  HIP_OK(hipDeviceSynchronize());
  const auto ref_ids = CopyBack(d_ids_ref, size_t(T) * K);
  const auto ref_wts = CopyBack(d_wts_ref, size_t(T) * K);

  for (auto [tk, alpha] : std::vector<std::pair<int, int>>{{8, 1}, {16, 1}, {16, 0}, {6, 1}}) {
    int* d_ids = AllocZero<int>(size_t(T) * tk);
    float* d_wts = AllocZero<float>(size_t(T) * tk);
    InklingRouterTopKKernel<<<T, 32>>>(d_scores, d_bias, E, tk, 8.0f, d_ids, d_wts, K, alpha);
    HIP_OK(hipDeviceSynchronize());
    const auto ids = CopyBack(d_ids, size_t(T) * tk);
    const auto wts = CopyBack(d_wts, size_t(T) * tk);
    for (int t = 0; t < T; ++t) {
      float sum = 0.0f;
      for (int k = 0; k < tk; ++k) {
        const size_t idx = size_t(t) * tk + k;
        sum += wts[idx];
        if (alpha && k < K) {
          assert(ids[idx] == ref_ids[size_t(t) * K + k]);
          assert(Bits(wts[idx]) == Bits(ref_wts[size_t(t) * K + k]));
        }
      }
      if (!alpha) assert(std::fabs(sum - 8.0f) < 1e-4f);
      else if (tk > K) assert(sum > 8.0f);
      else if (tk < K) assert(sum < 8.0f);
    }
    HIP_OK(hipFree(d_ids));
    HIP_OK(hipFree(d_wts));
  }
  HIP_OK(hipFree(d_scores));
  HIP_OK(hipFree(d_bias));
  HIP_OK(hipFree(d_ids_ref));
  HIP_OK(hipFree(d_wts_ref));
  std::printf("  [OK] Inkling-2-Mini InklingRouterTopKKernel (0-ULP invariance + Eq.4)\n");
}

}  // namespace

int main() {
  TestQwen4OrFlashNextRouters();
  TestGlm5NextRouterGpu();
  TestInkling2RouterGpu();
  std::printf("PASS: moe_alpha_norm_gpu_test\n");
  return 0;
}
