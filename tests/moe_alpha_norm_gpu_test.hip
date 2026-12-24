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
#ifdef QWEN4_MODEL_TARGET
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma.h"
#include "../engine/layers/qwen4_kernels.h"
#endif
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

#ifdef QWEN4_MODEL_TARGET
void TestQwen4Fp8DynFastPaths() {
  using namespace crucible;
  using namespace crucible::qwen4;
  constexpr int R = 1;
  std::mt19937 rng(0x4A02F8u);
  std::normal_distribution<float> dist(0.0f, 1.5f);
  std::vector<float> h_logits(kExperts + 1);
  for (float& v : h_logits) v = dist(rng);
  float hi = h_logits[0];
  for (int e = 1; e < kExperts; ++e) hi = std::max(hi, h_logits[e]);
  h_logits[3] = hi + 0.5f;
  h_logits[11] = hi + 0.5f;

  std::vector<uint16_t> h_wsd((size_t)kHidden * kMoeInter);
  std::vector<float> h_sh_mid(kMoeInter), h_post(kStreams), h_H0(kWide), h_y0(kHidden, 0.f);
  for (uint16_t& b : h_wsd) b = static_cast<uint16_t>(Bits(dist(rng) * 0.25f) >> 16);
  for (float& v : h_sh_mid) v = dist(rng) * 0.5f;
  for (float& v : h_post) v = dist(rng) * 0.5f;
  for (float& v : h_H0) v = dist(rng) * 0.5f;

  float* d_logits = AllocCopy(h_logits);
  uint16_t* d_wsd = AllocCopy(h_wsd);
  float* d_sh_mid = AllocCopy(h_sh_mid);
  float* d_post = AllocCopy(h_post);

  const int ks[] = {4, 6, 8, 10, 12, 16, 32};
  int checked = 0;
  for (int tk : ks) {
    const int slots = tk + 1;
    std::vector<float> h_routed_dn((size_t)tk * kHidden);
    for (float& v : h_routed_dn) v = dist(rng) * 0.5f;
    float* d_routed_dn = AllocCopy(h_routed_dn);

    for (int alpha = 0; alpha <= 1; ++alpha) {
      // Unfused reference: MoeRouteDynKernel + Fp8MoeUniqueDynKernel.
      int* d_sel_ref = AllocZero<int>(tk);
      float* d_wts_ref = AllocZero<float>(slots);
      int* d_uexp_ref = AllocZero<int>(kExperts);
      int* d_uoff_ref = AllocZero<int>(kExperts + 1);
      int* d_urows_ref = AllocZero<int>(tk);
      int* d_smap_ref = AllocZero<int>(tk);
      int* d_nuni_ref = AllocZero<int>(1);
      MoeRouteDynKernel<<<1, kExperts>>>(d_logits, d_sel_ref, d_wts_ref, tk, alpha);
      Fp8MoeUniqueDynKernel<<<1, kExperts>>>(d_sel_ref, R, tk, d_uexp_ref, d_uoff_ref, d_urows_ref, d_smap_ref,
                                             d_nuni_ref);

      // Fused candidate: Fp8MoeRouteAndUniqueDynKernel.
      int* d_sel_f = AllocZero<int>(tk);
      float* d_wts_f = AllocZero<float>(slots);
      int* d_uexp_f = AllocZero<int>(kExperts);
      int* d_uoff_f = AllocZero<int>(kExperts + 1);
      int* d_urows_f = AllocZero<int>(tk);
      int* d_smap_f = AllocZero<int>(tk);
      int* d_nuni_f = AllocZero<int>(1);
      Fp8MoeRouteAndUniqueDynKernel<<<1, kExperts>>>(d_logits, R, tk, alpha, d_sel_f, d_wts_f, d_uexp_f, d_uoff_f,
                                                     d_urows_f, d_smap_f, d_nuni_f);
      HIP_OK(hipDeviceSynchronize());

      const auto sel_ref = CopyBack(d_sel_ref, tk), sel_f = CopyBack(d_sel_f, tk);
      const auto wts_ref = CopyBack(d_wts_ref, slots), wts_f = CopyBack(d_wts_f, slots);
      const auto nuni_ref = CopyBack(d_nuni_ref, 1), nuni_f = CopyBack(d_nuni_f, 1);
      assert(sel_ref == sel_f);
      assert(nuni_ref[0] == nuni_f[0] && nuni_ref[0] == tk);
      for (int i = 0; i < slots; ++i) assert(Bits(wts_ref[i]) == Bits(wts_f[i]));
      const auto uexp_ref = CopyBack(d_uexp_ref, tk), uexp_f = CopyBack(d_uexp_f, tk);
      const auto uoff_ref = CopyBack(d_uoff_ref, tk + 1), uoff_f = CopyBack(d_uoff_f, tk + 1);
      const auto urows_ref = CopyBack(d_urows_ref, tk), urows_f = CopyBack(d_urows_f, tk);
      const auto smap_ref = CopyBack(d_smap_ref, tk), smap_f = CopyBack(d_smap_f, tk);
      assert(uexp_ref == uexp_f);
      assert(uoff_ref == uoff_f);
      assert(urows_ref == urows_f);
      assert(smap_ref == smap_f);

      // Shared down + combine parity: unfused (LaunchBf16Linear + Fp8MoeCombineDynKernel) vs
      // fused LaunchFp8MoeSharedDownCombine(..., top_k=tk) for both ablate=false and ablate=true (with ys).
      float* d_sh_dn = AllocZero<float>(kHidden);
      LaunchBf16Linear(d_wsd, kHidden, kMoeInter, d_sh_mid, kMoeInter, d_sh_dn, kHidden, nullptr, R, false, false);
      float* d_H_ref = AllocCopy(h_H0);
      float* d_H_f = AllocCopy(h_H0);
      Fp8MoeCombineDynKernel<false><<<dim3((kHidden + 255) / 256, R), 256>>>(
          d_routed_dn, d_sh_dn, d_smap_ref, d_wts_ref, d_post, d_H_ref, kWide, R, tk);
      LaunchFp8MoeSharedDownCombine(d_wsd, d_sh_mid, d_routed_dn, d_smap_f, d_wts_f, d_post, d_H_f, kWide, R, false,
                                    nullptr, nullptr, tk);

      float* d_y_ref = AllocCopy(h_y0);
      float* d_y_f = AllocCopy(h_y0);
      float* d_ys_f = AllocZero<float>(kHidden);
      Fp8MoeCombineDynKernel<true><<<dim3((kHidden + 255) / 256, R), 256>>>(
          d_routed_dn, d_sh_dn, d_smap_ref, d_wts_ref, nullptr, d_y_ref, kHidden, R, tk);
      LaunchFp8MoeSharedDownCombine(d_wsd, d_sh_mid, d_routed_dn, d_smap_f, d_wts_f, nullptr, d_y_f, kHidden, R, true,
                                    d_ys_f, nullptr, tk);
      HIP_OK(hipDeviceSynchronize());

      const auto H_ref = CopyBack(d_H_ref, kWide), H_f = CopyBack(d_H_f, kWide);
      const auto y_ref = CopyBack(d_y_ref, kHidden), y_f = CopyBack(d_y_f, kHidden);
      const auto sh_dn_ref = CopyBack(d_sh_dn, kHidden), ys_f = CopyBack(d_ys_f, kHidden);
      for (int i = 0; i < kWide; ++i) assert(Bits(H_ref[i]) == Bits(H_f[i]));
      for (int i = 0; i < kHidden; ++i) {
        assert(Bits(y_ref[i]) == Bits(y_f[i]));
        assert(Bits(sh_dn_ref[i]) == Bits(ys_f[i]));
      }

      HIP_OK(hipFree(d_sel_ref));
      HIP_OK(hipFree(d_wts_ref));
      HIP_OK(hipFree(d_uexp_ref));
      HIP_OK(hipFree(d_uoff_ref));
      HIP_OK(hipFree(d_urows_ref));
      HIP_OK(hipFree(d_smap_ref));
      HIP_OK(hipFree(d_nuni_ref));
      HIP_OK(hipFree(d_sel_f));
      HIP_OK(hipFree(d_wts_f));
      HIP_OK(hipFree(d_uexp_f));
      HIP_OK(hipFree(d_uoff_f));
      HIP_OK(hipFree(d_urows_f));
      HIP_OK(hipFree(d_smap_f));
      HIP_OK(hipFree(d_nuni_f));
      HIP_OK(hipFree(d_sh_dn));
      HIP_OK(hipFree(d_H_ref));
      HIP_OK(hipFree(d_H_f));
      HIP_OK(hipFree(d_y_ref));
      HIP_OK(hipFree(d_y_f));
      HIP_OK(hipFree(d_ys_f));
      ++checked;
    }
    HIP_OK(hipFree(d_routed_dn));
  }

  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_wsd));
  HIP_OK(hipFree(d_sh_mid));
  HIP_OK(hipFree(d_post));
  std::printf("  [OK] Qwen4 FP8 Fp8MoeRouteAndUniqueDyn + SharedDownCombine<DynK=true> (%d cases, 0-ULP)\n", checked);
}
#endif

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
#ifdef QWEN4_MODEL_TARGET
  TestQwen4Fp8DynFastPaths();
#endif
  TestGlm5NextRouterGpu();
  TestInkling2RouterGpu();
  std::printf("PASS: moe_alpha_norm_gpu_test\n");
  return 0;
}
