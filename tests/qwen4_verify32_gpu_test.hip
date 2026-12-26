// Standalone GPU parity and tile-boundary test for Qwen4 wide-verify (R = 17..32) kernels:
//   1. HcQ8Wmma32Launch (KS=8 Dots + Mid + MT=1 Mix) vs LaunchHcQ8Rows + row invariance across R=17..32
//   2. VerifyWmmaK6FrontKernel<2> vs PrefillGemmOutKernel<2, 2, true, true, true> (bitwise exact)
//   3. VerifyWmmaOutSplitKernel<K> (K=5..8) vs LinRingRowsDyn32Kernel/LinRingRowsWideKernel (store + residual, done-counter reuse, tail OOB)
//   4. DenseRowsDyn32Kernel vs DenseRowsKernel<16, 1> (bitwise exact on O=257 and O=10240, zero tail OOB)
// Build:
//   hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4_verify32_gpu_test.hip -o build-qwen4/tests/qwen4_verify32_gpu_test
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif

#include "../engine/exl3/prefill_linear.h"
#include "../engine/exl3/ring_rows.h"
#include "../engine/layers/dense_rows.h"
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma2.h"
#include "../engine/layers/moe_sg.h"
#include "../engine/layers/qwen4_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible;

namespace {

int g_fails = 0;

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
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

void Check(bool ok, const char* msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
  if (!ok) ++g_fails;
}

struct ErrStats {
  int bit_diffs = 0;
  float max_abs = 0.f;
  double rel_l2 = 0.0;
};

ErrStats CompareF32(const float* a, const float* b, size_t n) {
  ErrStats s{};
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, a + i, 4);
    std::memcpy(&ub, b + i, 4);
    if (ua != ub) ++s.bit_diffs;
    const double d = double(a[i]) - double(b[i]);
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      s.max_abs = INFINITY;
      s.rel_l2 = INFINITY;
      return s;
    }
    s.max_abs = std::max(s.max_abs, float(std::fabs(d)));
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  s.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  return s;
}

void TestHcQ8Wmma32() {
  constexpr int M = kRank + kStreams;
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<_Float16> fn_h((size_t)M * kWide), up_h((size_t)kWide * kRank);
  for (auto& v : fn_h) v = (_Float16)dist(rng);
  for (auto& v : up_h) v = (_Float16)dist(rng);
  std::vector<float> w1(kWide), H((size_t)kPackedRows * kWide);
  for (auto& v : w1) v = 0.5f + dist(rng);
  for (auto& v : H) v = dist(rng) * 2.f;

  // Quantize to HC int8 format on host.
  std::vector<uint8_t> fnq_h(Hc8Bytes(M, kWide, kHc8FnGroup));
  std::vector<uint8_t> upq_h(Hc8Bytes(kWide, kRank, kHc8UpGroup));
  Hc8Quantize(fn_h.data(), M, kWide, kHc8FnGroup, fnq_h.data(), nullptr);
  Hc8Quantize(up_h.data(), kWide, kRank, kHc8UpGroup, upq_h.data(), nullptr);

  HcW8 q8{AllocCopy(fnq_h), AllocCopy(upq_h)};
  float* d_w1 = AllocCopy(w1);
  float* d_H = AllocCopy(H);
  float* d_x = AllocZero<float>((size_t)kPackedRows * kHidden);
  float* d_post = AllocZero<float>((size_t)kPackedRows * kStreams);
  float* d_xref = AllocZero<float>((size_t)kPackedRows * kHidden);
  float* d_pref = AllocZero<float>((size_t)kPackedRows * kStreams);
  HcWScratch sc = HcW2Alloc();

  // Reference: VALU LaunchHcQ8Rows on all 32 rows (16 + 16).
  qwen4::LaunchHcQ8Rows(q8, M, d_w1, d_H, 16, d_xref, d_pref, sc, nullptr, false, false);
  qwen4::LaunchHcQ8Rows(q8, M, d_w1, d_H + 16 * (size_t)kWide, 16, d_xref + 16 * (size_t)kHidden,
                        d_pref + 16 * kStreams, sc, nullptr, false, false);
  const auto x_ref = CopyBack(d_xref, (size_t)kPackedRows * kHidden);
  const auto p_ref = CopyBack(d_pref, (size_t)kPackedRows * kStreams);

  std::vector<float> x17, p17;
  bool all_ok = true;
  bool row_inv = true;
  for (int R : {17, 24, 31, 32}) {
    HIP_OK(hipMemset(d_x, 0, (size_t)kPackedRows * kHidden * sizeof(float)));
    HIP_OK(hipMemset(d_post, 0, (size_t)kPackedRows * kStreams * sizeof(float)));
    HcQ8Wmma32Launch(M, d_w1, d_H, R, d_x, d_post, sc, q8);
    const auto x_got = CopyBack(d_x, (size_t)kPackedRows * kHidden);
    const auto p_got = CopyBack(d_post, (size_t)kPackedRows * kStreams);
    const auto ex = CompareF32(x_got.data(), x_ref.data(), (size_t)R * kHidden);
    const auto ep = CompareF32(p_got.data(), p_ref.data(), (size_t)R * kStreams);
    if (ex.rel_l2 > 2e-2 || ep.rel_l2 > 2e-2) all_ok = false;
    // Rows >= R must remain untouched (0).
    for (size_t i = (size_t)R * kHidden; i < x_got.size(); ++i)
      if (x_got[i] != 0.f) all_ok = false;
    for (size_t i = (size_t)R * kStreams; i < p_got.size(); ++i)
      if (p_got[i] != 0.f) all_ok = false;
    if (R == 17) {
      x17.assign(x_got.begin(), x_got.begin() + 17 * kHidden);
      p17.assign(p_got.begin(), p_got.begin() + 17 * kStreams);
    } else {
      if (std::memcmp(x_got.data(), x17.data(), x17.size() * sizeof(float)) != 0 ||
          std::memcmp(p_got.data(), p17.data(), p17.size() * sizeof(float)) != 0)
        row_inv = false;
    }
    std::printf("  HcQ8Wmma32 R=%2d: x_rel=%.2e post_rel=%.2e\n", R, ex.rel_l2, ep.rel_l2);
  }
  Check(all_ok, "HcQ8Wmma32 (KS=8 Dots + MT=1 Mix) matches VALU ref with zero tail OOB");
  Check(row_inv, "HcQ8Wmma32 is bitwise row-invariant across R = 17, 24, 31, 32");

  HIP_OK(hipFree(const_cast<uint8_t*>(q8.fn)));
  HIP_OK(hipFree(const_cast<uint8_t*>(q8.up)));
  HIP_OK(hipFree(d_w1));
  HIP_OK(hipFree(d_H));
  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_post));
  HIP_OK(hipFree(d_xref));
  HIP_OK(hipFree(d_pref));
}

void TestVerifyWmmaK6AndSplitK() {
  std::mt19937 rng(202);
  // 1) VerifyWmmaK6FrontKernel<2> vs PrefillGemmOutKernel<2, 2, true, true, true>: bitwise exact.
  {
    constexpr int I = 2048, O = 1024, K = 6, S = 2;
    constexpr int A = I / 16, B = O / 16, T = TileDwords(K);
    std::vector<uint32_t> tiles((size_t)A * B * T);
    for (auto& w : tiles) w = rng();
    std::vector<__half> suh(I), svh(O);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : suh) v = __float2half(dist(rng));
    for (auto& v : svh) v = __float2half(0.5f + std::fabs(dist(rng)));
    std::vector<float> src((size_t)kPackedRows * I);
    for (auto& v : src) v = dist(rng);

    uint32_t* d_tiles = AllocCopy(tiles);
    __half* d_suh = AllocCopy(suh);
    __half* d_svh = AllocCopy(svh);
    float* d_src = AllocCopy(src);
    __half* d_xh = AllocZero<__half>((size_t)kPackedRows * I);
    float* d_ref = AllocZero<float>((size_t)kPackedRows * O);
    float* d_got = AllocZero<float>((size_t)kPackedRows * O);
    float* d_part = AllocZero<float>((size_t)kPackedRows * O);

    bool exact = true;
    for (int R : {17, 24, 31, 32}) {
      LinJob L{};
      L.tiles = d_tiles; L.suh = d_suh; L.svh = d_svh; L.src = d_src; L.xh = d_xh;
      L.partial = d_part; L.I = I; L.O = O; L.K = K; L.S = 1; L.R = R; L.lds = I; L.ldd = O; L.epi = kEpiStore;

      L.dst = d_ref;
      LinJob* d_lin_ref = AllocCopy(std::vector<LinJob>{L});
      L.dst = d_got;
      LinJob* d_lin_got = AllocCopy(std::vector<LinJob>{L});
      const int nin = R * (I / 128);
      PrefillLinInPackedKernel<<<(nin + 7) / 8, 256>>>(d_lin_ref, nullptr, nin);

      Exl3GemmJob gj{d_tiles, d_xh, d_part, nullptr, I, O, R, 1, K, R, S};
      Exl3GemmJob* d_gj = AllocCopy(std::vector<Exl3GemmJob>{gj});
      std::vector<Exl3GemmItem> items;
      for (int b = 0; b < B; b += 8) items.push_back({0, 0, 0, b});
      Exl3GemmItem* d_items = AllocCopy(items);

      HIP_OK(hipMemset(d_ref, 0, (size_t)kPackedRows * O * sizeof(float)));
      HIP_OK(hipMemset(d_got, 0, (size_t)kPackedRows * O * sizeof(float)));
      PrefillGemmOutKernel<2, 2, true, true, true><<<(int)items.size(), 128>>>(d_lin_ref, d_gj, d_items, (int)items.size());
      VerifyWmmaK6FrontKernel<2><<<(int)items.size(), 256>>>(d_lin_got, d_gj, d_items, (int)items.size());
      const auto vr = CopyBack(d_ref, (size_t)kPackedRows * O);
      const auto vg = CopyBack(d_got, (size_t)kPackedRows * O);
      const auto e = CompareF32(vg.data(), vr.data(), (size_t)kPackedRows * O);
      if (e.bit_diffs != 0) exact = false;
      std::printf("  VerifyWmmaK6Front R=%2d: bit_diffs=%d max_abs=%.2e\n", R, e.bit_diffs, e.max_abs);
      HIP_OK(hipFree(d_lin_ref));
      HIP_OK(hipFree(d_lin_got));
      HIP_OK(hipFree(d_gj));
      HIP_OK(hipFree(d_items));
    }
    Check(exact, "VerifyWmmaK6FrontKernel<2> is bitwise equal to PrefillGemmOutKernel<2,2,true,true,true>");
    HIP_OK(hipFree(d_tiles)); HIP_OK(hipFree(d_suh)); HIP_OK(hipFree(d_svh));
    HIP_OK(hipFree(d_src)); HIP_OK(hipFree(d_xh)); HIP_OK(hipFree(d_ref));
    HIP_OK(hipFree(d_got)); HIP_OK(hipFree(d_part));
  }

  // 2) VerifyWmmaOutSplitKernel<K> for K in {5, 6, 7, 8} (I=4096, O=2048, S=8, row-major xh,
  //    store + residual + counter reuse + zero tail OOB).
  auto test_split_k = [&](auto k_tag) {
    constexpr int K = decltype(k_tag)::value;
    constexpr int I = 4096, O = 2048, S = 8;
    constexpr int A = I / 16, B = O / 16, T = TileDwords(K);
    std::vector<uint32_t> tiles((size_t)A * B * T);
    for (auto& w : tiles) w = rng();
    std::vector<__half> svh(O), xh((size_t)kPackedRows * I);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : svh) v = __float2half(0.5f + std::fabs(dist(rng)));
    for (auto& v : xh) v = __float2half(dist(rng));
    std::vector<float> H0((size_t)kPackedRows * kWide), aux((size_t)kPackedRows * kStreams);
    for (auto& v : H0) v = dist(rng);
    for (auto& v : aux) v = 0.5f + std::fabs(dist(rng));

    uint32_t* d_tiles = AllocCopy(tiles);
    __half* d_svh = AllocCopy(svh);
    __half* d_xh = AllocCopy(xh);
    float* d_aux = AllocCopy(aux);
    float* d_part_ref = AllocZero<float>((size_t)S * kPackedRows * O);
    float* d_part_got = AllocZero<float>((size_t)S * kPackedRows * O);
    unsigned* d_done_ref = AllocZero<unsigned>(O / 128);
    unsigned* d_done_got = AllocZero<unsigned>(O / 128);
    float* d_Href = AllocZero<float>((size_t)kPackedRows * kWide);
    float* d_Hgot = AllocZero<float>((size_t)kPackedRows * kWide);

    std::vector<GemvItem> gitems;
    for (int s = 0; s < S; ++s)
      for (int b0 = 0; b0 < B; b0 += 8) gitems.push_back({0, s, b0, 8});
    GemvItem* d_gitems = AllocCopy(gitems);

    bool ok = true;
    for (int R : {17, 24, 31, 32}) {
      for (int epi : {kEpiStore, kEpiResidual}) {
        HIP_OK(hipMemcpy(d_Href, H0.data(), H0.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_Hgot, H0.data(), H0.size() * sizeof(float), hipMemcpyHostToDevice));
        LinJob jref{};
        jref.tiles = d_tiles; jref.svh = d_svh; jref.xh = d_xh; jref.partial = d_part_ref;
        jref.done = d_done_ref; jref.dst = d_Href; jref.aux = epi == kEpiResidual ? d_aux : nullptr;
        jref.I = I; jref.O = O; jref.K = K; jref.S = S; jref.R = kPackedRows;
        jref.ldd = epi == kEpiStore ? O : kWide; jref.epi = epi;
        LinJob jgot = jref;
        jgot.partial = d_part_got; jgot.done = d_done_got; jgot.dst = d_Hgot;
        LinJob* d_jref = AllocCopy(std::vector<LinJob>{jref});
        LinJob* d_jgot = AllocCopy(std::vector<LinJob>{jgot});

        const int grid = std::min(80, (int)gitems.size());
        if constexpr (K <= kMaxNarrowDecodeK) {
          LinRingRowsDyn32Kernel<true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, R);
        } else {
          LinRingRowsWideKernel<16, true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, 0);
          const int tail = R - 16;
          if (tail == 1) LinRingRowsWideKernel<1, true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, 16);
          else if (tail == 8) LinRingRowsWideKernel<8, true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, 16);
          else if (tail == 15) LinRingRowsWideKernel<15, true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, 16);
          else LinRingRowsWideKernel<16, true><<<grid, 320>>>(d_jref, d_gitems, (int)gitems.size(), true, 16);
        }
        LaunchVerifyWmmaOutSplit(K, d_jgot, R, O / 128, S);
        const size_t n_check = (size_t)R * (epi == kEpiStore ? O : kWide);
        const auto vr = CopyBack(d_Href, H0.size());
        const auto vg = CopyBack(d_Hgot, H0.size());
        const auto e = CompareF32(vg.data(), vr.data(), n_check);
        if (e.rel_l2 > 5e-3) ok = false;
        // Verify rows >= R are untouched against H0!
        for (size_t i = n_check; i < H0.size(); ++i)
          if (vg[i] != H0[i]) ok = false;
        // Verify done counters reset to 0 for safe reuse across launches!
        const auto done_v = CopyBack(d_done_got, O / 128);
        for (unsigned dv : done_v)
          if (dv != 0u) ok = false;
        std::printf("  VerifyWmmaOutSplit<K=%d> R=%2d epi=%d: rel=%.2e max_abs=%.2e\n", K, R, epi, e.rel_l2, e.max_abs);
        HIP_OK(hipFree(d_jref));
        HIP_OK(hipFree(d_jgot));
      }
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "VerifyWmmaOutSplit<K=%d> matches LinRingRows ref (store+residual, 0 tail OOB, done reset)", K);
    Check(ok, msg);
    HIP_OK(hipFree(d_tiles)); HIP_OK(hipFree(d_svh)); HIP_OK(hipFree(d_xh));
    HIP_OK(hipFree(d_aux)); HIP_OK(hipFree(d_part_ref)); HIP_OK(hipFree(d_part_got));
    HIP_OK(hipFree(d_done_ref)); HIP_OK(hipFree(d_done_got));
    HIP_OK(hipFree(d_Href)); HIP_OK(hipFree(d_Hgot)); HIP_OK(hipFree(d_gitems));
  };
  test_split_k(std::integral_constant<int, 5>{});
  test_split_k(std::integral_constant<int, 6>{});
  test_split_k(std::integral_constant<int, 7>{});
  test_split_k(std::integral_constant<int, 8>{});
}

void TestDenseRowsDyn32() {
  std::mt19937 rng(303);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> x((size_t)kPackedRows * kHidden);
  for (auto& v : x) v = dist(rng);
  float* d_x = AllocCopy(x);

  // DenseRowsDyn32Kernel on O=257 (tail) and O=10240 (PLE kv) across R=17, 24, 31, 32: bitwise exact.
  bool dense_exact = true;
  for (int O : {257, kPleKvWidth}) {
    std::vector<__half> W((size_t)O * kHidden);
    for (auto& v : W) v = __float2half(dist(rng));
    __half* d_W = AllocCopy(W);
    float* d_y = AllocZero<float>((size_t)kPackedRows * O);
    float* d_ref = AllocZero<float>((size_t)kPackedRows * O);
    for (int r0 = 0; r0 < kPackedRows; r0 += 16)
      LaunchDenseRows<16, 1>(d_W, O, d_x + (size_t)r0 * kHidden, kHidden, d_ref + (size_t)r0 * O, O);
    const auto vr = CopyBack(d_ref, (size_t)kPackedRows * O);
    for (int R : {17, 24, 31, 32}) {
      HIP_OK(hipMemset(d_y, 0, (size_t)kPackedRows * O * sizeof(float)));
      LaunchDenseRowsDyn32(d_W, O, d_x, kHidden, d_y, O, R);
      const auto vg = CopyBack(d_y, (size_t)kPackedRows * O);
      const auto e = CompareF32(vg.data(), vr.data(), (size_t)R * O);
      if (e.bit_diffs != 0) dense_exact = false;
      for (size_t i = (size_t)R * O; i < vg.size(); ++i)
        if (vg[i] != 0.f) dense_exact = false;
      std::printf("  DenseRowsDyn32 O=%5d R=%2d: bit_diffs=%d max_abs=%.2e\n", O, R, e.bit_diffs, e.max_abs);
    }
    HIP_OK(hipFree(d_W)); HIP_OK(hipFree(d_y)); HIP_OK(hipFree(d_ref));
  }
  Check(dense_exact, "DenseRowsDyn32 is bitwise equal to DenseRowsKernel<16,1> on O=257 and O=10240 with zero OOB");
  HIP_OK(hipFree(d_x));
}

}  // namespace

int main() {
  TestHcQ8Wmma32();
  TestVerifyWmmaK6AndSplitK();
  TestDenseRowsDyn32();
  if (g_fails == 0) {
    std::printf("qwen4_verify32_gpu_test: PASS\n");
    return 0;
  }
  std::printf("qwen4_verify32_gpu_test: FAIL (%d failures)\n", g_fails);
  return 1;
}
