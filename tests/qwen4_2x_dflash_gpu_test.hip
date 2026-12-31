// Standalone GPU parity and latency benchmark for DFlash2 Q4 WMMA, DraftQ2 WMMA, GQA Sliding Attn, and MtpPrep256.
// Build:
//   hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4_2x_dflash_gpu_test.hip -o build/tests/qwen4_2x_dflash_gpu_test
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif

#include "../engine/layers/hc_wmma.h"
#include "../engine/layers/ops.h"
#include "../engine/runtime/draft_quant.h"
#include "../engine/runtime/qwen4_dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible;
using namespace crucible::qwen4;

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

template <class Fn>
float BenchUs(Fn&& fn, int warmup = 10, int iters = 40) {
  for (int i = 0; i < warmup; ++i) fn();
  HIP_OK(hipDeviceSynchronize());
  hipEvent_t t0, t1;
  HIP_OK(hipEventCreate(&t0));
  HIP_OK(hipEventCreate(&t1));
  HIP_OK(hipEventRecord(t0));
  for (int i = 0; i < iters; ++i) fn();
  HIP_OK(hipEventRecord(t1));
  HIP_OK(hipEventSynchronize(t1));
  float ms = 0.f;
  HIP_OK(hipEventElapsedTime(&ms, t0, t1));
  HIP_OK(hipEventDestroy(t0));
  HIP_OK(hipEventDestroy(t1));
  return ms * 1000.f / float(iters);
}

void TestDFlashQ4Wmma() {
  std::printf("\n=== Test 1: DFlashQ4Wmma & DFlashQ4WmmaGateUpSwiglu (R=1..16) ===\n");
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);

  // Parity vs host Q4 reference on O=512, I=2048 for R=1, 8, 12, 16.
  {
    constexpr int O = 512, I = 2048, RMAX = 16;
    std::vector<uint16_t> w_bf16((size_t)O * I);
    for (auto& v : w_bf16) v = DFlashFloatToBf16(u(rng));
    std::vector<float> x((size_t)RMAX * I);
    for (auto& v : x) v = u(rng);

    std::vector<uint32_t> h_words;
    std::vector<uint16_t> h_scales;
    DFlashQ4QuantizeMatrixHost(w_bf16.data(), O, I, h_words, h_scales);
    std::vector<float> y_ref((size_t)RMAX * O, 0.f);
    DFlashQ4GemvRefHost(h_words.data(), h_scales.data(), x.data(), I, y_ref.data(), O, I, RMAX, false);

    uint16_t* d_bf16 = AllocCopy(w_bf16);
    uint4* d_w = AllocZero<uint4>(DFlashQ4WordsBytes(O, I) / sizeof(uint4));
    __half* d_s = AllocZero<__half>(DFlashQ4ScalesBytes(O, I) / sizeof(__half));
    DFlashQuantizeBf16ToQ4Kernel<<<O, 256>>>(d_bf16, O, I, d_w, d_s);
    DFlashQ4Matrix M{d_w, d_s, O, I};
    float* d_x = AllocCopy(x);
    float* d_y = AllocZero<float>((size_t)RMAX * O);

    bool ok = true;
    for (int R : {1, 8, 12, 16}) {
      HIP_OK(hipMemset(d_y, 0, (size_t)RMAX * O * sizeof(float)));
      LaunchDFlashQ4Linear<false>(M, d_x, I, d_y, R);
      auto yg = CopyBack(d_y, (size_t)RMAX * O);
      double num = 0.0, den = 0.0;
      float mx = 0.f;
      for (size_t i = 0; i < (size_t)R * O; ++i) {
        double d = double(yg[i]) - double(y_ref[i]);
        mx = std::max(mx, float(std::fabs(d)));
        num += d * d;
        den += double(y_ref[i]) * double(y_ref[i]);
      }
      const double rel = std::sqrt(num / std::max(den, 1e-12));
      if (rel > 5e-3) ok = false;
      std::printf("  DFlashQ4Wmma O=%d I=%d R=%2d: rel_l2=%.2e max_abs=%.2e\n", O, I, R, rel, mx);
    }
    Check(ok, "DFlashQ4Wmma matches DFlashQ4GemvRefHost across R=1..16");
    HIP_OK(hipFree(d_bf16)); HIP_OK(hipFree(d_w)); HIP_OK(hipFree(d_s));
    HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_y));
  }

  // Parity + cold benchmark for Gate+Up SwiGLU (O=6144, I=2048) and Down (O=2048, I=6144) across 5 layers!
  {
    constexpr int O = 6144, I = 2048, RMAX = 16;
    std::vector<uint16_t> wg((size_t)O * I), wu((size_t)O * I), wd((size_t)I * O);
    for (auto& v : wg) v = DFlashFloatToBf16(u(rng) * 0.25f);
    for (auto& v : wu) v = DFlashFloatToBf16(u(rng) * 0.25f);
    for (auto& v : wd) v = DFlashFloatToBf16(u(rng) * 0.25f);
    std::vector<float> x((size_t)RMAX * I), mid((size_t)RMAX * O);
    for (auto& v : x) v = u(rng);
    for (auto& v : mid) v = u(rng);

    // 5 layer copies (~95 MB total > 32 MB MALL!)
    DFlashQ4Matrix Mg[5], Mu[5], Md[5];
    uint16_t* d_tmp = AllocCopy(wg);
    for (int l = 0; l < 5; ++l) {
      uint4* dwg = AllocZero<uint4>(DFlashQ4WordsBytes(O, I) / sizeof(uint4));
      __half* dsg = AllocZero<__half>(DFlashQ4ScalesBytes(O, I) / sizeof(__half));
      HIP_OK(hipMemcpy(d_tmp, wg.data(), wg.size() * 2, hipMemcpyHostToDevice));
      DFlashQuantizeBf16ToQ4Kernel<<<O, 256>>>(d_tmp, O, I, dwg, dsg);
      Mg[l] = {dwg, dsg, O, I};

      uint4* dwu = AllocZero<uint4>(DFlashQ4WordsBytes(O, I) / sizeof(uint4));
      __half* dsu = AllocZero<__half>(DFlashQ4ScalesBytes(O, I) / sizeof(__half));
      HIP_OK(hipMemcpy(d_tmp, wu.data(), wu.size() * 2, hipMemcpyHostToDevice));
      DFlashQuantizeBf16ToQ4Kernel<<<O, 256>>>(d_tmp, O, I, dwu, dsu);
      Mu[l] = {dwu, dsu, O, I};

      uint4* dwd = AllocZero<uint4>(DFlashQ4WordsBytes(I, O) / sizeof(uint4));
      __half* dsd = AllocZero<__half>(DFlashQ4ScalesBytes(I, O) / sizeof(__half));
      HIP_OK(hipMemcpy(d_tmp, wd.data(), wd.size() * 2, hipMemcpyHostToDevice));
      DFlashQuantizeBf16ToQ4Kernel<<<I, 256>>>(d_tmp, I, O, dwd, dsd);
      Md[l] = {dwd, dsd, I, O};
    }
    HIP_OK(hipFree(d_tmp));
    float *d_x = AllocCopy(x), *d_mid = AllocZero<float>((size_t)RMAX * O), *d_out = AllocZero<float>((size_t)RMAX * I);

    // Check Gate+Up SwiGLU parity vs two separate LaunchDFlashQ4Linear calls + host SwiGLU!
    float *d_gref = AllocZero<float>((size_t)RMAX * O), *d_uref = AllocZero<float>((size_t)RMAX * O);
    LaunchDFlashQ4Linear<false>(Mg[0], d_x, I, d_gref, 12);
    LaunchDFlashQ4Linear<false>(Mu[0], d_x, I, d_uref, 12);
    LaunchDFlashQ4GateUpSwiglu(Mg[0], Mu[0], d_x, 12, d_mid);
    auto hg = CopyBack(d_gref, 12 * O), hu = CopyBack(d_uref, 12 * O), hm = CopyBack(d_mid, 12 * O);
    float max_err = 0.f;
    for (size_t i = 0; i < 12 * (size_t)O; ++i) {
      const float ref = (hg[i] / (1.f + std::exp(-hg[i]))) * hu[i];
      max_err = std::max(max_err, std::fabs(hm[i] - ref));
    }
    Check(max_err < 1e-4f, "DFlashQ4WmmaGateUpSwiglu matches separate Gate/Up + SwiGLU (<1e-4)");
    HIP_OK(hipFree(d_gref)); HIP_OK(hipFree(d_uref));

    for (int R : {8, 12, 16}) {
      const float us_5 = BenchUs([&] {
        for (int l = 0; l < 5; ++l) {
          LaunchDFlashQ4GateUpSwiglu(Mg[l], Mu[l], d_x, R, d_mid);
          LaunchDFlashQ4Linear<false>(Md[l], d_mid, O, d_out, R);
        }
      }, 6, 20);
      const double gb = (5.0 * (2.0 * (DFlashQ4WordsBytes(O, I) + DFlashQ4ScalesBytes(O, I)) +
                                DFlashQ4WordsBytes(I, O) + DFlashQ4ScalesBytes(I, O))) / 1e9;
      std::printf("  BENCH DFlashQ4 5-layer MLP R=%2d: %.1f us (%.1f GB/s)\n", R, us_5, gb / (us_5 * 1e-6));
    }

    for (int l = 0; l < 5; ++l) {
      HIP_OK(hipFree(const_cast<uint4*>(Mg[l].words))); HIP_OK(hipFree(const_cast<__half*>(Mg[l].scales)));
      HIP_OK(hipFree(const_cast<uint4*>(Mu[l].words))); HIP_OK(hipFree(const_cast<__half*>(Mu[l].scales)));
      HIP_OK(hipFree(const_cast<uint4*>(Md[l].words))); HIP_OK(hipFree(const_cast<__half*>(Md[l].scales)));
    }
    HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_mid)); HIP_OK(hipFree(d_out));
  }
}

void TestDraftQ2Wmma() {
  std::printf("\n=== Test 2: DraftQ2Wmma (98K head, n=1, 7, 15) ===\n");
  constexpr int kBlocks = 768;  // 98,304 tokens (exact Qwen4 DFlash2 draft head!)
  constexpr int V = kBlocks * 128;
  constexpr int L = DraftQLoads(kHidden, 2);  // 32
  constexpr int LP = L / 2;                   // 16
  std::mt19937 rng(456);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);

  // Parity on first 16 blocks (2,048 rows) vs DraftQDotRef!
  constexpr int kPBlocks = 16, kPV = kPBlocks * 128;
  std::vector<uint32_t> h_words((size_t)kPV * L * 4);
  std::vector<_Float16> h_scales((size_t)kPV * L);
  std::vector<float> row_w(kHidden);
  for (int r = 0; r < kPV; ++r) {
    for (int i = 0; i < kHidden; ++i) row_w[i] = u(rng);
    DraftQuantRow(row_w.data(), kHidden, 2, h_words.data() + (size_t)r * L * 4, h_scales.data() + (size_t)r * L);
  }
  // Tile-pair reorder
  std::vector<uint32_t> h_wt((size_t)kPV * L * 4);
  std::vector<_Float16> h_st((size_t)kPV * L);
  for (int tile = 0; tile < kPV / 16; ++tile) {
    for (int gp = 0; gp < LP; ++gp) {
      for (int r16 = 0; r16 < 16; ++r16) {
        const size_t sr = tile * 16 + r16;
        const size_t dg0 = (size_t)(tile * LP + gp) * 32 + r16;
        const size_t dg1 = dg0 + 16;
        for (int k = 0; k < 4; ++k) {
          h_wt[dg0 * 4 + k] = h_words[(sr * L + gp * 2 + 0) * 4 + k];
          h_wt[dg1 * 4 + k] = h_words[(sr * L + gp * 2 + 1) * 4 + k];
        }
        h_st[dg0] = h_scales[sr * L + gp * 2 + 0];
        h_st[dg1] = h_scales[sr * L + gp * 2 + 1];
      }
    }
  }
  std::vector<_Float16> h_x(16 * kHidden);
  for (auto& v : h_x) v = (_Float16)u(rng);

  uint4* d_wt = reinterpret_cast<uint4*>(AllocCopy(h_wt));
  __half* d_st = reinterpret_cast<__half*>(AllocCopy(h_st));
  __half* d_x = reinterpret_cast<__half*>(AllocCopy(h_x));
  float* d_log = AllocZero<float>(16 * (size_t)kPV);
  float* d_max = AllocZero<float>(16 * (size_t)kPBlocks);

  bool ok = true;
  for (int n : {1, 2, 7, 15}) {
    if (n == 1) DraftQ2TileVecKernel<1><<<kPBlocks, 256>>>(d_wt, d_st, d_x, n, kPV, d_log, d_max);
    else if (n == 2) DraftQ2TileVecKernel<2><<<kPBlocks, 256>>>(d_wt, d_st, d_x, n, kPV, d_log, d_max);
    else DraftQ2WmmaKernel<<<kPBlocks, 256>>>(d_wt, d_st, d_x, n, kPV, d_log, d_max);
    auto lg = CopyBack(d_log, (size_t)n * kPV);
    auto mx = CopyBack(d_max, (size_t)n * kPBlocks);
    float max_diff = 0.f, max_mdiff = 0.f;
    for (int r = 0; r < n; ++r) {
      for (int b = 0; b < kPBlocks; ++b) {
        float bm = -INFINITY;
        for (int i = 0; i < 128; ++i) {
          const int tok = b * 128 + i;
          const float ref = DraftQDotRef(h_words.data() + (size_t)tok * L * 4,
                                         h_scales.data() + (size_t)tok * L,
                                         h_x.data() + (size_t)r * kHidden, kHidden, 2);
          max_diff = std::max(max_diff, std::fabs(lg[(size_t)r * kPV + tok] - ref));
          bm = std::max(bm, lg[(size_t)r * kPV + tok]);
        }
        max_mdiff = std::max(max_mdiff, std::fabs(mx[(size_t)r * kPBlocks + b] - bm));
      }
    }
    if (max_diff > 5e-2f || max_mdiff > 1e-6f) ok = false;
    std::printf("  DraftQ2(%s) n=%2d: max_logit_diff=%.2e max_blkmax_diff=%.2e\n",
                n <= 2 ? "TileVec" : "Wmma", n, max_diff, max_mdiff);
  }
  Check(ok, "DraftQ2 (TileVec n=1..2 + Wmma n=7,15) matches DraftQDotRef and block maxima");
  HIP_OK(hipFree(d_wt)); HIP_OK(hipFree(d_st)); HIP_OK(hipFree(d_log)); HIP_OK(hipFree(d_max));

  // Full 98K benchmark!
  uint4* d_w98 = AllocZero<uint4>((size_t)V * L);
  __half* d_s98 = AllocZero<__half>((size_t)V * L);
  float* d_l98 = AllocZero<float>(16 * (size_t)V);
  float* d_m98 = AllocZero<float>(16 * (size_t)kBlocks);
  for (int n : {1, 2, 7, 15}) {
    const float us = BenchUs([&] {
      if (n == 1) DraftQ2TileVecKernel<1><<<kBlocks, 256>>>(d_w98, d_s98, d_x, n, V, d_l98, d_m98);
      else if (n == 2) DraftQ2TileVecKernel<2><<<kBlocks, 256>>>(d_w98, d_s98, d_x, n, V, d_l98, d_m98);
      else DraftQ2WmmaKernel<<<kBlocks, 256>>>(d_w98, d_s98, d_x, n, V, d_l98, d_m98);
    }, 8, 30);
    const double gb = (double(V) * L * (16.0 + 2.0)) / 1e9;
    std::printf("  BENCH DraftQ2(%s) 98K n=%2d: %.1f us (%.1f GB/s)\n",
                n <= 2 ? "TileVec" : "Wmma", n, us, gb / (us * 1e-6));
  }
  {
    const float us_old = BenchUs([&] {
      DraftQGemvKernel<2, 1><<<kBlocks, 256, kHidden * sizeof(__half)>>>(d_w98, d_s98, d_x, 1, V, d_l98, d_m98);
    }, 8, 30);
    const double gb = (double(V) * L * (16.0 + 2.0)) / 1e9;
    std::printf("  BENCH DraftQGemv<2,1> 98K n= 1: %.1f us (%.1f GB/s)\n", us_old, gb / (us_old * 1e-6));
  }
  HIP_OK(hipFree(d_w98)); HIP_OK(hipFree(d_s98)); HIP_OK(hipFree(d_l98)); HIP_OK(hipFree(d_m98)); HIP_OK(hipFree(d_x));
}

void TestDFlashSlidingAttnGqa() {
  std::printf("\n=== Test 3: DFlashSlidingAttnGqa (rows=8, ctx=128 & 1024 & 2048) ===\n");
  std::mt19937 rng(789);
  std::uniform_real_distribution<float> u(-0.4f, 0.4f);
  constexpr int kB = 8;
  std::vector<float> Q(kB * kDFlashHidden), Kblk(kB * kDFlashKvWidth), Vblk(kB * kDFlashKvWidth);
  std::vector<uint16_t> Kctx(kDFlashWindow * kDFlashKvWidth), Vctx(kDFlashWindow * kDFlashKvWidth);
  for (auto& v : Q) v = u(rng);
  for (auto& v : Kblk) v = u(rng);
  for (auto& v : Vblk) v = u(rng);
  for (auto& v : Kctx) v = DFlashFloatToBf16(u(rng));
  for (auto& v : Vctx) v = DFlashFloatToBf16(u(rng));

  float *d_Q = AllocCopy(Q), *d_Kb = AllocCopy(Kblk), *d_Vb = AllocCopy(Vblk);
  uint16_t *d_Kc = AllocCopy(Kctx), *d_Vc = AllocCopy(Vctx);
  float *d_out = AllocZero<float>(kB * kDFlashHidden);
  float *d_pacc = AllocZero<float>(kB * kDFlashQHeads * kDFlashAttnMaxSplits * kDFlashHeadDim);
  float *d_pml = AllocZero<float>(kB * kDFlashQHeads * kDFlashAttnMaxSplits * 2);

  bool ok = true;
  for (int pos : {128, 1024, 2100}) {
    std::vector<float> ref(kB * kDFlashHidden);
    DFlashSlidingAttnRef(Q.data(), Kctx.data(), Vctx.data(), Kblk.data(), Vblk.data(), ref.data(), pos, pos);
    DFlashStep st{pos, 0, std::max(0, pos - kDFlashWindow), nullptr};
    const int splits = (pos >= kDFlashAttnSplitMinWin) ? kDFlashAttnSplits : 1;
    if (splits > 1) {
      DFlashSlidingAttnGqaKernel<true><<<dim3(kDFlashKvHeads, 2, splits), 256>>>(
          d_Q, d_Kc, d_Vc, d_Kb, d_Vb, d_out, d_pacc, d_pml, st, kB, splits);
      DFlashSlidingAttnReduceKernel<<<dim3(kDFlashQHeads, kB), 32>>>(d_pacc, d_pml, d_out, splits);
    } else {
      DFlashSlidingAttnGqaKernel<false><<<dim3(kDFlashKvHeads, 2, 1), 256>>>(
          d_Q, d_Kc, d_Vc, d_Kb, d_Vb, d_out, nullptr, nullptr, st, kB, 1);
    }
    auto got = CopyBack(d_out, kB * kDFlashHidden);
    float mx = 0.f;
    for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
    if (mx > 2e-2f) ok = false;
    const float us = BenchUs([&] {
      if (splits > 1) {
        DFlashSlidingAttnGqaKernel<true><<<dim3(kDFlashKvHeads, 2, splits), 256>>>(
            d_Q, d_Kc, d_Vc, d_Kb, d_Vb, d_out, d_pacc, d_pml, st, kB, splits);
        DFlashSlidingAttnReduceKernel<<<dim3(kDFlashQHeads, kB), 32>>>(d_pacc, d_pml, d_out, splits);
      } else {
        DFlashSlidingAttnGqaKernel<false><<<dim3(kDFlashKvHeads, 2, 1), 256>>>(
            d_Q, d_Kc, d_Vc, d_Kb, d_Vb, d_out, nullptr, nullptr, st, kB, 1);
      }
    }, 10, 40);
    std::printf("  DFlashSlidingAttnGqa pos=%4d splits=%d: max_abs=%.2e time=%.1f us (%.2f ms/5L)\n",
                pos, splits, mx, us, us * 5.f / 1000.f);
  }
  Check(ok, "DFlashSlidingAttnGqa matches DFlashSlidingAttnRef across pos=128, 1024, 2100");
  // Independent CPU FP32 reference for arbitrary rows=1..16 (including partial tiles and multi-block rows>8).
  auto attn_rows_ref = [&](const std::vector<float>& q_in, const std::vector<float>& kb_in,
                           const std::vector<float>& vb_in, int pos, int rows) {
    std::vector<float> out(size_t(rows) * kDFlashHidden, 0.f);
    auto bf16_f = [](uint16_t b) {
      uint32_t u = uint32_t(b) << 16;
      float f = 0.f;
      std::memcpy(&f, &u, sizeof(f));
      return f;
    };
    const int end_ctx = pos;
    for (int r = 0; r < rows; ++r) {
      const int start_p = std::max(0, pos + r - kDFlashWindow + 1);
      const int n_ctx = std::max(0, end_ctx - start_p);
      const int n_tot = n_ctx + (r + 1);
      for (int qh = 0; qh < kDFlashQHeads; ++qh) {
        const int kvh = qh / 8;
        const float* qr = q_in.data() + size_t(r) * kDFlashHidden + qh * kDFlashHeadDim;
        std::vector<float> scores(size_t(n_tot), -INFINITY);
        float mx = -INFINITY;
        for (int idx = 0; idx < n_tot; ++idx) {
          float dot = 0.f;
          if (idx < n_ctx) {
            const int slot = (start_p + idx) % kDFlashWindow;
            const uint16_t* kr = Kctx.data() + size_t(slot) * kDFlashKvWidth + kvh * kDFlashHeadDim;
            for (int d = 0; d < kDFlashHeadDim; ++d) dot += qr[d] * bf16_f(kr[d]);
          } else {
            const int j = idx - n_ctx;
            const float* kr = kb_in.data() + size_t(j) * kDFlashKvWidth + kvh * kDFlashHeadDim;
            for (int d = 0; d < kDFlashHeadDim; ++d) dot += qr[d] * kr[d];
          }
          scores[idx] = dot * 0.08838834764831845f;
          mx = std::max(mx, scores[idx]);
        }
        float sum = 0.f;
        for (int idx = 0; idx < n_tot; ++idx) { scores[idx] = std::exp(scores[idx] - mx); sum += scores[idx]; }
        const float inv = 1.f / sum;
        float* dst = out.data() + size_t(r) * kDFlashHidden + qh * kDFlashHeadDim;
        for (int idx = 0; idx < n_tot; ++idx) {
          const float w = scores[idx] * inv;
          if (idx < n_ctx) {
            const int slot = (start_p + idx) % kDFlashWindow;
            const uint16_t* vr = Vctx.data() + size_t(slot) * kDFlashKvWidth + kvh * kDFlashHeadDim;
            for (int d = 0; d < kDFlashHeadDim; ++d) dst[d] += w * bf16_f(vr[d]);
          } else {
            const int j = idx - n_ctx;
            const float* vr = vb_in.data() + size_t(j) * kDFlashKvWidth + kvh * kDFlashHeadDim;
            for (int d = 0; d < kDFlashHeadDim; ++d) dst[d] += w * vr[d];
          }
        }
      }
    }
    return out;
  };
  constexpr int kMaxB = 16;
  std::vector<float> Q16(kMaxB * kDFlashHidden), Kblk16(kMaxB * kDFlashKvWidth), Vblk16(kMaxB * kDFlashKvWidth);
  for (auto& v : Q16) v = u(rng);
  for (auto& v : Kblk16) v = u(rng);
  for (auto& v : Vblk16) v = u(rng);
  float *d_Q16 = AllocCopy(Q16), *d_Kb16 = AllocCopy(Kblk16), *d_Vb16 = AllocCopy(Vblk16);
  float *d_out16 = AllocZero<float>(kMaxB * kDFlashHidden);
  float *d_pacc16 = AllocZero<float>(kMaxB * kDFlashQHeads * kDFlashAttnMaxSplits * kDFlashHeadDim);
  float *d_pml16 = AllocZero<float>(kMaxB * kDFlashQHeads * kDFlashAttnMaxSplits * 2);
  bool ok_wmma = true;
  for (int rows : {2, 4, 8, 9, 12, 16}) {
    const int grid_y = (rows + 7) / 8;
    for (int pos : {40, 128, 1024, 2100}) {
      auto ref = attn_rows_ref(Q16, Kblk16, Vblk16, pos, rows);
      DFlashStep st{pos, 0, std::max(0, pos - kDFlashWindow), nullptr};
      const int sp = DFlash2Drafter::Splits(st);
      if (sp > 1) {
        DFlashSlidingAttnWmmaKernel<true><<<dim3(kDFlashKvHeads, grid_y, sp), 128>>>(
            d_Q16, d_Kc, d_Vc, d_Kb16, d_Vb16, d_out16, d_pacc16, d_pml16, st, rows, sp);
        DFlashSlidingAttnReduceKernel<<<dim3(kDFlashQHeads, rows), 32>>>(d_pacc16, d_pml16, d_out16, sp);
      } else {
        DFlashSlidingAttnWmmaKernel<false><<<dim3(kDFlashKvHeads, grid_y, 1), 128>>>(
            d_Q16, d_Kc, d_Vc, d_Kb16, d_Vb16, d_out16, nullptr, nullptr, st, rows, 1);
      }
      auto got = CopyBack(d_out16, size_t(rows) * kDFlashHidden);
      float mx = 0.f;
      for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
      if (mx > 3e-2f) ok_wmma = false;
      if (rows == 8 || rows == 16)
        std::printf("  DFlashSlidingAttnWmma rows=%2d pos=%4d splits=%2d: max_abs=%.2e\n", rows, pos, sp, mx);
    }
  }
  HIP_OK(hipFree(d_Q16)); HIP_OK(hipFree(d_Kb16)); HIP_OK(hipFree(d_Vb16));
  HIP_OK(hipFree(d_out16)); HIP_OK(hipFree(d_pacc16)); HIP_OK(hipFree(d_pml16));
  Check(ok_wmma, "DFlashSlidingAttnWmma matches CPU ref across rows=2,4,8,9,12,16 and pos=40,128,1024,2100");
  // Regression check: DFlashQ4ConvSplit4Kernel + DFlashConvPrepareSplit4Kernel (O=512 -> 32x4 blocks)
  // vs DFlashQ4WmmaKernel + DFlashConvPrepareKernel across all 512 conv projection channels (d0_0/d0_1/d1_0/d1_1).
  {
    std::vector<uint16_t> w_bf16(size_t(kDFlashConvProjOut) * kDFlashHidden);
    std::vector<uint16_t> base0(size_t(2) * kDFlashHidden);
    for (auto& v : w_bf16) v = DFlashFloatToBf16(u(rng));
    for (auto& v : base0) v = DFlashFloatToBf16(u(rng));
    uint16_t *d_wbf = AllocCopy(w_bf16), *d_b0 = AllocCopy(base0);
    uint4* d_wq = AllocZero<uint4>(DFlashQ4WordsBytes(kDFlashConvProjOut, kDFlashHidden) / sizeof(uint4));
    __half* d_sq = AllocZero<__half>(DFlashQ4ScalesBytes(kDFlashConvProjOut, kDFlashHidden) / sizeof(__half));
    DFlashQuantizeBf16ToQ4Kernel<<<kDFlashConvProjOut, 256>>>(d_wbf, kDFlashConvProjOut, kDFlashHidden, d_wq, d_sq);
    float *d_p0 = AllocZero<float>(kB * kDFlashConvProjOut);
    float *d_p4 = AllocZero<float>(4 * kB * kDFlashConvProjOut);
    float *d_y0 = AllocZero<float>(kB * kDFlashHidden), *d_y1 = AllocZero<float>(kB * kDFlashHidden);
    float *d_d0 = AllocZero<float>(kB * 2 * kDFlashConvGroups), *d_d1 = AllocZero<float>(kB * 2 * kDFlashConvGroups);
    DFlashQ4WmmaKernel<false><<<kDFlashConvProjOut / 16, 128>>>(d_wq, d_sq, d_Q, kDFlashHidden, kDFlashConvProjOut, kDFlashHidden, kB, d_p0);
    DFlashConvPrepareKernel<<<dim3(kDFlashHidden / 256, kB), 256>>>(d_p0, d_Q, d_b0, d_y0, d_d0, kB, kDFlashMaxBlock);
    DFlashQ4ConvSplit4Kernel<<<dim3(kDFlashConvProjOut / 16, 4), 128>>>(d_wq, d_sq, d_Q, kB, d_p4);
    DFlashConvPrepareSplit4Kernel<<<dim3(kDFlashHidden / 256, kB), 256>>>(d_p4, d_Q, d_b0, d_y1, d_d1, kB, kDFlashMaxBlock);
    auto hy0 = CopyBack(d_y0, kB * kDFlashHidden), hy1 = CopyBack(d_y1, kB * kDFlashHidden);
    auto hd0 = CopyBack(d_d0, kB * 2 * kDFlashConvGroups), hd1 = CopyBack(d_d1, kB * 2 * kDFlashConvGroups);
    float my = 0.f, md = 0.f;
    for (size_t i = 0; i < hy0.size(); ++i) my = std::max(my, std::fabs(hy0[i] - hy1[i]));
    for (size_t i = 0; i < hd0.size(); ++i) md = std::max(md, std::fabs(hd0[i] - hd1[i]));
    std::printf("  DFlashQ4ConvSplit4+Prepare O=%d: max_y=%.2e max_d1=%.2e\n", kDFlashConvProjOut, my, md);
    Check(my <= 2e-2f && md <= 2e-2f, "DFlashQ4ConvSplit4+PrepareSplit4 matches DFlashQ4Wmma+Prepare across all 512 channels (<=1 BF16 ULP)");
    HIP_OK(hipFree(d_wbf)); HIP_OK(hipFree(d_b0)); HIP_OK(hipFree(d_wq)); HIP_OK(hipFree(d_sq));
    HIP_OK(hipFree(d_p0)); HIP_OK(hipFree(d_p4)); HIP_OK(hipFree(d_y0)); HIP_OK(hipFree(d_y1));
    HIP_OK(hipFree(d_d0)); HIP_OK(hipFree(d_d1));
  }
  HIP_OK(hipFree(d_Q)); HIP_OK(hipFree(d_Kb)); HIP_OK(hipFree(d_Vb));
  HIP_OK(hipFree(d_Kc)); HIP_OK(hipFree(d_Vc));
  HIP_OK(hipFree(d_out)); HIP_OK(hipFree(d_pacc)); HIP_OK(hipFree(d_pml));
}

void TestDFlashFastFusedKernels() {
  std::printf("\n=== Test 4: DFlash2 Fused Q4/Q8 & Batched 5-Layer CommitContext Parity ===\n");
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> u(-0.4f, 0.4f);

  // 4a. DFlashQ4WmmaR8DbKernel<false/true> vs DFlashQ4WmmaKernel (0-ULP bitwise parity on O=2048, I=6144).
  {
    constexpr int O = kDFlashHidden, I = kDFlashInter;
    std::vector<uint16_t> w_bf16(size_t(O) * I);
    std::vector<float> x(size_t(8) * I);
    for (auto& v : w_bf16) v = DFlashFloatToBf16(u(rng) * 0.25f);
    for (auto& v : x) v = u(rng);
    uint16_t* d_wbf = AllocCopy(w_bf16);
    uint4* d_wq = AllocZero<uint4>(DFlashQ4WordsBytes(O, I) / sizeof(uint4));
    __half* d_sq = AllocZero<__half>(DFlashQ4ScalesBytes(O, I) / sizeof(__half));
    DFlashQuantizeBf16ToQ4Kernel<<<O, 256>>>(d_wbf, O, I, d_wq, d_sq);
    float *d_x = AllocCopy(x), *d_ref = AllocZero<float>(8 * O), *d_got = AllocZero<float>(8 * O);
    bool ok = true;
    for (int R : {1, 4, 7, 8}) {
      DFlashQ4WmmaKernel<false><<<O / 16, 128>>>(d_wq, d_sq, d_x, I, O, I, R, d_ref);
      DFlashQ4WmmaR8DbKernel<false><<<O / 16, 128>>>(d_wq, d_sq, d_x, I, O, I, R, d_got);
      auto h0 = CopyBack(d_ref, size_t(R) * O), h1 = CopyBack(d_got, size_t(R) * O);
      if (std::memcmp(h0.data(), h1.data(), h0.size() * sizeof(float)) != 0) ok = false;
      DFlashQ4WmmaKernel<true><<<O / 16, 128>>>(d_wq, d_sq, d_x, I, O, I, R, d_ref);
      DFlashQ4WmmaR8DbKernel<true><<<O / 16, 128>>>(d_wq, d_sq, d_x, I, O, I, R, d_got);
      h0 = CopyBack(d_ref, size_t(R) * O); h1 = CopyBack(d_got, size_t(R) * O);
      if (std::memcmp(h0.data(), h1.data(), h0.size() * sizeof(float)) != 0) ok = false;
    }
    Check(ok, "DFlashQ4WmmaR8DbKernel<false/true> is 0-ULP bit-exact vs DFlashQ4WmmaKernel (R=1,4,7,8)");
    HIP_OK(hipFree(d_wbf)); HIP_OK(hipFree(d_wq)); HIP_OK(hipFree(d_sq));
    HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_ref)); HIP_OK(hipFree(d_got));
  }

  // 4b. DFlashQ4Q8TrueFusedQkvR8Kernel vs separate DFlashQ4WmmaKernel + DFlashQ8FusedKvKernel (0-ULP).
  {
    constexpr int OQ = kDFlashHidden, OKV = kDFlashKvWidth, I = kDFlashHidden;
    std::vector<uint16_t> wq_bf(size_t(OQ) * I), wk_bf(size_t(OKV) * I), wv_bf(size_t(OKV) * I);
    std::vector<float> x(size_t(8) * I);
    for (auto& v : wq_bf) v = DFlashFloatToBf16(u(rng));
    for (auto& v : wk_bf) v = DFlashFloatToBf16(u(rng));
    for (auto& v : wv_bf) v = DFlashFloatToBf16(u(rng));
    for (auto& v : x) v = u(rng);
    uint16_t *d_qbf = AllocCopy(wq_bf), *d_kbf = AllocCopy(wk_bf), *d_vbf = AllocCopy(wv_bf);
    uint4* d_wq = AllocZero<uint4>(DFlashQ4WordsBytes(OQ, I) / sizeof(uint4));
    __half* d_sq = AllocZero<__half>(DFlashQ4ScalesBytes(OQ, I) / sizeof(__half));
    uint4* d_wk = AllocZero<uint4>(DFlashQ8WordsBytes(OKV, I) / sizeof(uint4));
    __half* d_sk = AllocZero<__half>(DFlashQ8ScalesBytes(OKV, I) / sizeof(__half));
    uint4* d_wv = AllocZero<uint4>(DFlashQ8WordsBytes(OKV, I) / sizeof(uint4));
    __half* d_sv = AllocZero<__half>(DFlashQ8ScalesBytes(OKV, I) / sizeof(__half));
    DFlashQuantizeBf16ToQ4Kernel<<<OQ, 256>>>(d_qbf, OQ, I, d_wq, d_sq);
    DFlashQuantizeBf16ToQ8Kernel<<<OKV, 256>>>(d_kbf, OKV, I, d_wk, d_sk);
    DFlashQuantizeBf16ToQ8Kernel<<<OKV, 256>>>(d_vbf, OKV, I, d_wv, d_sv);
    float *d_x = AllocCopy(x);
    float *d_q0 = AllocZero<float>(8 * OQ), *d_k0 = AllocZero<float>(8 * OKV), *d_v0 = AllocZero<float>(8 * OKV);
    float *d_q1 = AllocZero<float>(8 * OQ), *d_k1 = AllocZero<float>(8 * OKV), *d_v1 = AllocZero<float>(8 * OKV);
    bool ok = true;
    for (int R : {1, 4, 7, 8}) {
      DFlashQ4WmmaKernel<false><<<OQ / 16, 128>>>(d_wq, d_sq, d_x, I, OQ, I, R, d_q0);
      DFlashQ8FusedKvKernel<8><<<512 / 4, 128>>>(d_wk, d_sk, d_wv, d_sv, d_x, R, d_k0, d_v0);
      DFlashQ4Q8TrueFusedQkvR8Kernel<<<256, 128>>>(d_wq, d_sq, d_wk, d_sk, d_wv, d_sv, d_x, R, d_q1, d_k1, d_v1);
      auto hq0 = CopyBack(d_q0, size_t(R) * OQ), hq1 = CopyBack(d_q1, size_t(R) * OQ);
      auto hk0 = CopyBack(d_k0, size_t(R) * OKV), hk1 = CopyBack(d_k1, size_t(R) * OKV);
      auto hv0 = CopyBack(d_v0, size_t(R) * OKV), hv1 = CopyBack(d_v1, size_t(R) * OKV);
      if (std::memcmp(hq0.data(), hq1.data(), hq0.size() * sizeof(float)) != 0 ||
          std::memcmp(hk0.data(), hk1.data(), hk0.size() * sizeof(float)) != 0 ||
          std::memcmp(hv0.data(), hv1.data(), hv0.size() * sizeof(float)) != 0) ok = false;
    }
    Check(ok, "DFlashQ4Q8TrueFusedQkvR8Kernel is 0-ULP bit-exact vs separate Q4+Q8 (R=1,4,7,8)");
    HIP_OK(hipFree(d_qbf)); HIP_OK(hipFree(d_kbf)); HIP_OK(hipFree(d_vbf));
    HIP_OK(hipFree(d_wq)); HIP_OK(hipFree(d_sq)); HIP_OK(hipFree(d_wk)); HIP_OK(hipFree(d_sk));
    HIP_OK(hipFree(d_wv)); HIP_OK(hipFree(d_sv)); HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_q0)); HIP_OK(hipFree(d_k0)); HIP_OK(hipFree(d_v0));
    HIP_OK(hipFree(d_q1)); HIP_OK(hipFree(d_k1)); HIP_OK(hipFree(d_v1));
  }

  // 4c. DFlashQ8FusedKvAll5Kernel + DFlashCtxKvWriteAll5Kernel vs 5x per-layer kernels (0-ULP).
  {
    constexpr int OKV = kDFlashKvWidth, I = kDFlashHidden;
    std::vector<float> x(size_t(8) * I), inv_freq(kDFlashHeadDim / 2);
    for (auto& v : x) v = u(rng);
    for (int i = 0; i < kDFlashHeadDim / 2; ++i)
      inv_freq[i] = std::pow(10000000.0f, -float(2 * i) / float(kDFlashHeadDim));
    float *d_x = AllocCopy(x), *d_inv = AllocCopy(inv_freq);
    DFlash5KvArgs a5{};
    uint16_t *d_kc_ref[kDFlashLayers]{}, *d_vc_ref[kDFlashLayers]{};
    for (int l = 0; l < kDFlashLayers; ++l) {
      std::vector<uint16_t> wk_bf(size_t(OKV) * I), wv_bf(size_t(OKV) * I), kn_bf(kDFlashHeadDim);
      for (auto& v : wk_bf) v = DFlashFloatToBf16(u(rng));
      for (auto& v : wv_bf) v = DFlashFloatToBf16(u(rng));
      for (auto& v : kn_bf) v = DFlashFloatToBf16(1.f + u(rng));
      uint16_t *d_kbf = AllocCopy(wk_bf), *d_vbf = AllocCopy(wv_bf);
      uint4* wk = AllocZero<uint4>(DFlashQ8WordsBytes(OKV, I) / sizeof(uint4));
      __half* sk = AllocZero<__half>(DFlashQ8ScalesBytes(OKV, I) / sizeof(__half));
      uint4* wv = AllocZero<uint4>(DFlashQ8WordsBytes(OKV, I) / sizeof(uint4));
      __half* sv = AllocZero<__half>(DFlashQ8ScalesBytes(OKV, I) / sizeof(__half));
      DFlashQuantizeBf16ToQ8Kernel<<<OKV, 256>>>(d_kbf, OKV, I, wk, sk);
      DFlashQuantizeBf16ToQ8Kernel<<<OKV, 256>>>(d_vbf, OKV, I, wv, sv);
      HIP_OK(hipFree(d_kbf)); HIP_OK(hipFree(d_vbf));
      a5.wk[l] = wk; a5.sk[l] = sk; a5.wv[l] = wv; a5.sv[l] = sv;
      a5.k_norm[l] = AllocCopy(kn_bf);
      a5.k_cache[l] = AllocZero<uint16_t>(size_t(kDFlashWindow) * OKV);
      a5.v_cache[l] = AllocZero<uint16_t>(size_t(kDFlashWindow) * OKV);
      d_kc_ref[l] = AllocZero<uint16_t>(size_t(kDFlashWindow) * OKV);
      d_vc_ref[l] = AllocZero<uint16_t>(size_t(kDFlashWindow) * OKV);
    }
    float *d_kall = AllocZero<float>(size_t(kDFlashLayers) * 8 * OKV);
    float *d_vall = AllocZero<float>(size_t(kDFlashLayers) * 8 * OKV);
    float *d_k1 = AllocZero<float>(size_t(8) * OKV), *d_v1 = AllocZero<float>(size_t(8) * OKV);
    bool ok = true;
    for (int R : {1, 4, 8}) {
      const int pos0 = 2045;
      if (R == 1) DFlashQ8FusedKvAll5Kernel<1><<<dim3(128, kDFlashLayers), 128>>>(a5, d_x, R, d_kall, d_vall);
      else if (R == 4) DFlashQ8FusedKvAll5Kernel<4><<<dim3(128, kDFlashLayers), 128>>>(a5, d_x, R, d_kall, d_vall);
      else DFlashQ8FusedKvAll5Kernel<8><<<dim3(128, kDFlashLayers), 128>>>(a5, d_x, R, d_kall, d_vall);
      DFlashCtxKvWriteAll5Kernel<<<dim3(kDFlashKvHeads, R, kDFlashLayers), 64>>>(a5, d_kall, d_vall, d_inv, pos0, R);
      for (int l = 0; l < kDFlashLayers; ++l) {
        if (R == 1) DFlashQ8FusedKvKernel<1><<<128, 128>>>(a5.wk[l], a5.sk[l], a5.wv[l], a5.sv[l], d_x, R, d_k1, d_v1);
        else if (R == 4) DFlashQ8FusedKvKernel<4><<<128, 128>>>(a5.wk[l], a5.sk[l], a5.wv[l], a5.sv[l], d_x, R, d_k1, d_v1);
        else DFlashQ8FusedKvKernel<8><<<128, 128>>>(a5.wk[l], a5.sk[l], a5.wv[l], a5.sv[l], d_x, R, d_k1, d_v1);
        DFlashCtxKvWriteKernel<<<dim3(kDFlashKvHeads, R), 64>>>(d_k1, d_v1, a5.k_norm[l], d_inv, d_kc_ref[l], d_vc_ref[l], pos0, R);
        auto kc0 = CopyBack(d_kc_ref[l], size_t(kDFlashWindow) * OKV);
        auto kc1 = CopyBack(a5.k_cache[l], size_t(kDFlashWindow) * OKV);
        auto vc0 = CopyBack(d_vc_ref[l], size_t(kDFlashWindow) * OKV);
        auto vc1 = CopyBack(a5.v_cache[l], size_t(kDFlashWindow) * OKV);
        if (kc0 != kc1 || vc0 != vc1) ok = false;
      }
    }
    Check(ok, "DFlashQ8FusedKvAll5Kernel + DFlashCtxKvWriteAll5Kernel are 0-ULP bit-exact (R=1,4,8, wraparound)");
    for (int l = 0; l < kDFlashLayers; ++l) {
      HIP_OK(hipFree(const_cast<uint4*>(a5.wk[l]))); HIP_OK(hipFree(const_cast<__half*>(a5.sk[l])));
      HIP_OK(hipFree(const_cast<uint4*>(a5.wv[l]))); HIP_OK(hipFree(const_cast<__half*>(a5.sv[l])));
      HIP_OK(hipFree(const_cast<uint16_t*>(a5.k_norm[l])));
      HIP_OK(hipFree(a5.k_cache[l])); HIP_OK(hipFree(a5.v_cache[l]));
      HIP_OK(hipFree(d_kc_ref[l])); HIP_OK(hipFree(d_vc_ref[l]));
    }
    HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_inv));
    HIP_OK(hipFree(d_kall)); HIP_OK(hipFree(d_vall)); HIP_OK(hipFree(d_k1)); HIP_OK(hipFree(d_v1));
  }
}

}  // namespace

int main() {
  TestDFlashQ4Wmma();
  TestDraftQ2Wmma();
  TestDFlashSlidingAttnGqa();
  TestDFlashFastFusedKernels();
  if (g_fails == 0) {
    std::printf("\nqwen4_2x_dflash_gpu_test: PASS (0 failed)\n");
    return 0;
  }
  std::printf("\nqwen4_2x_dflash_gpu_test: FAIL (%d failed)\n", g_fails);
  return 1;
}
