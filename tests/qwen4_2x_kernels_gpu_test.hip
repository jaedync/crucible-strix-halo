// Standalone GPU parity, row-invariance, and latency benchmark for Qwen4 v0.44.26 breakthroughs:
//   1. HcQ8WmmaHiLoLaunch (fused 2-launch hi+lo FP16 WMMA INT8 HC, R = 1..16) vs LaunchHcQ8Rows
//   2. LaunchGdnVerifySplit (R = 1..16) vs GdnKernel / GdnVerifyKernel
//   3. Packed LaunchGdnVerifySplit (2 or 3 spans) vs one solo launch per span, bit for bit
// Build:
//   hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4_2x_kernels_gpu_test.hip -o build/qwen4_2x_kernels_gpu_test
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif

#include "../engine/layers/gdn_verify_split.h"
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma_hilo.h"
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
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      s.max_abs = INFINITY;
      s.rel_l2 = INFINITY;
      return s;
    }
    const double d = double(a[i]) - double(b[i]);
    s.max_abs = std::max(s.max_abs, float(std::fabs(d)));
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  s.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  return s;
}

ErrStats CompareHalf(const __half* a, const __half* b, size_t n) {
  ErrStats s{};
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    uint16_t ua = 0, ub = 0;
    std::memcpy(&ua, a + i, 2);
    std::memcpy(&ub, b + i, 2);
    if (ua != ub) ++s.bit_diffs;
    const float fa = __half2float(a[i]), fb = __half2float(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
      s.max_abs = INFINITY;
      s.rel_l2 = INFINITY;
      return s;
    }
    const double d = double(fa) - double(fb);
    s.max_abs = std::max(s.max_abs, float(std::fabs(d)));
    num += d * d;
    den += double(fb) * double(fb);
  }
  s.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  return s;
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

void TestHcQ8WmmaHiLo() {
  std::printf("\n=== Test 1: HcQ8WmmaHiLo (R=1..16, M=260 & M=256) ===\n");
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  constexpr int kRMax = 16;

  for (int M : {kRank + kStreams, kRank}) {
    std::vector<_Float16> fn_h((size_t)M * kWide), up_h((size_t)kWide * kRank);
    for (auto& v : fn_h) v = (_Float16)dist(rng);
    for (auto& v : up_h) v = (_Float16)dist(rng);
    std::vector<float> w1(kWide), H((size_t)kRMax * kWide);
    for (auto& v : w1) v = 0.5f + dist(rng);
    // Include realistic large outlier activations (up to ~20.0) to stress hi+lo precision!
    for (size_t i = 0; i < H.size(); ++i) H[i] = dist(rng) * ((i % 97 == 0) ? 80.f : 2.f);

    std::vector<uint8_t> fnq_h(Hc8Bytes(M, kWide, kHc8FnGroup));
    std::vector<uint8_t> upq_h(Hc8Bytes(kWide, kRank, kHc8UpGroup));
    Hc8Quantize(fn_h.data(), M, kWide, kHc8FnGroup, fnq_h.data(), nullptr);
    Hc8Quantize(up_h.data(), kWide, kRank, kHc8UpGroup, upq_h.data(), nullptr);

    HcW8 q8{AllocCopy(fnq_h), AllocCopy(upq_h)};
    float* d_w1 = AllocCopy(w1);
    float* d_H = AllocCopy(H);
    float* d_x = AllocZero<float>((size_t)kRMax * kHidden);
    float* d_post = AllocZero<float>((size_t)kRMax * kStreams);
    float* d_xref = AllocZero<float>((size_t)kRMax * kHidden);
    float* d_pref = AllocZero<float>((size_t)kRMax * kStreams);
    HcWScratch sc = HcW2Alloc();
    const bool inject = (M > kRank);

    qwen4::LaunchHcQ8Rows(q8, M, d_w1, d_H, kRMax, d_xref, inject ? d_pref : nullptr, sc, nullptr, false, false);
    const auto x_ref = CopyBack(d_xref, (size_t)kRMax * kHidden);
    const auto p_ref = CopyBack(d_pref, (size_t)kRMax * kStreams);

    // Row-invariance reference from R=1 launches of every row 0..15.
    std::vector<float> x_r1((size_t)kRMax * kHidden), p_r1((size_t)kRMax * kStreams);
    for (int r = 0; r < kRMax; ++r) {
      HcQ8WmmaHiLoLaunch(M, d_w1, d_H + (size_t)r * kWide, 1, d_x, inject ? d_post : nullptr, sc, q8, false, false);
      auto xr = CopyBack(d_x, kHidden);
      auto pr = CopyBack(d_post, kStreams);
      std::copy(xr.begin(), xr.end(), x_r1.begin() + (size_t)r * kHidden);
      std::copy(pr.begin(), pr.end(), p_r1.begin() + (size_t)r * kStreams);
    }

    bool acc_ok = true, inv_ok = true, oob_ok = true;
    for (int R : {1, 2, 4, 7, 8, 9, 12, 16}) {
      HIP_OK(hipMemset(d_x, 0, (size_t)kRMax * kHidden * sizeof(float)));
      HIP_OK(hipMemset(d_post, 0, (size_t)kRMax * kStreams * sizeof(float)));
      HcQ8WmmaHiLoLaunch(M, d_w1, d_H, R, d_x, inject ? d_post : nullptr, sc, q8, false, false);
      const auto x_got = CopyBack(d_x, (size_t)kRMax * kHidden);
      const auto p_got = CopyBack(d_post, (size_t)kRMax * kStreams);
      const auto ex = CompareF32(x_got.data(), x_ref.data(), (size_t)R * kHidden);
      const auto ep = inject ? CompareF32(p_got.data(), p_ref.data(), (size_t)R * kStreams) : ErrStats{};
      const auto ix = CompareF32(x_got.data(), x_r1.data(), (size_t)R * kHidden);
      const auto ip = inject ? CompareF32(p_got.data(), p_r1.data(), (size_t)R * kStreams) : ErrStats{};
      if (ex.rel_l2 > 1e-4 || ep.rel_l2 > 1e-4) acc_ok = false;
      if (ix.bit_diffs != 0 || ip.bit_diffs != 0) inv_ok = false;
      for (size_t i = (size_t)R * kHidden; i < x_got.size(); ++i) if (x_got[i] != 0.f) oob_ok = false;
      if (inject)
        for (size_t i = (size_t)R * kStreams; i < p_got.size(); ++i) if (p_got[i] != 0.f) oob_ok = false;
      std::printf("  M=%d R=%2d: x_rel=%.2e x_max=%.2e p_rel=%.2e row_inv_bits=(%d,%d)\n",
                  M, R, ex.rel_l2, ex.max_abs, ep.rel_l2, ix.bit_diffs, ip.bit_diffs);
    }
    Check(acc_ok && oob_ok, M > kRank ? "HcQ8WmmaHiLo M=260 matches VALU FP32 (<1e-4 rel_l2, 0 OOB)"
                                      : "HcQ8WmmaHiLo M=256 matches VALU FP32 (<1e-4 rel_l2, 0 OOB)");
    Check(inv_ok, M > kRank ? "HcQ8WmmaHiLo M=260 is 0-bit row-invariant across R=1..16"
                            : "HcQ8WmmaHiLo M=256 is 0-bit row-invariant across R=1..16");

    if (M == kRank + kStreams) {
      // Cold-ish benchmark rotating across 16 copies (~70 MB > 32 MB MALL!) so numbers reflect real DRAM!
      constexpr int kCopies = 16;
      std::vector<HcW8> ring(kCopies);
      for (int c = 0; c < kCopies; ++c) ring[c] = {AllocCopy(fnq_h), AllocCopy(upq_h)};
      for (int R : {1, 2, 4, 8, 12, 16}) {
        int idx = 0;
        const float us_valu = BenchUs([&] {
          qwen4::LaunchHcQ8Rows(ring[idx++ % kCopies], M, d_w1, d_H, R, d_xref, d_pref, sc, nullptr, false, false);
        }, 16, 48);
        idx = 0;
        const float us_wmma = BenchUs([&] {
          HcQ8WmmaHiLoLaunch(M, d_w1, d_H, R, d_x, d_post, sc, ring[idx++ % kCopies], false, false);
        }, 16, 48);
        std::printf("  BENCH HC cold R=%2d: VALU=%.1f us (%.2f ms/81) | HiLoWMMA=%.1f us (%.2f ms/81) | speedup=%.2fx (save %.2f ms)\n",
                    R, us_valu, us_valu * 81.f / 1000.f, us_wmma, us_wmma * 81.f / 1000.f,
                    us_valu / us_wmma, (us_valu - us_wmma) * 81.f / 1000.f);
      }
      for (auto& r : ring) {
        HIP_OK(hipFree(const_cast<uint8_t*>(r.fn)));
        HIP_OK(hipFree(const_cast<uint8_t*>(r.up)));
      }
    }

    HIP_OK(hipFree(const_cast<uint8_t*>(q8.fn)));
    HIP_OK(hipFree(const_cast<uint8_t*>(q8.up)));
    HIP_OK(hipFree(d_w1)); HIP_OK(hipFree(d_H));
    HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_post));
    HIP_OK(hipFree(d_xref)); HIP_OK(hipFree(d_pref));
    for (void* p : {(void*)sc.part, (void*)sc.pss, (void*)sc.inv, (void*)sc.thi, (void*)sc.tlo,
                    (void*)sc.count, (void*)sc.flag, (void*)sc.part32, (void*)sc.pss32,
                    (void*)sc.inv32, (void*)sc.thi32})
      if (p) HIP_OK(hipFree(p));
  }
}

void TestGdnVerifySplit() {
  std::printf("\n=== Test 2: GdnVerifySplit (R=1..16, BF16 & FP32 state, replay=0..7) ===\n");
  GdnSplitScratch sc = GdnSplitAlloc();
  bool all_ok = true;

  for (bool bf16 : {true, false}) {
    for (int R : {1, 2, 4, 8, 12, 13, 16}) {
      for (int replay : {0, 2, 7, 8}) {
        if (R < 8 && replay > 7) continue;
        const int pos0 = 11;
        // Rows 13..15 write a side buffer, as in the engine. Without it they overwrite the 3 old rows that the pass reads.
        const size_t side_words = R > 13 ? size_t(3) * kGdnQkvWidth : 0;
        const int commit = (replay > 0 || R <= 2) ? 1 : (R - 1);
        const bool use_span = (R > 8 || replay >= 8);
        const int pend_rows = use_span ? 2 * kMaxRows : kMaxRows;

        std::mt19937 rng(1000 + R * 31 + replay * 7 + int(bf16) * 3);
        std::uniform_real_distribution<float> u(-1.2f, 1.2f);
        std::uniform_real_distribution<float> us(0.5f, 1.5f);

        std::vector<float> qkv((size_t)R * kGdnQkvWidth), z((size_t)R * kGdnValueWidth), x((size_t)R * kHidden);
        std::vector<__half> ab((size_t)2 * kGdnHeads * kHidden), suh(kGdnValueWidth);
        std::vector<float> conv((size_t)kGdnQkvWidth * 4), A_log(kGdnHeads), dt_bias(kGdnHeads), gamma(kGdnDim);
        std::vector<float> hist(16 * kGdnQkvWidth), pend((size_t)kGdnHeads * pend_rows * kPend);
        std::vector<float> st_f32((size_t)kGdnHeads * 128 * 128);
        std::vector<uint16_t> st_bf16((size_t)kGdnHeads * 128 * 128);

        for (float& v : qkv) v = u(rng);
        for (float& v : z) v = u(rng);
        for (float& v : x) v = u(rng) * 0.25f;
        for (__half& v : ab) v = __float2half(u(rng) * 0.1f);
        for (float& v : conv) v = u(rng) * 0.5f;
        for (float& v : A_log) v = u(rng) * 0.5f;
        for (float& v : dt_bias) v = u(rng) * 0.5f;
        for (float& v : gamma) v = us(rng);
        for (float& v : hist) v = u(rng);
        for (size_t i = 0; i < st_f32.size(); ++i) {
          float v = u(rng) * 0.2f;
          st_f32[i] = v;
          uint32_t bits = 0;
          std::memcpy(&bits, &v, 4);
          st_bf16[i] = uint16_t(bits >> 16);
        }
        for (__half& v : suh) v = __float2half((rng() & 1) ? 1.f : -1.f);
        for (float& v : pend) v = u(rng) * 0.1f;
        for (int h = 0; h < kGdnHeads; ++h)
          for (int i = 0; i < pend_rows; ++i) {
            pend[((size_t)h * pend_rows + i) * kPend + 256] = 0.85f;
            pend[((size_t)h * pend_rows + i) * kPend + 257] = 0.35f;
          }

        float *d_qkv = AllocCopy(qkv), *d_z = AllocCopy(z), *d_x = AllocCopy(x);
        __half *d_ab = AllocCopy(ab), *d_suh = AllocCopy(suh);
        float *d_conv = AllocCopy(conv), *d_A = AllocCopy(A_log), *d_dt = AllocCopy(dt_bias), *d_g = AllocCopy(gamma);
        float *d_hist0 = AllocCopy(hist), *d_hist1 = AllocCopy(hist);
        float *d_pend0 = AllocCopy(pend), *d_pend1 = AllocCopy(pend);
        float *d_st0 = bf16 ? reinterpret_cast<float*>(AllocCopy(st_bf16)) : AllocCopy(st_f32);
        float *d_st1 = bf16 ? reinterpret_cast<float*>(AllocCopy(st_bf16)) : AllocCopy(st_f32);
        __half *d_out0 = AllocZero<__half>((size_t)R * kGdnValueWidth);
        __half *d_out1 = AllocZero<__half>((size_t)R * kGdnValueWidth);

        GdnArgs a0{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist0, d_st0, d_suh, d_out0, d_pend0, pos0, R, replay, commit};
        GdnArgs a1{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist1, d_st1, d_suh, d_out1, d_pend1, pos0, R, replay, commit};
        float *d_side0 = side_words ? AllocZero<float>(side_words) : nullptr;
        float *d_side1 = side_words ? AllocZero<float>(side_words) : nullptr;
        a0.hist_side = d_side0;
        a1.hist_side = d_side1;
        sc.xh_base = d_out1;

        if (use_span) {
          if (bf16) GdnKernel<4, false, GdnSpanArgs, uint16_t><<<kGdnHeads, 256>>>(GdnSpanArgs{a0});
          else GdnKernel<4, false, GdnSpanArgs, float><<<kGdnHeads, 256>>>(GdnSpanArgs{a0});
          LaunchGdnVerifySplit(GdnSpanArgs{a1}, 1, R, replay + R, 4, sc, 0, bf16);
        } else {
          if (bf16) GdnKernel<4, false, GdnArgs, uint16_t><<<kGdnHeads, 256>>>(a0);
          else GdnKernel<4, false, GdnArgs, float><<<kGdnHeads, 256>>>(a0);
          LaunchGdnVerifySplit(a1, 1, R, replay + R, 4, sc, 0, bf16);
        }

        const auto o0 = CopyBack(d_out0, (size_t)R * kGdnValueWidth);
        const auto o1 = CopyBack(d_out1, (size_t)R * kGdnValueWidth);
        const auto h0 = CopyBack(d_hist0, hist.size()), h1 = CopyBack(d_hist1, hist.size());
        const auto p0 = CopyBack(d_pend0, pend.size()), p1 = CopyBack(d_pend1, pend.size());
        const auto eo = CompareHalf(o1.data(), o0.data(), o0.size());
        auto eh = CompareF32(h1.data(), h0.data(), h0.size());
        if (side_words) {
          const auto s0 = CopyBack(d_side0, side_words), s1 = CopyBack(d_side1, side_words);
          eh.bit_diffs += CompareF32(s1.data(), s0.data(), side_words).bit_diffs;
          HIP_OK(hipFree(d_side0)); HIP_OK(hipFree(d_side1));
        }
        const auto ep = CompareF32(p1.data(), p0.data(), p0.size());
        float st_max = 0.f;
        if (bf16) {
          auto s0 = CopyBack(reinterpret_cast<uint16_t*>(d_st0), st_bf16.size());
          auto s1 = CopyBack(reinterpret_cast<uint16_t*>(d_st1), st_bf16.size());
          for (size_t i = 0; i < s0.size(); ++i) {
            uint32_t u0 = uint32_t(s0[i]) << 16, u1 = uint32_t(s1[i]) << 16;
            float f0 = 0.f, f1 = 0.f;
            std::memcpy(&f0, &u0, 4);
            std::memcpy(&f1, &u1, 4);
            st_max = std::max(st_max, std::fabs(f0 - f1));
          }
        } else {
          auto s0 = CopyBack(d_st0, st_f32.size()), s1 = CopyBack(d_st1, st_f32.size());
          st_max = CompareF32(s1.data(), s0.data(), s0.size()).max_abs;
        }
        const bool ok = (eo.rel_l2 < 1e-3 && eh.bit_diffs == 0 && ep.bit_diffs == 0 && st_max < 2e-2f);
        if (!ok) all_ok = false;
        if (!ok || (bf16 && replay == 2) || (bf16 && R == 16 && replay == 7)) {
          std::printf("  bf16=%d R=%2d rep=%d: out_rel=%.2e out_max=%.2e hist_b=%d pend_b=%d st_max=%.2e [%s]\n",
                      int(bf16), R, replay, eo.rel_l2, eo.max_abs, eh.bit_diffs, ep.bit_diffs, st_max, ok ? "OK" : "FAIL");
        }

        HIP_OK(hipFree(d_qkv)); HIP_OK(hipFree(d_z)); HIP_OK(hipFree(d_x));
        HIP_OK(hipFree(d_ab)); HIP_OK(hipFree(d_suh)); HIP_OK(hipFree(d_conv));
        HIP_OK(hipFree(d_A)); HIP_OK(hipFree(d_dt)); HIP_OK(hipFree(d_g));
        HIP_OK(hipFree(d_hist0)); HIP_OK(hipFree(d_hist1));
        HIP_OK(hipFree(d_pend0)); HIP_OK(hipFree(d_pend1));
        HIP_OK(hipFree(d_st0)); HIP_OK(hipFree(d_st1));
        HIP_OK(hipFree(d_out0)); HIP_OK(hipFree(d_out1));
      }
    }
  }
  Check(all_ok, "GdnVerifySplit matches GdnKernel across R=1..16, replay=0..7, BF16 & FP32 (0 hist/pend bit diffs)");

  // Cold benchmark rotating 30 layer states (30 * 1.05 MB = 31.5 MB -> real 30-layer DRAM traffic!).
  constexpr int kLayersBench = 30;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<float> qkv(16 * kGdnQkvWidth, 0.1f), z(16 * kGdnValueWidth, 0.1f), x(16 * kHidden, 0.1f);
  std::vector<__half> ab(2 * kGdnHeads * kHidden, __float2half(0.05f)), suh(kGdnValueWidth, __float2half(1.f));
  std::vector<float> conv(kGdnQkvWidth * 4, 0.1f), A_log(kGdnHeads, -1.f), dt_bias(kGdnHeads, 0.1f), gamma(kGdnDim, 1.f);
  std::vector<float> hist(16 * kGdnQkvWidth, 0.1f), pend((size_t)kGdnHeads * 16 * kPend, 0.1f);
  std::vector<uint16_t> st_bf16((size_t)kGdnHeads * 128 * 128, 0x3C00u);
  float *d_qkv = AllocCopy(qkv), *d_z = AllocCopy(z), *d_x = AllocCopy(x);
  __half *d_ab = AllocCopy(ab), *d_suh = AllocCopy(suh);
  float *d_conv = AllocCopy(conv), *d_A = AllocCopy(A_log), *d_dt = AllocCopy(dt_bias), *d_g = AllocCopy(gamma);
  float *d_hist = AllocCopy(hist), *d_pend = AllocCopy(pend);
  __half *d_out = AllocZero<__half>(16 * kGdnValueWidth);
  sc.xh_base = d_out;
  std::vector<float*> states(kLayersBench);
  for (int l = 0; l < kLayersBench; ++l) states[l] = reinterpret_cast<float*>(AllocCopy(st_bf16));

  for (auto [R, rep] : std::vector<std::pair<int, int>>{{1, 0}, {4, 3}, {8, 4}, {8, 7}, {12, 5}, {13, 7}}) {
    const int commit = (R > 1) ? (R - 1) : 1;
    int li = 0;
    float us_old = 0.f;
    if (R <= 8) {
      us_old = BenchUs([&] {
        GdnArgs a{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist, states[li++ % kLayersBench],
                  d_suh, d_out, d_pend, 11, R, rep, commit};
        GdnVerifyKernel<4, false, GdnArgs, 0, 2, uint16_t><<<kGdnHeads, kGdnVerifyThreads>>>(a);
      }, 30, 90);
    } else {
      us_old = BenchUs([&] {
        GdnArgs a{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist, states[li++ % kLayersBench],
                  d_suh, d_out, d_pend, 11, R, rep, commit};
        GdnKernel<4, false, GdnSpanArgs, uint16_t><<<kGdnHeads, 256>>>(GdnSpanArgs{a});
      }, 30, 90);
    }
    li = 0;
    const float us_new = BenchUs([&] {
      GdnArgs a{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist, states[li++ % kLayersBench],
                d_suh, d_out, d_pend, 11, R, rep, commit};
      if (R <= 8) LaunchGdnVerifySplit(a, 1, R, rep + R, 4, sc, 0, true);
      else LaunchGdnVerifySplit(GdnSpanArgs{a}, 1, R, rep + R, 4, sc, 0, true);
    }, 30, 90);
    std::printf("  BENCH GDN BF16 R=%2d rep=%d: old=%.1f us (%.2f ms/30) | Split=%.1f us (%.2f ms/30) | speedup=%.2fx (save %.2f ms)\n",
                R, rep, us_old, us_old * 30.f / 1000.f, us_new, us_new * 30.f / 1000.f,
                us_old / us_new, (us_old - us_new) * 30.f / 1000.f);
  }
  for (auto* p : states) HIP_OK(hipFree(p));
  HIP_OK(hipFree(d_qkv)); HIP_OK(hipFree(d_z)); HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_ab)); HIP_OK(hipFree(d_suh)); HIP_OK(hipFree(d_conv));
  HIP_OK(hipFree(d_A)); HIP_OK(hipFree(d_dt)); HIP_OK(hipFree(d_g));
  HIP_OK(hipFree(d_hist)); HIP_OK(hipFree(d_pend)); HIP_OK(hipFree(d_out));
  HIP_OK(hipFree(sc.y)); HIP_OK(hipFree(sc.yy)); HIP_OK(hipFree(sc.cnt));
}

// Several spans run the packed kernel (one block per head). One span alone runs the
// split kernel (four blocks per head). Both must give the same bits.
void TestGdnPackedSpansMatchSolo() {
  constexpr int kSpans = 3, kHistRows = 19;
  constexpr size_t kPendFloats = 16ull * kGdnHeads * 512, kStateValues = size_t(kGdnHeads) * 128 * 128;
  std::mt19937 rng(2901);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  auto floats = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) x = unit(rng) * scale;
    return v;
  };
  auto halves = [&](size_t n, float scale) {
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(unit(rng) * scale);
    return v;
  };
  const auto hist = floats(kSpans * kHistRows * size_t(kGdnQkvWidth), .5f);
  auto pend = floats(kSpans * kPendFloats, .5f);
  auto state = floats(kSpans * kStateValues, 1.f);
  std::vector<uint16_t> state_bf16(state.size());
  for (size_t i = 0; i < state.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &state[i], 4);
    state_bf16[i] = uint16_t(bits >> 16);
  }
  state_bf16[5] = 0x7fc0;                     // NaN
  state_bf16[kStateValues + 77777] = 0x7f80;  // infinity
  state_bf16[2 * kStateValues + 3] = 0x7f7f;  // largest finite value

  float *d_qkv = AllocCopy(floats(32 * size_t(kGdnQkvWidth), .5f)), *d_x = AllocCopy(floats(32 * size_t(kHidden), 1.f));
  float *d_z = AllocCopy(floats(32 * size_t(kGdnValueWidth), 1.f)), *d_conv = AllocCopy(floats(4 * size_t(kGdnQkvWidth), .25f));
  float *d_A = AllocCopy(floats(kGdnHeads, 1.f)), *d_dt = AllocCopy(floats(kGdnHeads, .5f));
  float* d_gamma = AllocCopy(floats(kGdnDim, 1.f));
  __half *d_ab = AllocCopy(halves(2 * size_t(kGdnHeads) * kHidden, .02f)), *d_suh = AllocCopy(halves(kGdnValueWidth, 1.f));
  float *d_hist = AllocCopy(hist), *d_pend = AllocCopy(pend), *d_state = AllocCopy(state);
  __half* d_out = AllocZero<__half>(32 * size_t(kGdnValueWidth));
  auto scratch = GdnSplitAlloc();
  scratch.xh_base = d_out;

  struct Result {
    std::vector<__half> out;
    std::vector<uint32_t> hist, pend;
    std::vector<uint16_t> state;
  };
  // The spans of one pass differ in rows, replay and commit. The shape holds the largest values.
  struct Shape {
    int rows, replay, commit, spans;
    bool bf16;
    int cache = 4;
    bool scale_out = true;
  };
  auto run = [&](const Shape& c, bool packed) {
    HIP_OK(hipMemcpy(d_hist, hist.data(), hist.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_pend, pend.data(), pend.size() * 4, hipMemcpyHostToDevice));
    if (c.bf16) HIP_OK(hipMemcpy(d_state, state_bf16.data(), state_bf16.size() * 2, hipMemcpyHostToDevice));
    else HIP_OK(hipMemcpy(d_state, state.data(), state.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_out, 0, 32 * size_t(kGdnValueWidth) * sizeof(__half)));
    PackedStateArgs<GdnArgs, kMaxStreams> p{};
    for (int s = 0; s < c.spans; ++s) {
      GdnArgs& g = p.rows[s];
      const size_t first = size_t(s) * c.rows;
      g.R = std::max(1, c.rows - s), g.replay = std::max(0, c.replay - 2 * s), g.commit = std::min(c.commit, g.R);
      g.qkv = d_qkv + first * kGdnQkvWidth;
      g.x = d_x + first * kHidden;
      g.z = d_z + first * kGdnValueWidth;
      g.xh_out = d_out + first * kGdnValueWidth;
      g.conv = d_conv, g.A_log = d_A, g.dt_bias = d_dt, g.gamma = d_gamma, g.ab = d_ab;
      g.suh_out = c.scale_out ? d_suh : nullptr;
      g.hist = d_hist + size_t(s) * kHistRows * kGdnQkvWidth;
      if (g.R > 13) g.hist_side = g.hist + 16 * size_t(kGdnQkvWidth);
      g.pend = d_pend + s * kPendFloats;
      g.state = c.bf16 ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(d_state) + s * kStateValues)
                       : d_state + s * kStateValues;
      g.pos0 = s == 2 ? 1 : 4099 + s;
    }
    const int updates = c.rows + c.replay;
    auto launch = [&](const auto& args, int spans) {
      LaunchGdnVerifySplit(args, spans, c.rows, updates, c.cache, scratch, 0, c.bf16);
    };
    const bool wide = c.rows > 8 || c.replay >= 8;
    if (packed && wide) launch(GdnSpanPackedArgs{p}, c.spans);
    else if (packed) launch(p, c.spans);
    else for (int s = 0; s < c.spans; ++s) {
      if (wide) launch(GdnSpanArgs{p.rows[s]}, 1);
      else launch(p.rows[s], 1);
    }
    return Result{CopyBack(d_out, 32 * size_t(kGdnValueWidth)),
                  CopyBack(reinterpret_cast<uint32_t*>(d_hist), hist.size()),
                  CopyBack(reinterpret_cast<uint32_t*>(d_pend), pend.size()),
                  CopyBack(reinterpret_cast<uint16_t*>(d_state), state.size() * (c.bf16 ? 1 : 2))};
  };
  auto same = [](const auto& a, const auto& b) { return !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])); };
  bool all = true;
  auto check = [&](const Shape& c) {
    const Result solo = run(c, false), packed = run(c, true);
    if (same(solo.out, packed.out) && same(solo.hist, packed.hist) && same(solo.pend, packed.pend) &&
        same(solo.state, packed.state)) return;
    std::printf("  bf16=%d rows=%d replay=%d commit=%d spans=%d cache=%d scale_out=%d differs\n", c.bf16, c.rows,
                c.replay, c.commit, c.spans, c.cache, c.scale_out);
    all = false;
  };
  for (bool bf16 : {true, false}) {
    for (int rows : {2, 4, 5, 8, 9, 16})
      for (int replay : {0, 3, 7, 15})
        for (int commit : {1, rows})
          for (int spans : {2, kSpans}) {
            if (replay + rows > 31 || spans * rows > 32) continue;
            check({rows, replay, commit, spans, bf16});
          }
    for (int rows : {8, 10})
      for (int cache : {0, 4, 6})
        for (bool scale_out : {true, false}) check({rows, 5, rows - 2, kSpans, bf16, cache, scale_out});
  }
  Check(all, "packed GDN spans match the solo kernel bit for bit (FP32 and BF16 state, NaN, infinity, replay 0..15)");

  // One replay update computes (1 + 2^-13) * (1 - 2^-13) - 1 at key 1, column 0.
  // A separate multiply rounds to 1. Zero conv and unit decay preserve the result through commit.
  std::fill_n(state.begin(), kStateValues, 0.f);
  state[kGdnDim] = -1.f;
  std::fill_n(pend.begin(), kPend, 0.f);
  pend[1] = 1.f + 0x1p-13f;
  pend[kGdnDim] = -0x1p-12f;
  pend[256] = pend[257] = 1.f;
  HIP_OK(hipMemset(d_conv, 0, 4 * kGdnQkvWidth * sizeof(float)));
  const float log_a = -1000.f;
  HIP_OK(hipMemcpy(d_A, &log_a, sizeof(float), hipMemcpyHostToDevice));
  for (bool packed : {false, true}) {
    const auto result = run({2, 1, 1, 2, false}, packed);
    float updated;
    std::memcpy(&updated, result.state.data() + 2 * kGdnDim, sizeof(updated));
    Check(updated == -0x1p-26f, packed ? "packed GDN replay rounds once" : "solo GDN replay rounds once");
  }
  for (float* p : {d_qkv, d_x, d_z, d_conv, d_A, d_dt, d_gamma, d_hist, d_pend, d_state}) HIP_OK(hipFree(p));
  for (__half* p : {d_ab, d_suh, d_out}) HIP_OK(hipFree(p));
  GdnSplitFree(scratch);
}

}  // namespace

int main() {
  TestHcQ8WmmaHiLo();
  TestGdnVerifySplit();
  TestGdnPackedSpansMatchSolo();
  if (g_fails == 0) {
    std::printf("\nqwen4_2x_kernels_gpu_test: PASS (0 failed)\n");
    return 0;
  }
  std::printf("\nqwen4_2x_kernels_gpu_test: FAIL (%d failed)\n", g_fails);
  return 1;
}
