// GPU parity & microbenchmark check for Flash-Next solo decode kernels:
//   1. HcQ8Launch (3-launch WMMA with dead-row skip) 0-ULP invariance across R=1..17, M=kRank & kRank+kStreams
//   2. F16RouterSplit5Kernel vs DenseRowsKernel (R=1..16, RoundH-valued x)
//   3. GdnVerifySplitKernel vs GdnVerifyKernel (Flash-Next kGdnHeads, BF16 & FP32 state, R=1,4,8, replay=0,2,7)
// Build: hipcc --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//        tests/flashnext_solo_kernels_gpu_test.hip -o .tmp/flashnext_solo_kernels_gpu_test
#include "../engine/layers/dense_rows.h"
#include "../engine/layers/gdn_verify_split.h"
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace crucible;

namespace {

template <typename T>
T* AllocCopy(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
std::vector<T> CopyBack(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

int BitDiffs(const std::vector<float>& a, const std::vector<float>& b, size_t off_a, size_t off_b, size_t n) {
  int d = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[off_a + i], 4);
    std::memcpy(&ub, &b[off_b + i], 4);
    if (ua != ub) ++d;
  }
  return d;
}

template <typename Fn>
float TimeUs(Fn fn, int iters = 30) {
  for (int i = 0; i < 5; ++i) fn();
  HIP_OK(hipDeviceSynchronize());
  hipEvent_t t0, t1;
  HIP_OK(hipEventCreate(&t0));
  HIP_OK(hipEventCreate(&t1));
  HIP_OK(hipEventRecord(t0, 0));
  for (int i = 0; i < iters; ++i) fn();
  HIP_OK(hipEventRecord(t1, 0));
  HIP_OK(hipEventSynchronize(t1));
  float ms = 0.f;
  HIP_OK(hipEventElapsedTime(&ms, t0, t1));
  HIP_OK(hipEventDestroy(t0));
  HIP_OK(hipEventDestroy(t1));
  return ms * 1000.f / float(iters);
}

int TestHcQ8Fused() {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  constexpr int kMaxR = 17;

  std::vector<float> h_H((size_t)kMaxR * kWide);
  std::vector<float> h_w1(kWide);
  for (float& v : h_H) v = u(rng);
  for (float& v : h_w1) v = 1.f + 0.1f * u(rng);

  float* d_H = AllocCopy(h_H);
  float* d_w1 = AllocCopy(h_w1);
  float* d_x_val = nullptr;
  float* d_x_ref = nullptr;
  float* d_p_val = nullptr;
  float* d_p_ref = nullptr;
  HIP_OK(hipMalloc(&d_x_val, (size_t)kMaxR * kHidden * sizeof(float)));
  HIP_OK(hipMalloc(&d_x_ref, (size_t)kMaxR * kHidden * sizeof(float)));
  HIP_OK(hipMalloc(&d_p_val, (size_t)kMaxR * kStreams * sizeof(float)));
  HIP_OK(hipMalloc(&d_p_ref, (size_t)kMaxR * kStreams * sizeof(float)));

  HcWScratch sc = HcW2Alloc();
  sc.hi_only = true;

  for (int M : {kRank, kRank + kStreams}) {
    const bool inject = (M > kRank);
    std::vector<_Float16> h_fn((size_t)M * kWide);
    std::vector<_Float16> h_up((size_t)kWide * kRank);
    for (_Float16& v : h_fn) v = static_cast<_Float16>(u(rng) * 0.08f);
    for (_Float16& v : h_up) v = static_cast<_Float16>(u(rng) * 0.08f);

    std::vector<uint8_t> h_fnq(Hc8Bytes(M, kWide, kHc8FnGroup));
    std::vector<uint8_t> h_upq(Hc8Bytes(kWide, kRank, kHc8UpGroup));
    Hc8Quantize(h_fn.data(), M, kWide, kHc8FnGroup, h_fnq.data(), nullptr);
    Hc8Quantize(h_up.data(), kWide, kRank, kHc8UpGroup, h_upq.data(), nullptr);

    HcW8 q8{};
    q8.fn = AllocCopy(h_fnq);
    q8.up = AllocCopy(h_upq);

    const dim3 dgrid((kHcWTiles + 3) / 4, kStreams * kHcWKs);
    // Reference R=1 row 0 for bitwise batch invariance across ALL R=1..17.
    HcQ8Launch(M, d_w1, d_H, 1, d_x_val, inject ? d_p_val : nullptr, sc, q8, false, false);
    HIP_OK(hipDeviceSynchronize());
    const std::vector<float> r1_x = CopyBack(d_x_val, (size_t)kHidden);
    const std::vector<float> r1_p = inject ? CopyBack(d_p_val, (size_t)kStreams) : std::vector<float>{};

    for (int R : {1, 2, 3, 4, 5, 6, 7, 8, 17}) {
      HcQ8Launch(M, d_w1, d_H, R, d_x_val, inject ? d_p_val : nullptr, sc, q8, false, false);
      if (R <= 16) {
        HcQ8WmmaDotsKernel<1><<<dgrid, 128>>>(q8.fn, q8.up, M, d_H, R, sc.part32, sc.pss32, false);
        HcQ8WmmaMidKernel<<<R, 256>>>(M, R, sc.part32, sc.pss32, sc.inv32, sc.thi32, inject ? d_p_ref : nullptr);
        HcQ8WmmaMixKernel<1><<<kHidden / 16, 256>>>(q8.up, d_w1, d_H, R, sc.inv32, sc.thi32, d_x_ref, false);
      } else {
        HcQ8WmmaDotsKernel<2><<<dgrid, 128>>>(q8.fn, q8.up, M, d_H, R, sc.part32, sc.pss32, false);
        HcQ8WmmaMidKernel<<<R, 256>>>(M, R, sc.part32, sc.pss32, sc.inv32, sc.thi32, inject ? d_p_ref : nullptr);
        HcQ8WmmaMixKernel<2><<<kHidden / 16, 256>>>(q8.up, d_w1, d_H, R, sc.inv32, sc.thi32, d_x_ref, false);
      }
      HIP_OK(hipDeviceSynchronize());

      auto xv = CopyBack(d_x_val, (size_t)R * kHidden);
      auto xr = CopyBack(d_x_ref, (size_t)R * kHidden);
      const float dx = MaxAbsDiff(xv, xr);
      const int inv_x = BitDiffs(xv, r1_x, 0, 0, (size_t)kHidden);
      float dp = 0.f;
      int inv_p = 0;
      if (inject) {
        auto pv = CopyBack(d_p_val, (size_t)R * kStreams);
        auto pr = CopyBack(d_p_ref, (size_t)R * kStreams);
        dp = MaxAbsDiff(pv, pr);
        inv_p = BitDiffs(pv, r1_p, 0, 0, (size_t)kStreams);
      }
      if (dx > 0.f || dp > 0.f || inv_x != 0 || inv_p != 0) {
        std::fprintf(stderr, "FAIL HcQ8Fused M=%d R=%d dx=%.6f dp=%.6f inv_x=%d inv_p=%d\n",
                     M, R, dx, dp, inv_x, inv_p);
        return 1;
      }
      if (inject && (R == 1 || R == 4 || R == 8 || R == 17)) {
        const float us_hc = TimeUs([&] {
          HcQ8Launch(M, d_w1, d_H, R, d_x_val, d_p_val, sc, q8, false, false);
        });
        std::printf("hc_q8 M=%d R=%d dx=%.6f dp=%.6f inv=0 us=%.1f\n", M, R, dx, dp, us_hc);
      }
    }
    HIP_OK(hipFree(const_cast<uint8_t*>(q8.fn)));
    HIP_OK(hipFree(const_cast<uint8_t*>(q8.up)));
  }

  HIP_OK(hipFree(d_H));
  HIP_OK(hipFree(d_w1));
  HIP_OK(hipFree(d_x_val));
  HIP_OK(hipFree(d_x_ref));
  HIP_OK(hipFree(d_p_val));
  HIP_OK(hipFree(d_p_ref));
  return 0;
}

int TestF16RouterSplit5() {
  std::mt19937 rng(54321);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  constexpr int kO = kExperts + 1;
  constexpr int kMaxR = 16;

  std::vector<__half> h_W((size_t)kO * kHidden);
  std::vector<float> h_x((size_t)kMaxR * kHidden);
  for (__half& v : h_W) v = __float2half(u(rng) * 0.1f);
  for (float& v : h_x) v = __half2float(__float2half(u(rng)));  // exact RoundH contract from HcRead

  __half* d_W = AllocCopy(h_W);
  float* d_x = AllocCopy(h_x);
  float* d_y_s5 = nullptr;
  float* d_y_ref = nullptr;
  HIP_OK(hipMalloc(&d_y_s5, (size_t)kMaxR * kO * sizeof(float)));
  HIP_OK(hipMalloc(&d_y_ref, (size_t)kMaxR * kO * sizeof(float)));

  std::vector<float> r1_y((size_t)kMaxR * kO);
  for (int r = 0; r < kMaxR; ++r) {
    LaunchF16RouterSplit5(d_W, kO, d_x + (size_t)r * kHidden, kHidden, d_y_s5, kO, 1);
    HIP_OK(hipDeviceSynchronize());
    auto y1 = CopyBack(d_y_s5, kO);
    std::copy(y1.begin(), y1.end(), r1_y.begin() + (size_t)r * kO);
  }

  for (int R : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
    LaunchF16RouterSplit5(d_W, kO, d_x, kHidden, d_y_s5, kO, R);
    switch (R) {
      case 1: LaunchDenseRows<1, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 2: LaunchDenseRows<2, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 3: LaunchDenseRows<3, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 4: LaunchDenseRows<4, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 5: LaunchDenseRows<5, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 6: LaunchDenseRows<6, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 7: LaunchDenseRows<7, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 8: LaunchDenseRows<8, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 9: LaunchDenseRows<9, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      case 12: LaunchDenseRows<12, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
      default: LaunchDenseRows<16, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO); break;
    }
    HIP_OK(hipDeviceSynchronize());
    auto ys = CopyBack(d_y_s5, (size_t)R * kO);
    auto yr = CopyBack(d_y_ref, (size_t)R * kO);
    const float dy = MaxAbsDiff(ys, yr);
    const int inv = BitDiffs(ys, r1_y, 0, 0, (size_t)R * kO);
    if (dy > 5e-4f || inv != 0) {
      std::fprintf(stderr, "FAIL F16RouterSplit5 R=%d dy=%.6f inv=%d\n", R, dy, inv);
      return 1;
    }
    if (R == 1 || R == 4 || R == 8) {
      const float us_s5 = TimeUs([&] { LaunchF16RouterSplit5(d_W, kO, d_x, kHidden, d_y_s5, kO, R); });
      const float us_ref = TimeUs([&] {
        if (R == 1) LaunchDenseRows<1, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO);
        else if (R == 4) LaunchDenseRows<4, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO);
        else LaunchDenseRows<8, 1>(d_W, kO, d_x, kHidden, d_y_ref, kO);
      });
      std::printf("router_split5 R=%d dy=%.6f inv=0 split5=%.1fus dense=%.1fus (%.2fx)\n",
                  R, dy, us_s5, us_ref, us_ref / us_s5);
    }
  }

  HIP_OK(hipFree(d_W));
  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_y_s5));
  HIP_OK(hipFree(d_y_ref));
  return 0;
}

int TestGdnVerifySplit() {
  std::mt19937 rng(98765);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  GdnSplitScratch sc = GdnSplitAlloc();

  for (bool bf16 : {true, false}) {
    for (int R : {1, 4, 8}) {
      for (int replay : {0, 2, 7}) {
        const int commit = 1;
        std::vector<float> qkv((size_t)R * kGdnQkvWidth);
        std::vector<float> z((size_t)R * kGdnValueWidth);
        std::vector<float> x((size_t)R * kHidden);
        std::vector<__half> ab((size_t)2 * kGdnHeads * kHidden);
        std::vector<float> conv((size_t)kGdnQkvWidth * 4);
        std::vector<float> A_log(kGdnHeads), dt_bias(kGdnHeads), gamma(kGdnDim);
        std::vector<float> hist(16 * kGdnQkvWidth);
        std::vector<float> state_f32((size_t)kGdnHeads * 128 * 128);
        std::vector<uint16_t> state_bf16((size_t)kGdnHeads * 128 * 128);
        std::vector<__half> suh(kGdnValueWidth);
        std::vector<float> pend((size_t)kGdnHeads * kMaxRows * kPend);

        for (float& v : qkv) v = u(rng);
        for (float& v : z) v = u(rng);
        for (float& v : x) v = u(rng) * 0.25f;
        for (__half& v : ab) v = __float2half(u(rng) * 0.1f);
        for (float& v : conv) v = u(rng) * 0.25f;
        for (float& v : A_log) v = -2.f + u(rng);
        for (float& v : dt_bias) v = u(rng);
        for (float& v : gamma) v = 1.f + 0.1f * u(rng);
        for (float& v : hist) v = u(rng);
        for (size_t i = 0; i < state_f32.size(); ++i) {
          const float v = u(rng) * 0.1f;
          state_f32[i] = v;
          uint32_t bits = 0;
          std::memcpy(&bits, &v, 4);
          state_bf16[i] = uint16_t(bits >> 16);
        }
        for (__half& v : suh) v = __float2half(0.5f + std::fabs(u(rng)));
        for (float& v : pend) v = u(rng) * 0.1f;
        // Ensure pending decays are in (0, 1).
        for (int h = 0; h < kGdnHeads; ++h) {
          for (int i = 0; i < kMaxRows; ++i) {
            pend[((size_t)h * kMaxRows + i) * kPend + 256] = 0.85f;
            pend[((size_t)h * kMaxRows + i) * kPend + 257] = 0.25f;
          }
        }

        float* d_qkv = AllocCopy(qkv);
        float* d_z = AllocCopy(z);
        float* d_x = AllocCopy(x);
        __half* d_ab = AllocCopy(ab);
        float* d_conv = AllocCopy(conv);
        float* d_A = AllocCopy(A_log);
        float* d_dt = AllocCopy(dt_bias);
        float* d_g = AllocCopy(gamma);
        __half* d_suh = AllocCopy(suh);

        float* d_hist1 = AllocCopy(hist);
        float* d_hist2 = AllocCopy(hist);
        float* d_pend1 = AllocCopy(pend);
        float* d_pend2 = AllocCopy(pend);
        float* d_st1 = bf16 ? reinterpret_cast<float*>(AllocCopy(state_bf16)) : AllocCopy(state_f32);
        float* d_st2 = bf16 ? reinterpret_cast<float*>(AllocCopy(state_bf16)) : AllocCopy(state_f32);
        __half* d_out1 = nullptr;
        __half* d_out2 = nullptr;
        HIP_OK(hipMalloc(&d_out1, (size_t)R * kGdnValueWidth * sizeof(__half)));
        HIP_OK(hipMalloc(&d_out2, (size_t)R * kGdnValueWidth * sizeof(__half)));

        GdnArgs a1{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist1, d_st1, d_suh, d_out1, d_pend1,
                   12, R, replay, commit};
        GdnArgs a2{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist2, d_st2, d_suh, d_out2, d_pend2,
                   12, R, replay, commit};

        sc.xh_base = d_out1;
        LaunchGdnVerifySplit(a1, 1, R, replay + R, 0, sc, 0, bf16);
        LaunchGdnVerify(a2, 1, 0, 0, bf16);
        HIP_OK(hipDeviceSynchronize());

        auto o1 = CopyBack(d_out1, (size_t)R * kGdnValueWidth);
        auto o2 = CopyBack(d_out2, (size_t)R * kGdnValueWidth);
        float max_d = 0.f;
        for (size_t i = 0; i < o1.size(); ++i) {
          const float v1 = __half2float(o1[i]), v2 = __half2float(o2[i]);
          if (!std::isfinite(v1) || !std::isfinite(v2)) { max_d = std::numeric_limits<float>::infinity(); break; }
          max_d = std::max(max_d, std::fabs(v1 - v2));
        }
        const float max_hist = MaxAbsDiff(CopyBack(d_hist1, hist.size()), CopyBack(d_hist2, hist.size()));
        const float max_pend = MaxAbsDiff(CopyBack(d_pend1, pend.size()), CopyBack(d_pend2, pend.size()));
        float max_st = 0.f;
        if (bf16) {
          auto s1 = CopyBack(reinterpret_cast<const uint16_t*>(d_st1), state_bf16.size());
          auto s2 = CopyBack(reinterpret_cast<const uint16_t*>(d_st2), state_bf16.size());
          auto bf16_f = [](uint16_t b) {
            uint32_t u = uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
          };
          for (size_t i = 0; i < s1.size(); ++i) {
            const float f1 = bf16_f(s1[i]), f2 = bf16_f(s2[i]);
            if (!std::isfinite(f1) || !std::isfinite(f2)) { max_st = std::numeric_limits<float>::infinity(); break; }
            max_st = std::max(max_st, std::fabs(f1 - f2));
          }
        } else {
          max_st = MaxAbsDiff(CopyBack(d_st1, state_f32.size()), CopyBack(d_st2, state_f32.size()));
        }
        const float tol = bf16 ? 5e-3f : 2e-3f;
        const float st_tol = bf16 ? 1e-2f : 2e-3f;
        if (max_d > tol || max_hist > 1e-5f || max_pend > 1e-5f || max_st > st_tol) {
          std::fprintf(stderr, "FAIL GdnVerifySplit bf16=%d R=%d replay=%d out=%.6f st=%.6f hist=%.6f pend=%.6f\n",
                       int(bf16), R, replay, max_d, max_st, max_hist, max_pend);
          return 1;
        }
        if (bf16 && replay == 2 && (R == 4 || R == 8)) {
          // Cold 36-layer DRAM rotation (36 * 1.57 MB = 56.6 MB > 32 MB MALL) matches real Flash-Next decode.
          constexpr int kColdLayers = 36;
          std::vector<float*> cold_s1(kColdLayers), cold_s2(kColdLayers);
          for (int li = 0; li < kColdLayers; ++li) {
            cold_s1[li] = reinterpret_cast<float*>(AllocCopy(state_bf16));
            cold_s2[li] = reinterpret_cast<float*>(AllocCopy(state_bf16));
          }
          const float us_split_hot = TimeUs([&] { LaunchGdnVerifySplit(a1, 1, R, replay + R, 0, sc, 0, true); });
          const float us_orig_hot = TimeUs([&] { LaunchGdnVerify(a2, 1, 0, 0, true); });
          const float us_split_cold = TimeUs([&] {
            for (int li = 0; li < kColdLayers; ++li) {
              GdnArgs ac = a1;
              ac.state = cold_s1[li];
              LaunchGdnVerifySplit(ac, 1, R, replay + R, 0, sc, 0, true);
            }
          }, 5) / float(kColdLayers);
          const float us_orig_cold = TimeUs([&] {
            for (int li = 0; li < kColdLayers; ++li) {
              GdnArgs ac = a2;
              ac.state = cold_s2[li];
              LaunchGdnVerify(ac, 1, 0, 0, true);
            }
          }, 5) / float(kColdLayers);
          for (int li = 0; li < kColdLayers; ++li) {
            HIP_OK(hipFree(cold_s1[li]));
            HIP_OK(hipFree(cold_s2[li]));
          }
          std::printf("gdn_split bf16=1 R=%d replay=%d max_d=%.6f hot:split=%.1fus/orig=%.1fus (%.2fx) "
                      "cold36:split=%.1fus/orig=%.1fus (%.2fx)\n",
                      R, replay, max_d, us_split_hot, us_orig_hot, us_orig_hot / us_split_hot,
                      us_split_cold, us_orig_cold, us_orig_cold / us_split_cold);
        }

        HIP_OK(hipFree(d_qkv));
        HIP_OK(hipFree(d_z));
        HIP_OK(hipFree(d_x));
        HIP_OK(hipFree(d_ab));
        HIP_OK(hipFree(d_conv));
        HIP_OK(hipFree(d_A));
        HIP_OK(hipFree(d_dt));
        HIP_OK(hipFree(d_g));
        HIP_OK(hipFree(d_suh));
        HIP_OK(hipFree(d_hist1));
        HIP_OK(hipFree(d_hist2));
        HIP_OK(hipFree(d_pend1));
        HIP_OK(hipFree(d_pend2));
        HIP_OK(hipFree(d_st1));
        HIP_OK(hipFree(d_st2));
        HIP_OK(hipFree(d_out1));
        HIP_OK(hipFree(d_out2));
      }
    }
  }
  return 0;
}

}  // namespace

int main() {
  if (TestHcQ8Fused() != 0) return 1;
  if (TestF16RouterSplit5() != 0) return 1;
  if (TestGdnVerifySplit() != 0) return 1;
  std::puts("flashnext_solo_kernels_gpu_test PASS");
  return 0;
}
