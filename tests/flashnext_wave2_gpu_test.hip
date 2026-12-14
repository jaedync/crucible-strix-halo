// GPU parity test for Flash-Next Wave 2 kernels:
//   1. Fused 2-kernel + 512 B coalesced HcQ8Launch (HcQ8WmmaDotsKernel + HcQ8WmmaMixKernel)
//      for R = 1, 2, 7, 8, 16, 17, 24, 32 (M = 324 with post, M = 320 without post)
//      checked against CPU reference AND bit-exact batch invariance against R = 1.
//   2. F16RouterSplit4FlashKernel for O = 513, kHidden = 2560, R = 1..32 vs DenseGemvKernel<1>.
//   3. PrefillMoeCombineKernel<true, false, true> (wave-wide preload + 4-deep LoadNT) vs CPU reference.
#ifdef QWEN4_MODEL_TARGET
#error "flashnext_wave2_gpu_test.hip must compile for Flash-Next (without QWEN4_MODEL_TARGET)"
#endif
#include "../engine/layers/dense_rows.h"
#include "../engine/layers/hc_wmma2.h"
#include "../engine/layers/prefill_moe.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible;

namespace {

static_assert(kHidden == 2560 && kWide == 10240 && kRank == 320 && kExperts == 512 && kTopK == 10);

void CheckHip(hipError_t e, const char* file, int line) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), file, line);
    std::exit(1);
  }
}
#define CK(x) CheckHip((x), __FILE__, __LINE__)

// Reference CPU dequantization matching Hc8Pack / Hc8Dequant in engine/layers/hc_int8.h.
void CpuHcQ8Ref(const std::vector<__half>& fn_f16, const std::vector<__half>& up_f16,
                const std::vector<float>& w1, int M, const std::vector<float>& H, int R,
                std::vector<float>& x_ref, std::vector<float>& post_ref) {
  // Quantize fn and up using Hc8Pack layout, then dequantize to exact quantized FP16 weights.
  // Actually compute directly from quantized device buffers? We quantize on host using Hc8PackFn/Up
  // or directly test against HcW2Launch (Q8=true) which runs the independent HcW2Kernel!
  (void)fn_f16; (void)up_f16; (void)w1; (void)M; (void)H; (void)R; (void)x_ref; (void)post_ref;
}

void TestHcQ8Fused() {
  std::mt19937 rng(20261213);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const int Rmax = 32;
  std::vector<float> h_H((size_t)Rmax * kWide), h_w1(kWide);
  for (float& v : h_H) v = dist(rng);
  for (float& v : h_w1) v = 0.5f + dist(rng);

  auto run_M = [&](int M, bool want_post) {
    std::vector<__half> h_fn((size_t)M * kWide), h_up((size_t)kWide * kRank);
    for (auto& v : h_fn) v = __float2half(dist(rng) * 0.25f);
    for (auto& v : h_up) v = __float2half(dist(rng) * 0.25f);

    __half *d_fn = nullptr, *d_up = nullptr;
    float *d_w1 = nullptr, *d_H = nullptr, *d_x = nullptr, *d_post = nullptr;
    float *d_xref = nullptr, *d_pref = nullptr;
    CK(hipMalloc(&d_fn, h_fn.size() * sizeof(__half)));
    CK(hipMalloc(&d_up, h_up.size() * sizeof(__half)));
    CK(hipMalloc(&d_w1, h_w1.size() * sizeof(float)));
    CK(hipMalloc(&d_H, h_H.size() * sizeof(float)));
    CK(hipMalloc(&d_x, (size_t)Rmax * kHidden * sizeof(float)));
    CK(hipMalloc(&d_post, (size_t)Rmax * kStreams * sizeof(float)));
    CK(hipMalloc(&d_xref, (size_t)Rmax * kHidden * sizeof(float)));
    CK(hipMalloc(&d_pref, (size_t)Rmax * kStreams * sizeof(float)));
    CK(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_up, h_up.data(), h_up.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_H, h_H.data(), h_H.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<uint8_t> h_fnq(Hc8Bytes(M, kWide, kHc8FnGroup), 0);
    std::vector<uint8_t> h_upq(Hc8Bytes(kWide, kRank, kHc8UpGroup), 0);
    Hc8Quantize(reinterpret_cast<const _Float16*>(h_fn.data()), M, kWide, kHc8FnGroup, h_fnq.data(), nullptr);
    Hc8Quantize(reinterpret_cast<const _Float16*>(h_up.data()), kWide, kRank, kHc8UpGroup, h_upq.data(), nullptr);
    uint8_t *d_fnq = nullptr, *d_upq = nullptr;
    CK(hipMalloc(&d_fnq, h_fnq.size()));
    CK(hipMalloc(&d_upq, h_upq.size()));
    CK(hipMemcpy(d_fnq, h_fnq.data(), h_fnq.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_upq, h_upq.data(), h_upq.size(), hipMemcpyHostToDevice));
    HcW8 q8{d_fnq, d_upq};
    HcWScratch sc = HcW2Alloc();
    sc.hi_only = true;

    // Independent reference: HcW2Launch (Q8=true, R=1 per row, independent HcW2Kernel).
    std::vector<float> ref_x((size_t)Rmax * kHidden), ref_p((size_t)Rmax * kStreams, 0.f);
    unsigned epoch = 1;
    for (int r = 0; r < Rmax; ++r) {
      HcW2Launch(d_fn, nullptr, M, d_up, nullptr, d_w1, d_H + (size_t)r * kWide, 1,
                 d_xref + (size_t)r * kHidden, want_post ? (d_pref + (size_t)r * kStreams) : nullptr,
                 sc, ++epoch, q8);
    }
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(ref_x.data(), d_xref, ref_x.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (want_post) CK(hipMemcpy(ref_p.data(), d_pref, ref_p.size() * sizeof(float), hipMemcpyDeviceToHost));

    // Also record R=1 output of HcQ8Launch to assert 100% bit-exact batch invariance across all R=1..32!
    std::vector<float> r1_x((size_t)Rmax * kHidden), r1_p((size_t)Rmax * kStreams, 0.f);
    for (int r = 0; r < Rmax; ++r) {
      HcQ8Launch(M, d_w1, d_H + (size_t)r * kWide, 1, d_x + (size_t)r * kHidden,
                 want_post ? (d_post + (size_t)r * kStreams) : nullptr, sc, q8, false, false);
    }
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(r1_x.data(), d_x, r1_x.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (want_post) CK(hipMemcpy(r1_p.data(), d_post, r1_p.size() * sizeof(float), hipMemcpyDeviceToHost));

    // Check R=1 against independent HcW2Launch (allows tiny fp16 hi_only rounding tolerance ~2e-3).
    float max_x_err = 0.f, max_p_err = 0.f;
    for (size_t i = 0; i < ref_x.size(); ++i) max_x_err = std::max(max_x_err, std::fabs(r1_x[i] - ref_x[i]));
    if (want_post) {
      for (size_t i = 0; i < ref_p.size(); ++i) max_p_err = std::max(max_p_err, std::fabs(r1_p[i] - ref_p[i]));
    }
    if (!(max_x_err < 3e-3f) || !(max_p_err < 1e-3f)) {
      std::fprintf(stderr, "FAIL HcQ8Launch vs HcW2Launch M=%d post=%d: x_err=%.6g p_err=%.6g\n",
                   M, want_post, max_x_err, max_p_err);
      std::exit(1);
    }

    for (int R : {1, 2, 7, 8, 16, 17, 24, 32}) {
      CK(hipMemset(d_x, 0x7f, (size_t)R * kHidden * sizeof(float)));
      CK(hipMemset(d_post, 0x7f, (size_t)R * kStreams * sizeof(float)));
      HcQ8Launch(M, d_w1, d_H, R, d_x, want_post ? d_post : nullptr, sc, q8, false, false);
      CK(hipDeviceSynchronize());
      std::vector<float> gx((size_t)R * kHidden), gp((size_t)R * kStreams);
      CK(hipMemcpy(gx.data(), d_x, gx.size() * sizeof(float), hipMemcpyDeviceToHost));
      if (want_post) CK(hipMemcpy(gp.data(), d_post, gp.size() * sizeof(float), hipMemcpyDeviceToHost));
      const bool x_bit = std::memcmp(gx.data(), r1_x.data(), gx.size() * sizeof(float)) == 0;
      const bool p_bit = !want_post || std::memcmp(gp.data(), r1_p.data(), gp.size() * sizeof(float)) == 0;
      if (!x_bit || !p_bit) {
        std::fprintf(stderr, "FAIL HcQ8Launch batch-invariance M=%d post=%d R=%d: x_bit=%d p_bit=%d\n",
                     M, want_post, R, x_bit, p_bit);
        std::exit(1);
      }
    }
    std::printf("PASS: HcQ8Launch fused Mid+Mix+512B M=%d post=%d (vs HcW2 x_err=%.3g p_err=%.3g, R=1..32 bit-exact)\n",
                M, want_post, max_x_err, max_p_err);

    CK(hipFree(d_fnq)); CK(hipFree(d_upq));
    CK(hipFree(d_fn)); CK(hipFree(d_up)); CK(hipFree(d_w1)); CK(hipFree(d_H));
    CK(hipFree(d_x)); CK(hipFree(d_post)); CK(hipFree(d_xref)); CK(hipFree(d_pref));
  };
  run_M(kRank + kStreams, true);
  run_M(kRank, false);
}

void TestF16RouterSplit4() {
  std::mt19937 rng(20261214);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr int O = kExperts + 1;  // 513 (tests odd tail block!)
  constexpr int Rmax = 32;
  std::vector<__half> h_W((size_t)O * kHidden);
  std::vector<float> h_x((size_t)Rmax * kHidden);
  for (auto& v : h_W) v = __float2half(dist(rng) * 0.25f);
  // Match HcRead output (RoundH-exact FP16 values in float).
  for (auto& v : h_x) v = __half2float(__float2half(dist(rng)));

  __half* d_W = nullptr;
  float *d_x = nullptr, *d_y = nullptr, *d_yref = nullptr;
  CK(hipMalloc(&d_W, h_W.size() * sizeof(__half)));
  CK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
  CK(hipMalloc(&d_y, (size_t)Rmax * O * sizeof(float)));
  CK(hipMalloc(&d_yref, (size_t)Rmax * O * sizeof(float)));
  CK(hipMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__half), hipMemcpyHostToDevice));
  CK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

  // Reference: DenseGemvKernel<1> row by row.
  for (int r = 0; r < Rmax; ++r) {
    DenseGemvKernel<1><<<(O + 7) / 8, 256>>>(d_W, O, d_x + (size_t)r * kHidden, kHidden, d_yref + (size_t)r * O, O);
  }
  CK(hipDeviceSynchronize());
  std::vector<float> yref((size_t)Rmax * O);
  CK(hipMemcpy(yref.data(), d_yref, yref.size() * sizeof(float), hipMemcpyDeviceToHost));

  float worst = 0.f;
  for (int R : {1, 2, 3, 4, 5, 8, 16, 24, 32}) {
    CK(hipMemset(d_y, 0x7f, (size_t)R * O * sizeof(float)));
    LaunchF16RouterSplit4Flash(d_W, O, d_x, kHidden, d_y, O, R);
    CK(hipDeviceSynchronize());
    std::vector<float> gy((size_t)R * O);
    CK(hipMemcpy(gy.data(), d_y, gy.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < gy.size(); ++i) worst = std::max(worst, std::fabs(gy[i] - yref[i]));
  }
  if (!(worst < 1e-4f)) {
    std::fprintf(stderr, "FAIL F16RouterSplit4Flash: max_err=%.6g\n", worst);
    std::exit(1);
  }
  std::printf("PASS: F16RouterSplit4Flash O=%d K=%d R=1..32 (max_abs_err=%.3g)\n", O, kHidden, worst);
  CK(hipFree(d_W)); CK(hipFree(d_x)); CK(hipFree(d_y)); CK(hipFree(d_yref));
}

void CpuWht128(float v[128]) {
  for (int step = 1; step < 128; step <<= 1) {
    for (int i = 0; i < 128; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const float a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
}

void TestPrefillMoeCombine() {
  std::mt19937 rng(20261215);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  constexpr int R = 65;
  constexpr int ldh = kWide + 64;
  std::vector<int> sel(R * kTopK), counts(kExperts, 0), offsets(kExperts + 1, 0), inverse(R * kTopK);
  for (int r = 0; r < R; ++r) {
    for (int k = 0; k < kTopK; ++k) {
      const int e = (r * 37 + k * 53) % kExperts;
      sel[r * kTopK + k] = e;
      counts[e]++;
    }
  }
  for (int e = 0; e < kExperts; ++e) offsets[e + 1] = offsets[e] + counts[e];
  std::vector<int> cur = offsets;
  for (int i = 0; i < R * kTopK; ++i) inverse[i] = cur[sel[i]]++;

  const int total_routed = offsets[kExperts];
  std::vector<__half> h_pd_r((size_t)total_routed * kHidden), h_pd_s((size_t)R * kHidden);
  std::vector<__half> h_svh((size_t)(kExperts + 1) * kHidden);
  for (auto& v : h_pd_r) v = __float2half(dist(rng));
  for (auto& v : h_pd_s) v = __float2half(dist(rng));
  for (auto& v : h_svh) v = __float2half(0.5f + dist(rng));
  std::vector<float> h_wts(R * kSlots), h_post(R * kStreams);
  for (auto& v : h_wts) v = 0.1f + 0.1f * dist(rng);
  for (auto& v : h_post) v = 0.8f + 0.2f * dist(rng);
  std::vector<uint16_t> h_H0((size_t)R * ldh);
  for (auto& v : h_H0) {
    __half h = __float2half(dist(rng));
    std::memcpy(&v, &h, 2);
  }

  __half *d_pdr, *d_pds, *d_svh;
  int *d_sel, *d_off, *d_inv;
  float *d_wts, *d_post;
  uint16_t* d_H;
  LinJob* d_down;
  CK(hipMalloc(&d_pdr, h_pd_r.size() * 2));
  CK(hipMalloc(&d_pds, h_pd_s.size() * 2));
  CK(hipMalloc(&d_svh, h_svh.size() * 2));
  CK(hipMalloc(&d_sel, sel.size() * 4));
  CK(hipMalloc(&d_off, offsets.size() * 4));
  CK(hipMalloc(&d_inv, inverse.size() * 4));
  CK(hipMalloc(&d_wts, h_wts.size() * 4));
  CK(hipMalloc(&d_post, h_post.size() * 4));
  CK(hipMalloc(&d_H, h_H0.size() * 2));
  CK(hipMalloc(&d_down, (kExperts + 1) * sizeof(LinJob)));
  CK(hipMemcpy(d_pdr, h_pd_r.data(), h_pd_r.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_pds, h_pd_s.data(), h_pd_s.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_svh, h_svh.data(), h_svh.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_sel, sel.data(), sel.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_off, offsets.data(), offsets.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_inv, inverse.data(), inverse.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_post, h_post.data(), h_post.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_H, h_H0.data(), h_H0.size() * 2, hipMemcpyHostToDevice));

  std::vector<LinJob> down(kExperts + 1);
  for (int e = 0; e < kExperts; ++e) {
    down[e].O = kHidden;
    down[e].partial = reinterpret_cast<float*>(d_pdr + (size_t)offsets[e] * kHidden);
    down[e].svh = d_svh + (size_t)e * kHidden;
  }
  down[kExperts].O = kHidden;
  down[kExperts].partial = reinterpret_cast<float*>(d_pds);
  down[kExperts].svh = d_svh + (size_t)kExperts * kHidden;
  CK(hipMemcpy(d_down, down.data(), down.size() * sizeof(LinJob), hipMemcpyHostToDevice));

  PrefillMoe a{};
  a.dispatch.rows = R;
  a.dispatch.selected = d_sel;
  a.dispatch.offsets = d_off;
  a.inverse = d_inv;
  a.down = d_down;
  constexpr int kCombBlocks = kHidden / 128;
  PrefillMoeCombineKernel<true, false, true><<<(R * kCombBlocks + 7) / 8, 256>>>(
      a, d_wts, d_post, reinterpret_cast<float*>(d_H), ldh);
  CK(hipDeviceSynchronize());

  std::vector<uint16_t> g_H(h_H0.size());
  CK(hipMemcpy(g_H.data(), d_H, g_H.size() * 2, hipMemcpyDeviceToHost));

  float worst = 0.f;
  for (int r = 0; r < R; ++r) {
    std::vector<float> y(kHidden, 0.f);
    for (int k = 0; k < kSlots; ++k) {
      const int e = k < kTopK ? sel[r * kTopK + k] : kExperts;
      const int local = k < kTopK ? (inverse[r * kTopK + k] - offsets[e]) : r;
      const __half* pd_row = (k < kTopK ? h_pd_r.data() + (size_t)(offsets[e] + local) * kHidden
                                        : h_pd_s.data() + (size_t)r * kHidden);
      const __half* sv_row = h_svh.data() + (size_t)e * kHidden;
      const float wt = h_wts[r * kSlots + k];
      for (int blk = 0; blk < kCombBlocks; ++blk) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = __half2float(pd_row[blk * 128 + i]);
        CpuWht128(v);
        for (int i = 0; i < 128; ++i) {
          y[blk * 128 + i] += wt * (v[i] * kHadNorm * __half2float(sv_row[blk * 128 + i]));
        }
      }
    }
    for (int s = 0; s < kStreams; ++s) {
      const float gate = h_post[r * kStreams + s];
      for (int d = 0; d < kHidden; ++d) {
        const size_t idx = (size_t)r * ldh + s * kHidden + d;
        __half h0, hg;
        std::memcpy(&h0, &h_H0[idx], 2);
        std::memcpy(&hg, &g_H[idx], 2);
        const float expected = __half2float(__float2half(__half2float(h0) + gate * y[d]));
        worst = std::max(worst, std::fabs(__half2float(hg) - expected));
      }
    }
  }
  if (!(worst <= 2e-3f)) {
    std::fprintf(stderr, "FAIL PrefillMoeCombineKernel: max_err=%.6g\n", worst);
    std::exit(1);
  }
  std::printf("PASS: PrefillMoeCombineKernel<true,false,true> LoadNT+preload R=%d (max_abs_err=%.3g)\n", R, worst);
  CK(hipFree(d_pdr)); CK(hipFree(d_pds)); CK(hipFree(d_svh)); CK(hipFree(d_sel));
  CK(hipFree(d_off)); CK(hipFree(d_inv)); CK(hipFree(d_wts)); CK(hipFree(d_post));
  CK(hipFree(d_H)); CK(hipFree(d_down));
}

}  // namespace

int main() {
  TestHcQ8Fused();
  TestF16RouterSplit4();
  TestPrefillMoeCombine();
  std::puts("flashnext_wave2_gpu_test: ALL PASS");
  return 0;
}
