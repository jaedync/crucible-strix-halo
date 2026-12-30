// GPU parity test for Flash-Next Chunk-32 FP16 WMMA WY/UT GDN prefill kernel
// (`GdnPrefillWyWmmaKernel` / `LaunchGdnWyWmma`, 48 heads, 25,856 B compacted LDS)
// and streaming `HalfGemmOutKernel<1, GdnPrepEpi>` against FP32 `GdnScanGateKernel`.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef QWEN4_MODEL_TARGET
#error "gdn_wy_wmma_flashnext_gpu_test.hip must compile for Flash-Next (without QWEN4_MODEL_TARGET)"
#endif
#include "../engine/exl3/prefill_half.h"
#include "../engine/layers/kernels/prefill_gdn.h"

#define CHECK_HIP(x)                                                                          \
  do {                                                                                        \
    const hipError_t _e = (x);                                                                \
    if (_e != hipSuccess) {                                                                   \
      std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

using namespace crucible;
using namespace crucible::prefill;

static_assert(HalfGroupFor(kGdnQkvWidth + kGdnValueWidth) == 16);
static_assert(HalfGroupFor(kQsaQWidth + 2 * kQsaKvWidth + kQsaIdxWidth) == 16);
static_assert(HalfGroupFor(kHidden) == 8);

static_assert(kGdnHeads == 48 && kGdnKeyHeads == 16 && kGdnValueWidth == 6144, "Flash-Next GDN geometry");

void FillRand(std::vector<float>& v, unsigned seed, float scale) {
  unsigned s = seed;
  for (float& x : v) {
    s = s * 1664525u + 1013904223u;
    x = ((static_cast<float>(s >> 8) / 16777216.f) - 0.5f) * 2.f * scale;
  }
}

struct CaseSpec {
  const char* name;
  int R;
  int pos0;
  bool nonzero_state;
  bool use_suh;
  bool pack_out;
  int qk_rows;
  bool slow_decay;
  bool qk_fp16;
};

bool RunCase(const CaseSpec& c, unsigned& gen) {
  const int chunks = (c.R + 63) / 64;
  const size_t rows = static_cast<size_t>(chunks) * 64;
  const size_t qk_stride = c.qk_rows ? static_cast<size_t>(c.qk_rows) : rows;
  const int pack_rows = c.pack_out ? (c.R + 13) : 0;
  const int pack_off = c.pack_out ? 7 : 0;
  const size_t out_elems = c.pack_out
      ? static_cast<size_t>(((pack_rows + 15) / 16) * 16) * kGdnValueWidth
      : static_cast<size_t>(c.R) * kGdnValueWidth;

  std::vector<float> h_qkv(static_cast<size_t>(c.R) * kGdnQkvWidth);
  std::vector<float> h_z(static_cast<size_t>(c.R) * kGdnValueWidth);
  std::vector<float> h_conv(static_cast<size_t>(kGdnQkvWidth) * 4);
  std::vector<float> h_gam(128);
  std::vector<float> h_hist(16 * static_cast<size_t>(kGdnQkvWidth));
  std::vector<float> h_q(static_cast<size_t>(kGdnKeyHeads) * qk_stride * 128);
  std::vector<float> h_k(static_cast<size_t>(kGdnKeyHeads) * qk_stride * 128);
  std::vector<float> h_g(static_cast<size_t>(kGdnHeads) * rows);
  std::vector<float> h_beta(static_cast<size_t>(kGdnHeads) * rows);
  std::vector<float> h_state0(static_cast<size_t>(kGdnHeads) * 128 * 128, 0.f);
  std::vector<__half> h_suh(kGdnValueWidth);

  const unsigned seed_base = static_cast<unsigned>(c.R * 31 + c.pos0 * 7 + (c.use_suh ? 3 : 1) + (c.qk_fp16 ? 53 : 0));
  FillRand(h_qkv, seed_base + 1, 0.5f);
  FillRand(h_z, seed_base + 2, 1.0f);
  FillRand(h_conv, seed_base + 3, 0.3f);
  FillRand(h_gam, seed_base + 4, 1.0f);
  FillRand(h_hist, seed_base + 5, 0.5f);
  FillRand(h_q, seed_base + 6, 0.2f);
  FillRand(h_k, seed_base + 7, 0.2f);
  if (c.nonzero_state) FillRand(h_state0, seed_base + 8, 0.15f);
  for (size_t i = 0; i < h_g.size(); ++i) {
    if (c.slow_decay) h_g[i] = -5e-5f - 1.5e-4f * static_cast<float>((i * 37 + seed_base) % 100) / 100.f;
    else h_g[i] = -0.04f - 0.16f * static_cast<float>((i * 37 + seed_base) % 100) / 100.f;
  }
  for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.05f + 0.2f * static_cast<float>((i * 53 + seed_base) % 100) / 100.f;
  for (size_t i = 0; i < h_suh.size(); ++i) h_suh[i] = __float2half((i % 2) ? 1.f : -1.f);

  std::vector<__half> h_q16, h_k16;
  if (c.qk_fp16) {
    h_q16.resize(h_q.size());
    h_k16.resize(h_k.size());
    for (size_t i = 0; i < h_q.size(); ++i) {
      h_q16[i] = __float2half(h_q[i]);
      h_k16[i] = __float2half(h_k[i]);
    }
  }

  float *d_qkv, *d_z, *d_conv, *d_gam, *d_hist, *d_q, *d_k, *d_g, *d_beta, *d_y, *d_s0, *d_s1, *d_carry;
  __half *d_suh = nullptr, *d_out0, *d_out1, *d_q16 = nullptr, *d_k16 = nullptr;
  unsigned long long* d_prog;
  CHECK_HIP(hipMalloc(&d_qkv, h_qkv.size() * 4));
  CHECK_HIP(hipMalloc(&d_z, h_z.size() * 4));
  CHECK_HIP(hipMalloc(&d_conv, h_conv.size() * 4));
  CHECK_HIP(hipMalloc(&d_gam, h_gam.size() * 4));
  CHECK_HIP(hipMalloc(&d_hist, h_hist.size() * 4));
  CHECK_HIP(hipMalloc(&d_q, h_q.size() * 4));
  CHECK_HIP(hipMalloc(&d_k, h_k.size() * 4));
  if (c.qk_fp16) {
    CHECK_HIP(hipMalloc(&d_q16, h_q16.size() * 2));
    CHECK_HIP(hipMalloc(&d_k16, h_k16.size() * 2));
  }
  CHECK_HIP(hipMalloc(&d_g, h_g.size() * 4));
  CHECK_HIP(hipMalloc(&d_beta, h_beta.size() * 4));
  CHECK_HIP(hipMalloc(&d_y, static_cast<size_t>(kGdnHeads) * rows * 128 * 4));
  CHECK_HIP(hipMalloc(&d_s0, h_state0.size() * 4));
  CHECK_HIP(hipMalloc(&d_s1, h_state0.size() * 4));
  CHECK_HIP(hipMalloc(&d_carry, kGdnHeads * 4));
  if (c.use_suh) CHECK_HIP(hipMalloc(&d_suh, h_suh.size() * 2));
  CHECK_HIP(hipMalloc(&d_out0, out_elems * 2));
  CHECK_HIP(hipMalloc(&d_out1, out_elems * 2));
  CHECK_HIP(hipMalloc(&d_prog, kGdnHeads * 4 * sizeof(unsigned long long)));

  CHECK_HIP(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_gam, h_gam.data(), h_gam.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice));
  if (c.qk_fp16) {
    CHECK_HIP(hipMemcpy(d_q16, h_q16.data(), h_q16.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k16, h_k16.data(), h_k16.size() * 2, hipMemcpyHostToDevice));
  }
  CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_s0, h_state0.data(), h_state0.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_s1, h_state0.data(), h_state0.size() * 4, hipMemcpyHostToDevice));
  if (c.use_suh) CHECK_HIP(hipMemcpy(d_suh, h_suh.data(), h_suh.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemset(d_carry, 0, kGdnHeads * 4));
  CHECK_HIP(hipMemset(d_out0, 0, out_elems * 2));
  CHECK_HIP(hipMemset(d_out1, 0, out_elems * 2));
  CHECK_HIP(hipMemset(d_prog, 0, kGdnHeads * 4 * sizeof(unsigned long long)));

  GdnPrefill a0{};
  a0.input = {d_qkv, d_z, nullptr, nullptr, d_conv, nullptr, nullptr, d_gam, d_hist, d_s0,
              d_suh, d_out0, nullptr, c.pos0, c.R, 0, c.R};
  a0.input.pack_rows = pack_rows;
  a0.input.pack_off = pack_off;
  a0.q = d_q;
  a0.k = d_k;
  a0.g = d_g;
  a0.beta = d_beta;
  a0.y = d_y;
  a0.carry = d_carry;
  a0.chunks = chunks;
  a0.qk_rows = c.qk_rows;
  a0.anchor = 0;

  GdnPrefill a1 = a0;
  a1.input.state = d_s1;
  a1.input.xh_out = d_out1;
  if (c.qk_fp16) {
    a1.q = reinterpret_cast<float*>(d_q16);
    a1.k = reinterpret_cast<float*>(d_k16);
    a1.qk_fp16 = true;
  }

  GdnScanGateKernel<><<<kGdnHeads * 4, 128>>>(a0, a0.k, d_prog, ++gen);
  if (c.qk_fp16) GdnPrefillWyWmmaKernel<false, true><<<kGdnHeads * 2, 128>>>(a1, d_prog, ++gen);
  else GdnPrefillWyWmmaKernel<false, false><<<kGdnHeads * 2, 128>>>(a1, d_prog, ++gen);
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<__half> o0(out_elems), o1(out_elems);
  std::vector<float> s0(h_state0.size()), s1(h_state0.size());
  CHECK_HIP(hipMemcpy(o0.data(), d_out0, out_elems * 2, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(o1.data(), d_out1, out_elems * 2, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s0.data(), d_s0, s0.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s1.data(), d_s1, s1.size() * 4, hipMemcpyDeviceToHost));

  double oe = 0.0, on = 0.0, omax = 0.0;
  int onan = 0;
  for (size_t i = 0; i < out_elems; ++i) {
    const float a = __half2float(o0[i]), b = __half2float(o1[i]);
    if (!std::isfinite(b)) ++onan;
    const double d = std::abs(static_cast<double>(a) - static_cast<double>(b));
    oe += d * d;
    on += static_cast<double>(a) * static_cast<double>(a);
    if (d > omax) omax = d;
  }
  double se = 0.0, sn = 0.0, smax = 0.0;
  int snan = 0;
  for (size_t i = 0; i < s0.size(); ++i) {
    if (!std::isfinite(s1[i])) ++snan;
    const double d = std::abs(static_cast<double>(s0[i]) - static_cast<double>(s1[i]));
    se += d * d;
    sn += static_cast<double>(s0[i]) * static_cast<double>(s0[i]);
    if (d > smax) smax = d;
  }
  const double o_rel = std::sqrt(oe / (on + 1e-30));
  const double s_rel = std::sqrt(se / (sn + 1e-30));
  const double tol = c.slow_decay ? 5e-3 : 2e-3;
  const bool ok = (onan == 0 && snan == 0 && o_rel < tol && s_rel < tol);
  std::printf("[%s] %-26s R=%-4d pos0=%-3d fp16=%d | out rel_l2=%.6f max=%.5f | state rel_l2=%.6f max=%.5f\n",
              ok ? "PASS" : "FAIL", c.name, c.R, c.pos0, c.qk_fp16, o_rel, omax, s_rel, smax);

  CHECK_HIP(hipFree(d_qkv));
  CHECK_HIP(hipFree(d_z));
  CHECK_HIP(hipFree(d_conv));
  CHECK_HIP(hipFree(d_gam));
  CHECK_HIP(hipFree(d_hist));
  CHECK_HIP(hipFree(d_q));
  CHECK_HIP(hipFree(d_k));
  if (d_q16) CHECK_HIP(hipFree(d_q16));
  if (d_k16) CHECK_HIP(hipFree(d_k16));
  CHECK_HIP(hipFree(d_g));
  CHECK_HIP(hipFree(d_beta));
  CHECK_HIP(hipFree(d_y));
  CHECK_HIP(hipFree(d_s0));
  CHECK_HIP(hipFree(d_s1));
  CHECK_HIP(hipFree(d_carry));
  if (d_suh) CHECK_HIP(hipFree(d_suh));
  CHECK_HIP(hipFree(d_out0));
  CHECK_HIP(hipFree(d_out1));
  CHECK_HIP(hipFree(d_prog));
  return ok;
}

bool RunStreamingEpiParityCase(const char* name, int R, int pos0, int cut, bool exact_fp32, unsigned& gen) {
  constexpr int I = 128;
  constexpr int O = kGdnQkvWidth;
  const int parts = (R + 2047) / 2048;
  const size_t qk_elems = std::max(static_cast<size_t>(kGdnHeads) * 2048 * 128,
                                   static_cast<size_t>(parts) * kGdnPrepPartFloats);
  const size_t out_elems = static_cast<size_t>(((R + 15) / 16) * 16) * kGdnValueWidth;

  std::vector<float> h_xf(static_cast<size_t>(I / 16) * R * 16);
  std::vector<float> h_wf(static_cast<size_t>(I / 16) * O * 16);
  std::vector<float> h_svf(O), h_z(static_cast<size_t>(R) * kGdnValueWidth);
  std::vector<float> h_ab(static_cast<size_t>(R) * 2 * kGdnHeads);
  std::vector<float> h_conv(static_cast<size_t>(O) * 4);
  std::vector<float> h_alog(kGdnHeads, -2.2f), h_dtbias(kGdnHeads, 0.f), h_gam(128);
  std::vector<float> h_hist0(16 * static_cast<size_t>(O));
  std::vector<float> h_state0(static_cast<size_t>(kGdnHeads) * 128 * 128);
  std::vector<__half> h_suh(kGdnValueWidth);

  const unsigned seed = static_cast<unsigned>(R * 41 + pos0 * 19 + cut * 7 + (exact_fp32 ? 101 : 3));
  FillRand(h_xf, seed + 1, 0.3f);
  FillRand(h_wf, seed + 2, 0.15f);
  FillRand(h_svf, seed + 3, 0.8f);
  FillRand(h_z, seed + 4, 1.0f);
  FillRand(h_ab, seed + 5, 0.5f);
  FillRand(h_conv, seed + 6, 0.25f);
  FillRand(h_gam, seed + 7, 1.0f);
  FillRand(h_hist0, seed + 8, 0.4f);
  FillRand(h_state0, seed + 9, 0.1f);
  std::vector<__half> h_x(h_xf.size()), h_w(h_wf.size()), h_svh(O);
  for (size_t i = 0; i < h_xf.size(); ++i) h_x[i] = __float2half(h_xf[i]);
  for (size_t i = 0; i < h_wf.size(); ++i) h_w[i] = __float2half(h_wf[i]);
  for (size_t i = 0; i < h_svf.size(); ++i) h_svh[i] = __float2half(h_svf[i]);
  for (size_t i = 0; i < h_suh.size(); ++i) h_suh[i] = __float2half((i % 2) ? 1.f : -1.f);

  __half *d_x, *d_w, *d_svh, *d_suh, *d_out0, *d_out1;
  float *d_qkv0, *d_qkv1, *d_z, *d_ab, *d_conv, *d_alog, *d_dt, *d_gam, *d_h0, *d_h1, *d_s0, *d_s1;
  float *d_q0, *d_k0, *d_q1, *d_k1, *d_g, *d_beta, *d_y, *d_carry;
  unsigned long long* d_prog;
  LinJob *d_lin0, *d_lin1;
  HalfGemmJob* d_hj;
  Exl3GemmItem* d_hi;

  CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
  CHECK_HIP(hipMalloc(&d_w, h_w.size() * 2));
  CHECK_HIP(hipMalloc(&d_svh, h_svh.size() * 2));
  CHECK_HIP(hipMalloc(&d_suh, h_suh.size() * 2));
  CHECK_HIP(hipMalloc(&d_out0, out_elems * 2));
  CHECK_HIP(hipMalloc(&d_out1, out_elems * 2));
  CHECK_HIP(hipMalloc(&d_qkv0, static_cast<size_t>(R) * O * 4));
  CHECK_HIP(hipMalloc(&d_qkv1, static_cast<size_t>(R) * O * 4));
  CHECK_HIP(hipMalloc(&d_z, h_z.size() * 4));
  CHECK_HIP(hipMalloc(&d_ab, h_ab.size() * 4));
  CHECK_HIP(hipMalloc(&d_conv, h_conv.size() * 4));
  CHECK_HIP(hipMalloc(&d_alog, h_alog.size() * 4));
  CHECK_HIP(hipMalloc(&d_dt, h_dtbias.size() * 4));
  CHECK_HIP(hipMalloc(&d_gam, h_gam.size() * 4));
  CHECK_HIP(hipMalloc(&d_h0, h_hist0.size() * 4));
  CHECK_HIP(hipMalloc(&d_h1, h_hist0.size() * 4));
  CHECK_HIP(hipMalloc(&d_s0, h_state0.size() * 4));
  CHECK_HIP(hipMalloc(&d_s1, h_state0.size() * 4));
  CHECK_HIP(hipMalloc(&d_q0, qk_elems * 4));
  CHECK_HIP(hipMalloc(&d_k0, qk_elems * 4));
  CHECK_HIP(hipMalloc(&d_q1, qk_elems * 4));
  CHECK_HIP(hipMalloc(&d_k1, qk_elems * 4));
  CHECK_HIP(hipMalloc(&d_g, static_cast<size_t>(kGdnHeads) * 2048 * 4));
  CHECK_HIP(hipMalloc(&d_beta, static_cast<size_t>(kGdnHeads) * 2048 * 4));
  CHECK_HIP(hipMalloc(&d_y, static_cast<size_t>(kGdnHeads) * 2048 * 128 * 4));
  CHECK_HIP(hipMalloc(&d_carry, kGdnHeads * 4));
  CHECK_HIP(hipMalloc(&d_prog, kGdnHeads * 4 * sizeof(unsigned long long)));

  CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_svh, h_svh.data(), h_svh.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_suh, h_suh.data(), h_suh.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_ab, h_ab.data(), h_ab.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_dt, h_dtbias.data(), h_dtbias.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_gam, h_gam.data(), h_gam.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_h0, h_hist0.data(), h_hist0.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_h1, h_hist0.data(), h_hist0.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_s0, h_state0.data(), h_state0.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_s1, h_state0.data(), h_state0.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemset(d_qkv0, 0, static_cast<size_t>(R) * O * 4));
  CHECK_HIP(hipMemset(d_qkv1, 0x7f, static_cast<size_t>(R) * O * 4));
  CHECK_HIP(hipMemset(d_out0, 0, out_elems * 2));
  CHECK_HIP(hipMemset(d_out1, 0, out_elems * 2));
  CHECK_HIP(hipMemset(d_carry, 0, kGdnHeads * 4));
  CHECK_HIP(hipMemset(d_prog, 0, kGdnHeads * 4 * sizeof(unsigned long long)));

  LinJob l0{};
  l0.svh = d_svh; l0.dst = d_qkv0; l0.I = I; l0.O = O; l0.R = R; l0.ldd = O; l0.epi = kEpiStore;
  LinJob l1 = l0; l1.dst = d_qkv1;
  HalfGemmJob hj{d_x, d_w, I, O, R, R};
  std::vector<Exl3GemmItem> hi = HalfItems({hj}, HalfGroupFor(O));
  CHECK_HIP(hipMalloc(&d_lin0, sizeof(LinJob)));
  CHECK_HIP(hipMalloc(&d_lin1, sizeof(LinJob)));
  CHECK_HIP(hipMalloc(&d_hj, sizeof(HalfGemmJob)));
  CHECK_HIP(hipMalloc(&d_hi, hi.size() * sizeof(Exl3GemmItem)));
  CHECK_HIP(hipMemcpy(d_lin0, &l0, sizeof(LinJob), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_lin1, &l1, sizeof(LinJob), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_hj, &hj, sizeof(HalfGemmJob), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_hi, hi.data(), hi.size() * sizeof(Exl3GemmItem), hipMemcpyHostToDevice));

  HalfGemmOutKernel<kHalfKC><<<static_cast<unsigned>(hi.size()), 128>>>(d_lin0, d_hj, d_hi, static_cast<int>(hi.size()));
  const GdnPrepEpi epi{d_qkv1, d_q1, d_k1, d_conv, R, !exact_fp32, !exact_fp32, cut};
  HalfGemmOutKernel<kHalfKC, GdnPrepEpi><<<static_cast<unsigned>(hi.size()), 128>>>(
      d_lin1, d_hj, d_hi, static_cast<int>(hi.size()), epi);

  struct Piece { int o, n, part, part_rows; };
  std::vector<Piece> pieces;
  for (int p0 = 0; p0 < R; p0 += 2048) {
    const int pr = std::min(2048, R - p0);
    if (cut > p0 && cut < p0 + pr) {
      pieces.push_back({p0, cut - p0, p0, pr});
      pieces.push_back({cut, p0 + pr - cut, p0, pr});
    } else {
      pieces.push_back({p0, pr, p0, pr});
    }
  }
  for (const auto& pc : pieces) {
    auto mk = [&](float* qkv, float* hist, float* state, __half* xh, float* q, float* k, bool qk16) {
      GdnPrefill a{};
      a.input = {qkv + static_cast<size_t>(pc.o) * O, d_z + static_cast<size_t>(pc.o) * kGdnValueWidth,
                 nullptr, nullptr, d_conv, d_alog, d_dt, d_gam, hist, state, d_suh, xh, nullptr,
                 pos0 + pc.o, pc.n, 0, pc.n};
      a.input.pack_rows = R;
      a.input.pack_off = pc.o;
      a.ab_logits = d_ab + static_cast<size_t>(pc.o) * (2 * kGdnHeads);
      a.q = q; a.k = k; a.g = d_g; a.beta = d_beta; a.y = d_y; a.carry = d_carry;
      a.chunks = (pc.n + 63) / 64;
      a.anchor = 0;
      a.qk_fp16 = qk16;
      return a;
    };
    GdnPrefill a0 = mk(d_qkv0, d_h0, d_s0, d_out0, d_q0, d_k0, false);
    const size_t part = static_cast<size_t>(pc.part / 2048) * kGdnPrepPartFloats;
    const size_t row_off = static_cast<size_t>(pc.o - pc.part) * 128;
    float* q1_ptr = exact_fp32 ? (d_q1 + part + row_off)
                               : reinterpret_cast<float*>(reinterpret_cast<__half*>(d_q1) + part + row_off);
    float* k1_ptr = exact_fp32 ? (d_k1 + part + row_off)
                               : reinterpret_cast<float*>(reinterpret_cast<__half*>(d_k1) + part + row_off);
    GdnPrefill a1 = mk(d_qkv1, d_h1, d_s1, d_out1, q1_ptr, k1_ptr, !exact_fp32);
    if (pc.n != pc.part_rows) {
      a1.qk_rows = (pc.part_rows + 63) & ~63;
      if (pc.o == pc.part) {
        GdnPrefill w = mk(d_qkv1, d_h1, d_s1, d_out1, q1_ptr, k1_ptr, !exact_fp32);
        w.input.R = w.input.commit = pc.part_rows;
        w.chunks = (pc.part_rows + 63) / 64;
        LaunchGdnPrepQkHalo(w, nullptr, 128);
      }
    }
    if (exact_fp32) {
      LaunchGdnScanGate(a0, d_prog, ++gen, nullptr, 0);
      LaunchGdnScanGate(a1, d_prog, ++gen, nullptr, 128);
    } else {
      LaunchGdnWyWmma(a0, d_prog, ++gen, nullptr, 0);
      LaunchGdnWyWmma(a1, d_prog, ++gen, nullptr, 128);
    }
  }
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<__half> o0(out_elems), o1(out_elems);
  std::vector<float> s0(h_state0.size()), s1(h_state0.size());
  std::vector<float> hist0(h_hist0.size()), hist1(h_hist0.size());
  CHECK_HIP(hipMemcpy(o0.data(), d_out0, out_elems * 2, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(o1.data(), d_out1, out_elems * 2, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s0.data(), d_s0, s0.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s1.data(), d_s1, s1.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(hist0.data(), d_h0, hist0.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(hist1.data(), d_h1, hist1.size() * 4, hipMemcpyDeviceToHost));

  const bool o_eq = std::memcmp(o0.data(), o1.data(), out_elems * 2) == 0;
  const bool s_eq = std::memcmp(s0.data(), s1.data(), s0.size() * 4) == 0;
  const bool h_eq = std::memcmp(hist0.data(), hist1.data(), hist0.size() * 4) == 0;
  bool qkv_eq = true;
  if (exact_fp32) {
    std::vector<float> q0(static_cast<size_t>(R) * O), q1(static_cast<size_t>(R) * O);
    CHECK_HIP(hipMemcpy(q0.data(), d_qkv0, q0.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(q1.data(), d_qkv1, q1.size() * 4, hipMemcpyDeviceToHost));
    qkv_eq = std::memcmp(q0.data(), q1.data(), q0.size() * 4) == 0;
  }
  const bool ok = o_eq && s_eq && h_eq && qkv_eq;
  std::printf("[%s] %-28s R=%-4d pos0=%-3d cut=%-4d exact=%d | out=%d state=%d hist=%d qkv=%d\n",
              ok ? "PASS" : "FAIL", name, R, pos0, cut, exact_fp32, o_eq, s_eq, h_eq, qkv_eq);

  CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_svh)); CHECK_HIP(hipFree(d_suh));
  CHECK_HIP(hipFree(d_out0)); CHECK_HIP(hipFree(d_out1)); CHECK_HIP(hipFree(d_qkv0)); CHECK_HIP(hipFree(d_qkv1));
  CHECK_HIP(hipFree(d_z)); CHECK_HIP(hipFree(d_ab)); CHECK_HIP(hipFree(d_conv)); CHECK_HIP(hipFree(d_alog));
  CHECK_HIP(hipFree(d_dt)); CHECK_HIP(hipFree(d_gam)); CHECK_HIP(hipFree(d_h0)); CHECK_HIP(hipFree(d_h1));
  CHECK_HIP(hipFree(d_s0)); CHECK_HIP(hipFree(d_s1)); CHECK_HIP(hipFree(d_q0)); CHECK_HIP(hipFree(d_k0));
  CHECK_HIP(hipFree(d_q1)); CHECK_HIP(hipFree(d_k1)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_beta));
  CHECK_HIP(hipFree(d_y)); CHECK_HIP(hipFree(d_carry)); CHECK_HIP(hipFree(d_prog));
  CHECK_HIP(hipFree(d_lin0)); CHECK_HIP(hipFree(d_lin1)); CHECK_HIP(hipFree(d_hj)); CHECK_HIP(hipFree(d_hi));
  return ok;
}

}  // namespace

int main() {
  if (!GdnWyWmmaFits()) {
    std::fprintf(stderr, "FAIL: Flash-Next GdnWyWmmaFits() returned false on this GPU (expected 5 blk/WGP >= 96)\n");
    return 1;
  }
  std::printf("Flash-Next GdnWyWmmaFits() == true (48 heads, 96 blocks)\n");

  const CaseSpec cases[] = {
      {"T=17 pos0=0 fp32",        17,   0, false, true,  false, 0,   false, false},
      {"T=17 pos0=23 fp16",       17,  23, true,  true,  true,  0,   false, true},
      {"T=64 pos0=0 fp32",        64,   0, false, true,  false, 0,   false, false},
      {"T=64 pos0=128 fp16",      64, 128, true,  true,  true,  0,   false, true},
      {"T=65 pos0=31 qkstr fp16", 65,  31, true,  true,  false, 128, false, true},
      {"T=193 pos0=77 qkstr",    193,  77, true,  true,  true,  256, false, true},
      {"T=2048 pos0=0 fp16",    2048,   0, false, true,  true,  0,   false, true},
      {"T=2048 slow-decay",     2048, 128, true,  true,  true,  0,   true,  true},
  };
  unsigned gen = 10;
  int fails = 0, total = 0;
  for (const auto& c : cases) {
    ++total;
    if (!RunCase(c, gen)) ++fails;
  }
  const int stream_rows[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 135, 256, 2048};
  for (int r : stream_rows) {
    ++total;
    if (!RunStreamingEpiParityCase("StreamEpi WY bit-exact", r, (r % 7) * 5, 0, false, gen)) ++fails;
  }
  ++total;
  if (!RunStreamingEpiParityCase("StreamEpi WY multi-part", 2050, 32, 0, false, gen)) ++fails;
  ++total;
  if (!RunStreamingEpiParityCase("StreamEpi WY pre-cut", 2050, 0, 500, false, gen)) ++fails;
  ++total;
  if (!RunStreamingEpiParityCase("StreamEpi EXACT FP32 R=135", 135, 17, 0, true, gen)) ++fails;
  ++total;
  if (!RunStreamingEpiParityCase("StreamEpi EXACT FP32 R=2048", 2048, 0, 0, true, gen)) ++fails;
  std::printf("Summary: %d/%d passed\n", total - fails, total);
  return fails ? 1 : 0;
}
