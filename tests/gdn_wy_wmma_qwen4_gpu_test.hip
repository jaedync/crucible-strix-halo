// GPU parity test for Qwen4 Chunk-32 FP16 WMMA WY/UT GDN prefill kernel
// (`GdnPrefillWyWmmaKernel` / `LaunchGdnWyWmma`) against FP32 `GdnScanGateKernel`.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define QWEN4_MODEL_TARGET 1
#include "engine/layers/kernels/prefill_gdn.h"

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

  const unsigned seed_base = static_cast<unsigned>(c.R * 31 + c.pos0 * 7 + (c.use_suh ? 3 : 1));
  FillRand(h_qkv, seed_base + 1, 0.5f);
  FillRand(h_z, seed_base + 2, 1.0f);
  FillRand(h_conv, seed_base + 3, 0.3f);
  FillRand(h_gam, seed_base + 4, 1.0f);
  FillRand(h_hist, seed_base + 5, 0.5f);
  FillRand(h_q, seed_base + 6, 0.2f);
  FillRand(h_k, seed_base + 7, 0.2f);
  if (c.nonzero_state) FillRand(h_state0, seed_base + 8, 0.15f);
  for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = -0.04f - 0.16f * static_cast<float>((i * 37 + seed_base) % 100) / 100.f;
  for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.05f + 0.2f * static_cast<float>((i * 53 + seed_base) % 100) / 100.f;
  for (size_t i = 0; i < h_suh.size(); ++i) h_suh[i] = __float2half((i % 2) ? 1.f : -1.f);

  float *d_qkv, *d_z, *d_conv, *d_gam, *d_hist, *d_q, *d_k, *d_g, *d_beta, *d_y, *d_s0, *d_s1, *d_carry;
  __half *d_suh = nullptr, *d_out0, *d_out1;
  unsigned long long* d_prog;
  CHECK_HIP(hipMalloc(&d_qkv, h_qkv.size() * 4));
  CHECK_HIP(hipMalloc(&d_z, h_z.size() * 4));
  CHECK_HIP(hipMalloc(&d_conv, h_conv.size() * 4));
  CHECK_HIP(hipMalloc(&d_gam, h_gam.size() * 4));
  CHECK_HIP(hipMalloc(&d_hist, h_hist.size() * 4));
  CHECK_HIP(hipMalloc(&d_q, h_q.size() * 4));
  CHECK_HIP(hipMalloc(&d_k, h_k.size() * 4));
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

  GdnScanGateKernel<><<<kGdnHeads * 4, 128>>>(a0, a0.k, d_prog, ++gen);
  GdnPrefillWyWmmaKernel<false><<<kGdnHeads * 2, 128>>>(a1, d_prog, ++gen);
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
  const bool ok = (onan == 0 && snan == 0 && o_rel < 2e-3 && s_rel < 2e-3);
  std::printf("[%s] %-26s R=%-4d pos0=%-3d suh=%d pack=%d qk_rows=%-3d | out rel_l2=%.6f max=%.5f | state rel_l2=%.6f max=%.5f\n",
              ok ? "PASS" : "FAIL", c.name, c.R, c.pos0, c.use_suh, c.pack_out, c.qk_rows, o_rel, omax, s_rel, smax);

  CHECK_HIP(hipFree(d_qkv));
  CHECK_HIP(hipFree(d_z));
  CHECK_HIP(hipFree(d_conv));
  CHECK_HIP(hipFree(d_gam));
  CHECK_HIP(hipFree(d_hist));
  CHECK_HIP(hipFree(d_q));
  CHECK_HIP(hipFree(d_k));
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

}  // namespace

int main() {
  if (!GdnWyWmmaFits()) {
    std::fprintf(stderr, "FAIL: GdnWyWmmaFits() returned false on this GPU\n");
    return 1;
  }
  std::printf("GdnWyWmmaFits() == true\n");

  const CaseSpec cases[] = {
      {"T=17 pos0=0 suh=1",       17,   0, false, true,  false, 0},
      {"T=17 pos0=23 nonzero S",  17,  23, true,  true,  true,  0},
      {"T=64 pos0=0 suh=0",       64,   0, false, false, false, 0},
      {"T=64 pos0=128 nonzero S", 64, 128, true,  true,  true,  0},
      {"T=65 pos0=0 suh=1",       65,   0, false, true,  true,  0},
      {"T=65 pos0=31 nonzero S",  65,  31, true,  false, false, 128},
      {"T=193 pos0=0 suh=1",     193,   0, false, true,  true,  0},
      {"T=193 pos0=77 qkstr",    193,  77, true,  true,  true,  256},
      {"T=2048 pos0=0 suh=1",   2048,   0, false, true,  true,  0},
      {"T=2048 pos0=512 nonzS", 2048, 512, true,  true,  true,  0},
  };
  unsigned gen = 10;
  int fails = 0;
  for (const auto& c : cases) {
    if (!RunCase(c, gen)) ++fails;
  }
  std::printf("Summary: %zu/%zu passed\n", sizeof(cases) / sizeof(cases[0]) - fails, sizeof(cases) / sizeof(cases[0]));
  return fails ? 1 : 0;
}
