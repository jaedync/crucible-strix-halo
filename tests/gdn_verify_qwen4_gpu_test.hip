// GPU bitwise parity check for Qwen4 GdnVerifyKernel vs GdnKernel (both EXL3 suh_out != nullptr
// and FP8 suh_out == nullptr, FP32 and BF16 recurrent state, R = 1, 2, 4, 8, replay = 0 and 2).
// Build: hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//        tests/gdn_verify_qwen4_gpu_test.hip -o build/tests/gdn_verify_qwen4_gpu_test
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/gdn_verify.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int CountBitDiffsU16(const std::vector<__half>& a, const std::vector<__half>& b, int* first_mod4 = nullptr) {
  int diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint16_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 2);
    std::memcpy(&ub, &b[i], 2);
    if (ua != ub) {
      if (diffs == 0 && first_mod4) *first_mod4 = int(i & 3);
      ++diffs;
    }
  }
  return diffs;
}

int CountBitDiffsU32(const std::vector<float>& a, const std::vector<float>& b) {
  int diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) ++diffs;
  }
  return diffs;
}

int RunCase(int R, int replay, int commit, bool with_suh, bool bf16_state, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.5f, 1.5f);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);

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
  for (float& v : conv) v = u(rng) * 0.5f;
  for (float& v : A_log) v = u(rng) * 0.5f;
  for (float& v : dt_bias) v = u(rng) * 0.5f;
  for (float& v : gamma) v = us(rng);
  for (float& v : hist) v = u(rng);
  for (size_t i = 0; i < state_f32.size(); ++i) {
    float v = u(rng) * 0.2f;
    state_f32[i] = v;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    state_bf16[i] = uint16_t(bits >> 16);
  }
  for (__half& v : suh) v = __float2half((rng() & 1) ? 1.f : -1.f);
  for (float& v : pend) v = u(rng) * 0.1f;
  // Keep replay decay/beta in valid ranges.
  for (int h = 0; h < kGdnHeads; ++h) {
    for (int i = 0; i < kMaxRows; ++i) {
      pend[((size_t)h * kMaxRows + i) * kPend + 256] = 0.85f;
      pend[((size_t)h * kMaxRows + i) * kPend + 257] = 0.35f;
    }
  }

  float *d_qkv = AllocCopy(qkv), *d_z = AllocCopy(z), *d_x = AllocCopy(x);
  __half* d_ab = AllocCopy(ab);
  float *d_conv = AllocCopy(conv), *d_A = AllocCopy(A_log), *d_dt = AllocCopy(dt_bias), *d_g = AllocCopy(gamma);
  __half* d_suh = with_suh ? AllocCopy(suh) : nullptr;

  float *d_hist0 = AllocCopy(hist), *d_hist1 = AllocCopy(hist);
  float *d_pend0 = AllocCopy(pend), *d_pend1 = AllocCopy(pend);
  float *d_st0 = nullptr, *d_st1 = nullptr;
  if (bf16_state) {
    d_st0 = reinterpret_cast<float*>(AllocCopy(state_bf16));
    d_st1 = reinterpret_cast<float*>(AllocCopy(state_bf16));
  } else {
    d_st0 = AllocCopy(state_f32);
    d_st1 = AllocCopy(state_f32);
  }
  std::vector<__half> zeros((size_t)R * kGdnValueWidth, __float2half(0.f));
  __half *d_out0 = AllocCopy(zeros), *d_out1 = AllocCopy(zeros);

  const int pos0 = 7;
  GdnArgs a0{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist0, d_st0, d_suh, d_out0, d_pend0, pos0, R, replay, commit};
  GdnArgs a1{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_hist1, d_st1, d_suh, d_out1, d_pend1, pos0, R, replay, commit};

  if (bf16_state) {
    GdnKernel<4, false, GdnArgs, uint16_t><<<kGdnHeads, 256>>>(a0);
    GdnVerifyKernel<4, false, GdnArgs, 0, 2, uint16_t><<<kGdnHeads, kGdnVerifyThreads>>>(a1);
  } else {
    GdnKernel<4, false, GdnArgs, float><<<kGdnHeads, 256>>>(a0);
    GdnVerifyKernel<4, false, GdnArgs, 0, 2, float><<<kGdnHeads, kGdnVerifyThreads>>>(a1);
  }
  HIP_OK(hipDeviceSynchronize());

  int first_mod4 = -1;
  const int out_diffs = CountBitDiffsU16(CopyBack(d_out0, zeros.size()), CopyBack(d_out1, zeros.size()), &first_mod4);
  const int hist_diffs = CountBitDiffsU32(CopyBack(d_hist0, hist.size()), CopyBack(d_hist1, hist.size()));
  const int pend_diffs = CountBitDiffsU32(CopyBack(d_pend0, pend.size()), CopyBack(d_pend1, pend.size()));
  int st_diffs = 0;
  if (bf16_state) {
    auto s0 = CopyBack(reinterpret_cast<uint16_t*>(d_st0), state_bf16.size());
    auto s1 = CopyBack(reinterpret_cast<uint16_t*>(d_st1), state_bf16.size());
    for (size_t i = 0; i < s0.size(); ++i) st_diffs += (s0[i] != s1[i]);
  } else {
    st_diffs = CountBitDiffsU32(CopyBack(d_st0, state_f32.size()), CopyBack(d_st1, state_f32.size()));
  }

  HIP_OK(hipFree(d_qkv)); HIP_OK(hipFree(d_z)); HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_ab)); HIP_OK(hipFree(d_conv));
  HIP_OK(hipFree(d_A)); HIP_OK(hipFree(d_dt)); HIP_OK(hipFree(d_g)); if (d_suh) HIP_OK(hipFree(d_suh));
  HIP_OK(hipFree(d_hist0)); HIP_OK(hipFree(d_hist1)); HIP_OK(hipFree(d_pend0)); HIP_OK(hipFree(d_pend1));
  HIP_OK(hipFree(d_st0)); HIP_OK(hipFree(d_st1)); HIP_OK(hipFree(d_out0)); HIP_OK(hipFree(d_out1));

  const int total = out_diffs + hist_diffs + pend_diffs + st_diffs;
  if (total != 0) {
    std::printf("FAIL R=%d replay=%d commit=%d suh=%d bf16=%d seed=%u: out=%d(mod4=%d) hist=%d pend=%d state=%d\n",
                R, replay, commit, int(with_suh), int(bf16_state), seed, out_diffs, first_mod4, hist_diffs, pend_diffs, st_diffs);
  }
  return total;
}

int RunDeferredCase(bool bf16_state, int period, int steps, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);
  std::vector<float> conv((size_t)kGdnQkvWidth * 4), A_log(kGdnHeads), dt_bias(kGdnHeads), gamma(kGdnDim);
  std::vector<__half> ab((size_t)2 * kGdnHeads * kHidden), suh(kGdnValueWidth);
  std::vector<float> hist(16 * kGdnQkvWidth), pend((size_t)kGdnHeads * kMaxRows * kPend, 0.f);
  std::vector<float> state_f32((size_t)kGdnHeads * 128 * 128);
  std::vector<uint16_t> state_bf16((size_t)kGdnHeads * 128 * 128);
  for (auto& v : ab) v = __float2half(u(rng) * 0.1f);
  for (auto& v : conv) v = u(rng) * 0.5f;
  for (auto& v : A_log) v = u(rng) * 0.5f;
  for (auto& v : dt_bias) v = u(rng) * 0.5f;
  for (auto& v : gamma) v = us(rng);
  for (auto& v : hist) v = u(rng);
  for (auto& v : suh) v = __float2half((rng() & 1) ? 1.f : -1.f);
  for (size_t i = 0; i < state_f32.size(); ++i) {
    float v = u(rng) * 0.2f;
    state_f32[i] = v;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    state_bf16[i] = uint16_t(bits >> 16);
  }
  float *d_conv = AllocCopy(conv), *d_A = AllocCopy(A_log), *d_dt = AllocCopy(dt_bias), *d_g = AllocCopy(gamma);
  __half *d_ab = AllocCopy(ab), *d_suh = AllocCopy(suh);
  float *d_h0 = AllocCopy(hist), *d_h1 = AllocCopy(hist);
  float *d_p0 = AllocCopy(pend), *d_p1 = AllocCopy(pend);
  float *d_st0 = bf16_state ? reinterpret_cast<float*>(AllocCopy(state_bf16)) : AllocCopy(state_f32);
  float *d_st1 = bf16_state ? reinterpret_cast<float*>(AllocCopy(state_bf16)) : AllocCopy(state_f32);
  std::vector<float> qkv(kGdnQkvWidth), z(kGdnValueWidth), x(kHidden);
  std::vector<__half> zeros(kGdnValueWidth, __float2half(0.f));
  float *d_qkv = AllocCopy(qkv), *d_z = AllocCopy(z), *d_x = AllocCopy(x);
  __half *d_o0 = AllocCopy(zeros), *d_o1 = AllocCopy(zeros);

  int out_diffs = 0;
  int d = 0;
  for (int t = 0; t < steps; ++t) {
    for (auto& v : qkv) v = u(rng);
    for (auto& v : z) v = u(rng);
    for (auto& v : x) v = u(rng) * 0.25f;
    HIP_OK(hipMemcpy(d_qkv, qkv.data(), qkv.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_z, z.data(), z.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    GdnArgs a0{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_h0, d_st0, d_suh, d_o0, d_p0, 7 + t, 1, 0, 1};
    LaunchGdnVerify(a0, 1, 0, 0, bf16_state);
    const int rep = d;
    const int com = (d + 1 < period) ? 0 : 1;
    d = com ? 0 : (d + 1);
    GdnArgs a1{d_qkv, d_z, d_x, d_ab, d_conv, d_A, d_dt, d_g, d_h1, d_st1, d_suh, d_o1, d_p1, 7 + t, 1, rep, com};
    LaunchGdnVerify(a1, 1, 0, 0, bf16_state);
    HIP_OK(hipDeviceSynchronize());
    out_diffs += CountBitDiffsU16(CopyBack(d_o0, kGdnValueWidth), CopyBack(d_o1, kGdnValueWidth));
  }
  if (d > 0) LaunchGdnFlushDeferred(d_st1, d_p1, d, bf16_state);
  HIP_OK(hipDeviceSynchronize());
  int st_diffs = 0;
  if (bf16_state) {
    auto s0 = CopyBack(reinterpret_cast<uint16_t*>(d_st0), state_bf16.size());
    auto s1 = CopyBack(reinterpret_cast<uint16_t*>(d_st1), state_bf16.size());
    for (size_t i = 0; i < s0.size(); ++i) st_diffs += (s0[i] != s1[i]);
  } else {
    st_diffs = CountBitDiffsU32(CopyBack(d_st0, state_f32.size()), CopyBack(d_st1, state_f32.size()));
  }
  HIP_OK(hipFree(d_qkv)); HIP_OK(hipFree(d_z)); HIP_OK(hipFree(d_x)); HIP_OK(hipFree(d_ab)); HIP_OK(hipFree(d_conv));
  HIP_OK(hipFree(d_A)); HIP_OK(hipFree(d_dt)); HIP_OK(hipFree(d_g)); HIP_OK(hipFree(d_suh));
  HIP_OK(hipFree(d_h0)); HIP_OK(hipFree(d_h1)); HIP_OK(hipFree(d_p0)); HIP_OK(hipFree(d_p1));
  HIP_OK(hipFree(d_st0)); HIP_OK(hipFree(d_st1)); HIP_OK(hipFree(d_o0)); HIP_OK(hipFree(d_o1));
  if (out_diffs || st_diffs) {
    std::printf("FAIL deferred bf16=%d period=%d steps=%d: out=%d state=%d\n", int(bf16_state), period, steps, out_diffs, st_diffs);
  }
  return out_diffs + st_diffs;
}

}  // namespace

int main() {
  int fails = 0;
  for (bool bf16 : {false, true}) {
    for (bool with_suh : {true, false}) {
      for (int R : {1, 2, 4, 8}) {
        for (int replay : {0, 2}) {
          const int commit = R > 1 ? R - 1 : 1;
          for (uint32_t seed = 100; seed < 108; ++seed) {
            if (RunCase(R, replay, commit, with_suh, bf16, seed + uint32_t(R * 17 + replay * 3)) != 0) ++fails;
          }
        }
      }
    }
    if (RunDeferredCase(bf16, kGdnDeferPeriod, 7, 777 + uint32_t(bf16)) != 0) ++fails;
    if (RunDeferredCase(bf16, kGdnDeferPeriod, 8, 888 + uint32_t(bf16)) != 0) ++fails;
  }
  if (fails == 0) {
    std::printf("gdn_verify_qwen4_gpu_test: PASS (132 cases incl. deferred+flush, 0 bit diffs)\n");
    return 0;
  }
  std::printf("gdn_verify_qwen4_gpu_test: FAIL (%d failing cases)\n", fails);
  return 1;
}
