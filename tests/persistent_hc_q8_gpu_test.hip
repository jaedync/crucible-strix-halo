// GPU bitwise parity check for generalized PersistentHcQ8Kernel<1..8> (32/36/40 WGs,
// PublishWeights, M=256/260 with poisoned dead rows 260..271) vs unfused HcQ8DotsKernel + HcQ8MixKernel.
// Build: hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//        tests/persistent_hc_q8_gpu_test.hip -o build/tests/persistent_hc_q8_gpu_test
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/hc_wmma.h"
#include "../engine/layers/qwen4_kernels.h"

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

int CountBitDiffsF32(const std::vector<float>& a, const std::vector<float>& b, float& max_abs) {
  int diffs = 0;
  max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      ++diffs;
      const float d = std::fabs(a[i] - b[i]);
      if (d > max_abs || !std::isfinite(d)) max_abs = d;
    }
  }
  return diffs;
}

}  // namespace

int main() {
  std::mt19937 rng(424242u);
  std::uniform_real_distribution<float> u(-1.5f, 1.5f);
  std::uniform_real_distribution<float> uw(0.75f, 1.25f);
  std::uniform_real_distribution<float> us(0.0005f, 0.0025f);

  // Allocate reusable HC scratch + persistent barrier.
  HcWScratch sc{};
  HIP_OK(hipMalloc(&sc.part, HcWPartFloats<kHcWKs>() * sizeof(float)));
  HIP_OK(hipMalloc(&sc.pss, (size_t)kHcWKs * kStreams * kHcWRows * sizeof(float)));
  uint32_t* d_bar = nullptr;
  HIP_OK(hipMalloc(&d_bar, 3 * sizeof(uint32_t)));
  HIP_OK(hipMemset(d_bar, 0, 3 * sizeof(uint32_t)));
  uint32_t gen = 0;

  std::vector<float> H_host((size_t)kHcWRows * kWide);
  std::vector<float> w1_host(kWide);
  for (float& v : H_host) v = u(rng);
  for (float& v : w1_host) v = uw(rng);
  float* d_H = AllocCopy(H_host);
  float* d_w1 = AllocCopy(w1_host);

  std::vector<float> zeros_x((size_t)kHcWRows * kHidden, 0.0f);
  std::vector<float> zeros_p((size_t)kHcWRows * kStreams, 0.0f);
  float* d_x0 = AllocCopy(zeros_x);
  float* d_x1 = AllocCopy(zeros_x);
  float* d_p0 = AllocCopy(zeros_p);
  float* d_p1 = AllocCopy(zeros_p);

  int fails = 0;
  int cases = 0;

  for (int M : {kRank, kRank + kStreams}) {
    const bool has_post = (M > kRank);
    const size_t fn_bytes = Hc8Bytes(M, kWide, kHc8FnGroup);
    const size_t up_bytes = Hc8Bytes(kWide, kRank, kHc8UpGroup);
    std::vector<uint8_t> fnq(fn_bytes, 0), upq(up_bytes, 0);
    for (size_t i = 0; i < Hc8ScaleOffset(M, kWide); ++i) fnq[i] = uint8_t(rng() & 0xffu);
    for (size_t i = 0; i < Hc8ScaleOffset(kWide, kRank); ++i) upq[i] = uint8_t(rng() & 0xffu);
    auto* fn_sc = reinterpret_cast<_Float16*>(fnq.data() + Hc8ScaleOffset(M, kWide));
    for (size_t i = 0; i < Hc8Tiles(M) * 16 * (kWide / kHc8FnGroup); ++i) fn_sc[i] = static_cast<_Float16>(us(rng));
    // Poison zero-padded dead rows m >= M (260..271 in tile 16) with NaN scales to verify they are never read.
    if (M < int(Hc8Tiles(M) * 16)) {
      const uint16_t qnan16 = 0x7e00u;
      for (int m = M; m < int(Hc8Tiles(M) * 16); ++m)
        for (int g = 0; g < kWide / kHc8FnGroup; ++g)
          std::memcpy(&fn_sc[size_t(m) * (kWide / kHc8FnGroup) + g], &qnan16, 2);
    }
    auto* up_sc = reinterpret_cast<_Float16*>(upq.data() + Hc8ScaleOffset(kWide, kRank));
    for (size_t i = 0; i < size_t(kWide) * (kRank / kHc8UpGroup); ++i) up_sc[i] = static_cast<_Float16>(us(rng));

    uint8_t* d_fnq = AllocCopy(fnq);
    uint8_t* d_upq = AllocCopy(upq);
    HcW8 q8{d_fnq, d_upq};

    for (int R : {1, 2, 3, 4, 5, 8, 12, 16}) {
      HIP_OK(hipMemset(d_x0, 0, (size_t)R * kHidden * sizeof(float)));
      HIP_OK(hipMemset(d_p0, 0, (size_t)R * kStreams * sizeof(float)));
      qwen4::LaunchHcQ8Rows(q8, M, d_w1, d_H, R, d_x0, has_post ? d_p0 : nullptr, sc);
      HIP_OK(hipDeviceSynchronize());
      const auto x_ref = CopyBack(d_x0, (size_t)R * kHidden);
      const auto p_ref = CopyBack(d_p0, (size_t)R * kStreams);

      for (int grid_wgs : {16, 32, 36, 40}) {
        ++cases;
        HIP_OK(hipMemset(d_x1, 0, (size_t)R * kHidden * sizeof(float)));
        HIP_OK(hipMemset(d_p1, 0, (size_t)R * kStreams * sizeof(float)));
        const persistent_decode::PersistentGridBarrier bar{d_bar, d_bar + 1, d_bar + 2, static_cast<uint32_t>(grid_wgs)};
        qwen4::LaunchPersistentHcQ8Rows(q8, M, d_w1, d_H, R, d_x1, has_post ? d_p1 : nullptr, sc, bar, gen);
        HIP_OK(hipDeviceSynchronize());

        const auto x_got = CopyBack(d_x1, (size_t)R * kHidden);
        const auto p_got = CopyBack(d_p1, (size_t)R * kStreams);
        float max_x = 0.0f, max_p = 0.0f;
        const int dx = CountBitDiffsF32(x_ref, x_got, max_x);
        const int dp = has_post ? CountBitDiffsF32(p_ref, p_got, max_p) : 0;
        bool finite = true;
        for (float v : x_got) if (!std::isfinite(v)) { finite = false; break; }
        if (has_post) for (float v : p_got) if (!std::isfinite(v)) { finite = false; break; }
        if (dx != 0 || dp != 0 || !finite) {
          std::printf("FAIL M=%d R=%d wgs=%d gen=%u: dx=%d (max=%.6g) dp=%d (max=%.6g) finite=%d\n",
                      M, R, grid_wgs, gen, dx, max_x, dp, max_p, int(finite));
          ++fails;
        }
      }
    }

    HIP_OK(hipFree(d_fnq));
    HIP_OK(hipFree(d_upq));
  }

  auto bar_h = CopyBack(d_bar, 3);
  if (bar_h[0] != 0u || bar_h[1] != gen || bar_h[2] != 0u) {
    std::printf("FAIL barrier state count=%u gen=%u(exp %u) err=%u\n", bar_h[0], bar_h[1], gen, bar_h[2]);
    ++fails;
  }

  HIP_OK(hipFree(d_x0)); HIP_OK(hipFree(d_x1)); HIP_OK(hipFree(d_p0)); HIP_OK(hipFree(d_p1));
  HIP_OK(hipFree(d_H)); HIP_OK(hipFree(d_w1)); HIP_OK(hipFree(d_bar));
  HIP_OK(hipFree(sc.part)); HIP_OK(hipFree(sc.pss));

  if (fails == 0) {
    std::printf("persistent_hc_q8_gpu_test: PASS (%d cases, %u barrier gens, 0 bit diffs, max_abs=0.000000)\n",
                cases, gen);
    return 0;
  }
  std::printf("persistent_hc_q8_gpu_test: FAIL (%d/%d failing cases)\n", fails, cases);
  return 1;
}
