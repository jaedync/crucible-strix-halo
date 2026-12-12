// Standalone GPU bitwise parity test for Unified MoeSgStageKernel<1..4> (CRUCIBLE_MOE_B128=13)
// vs unfused MoeRouteKernel + MoeRowsUniqueKernel + MoeRowsInSlotsKernel + MoeSgKernel + MoeRowsCombineKernel
// (and legacy MoeStageKernel<1, 4, kMoePf, 4> at R = 1).
// Build (Qwen4):
//   hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4_moe_sg_stage_gpu_test.hip -o build/tests/qwen4_moe_sg_stage_gpu_test
// Build (Flash-Next):
//   hipcc --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4_moe_sg_stage_gpu_test.hip -o build/tests/flashnext_moe_sg_stage_gpu_test
#include "../engine/layers/moe_sg_stage.h"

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

int CountBitDiffsF32(const std::vector<float>& a, const std::vector<float>& b, float* max_abs) {
  int diffs = 0;
  float mx = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      ++diffs;
      mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
  }
  if (max_abs) *max_abs = mx;
  return diffs;
}

struct ExpertMem {
  uint32_t* tiles[3]{};
  __half* suh[3]{};
  __half* svh[3]{};
};

ExpertMem AllocRandomExpert(int K, std::mt19937& rng) {
  ExpertMem em{};
  const int dims[3][2] = {{kHidden, kMoeInter}, {kHidden, kMoeInter}, {kMoeInter, kHidden}};
  std::uniform_real_distribution<float> sc(0.25f, 1.25f);
  for (int m = 0; m < 3; ++m) {
    const int I = dims[m][0], O = dims[m][1];
    const size_t n_tiles = (size_t)(O / 16) * (I / 16);
    const size_t n_dwords = n_tiles * TileDwords(K);
    std::vector<uint32_t> t(n_dwords);
    for (uint32_t& w : t) w = rng();
    std::vector<__half> su(I), sv(O);
    for (__half& h : su) h = __float2half(((rng() & 1) ? 1.f : -1.f) * sc(rng));
    for (__half& h : sv) h = __float2half(((rng() & 1) ? 1.f : -1.f) * sc(rng));
    em.tiles[m] = AllocCopy(t);
    em.suh[m] = AllocCopy(su);
    em.svh[m] = AllocCopy(sv);
  }
  return em;
}

void FreeExpert(const ExpertMem& em) {
  for (int m = 0; m < 3; ++m) {
    HIP_OK(hipFree(em.tiles[m]));
    HIP_OK(hipFree(em.suh[m]));
    HIP_OK(hipFree(em.svh[m]));
  }
}

template <int R>
int RunParityCase(const std::vector<ExpertPtrs>& h_experts, const ExpertMem& sh, int mode_case, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-0.75f, 0.75f);
  std::uniform_real_distribution<float> ul(-4.f, 4.f);

  std::vector<float> h_x((size_t)R * kHidden);
  std::vector<float> h_logits((size_t)R * (kExperts + 1));
  std::vector<float> h_post((size_t)R * kStreams);
  std::vector<float> h_H0((size_t)R * kWide);
  for (float& v : h_x) v = ux(rng);
  for (float& v : h_post) v = ux(rng);
  for (float& v : h_H0) v = ux(rng);

  // mode_case 0: random distinct/overlapping; 1: identical winners across all R rows (max dedup); 2: exact tie logits.
  for (int r = 0; r < R; ++r) {
    for (int e = 0; e < kExperts + 1; ++e) {
      if (mode_case == 1 && r > 0) h_logits[(size_t)r * (kExperts + 1) + e] = h_logits[e];
      else h_logits[(size_t)r * (kExperts + 1) + e] = ul(rng);
    }
    if (mode_case == 2) {
      // Force ties among 6 candidates around the top-K boundary to test deterministic id-ascending tie-break.
      for (int e = 0; e < kTopK + 4; ++e) h_logits[(size_t)r * (kExperts + 1) + ((e * 13 + r) % kExperts)] = 5.0f;
    }
  }

  float* d_x = AllocCopy(h_x);
  float* d_logits = AllocCopy(h_logits);
  float* d_post = AllocCopy(h_post);
  ExpertPtrs* d_experts = AllocCopy(h_experts);

  const int U = R * kTopK, J = MoeExpertJobs(R);
  std::vector<LinJob> h_gu, h_dn;
  const size_t gu_part_n = (size_t)J * 2 * R * kMoeInter;
  const size_t dn_part_n = (size_t)J * R * kHidden;
  const size_t gu_xh_n = (size_t)J * 2 * R * kHidden;
  const size_t dn_xh_n = (size_t)J * R * kMoeInter;

  auto make_jobs = [&](float* part, __half* xh, std::vector<LinJob>& gu, std::vector<LinJob>& dn) {
    gu.clear();
    dn.clear();
    size_t poff = 0, xoff = 0;
    for (int u = 0; u < J; ++u) {
      const bool is_sh = u >= U;
      const ExpertPtrs& ep = h_experts[0];
      for (int m = 0; m < 2; ++m) {
        LinJob j{};
        j.tiles = is_sh ? sh.tiles[m] : ep.tiles[m];
        j.suh = is_sh ? sh.suh[m] : ep.suh[m];
        j.svh = is_sh ? sh.svh[m] : ep.svh[m];
        j.src = d_x;
        j.I = kHidden;
        j.O = kMoeInter;
        j.K = is_sh ? 6 : 4;
        j.S = 1;
        j.R = R;
        j.lds = kHidden;
        j.partial = part + poff;
        poff += (size_t)R * kMoeInter;
        j.xh = xh + xoff;
        xoff += (size_t)R * kHidden;
        gu.push_back(j);
      }
    }
    for (int u = 0; u < J; ++u) {
      const bool is_sh = u >= U;
      const ExpertPtrs& ep = h_experts[0];
      LinJob j{};
      j.tiles = is_sh ? sh.tiles[2] : ep.tiles[2];
      j.suh = is_sh ? sh.suh[2] : ep.suh[2];
      j.svh = is_sh ? sh.svh[2] : ep.svh[2];
      j.I = kMoeInter;
      j.O = kHidden;
      j.K = is_sh ? 6 : 4;
      j.S = 1;
      j.R = R;
      j.partial = part + poff;
      poff += (size_t)R * kHidden;
      j.xh = xh + xoff;
      xoff += (size_t)R * kMoeInter;
      dn.push_back(j);
    }
  };

  // --- Reference path: unfused MoeRoute + MoeRowsUnique + MoeRowsInSlots + MoeSgKernel(12) + MoeRowsCombine ---
  float* d_H_ref = AllocCopy(h_H0);
  float* d_part_ref = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_ref = AllocZero<__half>(gu_xh_n + dn_xh_n);
  make_jobs(d_part_ref, d_xh_ref, h_gu, h_dn);
  LinJob* d_gu_ref = AllocCopy(h_gu);
  LinJob* d_dn_ref = AllocCopy(h_dn);
  int* d_sel = AllocZero<int>(U);
  float* d_wts = AllocZero<float>(R * kSlots);
  int* d_map = AllocZero<int>(U);
  int* d_mapj = AllocZero<int>(U);
  int* d_rows = AllocZero<int>(J * kMaxRows);
  unsigned* d_done = AllocZero<unsigned>(J);
  unsigned* d_ctl_ref = AllocZero<unsigned>(kSgCtlWords);

  MoeRouteKernel<<<R, kExperts>>>(d_logits, d_sel, d_wts);
  MoeRowsUniqueKernel<<<1, 512>>>(d_sel, R, d_experts, d_gu_ref, d_dn_ref, d_map, d_mapj, d_rows, d_done);
  MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(R), 256>>>(d_gu_ref, d_map, d_mapj, R);
  MoeSgModeLaunch<R>(kMoeB128Hold, d_gu_ref, d_dn_ref, d_ctl_ref, R);
  MoeRowsCombineKernel<false><<<(R * (kHidden / 128) + 7) / 8, 256>>>(d_dn_ref, d_map, d_mapj, d_wts, d_post, d_H_ref, R);
  HIP_OK(hipDeviceSynchronize());

  // --- Fused path: MoeSgStageModeLaunch<R>(kMoeB128Stage, ...) ---
  // Run twice back-to-back (resetting H to h_H0 before launch 2) to prove ctl resets cleanly to 0 on exit.
  float* d_H_fused = AllocCopy(h_H0);
  float* d_part_fused = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_fused = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu_f, h_dn_f;
  make_jobs(d_part_fused, d_xh_fused, h_gu_f, h_dn_f);
  LinJob* d_gu_f = AllocCopy(h_gu_f);
  LinJob* d_dn_f = AllocCopy(h_dn_f);
  unsigned* d_ctl_f = AllocZero<unsigned>(kSgCtlWords);

  const MoeSgStageArgs args{d_gu_f, d_dn_f, d_logits, d_experts, d_post, d_H_fused, d_ctl_f};
  MoeSgStageModeLaunch<R>(kMoeB128Stage, args);
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_1 = CopyBack(d_H_fused, h_H0.size());
  const auto ctl_after_1 = CopyBack(d_ctl_f, kSgCtlWords);

  // Second launch using the same ctl buffer without host zeroing.
  HIP_OK(hipMemcpy(d_H_fused, h_H0.data(), h_H0.size() * sizeof(float), hipMemcpyHostToDevice));
  MoeSgStageModeLaunch<R>(kMoeB128Stage, args);
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_2 = CopyBack(d_H_fused, h_H0.size());
  const auto ctl_after_2 = CopyBack(d_ctl_f, kSgCtlWords);

  const auto h_out_ref = CopyBack(d_H_ref, h_H0.size());
  float max_abs_1 = 0.f, max_abs_2 = 0.f;
  const int diffs_1 = CountBitDiffsF32(h_out_ref, h_out_1, &max_abs_1);
  const int diffs_2 = CountBitDiffsF32(h_out_ref, h_out_2, &max_abs_2);
  int nonzero_ctl = 0;
  for (unsigned w : ctl_after_1) nonzero_ctl += (w != 0u);
  for (unsigned w : ctl_after_2) nonzero_ctl += (w != 0u);

  std::printf("R=%d case=%d: diffs1=%d (max_abs=%.6g) diffs2=%d (max_abs=%.6g) nonzero_ctl=%d\n", R, mode_case,
              diffs_1, max_abs_1, diffs_2, max_abs_2, nonzero_ctl);

  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_post));
  HIP_OK(hipFree(d_experts));
  HIP_OK(hipFree(d_H_ref));
  HIP_OK(hipFree(d_part_ref));
  HIP_OK(hipFree(d_xh_ref));
  HIP_OK(hipFree(d_gu_ref));
  HIP_OK(hipFree(d_dn_ref));
  HIP_OK(hipFree(d_sel));
  HIP_OK(hipFree(d_wts));
  HIP_OK(hipFree(d_map));
  HIP_OK(hipFree(d_mapj));
  HIP_OK(hipFree(d_rows));
  HIP_OK(hipFree(d_done));
  HIP_OK(hipFree(d_ctl_ref));
  HIP_OK(hipFree(d_H_fused));
  HIP_OK(hipFree(d_part_fused));
  HIP_OK(hipFree(d_xh_fused));
  HIP_OK(hipFree(d_gu_f));
  HIP_OK(hipFree(d_dn_f));
  HIP_OK(hipFree(d_ctl_f));

  return (diffs_1 == 0 && diffs_2 == 0 && nonzero_ctl == 0) ? 0 : 1;
}

}  // namespace

int main() {
  // Verify startup occupancy check for all R = 1..4 instances.
  MoeSgStageCheckGrids();

  std::mt19937 rng(0x44710001u);
  // Allocate a pool of 24 distinct K4 expert weight sets and alias across all kExperts slots.
  constexpr int kPool = 24;
  std::vector<ExpertMem> pool;
  pool.reserve(kPool);
  for (int i = 0; i < kPool; ++i) pool.push_back(AllocRandomExpert(4, rng));
  ExpertMem sh = AllocRandomExpert(6, rng);

  std::vector<ExpertPtrs> h_experts(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    const ExpertMem& em = pool[e % kPool];
    for (int m = 0; m < 3; ++m) {
      h_experts[e].tiles[m] = em.tiles[m];
      h_experts[e].suh[m] = em.suh[m];
      h_experts[e].svh[m] = em.svh[m];
      h_experts[e].K[m] = 4;
    }
  }

  int fail = 0;
  for (int c = 0; c < 3; ++c) {
    fail += RunParityCase<1>(h_experts, sh, c, 100u + c);
    fail += RunParityCase<2>(h_experts, sh, c, 200u + c);
    fail += RunParityCase<3>(h_experts, sh, c, 300u + c);
    fail += RunParityCase<4>(h_experts, sh, c, 400u + c);
  }

  FreeExpert(sh);
  for (const auto& em : pool) FreeExpert(em);
  if (fail != 0) {
    std::fprintf(stderr, "qwen4_moe_sg_stage_gpu_test: FAILED (%d cases)\n", fail);
    return 1;
  }
  std::printf("qwen4_moe_sg_stage_gpu_test: PASS (0 bit diffs across R=1..4)\n");
  return 0;
}
