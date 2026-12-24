// Standalone GPU bitwise parity test for Unified MoeSgStageKernel<1..8> (CRUCIBLE_MOE_B128=13)
// and unfused MoeSgKernel<2..8> across all supported (KR, KS) width pairs:
//   (4, 6), (4, 8), (5, 8), (6, 8), (3, 7), (35, 7), (4, 7)
// Compares both MoeSgStageKernel and MoeSgKernel directly against independent ground-truth
// MoeRouteKernel + MoeRowsUniqueKernel + MoeRowsInSlotsKernel + MoeFusedKernel/MoeFusedKernelWide +
// MoeRowsCombineKernel (0-ULP bitwise equal, ctl zeroed on exit).
//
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

std::vector<GemvItem> MakeItems(const std::vector<LinJob>& jobs) {
  std::vector<GemvItem> items;
  constexpr int ib = kMoeItemBlocks<kMoeCols>;
  for (size_t ji = 0; ji < jobs.size(); ++ji)
    for (int b0 = 0; b0 < jobs[ji].O / 16; b0 += ib)
      items.push_back({(int)ji, 0, b0, std::min(ib, jobs[ji].O / 16 - b0)});
  return items;
}

template <int R, int KR, int KS>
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
      for (int e = 0; e < kTopK + 4; ++e) h_logits[(size_t)r * (kExperts + 1) + ((e * 13 + r) % kExperts)] = 5.0f;
    }
  }

  float* d_x = AllocCopy(h_x);
  float* d_logits = AllocCopy(h_logits);
  float* d_post = AllocCopy(h_post);
  ExpertPtrs* d_experts = AllocCopy(h_experts);

  const int U = R * kTopK, J = MoeExpertJobs(R);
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
        j.K = is_sh ? KS : KR;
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
      j.K = is_sh ? KS : KR;
      j.S = 1;
      j.R = R;
      j.partial = part + poff;
      poff += (size_t)R * kHidden;
      j.xh = xh + xoff;
      xoff += (size_t)R * kMoeInter;
      dn.push_back(j);
    }
  };

  // --- Independent reference path: MoeRoute + MoeRowsUnique + MoeRowsInSlots + MoeFusedKernel/Wide + MoeRowsCombine ---
  float* d_H_ref = AllocCopy(h_H0);
  float* d_part_ref = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_ref = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu, h_dn;
  make_jobs(d_part_ref, d_xh_ref, h_gu, h_dn);
  const auto h_gu_items = MakeItems(h_gu);
  const auto h_dn_items = MakeItems(h_dn);
  LinJob* d_gu_ref = AllocCopy(h_gu);
  LinJob* d_dn_ref = AllocCopy(h_dn);
  GemvItem* d_gu_items = AllocCopy(h_gu_items);
  GemvItem* d_dn_items = AllocCopy(h_dn_items);
  int* d_sel = AllocZero<int>(U);
  float* d_wts = AllocZero<float>(R * kSlots);
  int* d_map = AllocZero<int>(U);
  int* d_mapj = AllocZero<int>(U);
  int* d_rows = AllocZero<int>(J * kMaxRows);
  unsigned* d_done = AllocZero<unsigned>(J);

  const size_t gu_lds = (size_t)R * (kHidden / 16) * 32;
  const size_t dn_lds = (size_t)R * (kMoeInter / 16) * 32;
  const size_t fused_lds = MoeFusedLds(R, 0, gu_lds, dn_lds);

  MoeRouteKernel<<<R, kExperts>>>(d_logits, d_sel, d_wts);
  MoeRowsUniqueKernel<<<1, 512>>>(d_sel, R, d_experts, d_gu_ref, d_dn_ref, d_map, d_mapj, d_rows, d_done);
  MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(R), 256>>>(d_gu_ref, d_map, d_mapj, R);
  if constexpr (KR == 4 && KS == 6) {
    hipLaunchKernelGGL((MoeFusedKernel<R, 4, kMoePf, 4>), dim3((int)(h_gu_items.size() + h_dn_items.size())), dim3(256),
                       fused_lds, 0, d_gu_ref, d_gu_items, (int)h_gu_items.size(), d_dn_ref, d_dn_items,
                       (int)h_dn_items.size(), d_done);
  } else {
    hipLaunchKernelGGL((MoeFusedKernelWide<R, KR, KS, kMoePf, 4>), dim3((int)(h_gu_items.size() + h_dn_items.size())),
                       dim3(256), fused_lds, 0, d_gu_ref, d_gu_items, (int)h_gu_items.size(), d_dn_ref, d_dn_items,
                       (int)h_dn_items.size(), d_done);
  }
  MoeRowsCombineKernel<false><<<(R * (kHidden / 128) + 7) / 8, 256>>>(d_dn_ref, d_map, d_mapj, d_wts, d_post, d_H_ref, R);
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_ref = CopyBack(d_H_ref, h_H0.size());

  // --- Unfused stream-grid path (MoeSgKernel, R >= 2) ---
  int diffs_sg = 0, nonzero_ctl_sg = 0;
  float max_abs_sg = 0.f;
  if constexpr (R >= 2) {
    float* d_H_sg = AllocCopy(h_H0);
    float* d_part_sg = AllocZero<float>(gu_part_n + dn_part_n);
    __half* d_xh_sg = AllocZero<__half>(gu_xh_n + dn_xh_n);
    std::vector<LinJob> h_gu_s, h_dn_s;
    make_jobs(d_part_sg, d_xh_sg, h_gu_s, h_dn_s);
    LinJob* d_gu_s = AllocCopy(h_gu_s);
    LinJob* d_dn_s = AllocCopy(h_dn_s);
    unsigned* d_ctl_s = AllocZero<unsigned>(kSgCtlWords);

    MoeRowsUniqueKernel<<<1, 512>>>(d_sel, R, d_experts, d_gu_s, d_dn_s, d_map, d_mapj, d_rows, d_done);
    MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(R), 256>>>(d_gu_s, d_map, d_mapj, R);
    MoeSgModeLaunch<R, 0, KR, KS>(kMoeB128Hold, d_gu_s, d_dn_s, d_ctl_s, R);
    MoeRowsCombineKernel<false><<<(R * (kHidden / 128) + 7) / 8, 256>>>(d_dn_s, d_map, d_mapj, d_wts, d_post, d_H_sg, R);
    HIP_OK(hipDeviceSynchronize());
    const auto h_out_sg = CopyBack(d_H_sg, h_H0.size());
    const auto ctl_s = CopyBack(d_ctl_s, kSgCtlWords);
    diffs_sg = CountBitDiffsF32(h_out_ref, h_out_sg, &max_abs_sg);
    for (unsigned w : ctl_s) nonzero_ctl_sg += (w != 0u);

    HIP_OK(hipFree(d_H_sg));
    HIP_OK(hipFree(d_part_sg));
    HIP_OK(hipFree(d_xh_sg));
    HIP_OK(hipFree(d_gu_s));
    HIP_OK(hipFree(d_dn_s));
    HIP_OK(hipFree(d_ctl_s));
  }

  // --- Fused stage path: MoeSgStageModeLaunch<R, 0, KR, KS>(kMoeB128Stage, ...) for R <= kMoeSgStageMaxR ---
  // Run twice back-to-back (resetting H to h_H0 before launch 2) to prove ctl resets cleanly to 0 on exit.
  int diffs_1 = 0, diffs_2 = 0;
  float max_abs_1 = 0.f, max_abs_2 = 0.f;
  int nonzero_ctl = nonzero_ctl_sg;
  if constexpr (R <= kMoeSgStageMaxR) {
    float* d_H_fused = AllocCopy(h_H0);
    float* d_part_fused = AllocZero<float>(gu_part_n + dn_part_n);
    __half* d_xh_fused = AllocZero<__half>(gu_xh_n + dn_xh_n);
    std::vector<LinJob> h_gu_f, h_dn_f;
    make_jobs(d_part_fused, d_xh_fused, h_gu_f, h_dn_f);
    LinJob* d_gu_f = AllocCopy(h_gu_f);
    LinJob* d_dn_f = AllocCopy(h_dn_f);
    unsigned* d_ctl_f = AllocZero<unsigned>(kSgCtlWords);

    const MoeSgStageArgs args{d_gu_f, d_dn_f, d_logits, d_experts, d_post, d_H_fused, d_ctl_f};
    MoeSgStageModeLaunch<R, 0, KR, KS>(kMoeB128Stage, args);
    HIP_OK(hipDeviceSynchronize());
    const auto h_out_1 = CopyBack(d_H_fused, h_H0.size());
    const auto ctl_after_1 = CopyBack(d_ctl_f, kSgCtlWords);

    HIP_OK(hipMemcpy(d_H_fused, h_H0.data(), h_H0.size() * sizeof(float), hipMemcpyHostToDevice));
    MoeSgStageModeLaunch<R, 0, KR, KS>(kMoeB128Stage, args);
    HIP_OK(hipDeviceSynchronize());
    const auto h_out_2 = CopyBack(d_H_fused, h_H0.size());
    const auto ctl_after_2 = CopyBack(d_ctl_f, kSgCtlWords);

    diffs_1 = CountBitDiffsF32(h_out_ref, h_out_1, &max_abs_1);
    diffs_2 = CountBitDiffsF32(h_out_ref, h_out_2, &max_abs_2);
    for (unsigned w : ctl_after_1) nonzero_ctl += (w != 0u);
    for (unsigned w : ctl_after_2) nonzero_ctl += (w != 0u);

    HIP_OK(hipFree(d_H_fused));
    HIP_OK(hipFree(d_part_fused));
    HIP_OK(hipFree(d_xh_fused));
    HIP_OK(hipFree(d_gu_f));
    HIP_OK(hipFree(d_dn_f));
    HIP_OK(hipFree(d_ctl_f));
  }

  std::printf("K(%d,%d) R=%d case=%d: sg_diffs=%d (%.6g) stage_d1=%d (%.6g) stage_d2=%d (%.6g) ctl=%d\n", KR, KS, R,
              mode_case, diffs_sg, max_abs_sg, diffs_1, max_abs_1, diffs_2, max_abs_2, nonzero_ctl);

  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_post));
  HIP_OK(hipFree(d_experts));
  HIP_OK(hipFree(d_H_ref));
  HIP_OK(hipFree(d_part_ref));
  HIP_OK(hipFree(d_xh_ref));
  HIP_OK(hipFree(d_gu_ref));
  HIP_OK(hipFree(d_dn_ref));
  HIP_OK(hipFree(d_gu_items));
  HIP_OK(hipFree(d_dn_items));
  HIP_OK(hipFree(d_sel));
  HIP_OK(hipFree(d_wts));
  HIP_OK(hipFree(d_map));
  HIP_OK(hipFree(d_mapj));
  HIP_OK(hipFree(d_rows));
  HIP_OK(hipFree(d_done));

  return (diffs_sg == 0 && diffs_1 == 0 && diffs_2 == 0 && nonzero_ctl == 0) ? 0 : 1;
}

__global__ void __launch_bounds__(256) TestSharedYKernel(const LinJob* __restrict__ dn, float* __restrict__ ys,
                                                         int R, int top_k) {
  constexpr int kCombBlocks = kHidden / 128;
  const int wv = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wv >= R * kCombBlocks) return;
  const int r = wv / kCombBlocks, blk = wv % kCombBlocks, lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const LinJob& d = dn[MoeSharedJob(R, r, top_k)];
  __half scale[4];
  LinScaleLane(d.svh, c0, scale);
  const float4 p = *reinterpret_cast<const float4*>(d.partial + (size_t)MoeSharedRow(r) * d.O + c0);
  const float raw[4] = {p.x, p.y, p.z, p.w};
  float v[4];
  LinOutLane<true>(raw, scale, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) ys[(size_t)r * kHidden + c0 + i] = v[i];
}

template <int KR, int KS>
int RunDynParityCase(const std::vector<ExpertPtrs>& h_experts, const ExpertMem& sh, int top_k, int alpha_norm,
                     bool ablate, int mode_case, uint32_t seed) {
  constexpr int R = 1;
  const int slots = top_k + 1;
  const int U = R * top_k;
  const int J = MoeExpertJobs(R, top_k);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-0.75f, 0.75f);
  std::uniform_real_distribution<float> ul(-4.f, 4.f);

  std::vector<float> h_x(kHidden), h_logits(kExperts + 1), h_post(kStreams);
  std::vector<float> h_H0(ablate ? kHidden : kWide);
  for (float& v : h_x) v = ux(rng);
  for (float& v : h_post) v = ux(rng);
  for (float& v : h_H0) v = ux(rng);
  for (int e = 0; e < kExperts + 1; ++e) h_logits[e] = ul(rng);
  if (mode_case == 1) {
    for (int e = 0; e < std::min(kExperts, top_k + 4); ++e) h_logits[(e * 13) % kExperts] = 5.0f;
  }

  float* d_x = AllocCopy(h_x);
  float* d_logits = AllocCopy(h_logits);
  float* d_post = AllocCopy(h_post);
  ExpertPtrs* d_experts = AllocCopy(h_experts);

  const size_t gu_part_n = (size_t)J * 2 * kMoeInter;
  const size_t dn_part_n = (size_t)J * kHidden;
  const size_t gu_xh_n = (size_t)J * 2 * kHidden;
  const size_t dn_xh_n = (size_t)J * kMoeInter;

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
        j.K = is_sh ? KS : KR;
        j.S = 1;
        j.R = 1;
        j.lds = kHidden;
        j.partial = part + poff;
        poff += kMoeInter;
        j.xh = xh + xoff;
        xoff += kHidden;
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
      j.K = is_sh ? KS : KR;
      j.S = 1;
      j.R = 1;
      j.partial = part + poff;
      poff += kHidden;
      j.xh = xh + xoff;
      xoff += kMoeInter;
      dn.push_back(j);
    }
  };

  // Unfused dynamic reference: MoeRouteDyn + MoeRowsUniqueDyn + MoeRowsInSlotsDyn + MoeFused + MoeRowsCombineDyn.
  float* d_H_ref = AllocCopy(h_H0);
  float* d_ys_ref = AllocZero<float>(kHidden);
  float* d_part_ref = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_ref = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu, h_dn;
  make_jobs(d_part_ref, d_xh_ref, h_gu, h_dn);
  const auto h_gu_items = MakeItems(h_gu);
  const auto h_dn_items = MakeItems(h_dn);
  LinJob* d_gu_ref = AllocCopy(h_gu);
  LinJob* d_dn_ref = AllocCopy(h_dn);
  GemvItem* d_gu_items = AllocCopy(h_gu_items);
  GemvItem* d_dn_items = AllocCopy(h_dn_items);
  int* d_sel = AllocZero<int>(U);
  float* d_wts_ref = AllocZero<float>(slots);
  int* d_map = AllocZero<int>(U);
  int* d_mapj = AllocZero<int>(U);
  int* d_rows = AllocZero<int>(J * kMaxRows);
  unsigned* d_done = AllocZero<unsigned>(J);

  const size_t gu_lds = (kHidden / 16) * 32;
  const size_t dn_lds = (kMoeInter / 16) * 32;
  const size_t fused_lds = MoeFusedLds(1, 0, gu_lds, dn_lds);

  MoeRouteDynKernel<<<1, kExperts>>>(d_logits, d_sel, d_wts_ref, top_k, alpha_norm);
  MoeRowsUniqueDynKernel<<<1, 512>>>(d_sel, 1, top_k, d_experts, d_gu_ref, d_dn_ref, d_map, d_mapj, d_rows, d_done);
  MoeRowsInSlotsDynKernel<<<MoeInSlotsBlocks(1, top_k), 256>>>(d_gu_ref, d_map, d_mapj, 1, top_k);
  if constexpr (KR == 4 && KS == 6) {
    hipLaunchKernelGGL((MoeFusedKernel<1, 4, kMoePf, 4>), dim3((int)(h_gu_items.size() + h_dn_items.size())), dim3(256),
                       fused_lds, 0, d_gu_ref, d_gu_items, (int)h_gu_items.size(), d_dn_ref, d_dn_items,
                       (int)h_dn_items.size(), d_done);
  } else {
    hipLaunchKernelGGL((MoeFusedKernelWide<1, KR, KS, kMoePf, 4>), dim3((int)(h_gu_items.size() + h_dn_items.size())),
                       dim3(256), fused_lds, 0, d_gu_ref, d_gu_items, (int)h_gu_items.size(), d_dn_ref, d_dn_items,
                       (int)h_dn_items.size(), d_done);
  }
  if (ablate) {
    MoeRowsCombineDynKernel<true><<<(kHidden / 128 + 7) / 8, 256>>>(d_dn_ref, d_map, d_mapj, d_wts_ref, nullptr, d_H_ref,
                                                                    1, top_k);
    TestSharedYKernel<<<(kHidden / 128 + 7) / 8, 256>>>(d_dn_ref, d_ys_ref, 1, top_k);
  } else {
    MoeRowsCombineDynKernel<false><<<(kHidden / 128 + 7) / 8, 256>>>(d_dn_ref, d_map, d_mapj, d_wts_ref, d_post, d_H_ref,
                                                                     1, top_k);
  }
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_ref = CopyBack(d_H_ref, h_H0.size());
  const auto h_ys_ref = CopyBack(d_ys_ref, kHidden);
  const auto h_wts_ref = CopyBack(d_wts_ref, slots);

  // Fused DynK = true path (2 back-to-back launches to verify ctl resets cleanly to 0).
  const int ctl_words = MoeSgCtlWords(kMaxRuntimeMoeTopK);
  float* d_H_fused = AllocCopy(h_H0);
  float* d_ys_fused = AllocZero<float>(kHidden);
  float* d_wts_fused = AllocZero<float>(slots);
  float* d_part_fused = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_fused = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu_f, h_dn_f;
  make_jobs(d_part_fused, d_xh_fused, h_gu_f, h_dn_f);
  LinJob* d_gu_f = AllocCopy(h_gu_f);
  LinJob* d_dn_f = AllocCopy(h_dn_f);
  unsigned* d_ctl_f = AllocZero<unsigned>(ctl_words);

  const MoeSgStageArgs args{d_gu_f, d_dn_f, d_logits, d_experts, ablate ? nullptr : d_post, d_H_fused, d_ctl_f,
                            ablate ? d_ys_fused : nullptr, ablate ? d_wts_fused : nullptr, top_k, alpha_norm};
  MoeSgStageModeLaunch<1, 0, KR, KS, true>(kMoeB128Stage, args);
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_1 = CopyBack(d_H_fused, h_H0.size());
  const auto h_ys_1 = CopyBack(d_ys_fused, kHidden);
  const auto h_wts_1 = CopyBack(d_wts_fused, slots);
  const auto ctl_1 = CopyBack(d_ctl_f, ctl_words);

  HIP_OK(hipMemcpy(d_H_fused, h_H0.data(), h_H0.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(d_ys_fused, 0, sizeof(float) * kHidden));
  HIP_OK(hipMemset(d_wts_fused, 0, sizeof(float) * slots));
  MoeSgStageModeLaunch<1, 0, KR, KS, true>(kMoeB128Stage, args);
  HIP_OK(hipDeviceSynchronize());
  const auto h_out_2 = CopyBack(d_H_fused, h_H0.size());
  const auto ctl_2 = CopyBack(d_ctl_f, ctl_words);

  float ma1 = 0.f, ma2 = 0.f, mays = 0.f;
  const int d1 = CountBitDiffsF32(h_out_ref, h_out_1, &ma1);
  const int d2 = CountBitDiffsF32(h_out_ref, h_out_2, &ma2);
  const int dys = ablate ? CountBitDiffsF32(h_ys_ref, h_ys_1, &mays) : 0;
  int dw = 0;
  if (ablate) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &h_wts_ref[top_k], 4);
    std::memcpy(&ub, &h_wts_1[top_k], 4);
    dw = (ua != ub) ? 1 : 0;
  }
  int nonzero_ctl = 0;
  for (unsigned w : ctl_1) nonzero_ctl += (w != 0u);
  for (unsigned w : ctl_2) nonzero_ctl += (w != 0u);

  if (d1 || d2 || dys || dw || nonzero_ctl) {
    std::printf("FAIL DynK K(%d,%d) top_k=%d alpha=%d abl=%d case=%d: d1=%d (%.6g) d2=%d (%.6g) ys=%d (%.6g) wt=%d ctl=%d\n",
                KR, KS, top_k, alpha_norm, ablate ? 1 : 0, mode_case, d1, ma1, d2, ma2, dys, mays, dw, nonzero_ctl);
  }

  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_post));
  HIP_OK(hipFree(d_experts));
  HIP_OK(hipFree(d_H_ref));
  HIP_OK(hipFree(d_ys_ref));
  HIP_OK(hipFree(d_part_ref));
  HIP_OK(hipFree(d_xh_ref));
  HIP_OK(hipFree(d_gu_ref));
  HIP_OK(hipFree(d_dn_ref));
  HIP_OK(hipFree(d_gu_items));
  HIP_OK(hipFree(d_dn_items));
  HIP_OK(hipFree(d_sel));
  HIP_OK(hipFree(d_wts_ref));
  HIP_OK(hipFree(d_map));
  HIP_OK(hipFree(d_mapj));
  HIP_OK(hipFree(d_rows));
  HIP_OK(hipFree(d_done));
  HIP_OK(hipFree(d_H_fused));
  HIP_OK(hipFree(d_ys_fused));
  HIP_OK(hipFree(d_wts_fused));
  HIP_OK(hipFree(d_part_fused));
  HIP_OK(hipFree(d_xh_fused));
  HIP_OK(hipFree(d_gu_f));
  HIP_OK(hipFree(d_dn_f));
  HIP_OK(hipFree(d_ctl_f));
  return (d1 == 0 && d2 == 0 && dys == 0 && dw == 0 && nonzero_ctl == 0) ? 0 : 1;
}

template <int KR>
int RunMoeStageAblationCase(const std::vector<ExpertPtrs>& h_experts, const ExpertMem& sh, uint32_t seed) {
  constexpr int R = 1;
  constexpr int KS = KR + 2;
  const int U = R * kTopK;
  const int J = MoeExpertJobs(R);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-0.75f, 0.75f);
  std::uniform_real_distribution<float> ul(-4.f, 4.f);
  std::vector<float> h_x(kHidden), h_logits(kExperts + 1), h_y0(kHidden, 0.f);
  for (float& v : h_x) v = ux(rng);
  for (float& v : h_logits) v = ul(rng);

  float* d_x = AllocCopy(h_x);
  float* d_logits = AllocCopy(h_logits);
  ExpertPtrs* d_experts = AllocCopy(h_experts);
  const size_t gu_part_n = (size_t)J * 2 * kMoeInter;
  const size_t dn_part_n = (size_t)J * kHidden;
  const size_t gu_xh_n = (size_t)J * 2 * kHidden;
  const size_t dn_xh_n = (size_t)J * kMoeInter;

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
        j.K = is_sh ? KS : KR;
        j.S = 1;
        j.R = 1;
        j.lds = kHidden;
        j.partial = part + poff;
        poff += kMoeInter;
        j.xh = xh + xoff;
        xoff += kHidden;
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
      j.K = is_sh ? KS : KR;
      j.S = 1;
      j.R = 1;
      j.partial = part + poff;
      poff += kHidden;
      j.xh = xh + xoff;
      xoff += kMoeInter;
      dn.push_back(j);
    }
  };

  // Unfused reference (store_y + shared_y).
  float* d_y_ref = AllocCopy(h_y0);
  float* d_ys_ref = AllocZero<float>(kHidden);
  float* d_part_ref = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_ref = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu, h_dn;
  make_jobs(d_part_ref, d_xh_ref, h_gu, h_dn);
  const auto h_gu_items = MakeItems(h_gu);
  const auto h_dn_items = MakeItems(h_dn);
  LinJob* d_gu_ref = AllocCopy(h_gu);
  LinJob* d_dn_ref = AllocCopy(h_dn);
  GemvItem* d_gu_items = AllocCopy(h_gu_items);
  GemvItem* d_dn_items = AllocCopy(h_dn_items);
  int* d_sel = AllocZero<int>(U);
  float* d_wts_ref = AllocZero<float>(kSlots);
  int* d_map = AllocZero<int>(U);
  int* d_mapj = AllocZero<int>(U);
  int* d_rows = AllocZero<int>(J * kMaxRows);
  unsigned* d_done = AllocZero<unsigned>(J);
  const size_t gu_lds = (kHidden / 16) * 32;
  const size_t dn_lds = (kMoeInter / 16) * 32;
  const size_t fused_lds = MoeFusedLds(1, 0, gu_lds, dn_lds);

  MoeRouteKernel<<<1, kExperts>>>(d_logits, d_sel, d_wts_ref);
  MoeRowsUniqueKernel<<<1, 512>>>(d_sel, 1, d_experts, d_gu_ref, d_dn_ref, d_map, d_mapj, d_rows, d_done);
  MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(1), 256>>>(d_gu_ref, d_map, d_mapj, 1);
  hipLaunchKernelGGL((MoeFusedKernel<1, KR, kMoePf, 4>), dim3((int)(h_gu_items.size() + h_dn_items.size())), dim3(256),
                     fused_lds, 0, d_gu_ref, d_gu_items, (int)h_gu_items.size(), d_dn_ref, d_dn_items,
                     (int)h_dn_items.size(), d_done);
  MoeRowsCombineKernel<true><<<(kHidden / 128 + 7) / 8, 256>>>(d_dn_ref, d_map, d_mapj, d_wts_ref, nullptr, d_y_ref, 1);
  TestSharedYKernel<<<(kHidden / 128 + 7) / 8, 256>>>(d_dn_ref, d_ys_ref, 1, kTopK);
  HIP_OK(hipDeviceSynchronize());
  const auto h_y_ref = CopyBack(d_y_ref, kHidden);
  const auto h_ys_ref = CopyBack(d_ys_ref, kHidden);
  const auto h_wts_ref = CopyBack(d_wts_ref, kSlots);

  // Fused MoeStageKernel with ablation capture (store_y + abl_ys + abl_wts).
  std::vector<GemvItem> h_gu8;
  constexpr int ib8 = kMoeItemBlocks<1>;
  for (size_t ji = 0; ji < h_gu.size(); ++ji)
    for (int b0 = 0; b0 < h_gu[ji].O / 16; b0 += ib8)
      h_gu8.push_back({(int)ji, 0, b0, std::min(ib8, h_gu[ji].O / 16 - b0)});
  float* d_y_st = AllocCopy(h_y0);
  float* d_ys_st = AllocZero<float>(kHidden);
  float* d_wts_st = AllocZero<float>(kSlots);
  float* d_part_st = AllocZero<float>(gu_part_n + dn_part_n);
  __half* d_xh_st = AllocZero<__half>(gu_xh_n + dn_xh_n);
  std::vector<LinJob> h_gu_s, h_dn_s;
  make_jobs(d_part_st, d_xh_st, h_gu_s, h_dn_s);
  LinJob* d_gu_s = AllocCopy(h_gu_s);
  LinJob* d_dn_s = AllocCopy(h_dn_s);
  GemvItem* d_gu8 = AllocCopy(h_gu8);
  unsigned* d_sync = AllocZero<unsigned>(kMoeStageWords);

  const MoeStageArgs sa{d_gu_s, d_gu8, (int)h_gu8.size(), d_dn_s, d_dn_items, (int)h_dn_items.size(),
                        d_logits, d_experts, nullptr, d_y_st, d_sync, d_ys_st, d_wts_st};
  const int grid = (int)(h_gu8.size() + h_dn_items.size());
  hipLaunchKernelGGL((MoeStageKernel<1, KR, kMoePf, 4>), dim3(grid), dim3(256), fused_lds, 0, sa);
  HIP_OK(hipDeviceSynchronize());
  const auto h_y_1 = CopyBack(d_y_st, kHidden);
  const auto h_ys_1 = CopyBack(d_ys_st, kHidden);
  const auto h_wts_1 = CopyBack(d_wts_st, kSlots);
  const auto sync_1 = CopyBack(d_sync, kMoeStageWords);

  HIP_OK(hipMemset(d_y_st, 0, sizeof(float) * kHidden));
  HIP_OK(hipMemset(d_ys_st, 0, sizeof(float) * kHidden));
  HIP_OK(hipMemset(d_wts_st, 0, sizeof(float) * kSlots));
  hipLaunchKernelGGL((MoeStageKernel<1, KR, kMoePf, 4>), dim3(grid), dim3(256), fused_lds, 0, sa);
  HIP_OK(hipDeviceSynchronize());
  const auto h_y_2 = CopyBack(d_y_st, kHidden);
  const auto sync_2 = CopyBack(d_sync, kMoeStageWords);

  float ma1 = 0.f, ma2 = 0.f, mays = 0.f;
  const int d1 = CountBitDiffsF32(h_y_ref, h_y_1, &ma1);
  const int d2 = CountBitDiffsF32(h_y_ref, h_y_2, &ma2);
  const int dys = CountBitDiffsF32(h_ys_ref, h_ys_1, &mays);
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &h_wts_ref[kTopK], 4);
  std::memcpy(&ub, &h_wts_1[kTopK], 4);
  const int dw = (ua != ub) ? 1 : 0;
  int nonzero_sync = 0;
  for (unsigned w : sync_1) nonzero_sync += (w != 0u);
  for (unsigned w : sync_2) nonzero_sync += (w != 0u);

  std::printf("MoeStage ablation K(%d,%d) R=1: d1=%d (%.6g) d2=%d (%.6g) ys=%d (%.6g) wt=%d sync=%d\n",
              KR, KS, d1, ma1, d2, ma2, dys, mays, dw, nonzero_sync);

  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_experts));
  HIP_OK(hipFree(d_y_ref));
  HIP_OK(hipFree(d_ys_ref));
  HIP_OK(hipFree(d_part_ref));
  HIP_OK(hipFree(d_xh_ref));
  HIP_OK(hipFree(d_gu_ref));
  HIP_OK(hipFree(d_dn_ref));
  HIP_OK(hipFree(d_gu_items));
  HIP_OK(hipFree(d_dn_items));
  HIP_OK(hipFree(d_sel));
  HIP_OK(hipFree(d_wts_ref));
  HIP_OK(hipFree(d_map));
  HIP_OK(hipFree(d_mapj));
  HIP_OK(hipFree(d_rows));
  HIP_OK(hipFree(d_done));
  HIP_OK(hipFree(d_y_st));
  HIP_OK(hipFree(d_ys_st));
  HIP_OK(hipFree(d_wts_st));
  HIP_OK(hipFree(d_part_st));
  HIP_OK(hipFree(d_xh_st));
  HIP_OK(hipFree(d_gu_s));
  HIP_OK(hipFree(d_dn_s));
  HIP_OK(hipFree(d_gu8));
  HIP_OK(hipFree(d_sync));
  return (d1 == 0 && d2 == 0 && dys == 0 && dw == 0 && nonzero_sync == 0) ? 0 : 1;
}

template <int KR, int KS, bool AllR>
int RunWidthPair(uint32_t seed) {
  std::mt19937 rng(seed);
  constexpr int kPool = 16;
  std::vector<ExpertMem> pool;
  pool.reserve(kPool);
  for (int i = 0; i < kPool; ++i) pool.push_back(AllocRandomExpert(KR, rng));
  ExpertMem sh = AllocRandomExpert(KS, rng);

  std::vector<ExpertPtrs> h_experts(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    const ExpertMem& em = pool[e % kPool];
    for (int m = 0; m < 3; ++m) {
      h_experts[e].tiles[m] = em.tiles[m];
      h_experts[e].suh[m] = em.suh[m];
      h_experts[e].svh[m] = em.svh[m];
      h_experts[e].K[m] = KR;
    }
  }

  int fail = 0;
  const int ncases = AllR ? 3 : 2;
  for (int c = 0; c < ncases; ++c) {
    fail += RunParityCase<1, KR, KS>(h_experts, sh, c, seed + 100u + c);
    fail += RunParityCase<2, KR, KS>(h_experts, sh, c, seed + 200u + c);
    if constexpr (AllR) fail += RunParityCase<3, KR, KS>(h_experts, sh, c, seed + 300u + c);
    fail += RunParityCase<4, KR, KS>(h_experts, sh, c, seed + 400u + c);
    if constexpr (AllR || kMoeSgStageMaxR >= 5) fail += RunParityCase<5, KR, KS>(h_experts, sh, c, seed + 500u + c);
    fail += RunParityCase<6, KR, KS>(h_experts, sh, c, seed + 600u + c);
    if constexpr (AllR) fail += RunParityCase<7, KR, KS>(h_experts, sh, c, seed + 700u + c);
    fail += RunParityCase<8, KR, KS>(h_experts, sh, c, seed + 800u + c);
  }

  // DynK = true R = 1 parity across Charter 4A top_k matrix {4, 6, 8, 10, 12, 16, 32}, alpha_norm {0, 1}, ablate {0, 1}.
  const int dyn_ks[] = {4, 6, 8, 10, 12, 16, 32};
  int dyn_cases = 0;
  for (int tk : dyn_ks) {
    for (int alpha = 0; alpha <= 1; ++alpha) {
      if (!AllR && tk != 12 && tk != 16) continue;
      for (int abl = 0; abl <= 1; ++abl) {
        fail += RunDynParityCase<KR, KS>(h_experts, sh, tk, alpha, abl != 0, (tk == 12 && alpha == 1) ? 1 : 0,
                                         seed + 1000u + (uint32_t)(tk * 16 + alpha * 4 + abl));
        ++dyn_cases;
      }
    }
  }
  std::printf("K(%d,%d) DynK=true R=1: checked %d (top_k,alpha,ablate) cases\n", KR, KS, dyn_cases);
  if constexpr (KR == 4 && KS == 6) {
    fail += RunMoeStageAblationCase<4>(h_experts, sh, seed + 2000u);
  }

  FreeExpert(sh);
  for (const auto& em : pool) FreeExpert(em);
  return fail;
}

}  // namespace

int main() {
  // Verify startup occupancy check for all R and all supported (KR, KS) pairs.
  MoeSgCheckGrids(kMoeB128Stage);
  MoeSgStageCheckGrids();

  int fail = 0;
  fail += RunWidthPair<4, 6, true>(0x44710001u);
  fail += RunWidthPair<4, 8, false>(0x44710002u);
  fail += RunWidthPair<5, 8, true>(0x44710003u);
  fail += RunWidthPair<6, 8, false>(0x44710004u);
  fail += RunWidthPair<3, 7, false>(0x44710005u);
  fail += RunWidthPair<35, 7, true>(0x44710006u);
  fail += RunWidthPair<4, 7, false>(0x44710007u);

  if (fail != 0) {
    std::fprintf(stderr, "qwen4_moe_sg_stage_gpu_test: FAILED (%d cases)\n", fail);
    return 1;
  }
  std::printf("qwen4_moe_sg_stage_gpu_test: PASS (0 bit diffs across R=1..8 and all 7 (KR,KS) pairs)\n");
  return 0;
}
