// Live gfx1151 GPU parity test for standalone Rank-1 and Rank-2 in-place abliteration
// kernels (engine/layers/ablation_inplace_device.h) covering GLM-5.3-Flash (H=4096),
// Inkling-2-Mini (H=2304), and odd-width geometries (H=307), plus FamilyDeviceAblation
// safetensors upload, mixed 64-bit stock masks, b=0 exact identity, and FP64 math parity.
#include "../engine/layers/ablation_inplace_device.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace crucible;

namespace {

std::vector<float> Values(size_t n, float scale, unsigned seed) {
  std::vector<float> v(n);
  uint32_t x = seed * 2654435761u + 1u;
  for (float& f : v) {
    x = x * 1664525u + 1013904223u;
    f = scale * (float(x >> 8) / float(1u << 24) - 0.5f);
  }
  return v;
}

std::vector<float> UnitValues(size_t n, unsigned seed) {
  std::vector<float> v = Values(n, 1.f, seed);
  double s = 0.0;
  for (float f : v) s += double(f) * double(f);
  for (float& f : v) f = float(double(f) / std::sqrt(s));
  return v;
}

template <class T>
T* Device(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

void CheckInplace(int hidden, int rank, int R, uint64_t stock_mask, bool zero_b) {
  std::vector<float> a_cat, b_cat;
  for (int k = 0; k < rank; ++k) {
    const auto ak = UnitValues(static_cast<size_t>(hidden), 100u + static_cast<unsigned>(hidden + k * 7));
    const auto bk = zero_b ? std::vector<float>(static_cast<size_t>(hidden), 0.f)
                           : Values(static_cast<size_t>(hidden), 2.5f, 200u + static_cast<unsigned>(hidden + k * 13));
    a_cat.insert(a_cat.end(), ak.begin(), ak.end());
    b_cat.insert(b_cat.end(), bk.begin(), bk.end());
  }
  const std::vector<float> packed = PackAblationPair(a_cat, b_cat, rank, hidden, hidden);
  const std::vector<float> y_init = Values(static_cast<size_t>(R) * static_cast<size_t>(hidden), 4.f,
                                           static_cast<unsigned>(300 + hidden + R * 3 + rank));
  std::vector<float> want(y_init);
  for (int r = 0; r < R; ++r) {
    float* yr = want.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden);
    if (r < 64 && ((stock_mask >> r) & 1ull)) continue;
    std::vector<float> y_orig(yr, yr + hidden);
    AblateInplaceRef(yr, hidden, packed.data(), rank);
    if (zero_b && std::memcmp(yr, y_orig.data(), static_cast<size_t>(hidden) * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: b=0 reference mutated y for H=%d rank=%d\n", hidden, rank);
      std::exit(1);
    }
    std::vector<double> y_fp64(static_cast<size_t>(hidden));
    AblateLinearRefFp64(y_orig.data(), y_orig.data(), hidden, hidden, a_cat.data(), b_cat.data(), rank, y_fp64.data());
    double max_diff = 0.0;
    for (int i = 0; i < hidden; ++i) {
      max_diff = std::max(max_diff, std::fabs(double(yr[i]) - y_fp64[static_cast<size_t>(i)]));
    }
    if (!(max_diff < 5e-4)) {
      std::fprintf(stderr, "FAIL: H=%d rank=%d FP64 parity diff=%g\n", hidden, rank, max_diff);
      std::exit(1);
    }
  }

  float* dy = Device(y_init);
  float* dab = Device(packed);
  LaunchAblateInplace(R, dy, hidden, dab, rank, stock_mask, nullptr);
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got(y_init.size());
  HIP_OK(hipMemcpy(got.data(), dy, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
    std::fprintf(stderr, "FAIL: inplace GPU != CPU 0-ULP ref (H=%d rank=%d R=%d stock=0x%llx zero_b=%d)\n",
                 hidden, rank, R, static_cast<unsigned long long>(stock_mask), int(zero_b));
    std::exit(1);
  }
  HIP_OK(hipFree(dy));
  HIP_OK(hipFree(dab));
}

void CheckFamilyDeviceUpload(int num_layers, int hidden) {
  AblationSet set;
  set.sha256 = std::string(64, 'a');
  auto make_site = [&](int layer, bool mlp, int rank, unsigned seed) {
    AblationSite s;
    s.layer = layer;
    s.mlp = mlp;
    s.kind = mlp ? AblationKind::kMlp : AblationKind::kAttn;
    s.rank = rank;
    for (int k = 0; k < rank; ++k) {
      const auto ak = UnitValues(static_cast<size_t>(hidden), seed + static_cast<unsigned>(k));
      const auto bk = Values(static_cast<size_t>(hidden), 1.5f, seed + 50u + static_cast<unsigned>(k));
      s.a.insert(s.a.end(), ak.begin(), ak.end());
      s.b.insert(s.b.end(), bk.begin(), bk.end());
    }
    return s;
  };
  set.sites.push_back(make_site(1, false, 2, 500));
  set.sites.push_back(make_site(2, true, 1, 600));

  const FamilyDeviceAblation dev = FamilyDeviceAblation::Upload(set, num_layers, hidden, /*req_mode=*/true);
  if (!dev.Active() || dev.max_rank != 2 || !dev.HasAttn(1) || dev.HasAttn(0) || !dev.HasMlp(2) || dev.HasMlp(1)) {
    std::fprintf(stderr, "FAIL: FamilyDeviceAblation metadata mismatch\n");
    std::exit(1);
  }

  const int R = 4;
  const std::vector<float> y_init = Values(static_cast<size_t>(R) * static_cast<size_t>(hidden), 3.f, 777);
  // Disabled pass must be 0-ULP no-op.
  float* dy = Device(y_init);
  FamilyAblationPass disabled = MakeSingleRowAblationPass(&dev, /*row_ablated=*/false);
  disabled.ApplyAttn(1, R, dy, nullptr);
  disabled.ApplyMlp(2, R, dy, nullptr);
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got_disabled(y_init.size());
  HIP_OK(hipMemcpy(got_disabled.data(), dy, got_disabled.size() * sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(got_disabled.data(), y_init.data(), y_init.size() * sizeof(float)) != 0) {
    std::fprintf(stderr, "FAIL: disabled FamilyAblationPass mutated output\n");
    std::exit(1);
  }

  // Mixed batch pass: rows 0,2 ablated; rows 1,3 stock.
  const std::vector<bool> row_flags = {true, false, true, false};
  FamilyAblationPass mixed = MakeBatchAblationPass(&dev, row_flags);
  mixed.ApplyAttn(1, R, dy, nullptr);
  mixed.ApplyMlp(2, R, dy, nullptr);
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got_mixed(y_init.size());
  HIP_OK(hipMemcpy(got_mixed.data(), dy, got_mixed.size() * sizeof(float), hipMemcpyDeviceToHost));
  const std::vector<float> p0 = PackAblationPair(set.sites[0].a, set.sites[0].b, 2, hidden, hidden);
  const std::vector<float> p1 = PackAblationPair(set.sites[1].a, set.sites[1].b, 1, hidden, hidden);
  std::vector<float> want_mixed(y_init);
  for (int r = 0; r < R; ++r) {
    if (!row_flags[static_cast<size_t>(r)]) continue;
    float* yr = want_mixed.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden);
    AblateInplaceRef(yr, hidden, p0.data(), 2);
    AblateInplaceRef(yr, hidden, p1.data(), 1);
  }
  if (std::memcmp(got_mixed.data(), want_mixed.data(), want_mixed.size() * sizeof(float)) != 0) {
    std::fprintf(stderr, "FAIL: FamilyAblationPass mixed batch != CPU ref (H=%d)\n", hidden);
    std::exit(1);
  }
  // R > 64 MakeBatchAblationPass edge cases: all-stock returns inactive (no throw), all-ablated active with mask 0,
  // mixed with stock at r < 64 succeeds, mixed with stock at r >= 64 throws std::invalid_argument.
  {
    const FamilyAblationPass all_stock_70 = MakeBatchAblationPass(&dev, std::vector<bool>(70, false));
    if (all_stock_70.Active()) {
      std::fprintf(stderr, "FAIL: all-stock R=70 pass must be inactive\n");
      std::exit(1);
    }
    const FamilyAblationPass all_abl_70 = MakeBatchAblationPass(&dev, std::vector<bool>(70, true));
    if (!all_abl_70.Active() || all_abl_70.stock_mask != 0ull) {
      std::fprintf(stderr, "FAIL: all-ablated R=70 pass must be active with mask=0\n");
      std::exit(1);
    }
    std::vector<bool> ok_mix(70, true);
    ok_mix[3] = false;
    ok_mix[63] = false;
    const FamilyAblationPass ok_pass = MakeBatchAblationPass(&dev, ok_mix);
    if (!ok_pass.Active() || ok_pass.stock_mask != ((1ull << 3) | (1ull << 63))) {
      std::fprintf(stderr, "FAIL: mixed R=70 stock<64 pass mask mismatch\n");
      std::exit(1);
    }
    std::vector<bool> bad_mix(70, false);
    bad_mix[65] = true;
    bool threw = false;
    try {
      (void)MakeBatchAblationPass(&dev, bad_mix);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL: mixed R=70 stock at r=64 must throw\n");
      std::exit(1);
    }
  }
  HIP_OK(hipFree(dy));
}

void CheckGatedInplaceAndResidualTap(int hidden, int R, uint64_t stock_mask, bool has_detector, bool clamp_positive,
                                     bool zero_w, bool bf16_act, bool with_tap) {
  const auto r_vec = UnitValues(static_cast<size_t>(hidden), 801u + static_cast<unsigned>(hidden));
  std::vector<float> d_vec;
  if (has_detector) {
    d_vec = Values(static_cast<size_t>(hidden), 5.0f, 907u + static_cast<unsigned>(hidden));
  }
  const float weight = zero_w ? 0.0f : 1.45f;
  const float offset = 0.25f;

  // Craft rows so roughly half cross the detector threshold and half stay below it when has_detector is true.
  std::vector<float> y_init = Values(static_cast<size_t>(R) * static_cast<size_t>(hidden), 3.0f,
                                     1009u + static_cast<unsigned>(hidden + R * 5));
  float threshold = 0.0f;
  if (has_detector) {
    for (int row = 0; row < R; ++row) {
      float* yr = y_init.data() + static_cast<size_t>(row) * static_cast<size_t>(hidden);
      const float sign = (row % 2 == 0) ? 0.35f : -0.35f;
      for (int i = 0; i < hidden; ++i) yr[i] += sign * d_vec[static_cast<size_t>(i)] + 0.5f * r_vec[static_cast<size_t>(i)];
    }
    threshold = 0.1f;
  }

  // 1. Pure in-place gated kernel parity (0-ULP vs AblateGatedInplaceRef + FP64 ref).
  std::vector<float> want_inplace = y_init;
  for (int row = 0; row < R; ++row) {
    if (row < 64 && ((stock_mask >> row) & 1ull)) continue;
    float* yr = want_inplace.data() + static_cast<size_t>(row) * static_cast<size_t>(hidden);
    const std::vector<float> orig(yr, yr + hidden);
    AblateGatedInplaceRef(yr, hidden, r_vec.data(), has_detector ? d_vec.data() : nullptr, weight, offset, threshold,
                          clamp_positive);
    std::vector<double> y_fp64(static_cast<size_t>(hidden));
    AblateGatedRefFp64(orig.data(), hidden, r_vec.data(), has_detector ? d_vec.data() : nullptr, weight, offset,
                       threshold, clamp_positive, y_fp64.data());
    double max_diff = 0.0;
    for (int i = 0; i < hidden; ++i) max_diff = std::max(max_diff, std::fabs(double(yr[i]) - y_fp64[static_cast<size_t>(i)]));
    if (!(max_diff < 5e-4)) {
      std::fprintf(stderr, "FAIL: gated FP64 parity diff=%g (H=%d)\n", max_diff, hidden);
      std::exit(1);
    }
  }

  float* dr = Device(r_vec);
  float* dd = has_detector ? Device(d_vec) : nullptr;
  GatedSiteDevice site{dr, dd, weight, offset, threshold, clamp_positive};
  {
    float* dy = Device(y_init);
    LaunchAblateGatedInplace(R, dy, hidden, site, stock_mask, nullptr);
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> got(y_init.size());
    HIP_OK(hipMemcpy(got.data(), dy, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(got.data(), want_inplace.data(), got.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: gated inplace GPU != CPU 0-ULP ref (H=%d R=%d det=%d clamp=%d zero=%d)\n",
                   hidden, R, int(has_detector), int(clamp_positive), int(zero_w));
      std::exit(1);
    }
    HIP_OK(hipFree(dy));
  }

  // 2. Fused residual + optional BF16 + optional DFlash tap kernel parity (0-ULP vs host reference).
  auto round_bf16 = [](float f) -> float {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
      u = (u | 0x00400000u) & 0xFFFF0000u;
    } else {
      const uint32_t lsb = (u >> 16) & 1u;
      u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
  };
  const std::vector<float> residual = Values(static_cast<size_t>(R) * static_cast<size_t>(hidden), 2.0f, 1223u);
  const int num_taps = with_tap ? 3 : 0;
  std::vector<float> want_res = want_inplace;
  std::vector<float> want_tap(with_tap ? static_cast<size_t>(R) * static_cast<size_t>(num_taps) * static_cast<size_t>(hidden) : 0u, -7.0f);
  for (int row = 0; row < R; ++row) {
    for (int i = 0; i < hidden; ++i) {
      const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(hidden) + static_cast<size_t>(i);
      float out_v = residual[idx] + want_res[idx];
      if (bf16_act) out_v = round_bf16(out_v);
      want_res[idx] = out_v;
      if (with_tap) {
        // Write tap slot k=1 (offset +hidden from start of row's tap stride).
        want_tap[(static_cast<size_t>(row) * static_cast<size_t>(num_taps) + 1u) * static_cast<size_t>(hidden) +
                 static_cast<size_t>(i)] = out_v;
      }
    }
  }
  {
    float* dy = Device(y_init);
    float* dres = Device(residual);
    float* dtap_base = with_tap ? Device(std::vector<float>(want_tap.size(), -7.0f)) : nullptr;
    float* dtap_slot1 = with_tap ? (dtap_base + static_cast<size_t>(hidden)) : nullptr;
    LaunchAblateGatedResidualTap(R, dy, dres, dtap_slot1, num_taps, bf16_act, hidden, site, stock_mask, nullptr);
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> got_res(y_init.size());
    HIP_OK(hipMemcpy(got_res.data(), dy, got_res.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(got_res.data(), want_res.data(), got_res.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: gated residual GPU != CPU 0-ULP ref (H=%d R=%d bf16=%d)\n", hidden, R, int(bf16_act));
      std::exit(1);
    }
    if (with_tap) {
      std::vector<float> got_tap(want_tap.size());
      HIP_OK(hipMemcpy(got_tap.data(), dtap_base, got_tap.size() * sizeof(float), hipMemcpyDeviceToHost));
      if (std::memcmp(got_tap.data(), want_tap.data(), got_tap.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: gated tap GPU != CPU 0-ULP ref (H=%d R=%d)\n", hidden, R);
        std::exit(1);
      }
      HIP_OK(hipFree(dtap_base));
    }
    HIP_OK(hipFree(dy));
    HIP_OK(hipFree(dres));
  }
  HIP_OK(hipFree(dr));
  if (dd) HIP_OK(hipFree(dd));
}

void CheckGatedVisitUpload() {
  AblationSet set;
  set.sha256 = std::string(64, 'b');
  set.format = "crucible.ablate.4";
  set.visit_indexed = true;
  const int hidden = 2304;
  GatedAblationSite s_attn;
  s_attn.index = 31;
  s_attn.mlp = false;
  s_attn.kind = AblationKind::kPostAttn;
  s_attn.r = UnitValues(hidden, 1501);
  s_attn.d = Values(hidden, 4.0f, 1502);
  s_attn.weight = 1.25f;
  s_attn.offset = -0.3f;
  s_attn.threshold = 2.0f;
  s_attn.clamp_positive = true;
  GatedAblationSite s_mlp;
  s_mlp.index = 47;
  s_mlp.mlp = true;
  s_mlp.kind = AblationKind::kPostMlp;
  s_mlp.r = UnitValues(hidden, 1601);
  s_mlp.weight = 1.8f;
  s_mlp.offset = 0.5f;
  s_mlp.threshold = 0.0f;
  s_mlp.clamp_positive = true;
  set.gated_sites.push_back(s_attn);
  set.gated_sites.push_back(s_mlp);

  const FamilyDeviceAblation dev = FamilyDeviceAblation::Upload(set, 24, hidden, true, "test.safetensors", 48);
  if (!dev.Active() || !dev.visit_indexed || !dev.has_gated || !dev.has_post_conv || dev.detector_count != 1 ||
      !dev.HasPostAttn(7, 31) || dev.HasPostAttn(7, 7) || !dev.HasPostMlp(23, 47) || dev.HasPostMlp(23, 23)) {
    std::fprintf(stderr, "FAIL: visit-indexed gated FamilyDeviceAblation metadata mismatch\n");
    std::exit(1);
  }
}

}  // namespace

int main() {
  for (int hidden : {307, 2304, 4096}) {
    for (int rank : {1, 2}) {
      for (int R : {1, 4, 17, 37}) {
        CheckInplace(hidden, rank, R, 0ull, false);
        CheckInplace(hidden, rank, R, 0ull, true);
      }
      // Exercise 64-bit stock_mask including bits >= 32.
      CheckInplace(hidden, rank, 40, (1ull << 0) | (1ull << 17) | (1ull << 33) | (1ull << 39), false);
    }
    for (bool has_det : {true, false}) {
      for (bool clamp : {true, false}) {
        CheckGatedInplaceAndResidualTap(hidden, 1, 0ull, has_det, clamp, false, true, true);
        CheckGatedInplaceAndResidualTap(hidden, 40, (1ull << 1) | (1ull << 18) | (1ull << 35), has_det, clamp, false,
                                        false, true);
      }
    }
    CheckGatedInplaceAndResidualTap(hidden, 8, (1ull << 2), true, true, true, true, false);
  }
  CheckFamilyDeviceUpload(24, 2304);  // Inkling-2-Mini geometry
  CheckFamilyDeviceUpload(45, 4096);  // GLM-5.3-Flash geometry
  CheckGatedVisitUpload();
  std::puts("ablation_inplace_kernel_test: ok (rank-1/2 + gated 0-ULP + FP64 + GLM5Next/Inkling2 geometries)");
  return 0;
}
