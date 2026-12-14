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
  }
  CheckFamilyDeviceUpload(24, 2304);  // Inkling-2-Mini geometry
  CheckFamilyDeviceUpload(45, 4096);  // GLM-5.3-Flash geometry
  std::puts("ablation_inplace_kernel_test: ok (rank-1 + rank-2 0-ULP + FP64 + GLM5Next/Inkling2 geometries)");
  return 0;
}
