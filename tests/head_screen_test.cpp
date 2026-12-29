// Pure-host C++20 unit tests for 2-bit EXL3 lm_head screening policy, memory headroom gating,
// layout indexing, 2-bit group-64 quantizer round-trip, and deterministic block ranking.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../engine/exl3/head_screen_policy.h"
#include "../engine/model/glm5next/arena_plan.h"

using namespace crucible;

static void TestSwitchResolution() {
  // Numerics B (exact=false): unset, "", "auto", "1" enable; "0" disables.
  assert(ResolveHeadScreenMode(nullptr, false) == true);
  assert(ResolveHeadScreenMode("", false) == true);
  assert(ResolveHeadScreenMode("auto", false) == true);
  assert(ResolveHeadScreenMode("1", false) == true);
  assert(ResolveHeadScreenMode("0", false) == false);

  // Numerics A (CRUCIBLE_EXACT=1): always disabled regardless of valid text.
  assert(ResolveHeadScreenMode(nullptr, true) == false);
  assert(ResolveHeadScreenMode("", true) == false);
  assert(ResolveHeadScreenMode("auto", true) == false);
  assert(ResolveHeadScreenMode("1", true) == false);
  assert(ResolveHeadScreenMode("0", true) == false);

  // Invalid text throws even under CRUCIBLE_EXACT=1.
  for (const char* bad : {"2", "yes", "true", "q2", "off"}) {
    for (bool exact : {false, true}) {
      bool threw = false;
      try {
        (void)ResolveHeadScreenMode(bad, exact);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      assert(threw);
    }
  }
}

static void TestGeometryAndMemoryBudget() {
  static_assert(kHeadScreenMaxRows == 32);
  // GLM's separate WMMA kernel has only one 16-row tile.
  for (int r = 1; r <= kHeadScreenMaxRows; ++r) {
    assert(glm5next::UseGlm5NextTargetHead(glm5next::Glm5NextHeadMode::kOn, HeadScreenHint::kTopK, r) == (r <= 16));
  }
  // Qwen4 (H=2048, V=248320, K=6/8) and Flash-Next (H=2560, V=248320, K=5/6/8) with front_s=1.
  assert(HeadScreenSupportsLinear(2048, 248320, 8, 1));
  assert(HeadScreenSupportsLinear(2048, 248320, 6, 1));
  assert(HeadScreenSupportsLinear(2560, 248320, 6, 1));
  assert(HeadScreenSupportsLinear(2560, 248320, 5, 1));

  // Inkling keeps engine-order K6 tiles. The physical stride includes padding after the last token.
  assert(HeadScreenWeightBytes(2304, 201088) == 130305024ull);
  assert(HeadScreenTotalBytes(2304, 201088) == 136060288ull);

  // Rejects unsupported K, non-front order, unsupported H, and oversized vocab.
  assert(!HeadScreenSupportsLinear(2048, 248320, 4, 1));
  assert(!HeadScreenSupportsLinear(2048, 248320, 8, 0));
  assert(!HeadScreenSupportsLinear(2048, 248320, 8, 2));
  assert(!HeadScreenSupportsLinear(4096, 154880, 6, 1));
  assert(!HeadScreenSupportsLinear(2048, 300000, 6, 1));

  // Exact byte math for Qwen4: 248320 * 32 * (16 + 2) = 143,032,320 B.
  assert(HeadScreenWeightBytes(2048, 248320) == 143032320ull);
  assert(HeadScreenWeightBytes(2560, 248320) == 178790400ull);
  const size_t total_q4 = HeadScreenTotalBytes(2048, 248320);
  assert(HeadScreenTotalBytes(2048, 248320, true) == total_q4 + 1940 * sizeof(float));
  assert(HeadScreenTotalBytes(2304, 201088, true) == HeadScreenTotalBytes(2304, 201088));
  assert(total_q4 > 145000000ull && total_q4 < 150000000ull);

  // Tight UMA memory guard enforces >= 1 GiB headroom on min(device_free, host_free).
  assert(HeadScreenFitsMemory(total_q4 + kHeadScreenMinHeadroomBytes, total_q4 + kHeadScreenMinHeadroomBytes, total_q4));
  assert(!HeadScreenFitsMemory(total_q4 + kHeadScreenMinHeadroomBytes - 1, total_q4 + 4ull * kHeadScreenMinHeadroomBytes, total_q4));
  assert(!HeadScreenFitsMemory(total_q4 + 4ull * kHeadScreenMinHeadroomBytes, total_q4 + kHeadScreenMinHeadroomBytes - 1, total_q4));

  struct Specs { int k[2]; float margin[2]; };
  assert(HeadScreenCanSelect(Specs{{0, 64}, {0, 8}}, 2));
  assert(!HeadScreenCanSelect(Specs{{1, 65}, {0, 8}}, 2));
  assert(!HeadScreenCanSelect(Specs{{1, 20}, {0, 8.01f}}, 2));
  assert(!HeadScreenCanSelect(Specs{{1, 20}, {0, NAN}}, 2));

  // Hint mapping.
  assert(HeadScreenTopBForHint(HeadScreenHint::kGreedy) == kHeadScreenTopBGreedy);
  assert(HeadScreenTopBForHint(HeadScreenHint::kTopK) == kHeadScreenTopBSampled);
  assert(CombineHeadScreenHint(HeadScreenHint::kGreedy, HeadScreenHint::kGreedy) == HeadScreenHint::kGreedy);
  assert(CombineHeadScreenHint(HeadScreenHint::kGreedy, HeadScreenHint::kTopK) == HeadScreenHint::kTopK);
  assert(CombineHeadScreenHint(HeadScreenHint::kTopK, HeadScreenHint::kExact) == HeadScreenHint::kExact);
  assert(CombineHeadScreenHint(HeadScreenHint::kExact, HeadScreenHint::kGreedy) == HeadScreenHint::kExact);

  struct MockEngine {
    HeadScreenHint hint = HeadScreenHint::kTopK;
    HeadScreenHint SetHeadScreenHint(HeadScreenHint h) {
      auto p = hint;
      hint = h;
      return p;
    }
  } eng;
  {
    ScopedHeadScreenHint scope(eng, HeadScreenHint::kGreedy);
    assert(eng.hint == HeadScreenHint::kGreedy);
    {
      ScopedHeadScreenHint inner(eng, HeadScreenHint::kExact);
      assert(eng.hint == HeadScreenHint::kExact);
    }
    assert(eng.hint == HeadScreenHint::kGreedy);
  }
  assert(eng.hint == HeadScreenHint::kTopK);
}

static void TestFrontLayoutBijection() {
  constexpr int O = 256;
  constexpr int L = 32;
  std::vector<uint8_t> seen(static_cast<size_t>(O) * L, 0);
  for (int row = 0; row < O; ++row) {
    for (int grp = 0; grp < L; ++grp) {
      const size_t idx = HeadScreenFrontIndex(row, grp, O);
      assert(idx < seen.size());
      assert(seen[idx] == 0);
      seen[idx] = 1;
    }
  }
}

static void TestQuantizerAndRanking() {
  // 1. Exact 4-level vector: quantizer + dot must recover exact values (bit-packing & scale check).
  float w_exact[64];
  _Float16 x_exact[64];
  const float s0 = 0.125f;
  for (int i = 0; i < 64; ++i) {
    w_exact[i] = (static_cast<float>(i & 3) - 1.5f) * s0;
    x_exact[i] = static_cast<_Float16>((i - 32) * 0.0625f);
  }
  uint32_t w4[4];
  _Float16 sc;
  HeadScreenQuantGroup64Ref(w_exact, w4, sc);
  assert(std::fabs(static_cast<float>(sc) - s0) < 1e-4f);
  float ref_exact = 0.0f;
  for (int i = 0; i < 64; ++i) ref_exact += w_exact[i] * static_cast<float>(x_exact[i]);
  const float q_exact = HeadScreenDotGroup64Ref(w4, sc, x_exact);
  assert(std::fabs(q_exact - ref_exact) < 1e-3f);

  // 2. Gaussian correlation across 64 groups (MSE 16-step scale search preserves r > 0.90).
  std::mt19937 rng(20261214);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (int g = 0; g < 64; ++g) {
    float w[64];
    _Float16 x[64];
    for (int i = 0; i < 64; ++i) {
      w[i] = nd(rng);
      x[i] = static_cast<_Float16>(nd(rng) * 10.0f);
    }
    HeadScreenQuantGroup64Ref(w, w4, sc);
    assert(static_cast<float>(sc) > 0.0f);
    float ref_dot = 0.0f;
    for (int i = 0; i < 64; ++i) ref_dot += w[i] * static_cast<float>(x[i]);
    const float q_dot = HeadScreenDotGroup64Ref(w4, sc, x);
    assert(std::isfinite(q_dot));
    sx += ref_dot;
    sy += q_dot;
    sxx += double(ref_dot) * ref_dot;
    syy += double(q_dot) * q_dot;
    sxy += double(ref_dot) * q_dot;
  }
  const double cov = sxy - sx * sy / 64.0;
  const double vx = sxx - sx * sx / 64.0;
  const double vy = syy - sy * sy / 64.0;
  const double corr = cov / std::sqrt(vx * vy);
  assert(corr > 0.90);

  // 3. Zero group encodes cleanly with scale = 0 and dot = 0.
  float z[64] = {};
  HeadScreenQuantGroup64Ref(z, w4, sc);
  assert(static_cast<float>(sc) == 0.0f);
  assert(HeadScreenDotGroup64Ref(w4, sc, x_exact) == 0.0f);

  // 4. Deterministic block ordering: larger finite wins, ties to lower ID, NaN loses to finite and -Inf.
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  assert(HeadScreenBlockBefore(3.0f, 5, 2.0f, 1));
  assert(HeadScreenBlockBefore(3.0f, 1, 3.0f, 5));
  assert(!HeadScreenBlockBefore(3.0f, 5, 3.0f, 1));
  assert(HeadScreenBlockBefore(-100.0f, 9, nan_v, 0));
  assert(!HeadScreenBlockBefore(nan_v, 0, -100.0f, 9));
}

int main() {
  TestSwitchResolution();
  TestGeometryAndMemoryBudget();
  TestFrontLayoutBijection();
  TestQuantizerAndRanking();
  std::printf("head_screen_test: PASS\n");
  return 0;
}
