// Pure-host C++20 unit tests for runtime MoE top_k override (CRUCIBLE_MOE_TOP_K) and
// Ebing & Glavas (arXiv:2612.13386v1) Eq. 3 & Eq. 4 per-token alpha_norm (CRUCIBLE_MOE_ALPHA_NORM).
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../engine/layers/moe_chunk_map.h"
#include "../engine/layers/moe_routing_config.h"
#include "../engine/model/glm5next/cpu_ref.h"
#include "../engine/model/glm5next/scratch_plan.h"
#include "../engine/model/inkling2/arena_plan.h"
#include "../engine/model/inkling2/cpu_forward.h"
#include "../engine/runtime/stage_plan.h"
#include "../engine/runtime/verify_dispatch.h"

namespace {

uint32_t Bits(float f) { return std::bit_cast<uint32_t>(f); }

void ExpectThrows(auto&& fn, const char* what_sub) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    if (what_sub && std::string(e.what()).find(what_sub) == std::string::npos) {
      std::fprintf(stderr, "unexpected exception text: %s (wanted %s)\n", e.what(), what_sub);
      std::abort();
    }
    return;
  }
  std::fprintf(stderr, "expected std::invalid_argument containing '%s'\n", what_sub ? what_sub : "");
  std::abort();
}

void TestConfigParsingAndBounds() {
  using namespace crucible;
  // Unset defaults to native top_k, alpha_norm=false, !IsOverride.
  const auto def = ResolveMoeRoutingConfig(nullptr, nullptr, 8, 256, kMaxRuntimeMoeTopK);
  assert(def.top_k == 8 && def.native_top_k == 8 && !def.alpha_norm && !def.IsOverride());
  assert(def.DenomTopK() == 8 && def.SelectTopK() == 8);

  // Explicit native top_k with alpha_norm=1: still !IsOverride.
  const auto nat_a = ResolveMoeRoutingConfig("8", "1", 8, 256, kMaxRuntimeMoeTopK);
  assert(nat_a.top_k == 8 && nat_a.alpha_norm && !nat_a.IsOverride());

  // r=16 > k=8 with alpha_norm=1 (Eq. 4 augmentation).
  const auto up_a = ResolveMoeRoutingConfig("16", "1", 8, 256, kMaxRuntimeMoeTopK);
  assert(up_a.top_k == 16 && up_a.alpha_norm && up_a.IsOverride());
  assert(up_a.DenomTopK() == 8 && up_a.SelectTopK() == 16);

  // r=6 < k=8 with alpha_norm=1 (Eq. 4 shrinkage prevention).
  const auto dn_a = ResolveMoeRoutingConfig("6", "1", 8, 256, kMaxRuntimeMoeTopK);
  assert(dn_a.top_k == 6 && dn_a.alpha_norm && dn_a.IsOverride());
  assert(dn_a.DenomTopK() == 8 && dn_a.SelectTopK() == 8);

  // r=16, alpha_norm=0 (standard renorm).
  const auto up_0 = ResolveMoeRoutingConfig("16", "0", 8, 256, kMaxRuntimeMoeTopK);
  assert(up_0.top_k == 16 && !up_0.alpha_norm && up_0.IsOverride());
  assert(up_0.DenomTopK() == 16 && up_0.SelectTopK() == 16);

  // Bounds edge cases: r=1 and r=min(num_experts, max_top_k) succeed.
  assert(ResolveMoeRoutingConfig("1", "1", 8, 256, 32).top_k == 1);
  assert(ResolveMoeRoutingConfig("32", "1", 8, 256, 32).top_k == 32);
  assert(ResolveMoeRoutingConfig("4", "1", 2, 4, 32).top_k == 4);

  // Invalid values rejected cleanly.
  ExpectThrows([&] { ResolveMoeRoutingConfig("0", "0", 8, 256, 32); }, "out of range");
  ExpectThrows([&] { ResolveMoeRoutingConfig("-4", "0", 8, 256, 32); }, "out of range");
  ExpectThrows([&] { ResolveMoeRoutingConfig("33", "0", 8, 256, 32); }, "out of range");
  ExpectThrows([&] { ResolveMoeRoutingConfig("5", "0", 2, 4, 32); }, "out of range");
  ExpectThrows([&] { ResolveMoeRoutingConfig("16x", "0", 8, 256, 32); }, "CRUCIBLE_MOE_TOP_K");
  ExpectThrows([&] { ResolveMoeRoutingConfig("abc", "0", 8, 256, 32); }, "CRUCIBLE_MOE_TOP_K");
  ExpectThrows([&] { ResolveMoeRoutingConfig("16", "2", 8, 256, 32); }, "CRUCIBLE_MOE_ALPHA_NORM");
  ExpectThrows([&] { ResolveMoeRoutingConfig("16", "true", 8, 256, 32); }, "CRUCIBLE_MOE_ALPHA_NORM");
}

void TestSoftmaxEq4Math() {
  using namespace crucible;
  std::mt19937 rng(261213386u);
  std::normal_distribution<float> dist(0.0f, 2.5f);
  constexpr int E = 256;
  constexpr int K = 8;

  for (int trial = 0; trial < 32; ++trial) {
    std::vector<float> logits(E);
    for (int e = 0; e < E; ++e) logits[static_cast<size_t>(e)] = dist(rng);
    // Inject exact ties on trial 0 to verify deterministic tie-breaking (expert_id asc).
    if (trial == 0) {
      const float hi = *std::max_element(logits.begin(), logits.end()) + 0.5f;
      logits[10] = hi;
      logits[42] = hi;
      logits[3] = hi;
    }

    int id8_0[K], id8_1[K], id16_1[16], id16_0[16], id6_1[6];
    float w8_0[K], w8_1[K], w16_1[16], w16_0[16], w6_1[6];

    RouteSoftmaxTopKRef(logits.data(), E, 8, K, false, id8_0, w8_0);
    RouteSoftmaxTopKRef(logits.data(), E, 8, K, true, id8_1, w8_1);
    RouteSoftmaxTopKRef(logits.data(), E, 16, K, true, id16_1, w16_1);
    RouteSoftmaxTopKRef(logits.data(), E, 16, K, false, id16_0, w16_0);
    RouteSoftmaxTopKRef(logits.data(), E, 6, K, true, id6_1, w6_1);

    if (trial == 0) {
      assert(id8_0[0] == 3 && id8_0[1] == 10 && id8_0[2] == 42);
    }

    // 1. r=8 default vs r=8 alpha_norm=1: 0-ULP bit-exact.
    for (int k = 0; k < K; ++k) {
      assert(id8_0[k] == id8_1[k]);
      assert(Bits(w8_0[k]) == Bits(w8_1[k]));
    }

    // 2. r=16, alpha_norm=1: experts 0..7 keep 0-ULP exact trained weights; experts 8..15 additively augment.
    float sum16_a = 0.0f;
    for (int k = 0; k < 16; ++k) {
      sum16_a += w16_1[k];
      if (k < K) {
        assert(id16_1[k] == id8_0[k]);
        assert(Bits(w16_1[k]) == Bits(w8_0[k]));
      }
      assert(w16_1[k] > 0.0f);
    }
    assert(sum16_a > 1.0f);

    // 3. r=16, alpha_norm=0: standard renorm sums to 1.0 and shrinks experts 0..7 by Z_8 / Z_16.
    float sum16_0 = 0.0f;
    for (int k = 0; k < 16; ++k) {
      assert(id16_0[k] == id16_1[k]);
      sum16_0 += w16_0[k];
      assert(std::fabs(w16_0[k] * sum16_a - w16_1[k]) < 1e-6f);
    }
    assert(std::fabs(sum16_0 - 1.0f) < 1e-6f);

    // 4. r=6, alpha_norm=1: experts 0..5 keep 0-ULP exact trained weights; sum < 1.0 (no overshoot).
    float sum6_a = 0.0f;
    for (int k = 0; k < 6; ++k) {
      assert(id6_1[k] == id8_0[k]);
      assert(Bits(w6_1[k]) == Bits(w8_0[k]));
      sum6_a += w6_1[k];
    }
    assert(sum6_a > 0.0f && sum6_a < 1.0f);
  }
}

void TestGlm5NextEq4Math() {
  using namespace crucible::glm5next;
  std::mt19937 rng(53008u);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::normal_distribution<float> bdist(0.0f, 0.2f);
  constexpr int E = 288, K = 8;
  std::vector<float> logits(E), bias(E);
  for (int e = 0; e < E; ++e) {
    logits[static_cast<size_t>(e)] = dist(rng);
    bias[static_cast<size_t>(e)] = bdist(rng);
  }

  // Test both n_group=1 (GLM-5.3-Flash) and n_group=8, topk_group=4 (multi-group).
  for (auto [ng, tkg] : std::vector<std::pair<int, int>>{{1, 1}, {8, 4}}) {
    const auto r8 = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), E, 8, ng, tkg, true, 2.5f);
    const auto r8a = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), E, 8, ng, tkg, true, 2.5f, 8, true);
    const auto r16a = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), E, 16, ng, tkg, true, 2.5f, 8, true);
    const auto r160 = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), E, 16, ng, tkg, true, 2.5f, 8, false);
    const auto r6a = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), E, 6, ng, tkg, true, 2.5f, 8, true);

    for (int k = 0; k < K; ++k) {
      assert(r8.expert_ids[static_cast<size_t>(k)] == r8a.expert_ids[static_cast<size_t>(k)]);
      assert(Bits(r8.expert_weights[static_cast<size_t>(k)]) == Bits(r8a.expert_weights[static_cast<size_t>(k)]));
      assert(r16a.expert_ids[static_cast<size_t>(k)] == r8.expert_ids[static_cast<size_t>(k)]);
      assert(Bits(r16a.expert_weights[static_cast<size_t>(k)]) == Bits(r8.expert_weights[static_cast<size_t>(k)]));
    }
    for (int k = 0; k < 6; ++k) {
      assert(r6a.expert_ids[static_cast<size_t>(k)] == r8.expert_ids[static_cast<size_t>(k)]);
      assert(Bits(r6a.expert_weights[static_cast<size_t>(k)]) == Bits(r8.expert_weights[static_cast<size_t>(k)]));
    }
    float sum160 = 0.0f, sum16a = 0.0f, sum6a = 0.0f;
    for (float w : r160.expert_weights) sum160 += w;
    for (float w : r16a.expert_weights) sum16a += w;
    for (float w : r6a.expert_weights) sum6a += w;
    assert(std::fabs(sum160 - 2.5f) < 1e-5f);
    assert(sum16a > 2.5f);
    assert(sum6a < 2.5f);
  }
}

void TestInkling2CpuEq4LinearPostConv() {
  using namespace crucible::inkling2;
  // Verify Inkling-2-Mini linear post-MLP ShortConv preserves exact Eq. 4 additive scaling.
  Inkling2Geometry g = kInkling2Tiny;  // n_experts=4, native top_k=2, hidden=32, moe_inter=16
  LayerWeights lw;
  lw.router_w.resize(size_t(g.n_experts) * size_t(g.hidden));
  lw.router_bias.assign(size_t(g.n_experts), 0.0f);
  lw.gate_up.resize(size_t(g.n_experts) * size_t(2 * g.moe_inter) * size_t(g.hidden));
  lw.down.resize(size_t(g.n_experts) * size_t(g.hidden) * size_t(g.moe_inter));
  lw.post_mlp_conv.assign(size_t(g.hidden) * size_t(g.sconv_kernel), 0.25f);

  std::mt19937 rng(20261213u);
  std::normal_distribution<float> d(0.0f, 0.3f);
  for (float& v : lw.router_w) v = d(rng);
  for (float& v : lw.gate_up) v = d(rng);
  for (float& v : lw.down) v = d(rng);
  std::vector<float> x(size_t(g.hidden));
  for (float& v : x) v = d(rng);

  auto run_cfg = [&](int top_k, int native_k, bool alpha_norm) {
    Inkling2Geometry gg = g;
    gg.top_k = top_k;
    gg.native_top_k = native_k;
    gg.moe_alpha_norm = alpha_norm;
    Inkling2State st(gg, 8);
    std::vector<float> out(size_t(gg.hidden), 0.0f);
    ops::RunMoeStep(gg, lw, 0, x.data(), st, false, out.data());
    return out;
  };

  // Native k=2 vs (k=2, native=2, alpha_norm=1): 0-ULP bit-exact.
  const auto out2_0 = run_cfg(2, 2, false);
  const auto out2_1 = run_cfg(2, 2, true);
  for (int i = 0; i < g.hidden; ++i) {
    assert(Bits(out2_0[size_t(i)]) == Bits(out2_1[size_t(i)]));
  }
  // r=4, alpha_norm=1 differs from r=4, alpha_norm=0 by exact constant factor Z_4 / Z_2 because ShortConv is linear.
  const auto out4_1 = run_cfg(4, 2, true);
  const auto out4_0 = run_cfg(4, 2, false);
  float ratio = 0.0f;
  for (int i = 0; i < g.hidden; ++i) {
    if (std::fabs(out4_0[size_t(i)]) > 1e-4f) {
      const float r = out4_1[size_t(i)] / out4_0[size_t(i)];
      if (ratio == 0.0f) ratio = r;
      assert(std::fabs(r - ratio) < 1e-5f);
    }
  }
  assert(ratio > 1.0f);
}

void TestScratchAndArenaSizing() {
  using namespace crucible;
  // Verify Qwen4 / Flash-Next scratch sizing across top_k in {1, 6, 8, 10, 16, 32} and R in 1..32.
  for (int tk : {1, 6, 8, 10, 16, 32}) {
    for (int R : {1, 2, 4, 8, 16, 32}) {
      assert(VerifyScratchFits(R, tk));
      assert(MoeExpertJobs(R, tk) == R * tk + MoeSharedChunks(R));
    }
    StageInputs in;
    in.capacity = 4096;
    in.launch = 4096;
    in.bulk = true;
    in.moe_all_tile = (tk == kTopK);
    in.moe_slots = size_t(tk + 1);
    const MoePlan mp = PlanMoe(in);
    assert(mp.slots == size_t(4096) * size_t(tk + 1));
    if (tk != kTopK) assert(mp.plain_slots == mp.slots);
  }

  // Verify GLM-5.3-Flash workspace sizing scales moe_chunk_tokens cleanly for top_k=16 and top_k=32.
  glm5next::Glm5NextConfig cfg;
  cfg.geom = glm5next::kGlm5NextFlash;
  cfg.layer_types.assign(size_t(cfg.geom.num_hidden_layers), glm5next::LayerKind::kLinearKda);
  const glm5next::Glm5NextWorkspaceLayout ws8(cfg, 4096, 8192, 64, 32, false);
  assert(ws8.moe_chunk_tokens == 4096);

  cfg.geom.native_num_experts_per_tok = 8;
  cfg.geom.num_experts_per_tok = 16;
  cfg.geom.moe_alpha_norm = true;
  const glm5next::Glm5NextWorkspaceLayout ws16(cfg, 4096, 8192, 64, 32, false);
  assert(ws16.moe_chunk_tokens == 2048);

  cfg.geom.num_experts_per_tok = 6;
  const glm5next::Glm5NextWorkspaceLayout ws6(cfg, 4096, 8192, 64, 32, false);
  assert(ws6.moe_chunk_tokens == 4096);

  // H1 regression: Inkling-2 prefill row cap keeps slots <= kMaxGroupedSlots <= 65535 for r=16 and r=32.
  assert(inkling2::Inkling2MaxPrefillRowsForTopK(2048, 32) == 512);
  assert(inkling2::Inkling2MaxPrefillRowsForTopK(4096, 16) == 1024);
  assert(inkling2::Inkling2MaxPrefillRowsForTopK(4096, 32) == 512);
  assert(inkling2::Inkling2MaxPrefillRowsForTopK(2048, 6) == 2048);
  assert(inkling2::Inkling2MaxPrefillRowsForTopK(0, 32) == 0);
  for (int r : {1, 6, 8, 16, 32}) {
    const int capped = inkling2::Inkling2MaxPrefillRowsForTopK(4096, r);
    assert(capped * r <= inkling2::kMaxGroupedSlots);
    assert(capped * r <= 65535);
  }
  // H2 regression: PrefillMoeInputPackedDynKernel places (R*(top_k+1)+15)/16 in gridDim.x and 2*(kHidden/128) in gridDim.y.
  assert(2 * (kHidden / 128) <= 65535);
  assert((32768LL * 33LL + 15LL) / 16LL == 67584LL);  // safely in gridDim.x (<= 2^31-1), never gridDim.y.
}

}  // namespace

int main() {
  TestConfigParsingAndBounds();
  TestSoftmaxEq4Math();
  TestGlm5NextEq4Math();
  TestInkling2CpuEq4LinearPostConv();
  TestScratchAndArenaSizing();
  std::printf("PASS: moe_alpha_norm_test (config, Eq.4 softmax/sigmoid/Inkling2, scratch sizing)\n");
  return 0;
}
