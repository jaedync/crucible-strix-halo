// Pure-host C++20 unit test for Inkling-2-Mini visit-indexed post-ShortConv gated ablation
// (crucible.ablate.4) through engine/model/inkling2/cpu_forward.h and HostFamilyAblation.
// Covers:
//  1. 0-ULP stock invariance for w=0 and non-firing high-threshold detectors.
//  2. Visit-index independence across all 3 loop passes of the same physical layer (app 2, 6, 10 on Tiny).
//  3. Post-ShortConv conv-ring invariance (conv_attn / conv_mlp histories stay 0-ULP stock) vs pre-ShortConv.
//  4. Prefill vs cached incremental decode equivalence under gated post-ShortConv ablation (FP32 and BF16).
//  5. Selective per-token detector gating vs d==nullptr ungated fallback + SHA-256 tenant isolation.
#include "../engine/ffi/inkling2_backend.h"
#include "../engine/layers/ablation_core.h"
#include "../engine/model/inkling2/cpu_forward.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace crucible::inkling2;

namespace {

Inkling2Weights MakeSyntheticWeights(const Inkling2Geometry& g, uint32_t seed = 20261223u) {
  std::mt19937 rng(seed);
  auto fill = [&](std::vector<float>& v, size_t n, float scale) {
    v.resize(n);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) x = dist(rng);
  };
  auto fill_ones = [&](std::vector<float>& v, size_t n, float jitter) {
    v.resize(n);
    std::normal_distribution<float> dist(1.0f, jitter);
    for (float& x : v) x = dist(rng);
  };

  Inkling2Weights w;
  w.geom = g;
  const size_t d = size_t(g.hidden);
  const size_t q_dim = size_t(g.q_heads * g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads * g.head_dim);
  const size_t r_dim = size_t(g.q_heads * g.d_rel);

  fill(w.embed, size_t(g.vocab) * d, 0.25f);
  fill_ones(w.embed_norm, d, 0.1f);
  fill_ones(w.final_norm, d, 0.1f);
  fill(w.output_query, d, 0.15f);
  if (g.loop_passes > 1) fill(w.message_query, size_t(g.LoopLen()) * 4 * d, 0.15f);
  fill(w.unembed, size_t(g.unpadded_vocab) * d, 0.12f);

  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    LayerWeights& lw = w.layers[size_t(l)];
    lw.is_full = g.IsFullAttn(l);
    lw.is_loop = g.IsLoopLayer(l);
    fill(lw.mlp_query, d, 0.15f);
    if (l > 0) fill(lw.attn_query, lw.is_full ? 3 * d : d, 0.15f);
    if (lw.is_full) {
      fill_ones(lw.q_input_norm, d, 0.1f);
      fill_ones(lw.k_input_norm, d, 0.1f);
      fill_ones(lw.v_input_norm, d, 0.1f);
      fill(lw.k_sconv_w, size_t(g.sconv_kernel) * kv_dim, 0.2f);
      fill(lw.k_sconv_dyn, size_t(g.kv_heads * g.sconv_kernel) * d, 0.1f);
      fill(lw.v_sconv_w, size_t(g.sconv_kernel) * kv_dim, 0.2f);
      fill(lw.v_sconv_dyn, size_t(g.kv_heads * g.sconv_kernel) * d, 0.1f);
    } else {
      fill_ones(lw.input_norm, d, 0.1f);
      fill(lw.k_sconv_w, kv_dim * size_t(g.sconv_kernel), 0.2f);
      fill(lw.v_sconv_w, kv_dim * size_t(g.sconv_kernel), 0.2f);
    }
    fill_ones(lw.mlp_norm, d, 0.1f);
    fill(lw.wq, q_dim * d, 0.15f);
    fill(lw.wk, kv_dim * d, 0.15f);
    fill(lw.wv, kv_dim * d, 0.15f);
    fill(lw.wo, d * q_dim, 0.15f);
    fill(lw.gate_attn, q_dim * d, 0.15f);
    fill(lw.wr, r_dim * d, 0.15f);
    fill(lw.sink_proj, size_t(g.q_heads) * d, 0.15f);
    fill_ones(lw.q_clip_s, q_dim, 0.1f);
    fill_ones(lw.rel_clip_s, r_dim, 0.1f);
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    fill(lw.rel_proj, size_t(g.d_rel * rel_ext), 0.15f);
    fill(lw.post_attn_conv, d * size_t(g.sconv_kernel), 0.2f);
    fill(lw.post_mlp_conv, d * size_t(g.sconv_kernel), 0.2f);
    fill(lw.router_w, size_t(g.n_experts) * d, 0.2f);
    fill(lw.router_bias, size_t(g.n_experts), 0.05f);
    fill(lw.gate_up, size_t(g.n_experts) * size_t(2 * g.moe_inter) * d, 0.12f);
    fill(lw.down, size_t(g.n_experts) * d * size_t(g.moe_inter), 0.12f);
    if (lw.is_loop) {
      auto fill_ctrl = [&](MessageGateWeights& mg) {
        fill(mg.down, size_t(g.loop_gate_rank) * 2 * d, 0.12f);
        fill(mg.gain, d * size_t(g.loop_gate_rank), 0.12f);
        fill(mg.forget, d * size_t(g.loop_gate_rank), 0.12f);
      };
      fill_ctrl(lw.ctrl_q);
      fill_ctrl(lw.ctrl_k);
      fill_ctrl(lw.ctrl_v);
      fill_ctrl(lw.ctrl_mlp);
    }
  }
  return w;
}

std::vector<float> UnitVec(int n, uint32_t seed) {
  std::vector<float> v(static_cast<size_t>(n));
  double s = 0.0;
  uint32_t x = seed * 2654435761u + 1u;
  for (float& f : v) {
    x = x * 1664525u + 1013904223u;
    f = float(x >> 8) / float(1u << 24) - 0.5f;
    s += double(f) * double(f);
  }
  for (float& f : v) f = float(double(f) / std::sqrt(s));
  return v;
}

float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

crucible::GatedAblationSite MakeSite(int idx, crucible::AblationKind kind, int hidden, uint32_t seed, float w,
                                     float c, float t, bool with_det, bool clamp = true) {
  crucible::GatedAblationSite s;
  s.index = idx;
  s.mlp = (kind == crucible::AblationKind::kMlp || kind == crucible::AblationKind::kPostMlp);
  s.kind = kind;
  s.r = UnitVec(hidden, seed);
  if (with_det) {
    s.d = UnitVec(hidden, seed + 500u);
    for (float& x : s.d) x *= 4.0f;
  }
  s.weight = w;
  s.offset = c;
  s.threshold = with_det ? t : 0.0f;
  s.clamp_positive = clamp;
  return s;
}

void TestStockInvarianceAndVisitIndependence() {
  const auto& g = kInkling2Tiny;  // 8 physical layers, 16 logical visits (loop 2..5 x 3 passes)
  assert(g.LogicalApps() == 16);
  const Inkling2Weights w = MakeSyntheticWeights(g, 1111u);
  const std::vector<int> prompt = {1, 4, 7, 11};

  const auto stock_logits = ForwardTokens(w, prompt, nullptr, true);

  // 1a. Weight == 0 across all 16 visits must be 0-ULP identical to stock.
  {
    crucible::AblationSet set;
    set.format = "crucible.ablate.4";
    set.visit_indexed = true;
    for (int v = 0; v < g.LogicalApps(); ++v) {
      set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostAttn, g.hidden, uint32_t(10 + v), 0.0f, 0.0f, -10.0f, true));
      set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostMlp, g.hidden, uint32_t(50 + v), 0.0f, 0.0f, -10.0f, true));
    }
    const auto hab = crucible::HostFamilyAblation::FromSet(set, g.layers, g.hidden, g.LogicalApps());
    const auto got = ForwardTokens(w, prompt, nullptr, true, nullptr, &hab);
    assert(std::memcmp(stock_logits.data(), got.data(), stock_logits.size() * sizeof(float)) == 0);
  }

  // 1b. Non-firing detector (threshold = +500) with strong weight must be 0-ULP identical to stock.
  {
    crucible::AblationSet set;
    set.format = "crucible.ablate.4";
    set.visit_indexed = true;
    for (int v = 0; v < g.LogicalApps(); ++v) {
      set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostAttn, g.hidden, uint32_t(10 + v), 2.0f, -5.0f, 500.0f, true));
      set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostMlp, g.hidden, uint32_t(50 + v), 2.0f, -5.0f, 500.0f, true));
    }
    const auto hab = crucible::HostFamilyAblation::FromSet(set, g.layers, g.hidden, g.LogicalApps());
    const auto got = ForwardTokens(w, prompt, nullptr, true, nullptr, &hab);
    assert(std::memcmp(stock_logits.data(), got.data(), stock_logits.size() * sizeof(float)) == 0);
  }

  // 2. Visit independence: physical layer 2 executes at app = 2 (pass 0), 6 (pass 1), 10 (pass 2).
  // Editing only visit 6 must leave apps 0..5 bit-identical to stock and differ from editing visit 2 or 10.
  std::vector<std::vector<float>> stock_apps(size_t(g.LogicalApps()));
  (void)ForwardTokens(w, prompt, nullptr, false, [&](int app, const std::vector<float>& buf) {
    stock_apps[size_t(app)] = buf;
  });

  auto run_single_visit = [&](int visit_idx, std::vector<std::vector<float>>& apps_out) {
    crucible::AblationSet set;
    set.format = "crucible.ablate.4";
    set.visit_indexed = true;
    set.gated_sites.push_back(MakeSite(visit_idx, crucible::AblationKind::kPostAttn, g.hidden, 201u, 1.6f, -2.0f, 0.0f, false));
    set.gated_sites.push_back(MakeSite(visit_idx, crucible::AblationKind::kPostMlp, g.hidden, 202u, 1.8f, -2.0f, 0.0f, false));
    const auto hab = crucible::HostFamilyAblation::FromSet(set, g.layers, g.hidden, g.LogicalApps());
    apps_out.resize(size_t(g.LogicalApps()));
    return ForwardTokens(
        w, prompt, nullptr, false, [&](int app, const std::vector<float>& buf) { apps_out[size_t(app)] = buf; }, &hab);
  };
  std::vector<std::vector<float>> apps2, apps6, apps10;
  const auto l2 = run_single_visit(2, apps2);
  const auto l6 = run_single_visit(6, apps6);
  const auto l10 = run_single_visit(10, apps10);

  for (int a = 0; a < 6; ++a) {
    assert(std::memcmp(stock_apps[size_t(a)].data(), apps6[size_t(a)].data(), stock_apps[size_t(a)].size() * sizeof(float)) == 0);
  }
  assert(MaxDiff(stock_apps[6], apps6[6]) > 1e-3f);
  for (int a = 0; a < 10; ++a) {
    assert(std::memcmp(stock_apps[size_t(a)].data(), apps10[size_t(a)].data(), stock_apps[size_t(a)].size() * sizeof(float)) == 0);
  }
  assert(MaxDiff(stock_apps[10], apps10[10]) > 1e-3f);
  assert(MaxDiff(l2, l6) > 1e-3f && MaxDiff(l6, l10) > 1e-3f && MaxDiff(l2, l10) > 1e-3f);
}

void TestPostShortConvRingInvarianceAndPrefillDecodeParity() {
  const auto& g = kInkling2Tiny;
  const Inkling2Weights w = MakeSyntheticWeights(g, 2222u);
  const std::vector<int> prompt = {2, 5, 9, 13};

  // 3a. Post-ShortConv attn at visit 0 leaves conv_attn[0] 0-ULP identical to stock after token 0,
  //     while pre-ShortConv attn mutates conv_attn[0].
  Inkling2State st_stock(g, 16), st_post_a(g, 16), st_pre_a(g, 16);
  const auto l_stock_0 = ForwardTokens(w, {prompt[0]}, &st_stock, false);

  crucible::AblationSet post_a_set;
  post_a_set.format = "crucible.ablate.4";
  post_a_set.visit_indexed = true;
  post_a_set.gated_sites.push_back(MakeSite(0, crucible::AblationKind::kPostAttn, g.hidden, 301u, 1.5f, -3.0f, 0.0f, false));
  const auto hab_post_a = crucible::HostFamilyAblation::FromSet(post_a_set, g.layers, g.hidden, g.LogicalApps());
  const auto l_post_a = ForwardTokens(w, {prompt[0]}, &st_post_a, false, nullptr, &hab_post_a);
  assert(MaxDiff(l_stock_0, l_post_a) > 1e-3f);
  assert(st_stock.conv_attn[0].buf == st_post_a.conv_attn[0].buf);

  crucible::AblationSet pre_a_set;
  pre_a_set.format = "crucible.ablate.4";
  pre_a_set.visit_indexed = true;
  pre_a_set.gated_sites.push_back(MakeSite(0, crucible::AblationKind::kAttn, g.hidden, 301u, 1.5f, -3.0f, 0.0f, false));
  const auto hab_pre_a = crucible::HostFamilyAblation::FromSet(pre_a_set, g.layers, g.hidden, g.LogicalApps());
  (void)ForwardTokens(w, {prompt[0]}, &st_pre_a, false, nullptr, &hab_pre_a);
  assert(MaxDiff(st_stock.conv_attn[0].buf, st_pre_a.conv_attn[0].buf) > 1e-3f);

  // 3b. Post-ShortConv mlp at visit 0 leaves both conv_attn[0] and conv_mlp[0] 0-ULP identical to stock,
  //     while pre-ShortConv mlp mutates conv_mlp[0].
  Inkling2State st_post_m(g, 16), st_pre_m(g, 16);
  crucible::AblationSet post_m_set;
  post_m_set.format = "crucible.ablate.4";
  post_m_set.visit_indexed = true;
  post_m_set.gated_sites.push_back(MakeSite(0, crucible::AblationKind::kPostMlp, g.hidden, 302u, 1.7f, -3.0f, 0.0f, false));
  const auto hab_post_m = crucible::HostFamilyAblation::FromSet(post_m_set, g.layers, g.hidden, g.LogicalApps());
  const auto l_post_m = ForwardTokens(w, {prompt[0]}, &st_post_m, false, nullptr, &hab_post_m);
  assert(MaxDiff(l_stock_0, l_post_m) > 1e-3f);
  assert(st_stock.conv_attn[0].buf == st_post_m.conv_attn[0].buf);
  assert(st_stock.conv_mlp[0].buf == st_post_m.conv_mlp[0].buf);

  crucible::AblationSet pre_m_set;
  pre_m_set.format = "crucible.ablate.4";
  pre_m_set.visit_indexed = true;
  pre_m_set.gated_sites.push_back(MakeSite(0, crucible::AblationKind::kMlp, g.hidden, 302u, 1.7f, -3.0f, 0.0f, false));
  const auto hab_pre_m = crucible::HostFamilyAblation::FromSet(pre_m_set, g.layers, g.hidden, g.LogicalApps());
  (void)ForwardTokens(w, {prompt[0]}, &st_pre_m, false, nullptr, &hab_pre_m);
  assert(MaxDiff(st_stock.conv_mlp[0].buf, st_pre_m.conv_mlp[0].buf) > 1e-3f);

  // 4. Prefill vs incremental cached single-token decode equivalence (both FP32 and BF16 rounding).
  crucible::AblationSet full_set;
  full_set.format = "crucible.ablate.4";
  full_set.visit_indexed = true;
  for (int v : {0, 2, 6, 10, 15}) {
    full_set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostAttn, g.hidden, uint32_t(400 + v), 1.3f, -0.2f, -0.5f, true));
    full_set.gated_sites.push_back(MakeSite(v, crucible::AblationKind::kPostMlp, g.hidden, uint32_t(500 + v), 1.9f, 0.1f, 0.0f, false));
  }
  const auto hab_full = crucible::HostFamilyAblation::FromSet(full_set, g.layers, g.hidden, g.LogicalApps());
  for (bool bf16 : {false, true}) {
    Inkling2State st_bulk(g, 16), st_step(g, 16);
    const auto bulk = ForwardTokens(w, prompt, &st_bulk, bf16, nullptr, &hab_full);
    std::vector<float> stepped;
    for (int tok : prompt) {
      const auto one = ForwardTokens(w, {tok}, &st_step, bf16, nullptr, &hab_full);
      stepped.insert(stepped.end(), one.begin(), one.end());
    }
    assert(std::memcmp(bulk.data(), stepped.data(), bulk.size() * sizeof(float)) == 0);
  }
}

void TestSelectiveDetectorAndTenantIsolation() {
  const auto& g = kInkling2Tiny;
  const Inkling2Weights w = MakeSyntheticWeights(g, 3333u);

  // Capture visit-0 post-attn outputs for tokens 3 and 8 via a probe site on visit 0:
  // Use app-0 residual directly: pick detector d = unit direction of token 3's residual so dot(d, y_tok3) > dot(d, y_tok8)
  // or opposite sign; verify gated matches ungated on firing token and matches stock 0-ULP on non-firing token.
  const auto d_probe = UnitVec(g.hidden, 777u);
  // Find two tokens whose visit-0 post-attn output dot(d_probe, y) differs cleanly by testing app-0 states.
  auto stock_tok = [&](int tok) { return ForwardTokens(w, {tok}, nullptr, false); };

  // Directly construct a detector threshold right between two tokens' visit-0 output projections.
  // Compute visit-0 post-attn outputs explicitly via RunAttentionStep on tok=3 and tok=8.
  auto visit0_attn_out = [&](int tok) {
    Inkling2State st(g, 4);
    std::vector<float> h(size_t(g.hidden));
    ApplyEmbedNormF32(w.embed.data() + size_t(tok) * size_t(g.hidden), w.embed_norm.data(), g.hidden, g.rms_norm_eps,
                      h.data());
    std::vector<float> q_in(size_t(g.hidden));
    ops::RmsNorm(h.data(), w.layers[0].input_norm.data(), g.hidden, g.rms_norm_eps, q_in.data());
    std::vector<float> out(size_t(g.hidden));
    ops::RunAttentionStep(g, w.layers[0], 0, 0, q_in.data(), q_in.data(), q_in.data(), st, false, out.data());
    return out;
  };
  const auto y3 = visit0_attn_out(3);
  const auto y8 = visit0_attn_out(8);
  std::vector<float> diff_d(size_t(g.hidden));
  for (int i = 0; i < g.hidden; ++i) diff_d[size_t(i)] = y3[size_t(i)] - y8[size_t(i)];
  const float dot3 = crucible::AblationDotRefDyn(y3.data(), diff_d.data(), g.hidden);
  const float dot8 = crucible::AblationDotRefDyn(y8.data(), diff_d.data(), g.hidden);
  assert(dot3 > dot8 + 1e-4f);
  const float mid_t = 0.5f * (dot3 + dot8);

  const auto r0 = UnitVec(g.hidden, 888u);
  crucible::AblationSet gated_set, ungated_set;
  gated_set.format = ungated_set.format = "crucible.ablate.4";
  gated_set.visit_indexed = ungated_set.visit_indexed = true;
  gated_set.gated_sites.push_back({0, false, crucible::AblationKind::kPostAttn, r0, diff_d, 1.5f, -5.0f, mid_t, true});
  ungated_set.gated_sites.push_back({0, false, crucible::AblationKind::kPostAttn, r0, {}, 1.5f, -5.0f, 0.0f, true});
  const auto h_gated = crucible::HostFamilyAblation::FromSet(gated_set, g.layers, g.hidden, g.LogicalApps());
  const auto h_ungated = crucible::HostFamilyAblation::FromSet(ungated_set, g.layers, g.hidden, g.LogicalApps());

  // Token 3 fires: gated == ungated (0-ULP) and differs from stock.
  const auto l3_stock = stock_tok(3);
  const auto l3_gated = ForwardTokens(w, {3}, nullptr, false, nullptr, &h_gated);
  const auto l3_ungated = ForwardTokens(w, {3}, nullptr, false, nullptr, &h_ungated);
  assert(std::memcmp(l3_gated.data(), l3_ungated.data(), l3_gated.size() * sizeof(float)) == 0);
  assert(MaxDiff(l3_stock, l3_gated) > 1e-3f);

  // Token 8 does not fire: gated == stock (0-ULP) while ungated differs from stock.
  const auto l8_stock = stock_tok(8);
  const auto l8_gated = ForwardTokens(w, {8}, nullptr, false, nullptr, &h_gated);
  const auto l8_ungated = ForwardTokens(w, {8}, nullptr, false, nullptr, &h_ungated);
  assert(std::memcmp(l8_stock.data(), l8_gated.data(), l8_stock.size() * sizeof(float)) == 0);
  assert(MaxDiff(l8_stock, l8_ungated) > 1e-3f);

  // SHA-256 tenant isolation check for Inkling-2-Mini serve protocol.
  setenv("CRUCIBLE_ABLATE_MODE", "request", 1);
  const auto req_stock = crucible::ffi::inkling2::ParseInkling2ServeRequest(R"({"ids":[1,2],"max_tokens":4})", 40);
  const auto req_abl =
      crucible::ffi::inkling2::ParseInkling2ServeRequest(R"({"ids":[1,2],"max_tokens":4,"ablate":1})", 40);
  assert(!req_stock.ablate && req_abl.ablate);
  assert(req_abl.tenant == crucible::AblatedTenant(req_stock.tenant));
  assert(req_abl.tenant != req_stock.tenant);
  unsetenv("CRUCIBLE_ABLATE_MODE");
}

}  // namespace

int main(int argc, char** argv) {
  TestStockInvarianceAndVisitIndependence();
  TestPostShortConvRingInvarianceAndPrefillDecodeParity();
  TestSelectiveDetectorAndTenantIsolation();
  const crucible::AblationGeometry mini_geom{kInkling2Mini.layers, kInkling2Mini.hidden, 0, false, "inkling2",
                                             kInkling2Mini.LogicalApps(), true, true};
  for (int i = 1; i < argc; ++i) {
    const auto set = crucible::LoadFamilyAblationFile(argv[i], mini_geom);
    size_t dets = 0;
    for (const auto& s : set.gated_sites) dets += s.HasDetector() ? 1u : 0u;
    std::printf("validated %s: format=%s visit_indexed=%d sites=%zu detectors=%zu sha256=%s\n",
                argv[i], set.format.c_str(), int(set.visit_indexed), set.TotalSites(), dets, set.sha256.c_str());
  }
  std::puts("inkling2_gated_ablation_test: ok");
  return 0;
}
