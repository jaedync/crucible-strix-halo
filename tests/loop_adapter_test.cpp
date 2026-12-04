// CPU unit tests for engine/layers/loop_adapter.h, engine/runtime/loop_request.h,
// and Architecture 3 AddonPipeline / BF16 GDN compatibility.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "../engine/layers/gdn_state_bf16.h"
#include "../engine/layers/loop_adapter.h"
#include "../engine/runtime/addon_pipeline.h"
#include "../engine/runtime/layer_loop.h"
#include "../engine/runtime/loop_request.h"

namespace {

using namespace crucible;

void WriteSyntheticSafetensors(
    const std::filesystem::path& path,
    const std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>>& items) {
  std::string hdr = "{\"__metadata__\":{\"format\":\"alesha-v3\"}";
  uint64_t off = 0;
  for (const auto& [name, spec] : items) {
    const uint64_t bytes = spec.second.size() * sizeof(float);
    hdr += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t i = 0; i < spec.first.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(spec.first[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  hdr += "}";
  std::ofstream f(path, std::ios::binary);
  assert(f.good());
  const uint64_t hlen = hdr.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hdr.data(), (std::streamsize)hlen);
  for (const auto& [name, spec] : items) {
    f.write(reinterpret_cast<const char*>(spec.second.data()),
            (std::streamsize)(spec.second.size() * sizeof(float)));
  }
  assert(f.good());
}

void TestExl3RotationIdentity() {
  const int rank = 4, dim = 256;
  std::vector<float> a((size_t)rank * dim), x((size_t)dim), suh((size_t)dim);
  for (int i = 0; i < rank * dim; ++i) a[(size_t)i] = std::sin(float(i) * 0.13f) * 0.1f;
  for (int i = 0; i < dim; ++i) {
    x[(size_t)i] = std::cos(float(i) * 0.07f);
    suh[(size_t)i] = (i % 3 == 0) ? -1.0f : 1.0f;
  }
  const auto a_rot = RotateLoraAForExl3Xh(a, rank, dim, suh.data());

  // Compute xh = Wht128(x * suh) / sqrt(128).
  constexpr float kNorm = 0.08838834764831845f;
  std::vector<float> xh((size_t)dim);
  for (int b0 = 0; b0 < dim; b0 += 128) {
    float buf[128];
    for (int i = 0; i < 128; ++i) buf[i] = x[(size_t)(b0 + i)] * suh[(size_t)(b0 + i)];
    for (int stride = 1; stride < 128; stride <<= 1)
      for (int base = 0; base < 128; base += stride * 2)
        for (int i = 0; i < stride; ++i) {
          const float u = buf[base + i], v = buf[base + i + stride];
          buf[base + i] = u + v;
          buf[base + i + stride] = u - v;
        }
    for (int i = 0; i < 128; ++i) xh[(size_t)(b0 + i)] = buf[i] * kNorm;
  }

  for (int r = 0; r < rank; ++r) {
    float direct = 0.f, rotated = 0.f;
    for (int i = 0; i < dim; ++i) {
      direct += a[(size_t)r * dim + (size_t)i] * x[(size_t)i];
      rotated += a_rot[(size_t)r * dim + (size_t)i] * xh[(size_t)i];
    }
    assert(std::fabs(direct - rotated) < 1e-4f);
  }
}

void TestTenantStateLayerAndScheduleParity() {
  StateTenant base{};
  base[0] = 0x42;
  assert(LoopedTenant(base, 0) == base);
  std::set<StateTenant> seen{base};
  for (int t = 1; t <= kAddonMaxLoopPasses; ++t) {
    AddonSet::Spec loop_only;
    loop_only.loop_passes = t;
    const AddonSet addons = AddonSet::Make(loop_only);
    const StateTenant derived = DeriveAddonTenant(base, addons);
    assert(derived == LoopedTenant(base, t));
    assert(seen.insert(derived).second);

    // Combined loop + ablate is distinct from stock, ablate-only, and loop-only.
    AddonSet::Spec both;
    both.loop_passes = t;
    both.ablate = true;
    const StateTenant both_tenant = DeriveAddonTenant(base, AddonSet::Make(both));
    assert(seen.insert(both_tenant).second);
  }

  // LoopStateLayer matches AddonLoopStateLayer across all extra passes p=1..7.
  for (int p = 1; p < kAddonMaxLoopPasses; ++p) {
    for (int l = 16; l < 32; ++l) {
      assert(LoopStateLayer(l, p) == AddonLoopStateLayer(l, p));
    }
  }
  assert(LoopStateLayer(16, 0) == 16);
  assert(LoopStateLayer(16, 1) == 64);
  assert(LoopStateLayer(31, 1) == 79);
  assert(LoopStateLayer(16, 2) == 80);

  // Verify extra GDN/QSA layer counts across T=2..8 and BF16 conversion batch coverage.
  for (int total_passes = 2; total_passes <= kAddonMaxLoopPasses; ++total_passes) {
    const int extra_passes = total_passes - 1;
    const auto extra = LoopExtraStateLayers(extra_passes, 16, 32);
    assert((int)extra.size() == extra_passes * 16);
    int qsa = 0, gdn = 0;
    for (const auto& [id, is_q] : extra) {
      assert(id >= kLoopStateBase);
      if (is_q) ++qsa;
      else ++gdn;
    }
    assert(qsa == extra_passes * 4 && gdn == extra_passes * 12);
    // Total GDN states = 36 base + extra_gdn; BF16 converter chunks by 64 layers safely up to T=8 (120 layers).
    const int total_gdn = 36 + gdn;
    assert(total_gdn <= 120);
  }

  // Verify RunTrunkLooped visits the exact same logical steps as AddonPipeline::LayerScheduleHook::BuildSteps.
  for (int passes : {1, 2, 3, 4}) {
    AddonSet::Spec spec;
    spec.loop_passes = passes;
    const auto pipe = AddonPipeline::Compile(AddonSet::Make(spec));
    const auto expected = pipe.layer_schedule().BuildSteps();
    std::vector<std::pair<int, int>> visited;
    int anchors = 0, mprevs = 0, ws_entries = 0, mixers = 0, post_cores = 0;
    RunTrunkLooped(
        passes, 16, 32, kLayers,
        [](int) {},
        [&](int l, int p) { visited.emplace_back(l, p); },
        [](int) {},
        [&]() { ++anchors; },
        [&]() { ++mprevs; },
        [&](int) { ++ws_entries; },
        [&](int, int) { ++mixers; },
        [&]() { ++post_cores; });
    assert(visited.size() == expected.size());
    for (size_t i = 0; i < visited.size(); ++i) {
      assert(visited[i].first == expected[i].physical_layer);
      assert(visited[i].second == expected[i].pass);
    }
    assert(anchors == (passes >= 2 ? 1 : 0));
    assert(ws_entries == (passes >= 2 ? passes - 1 : 0));
    assert(mixers == (passes >= 2 ? (passes - 1) * 16 : 0));
    assert(post_cores == (passes >= 2 ? 1 : 0));
    assert(mprevs == (passes >= 2 ? passes - 1 : 0));
  }
}

void TestLoopSwitchParsingAndCapabilities() {
  assert(!ParseLoopAdapterSwitch(nullptr).enabled);
  assert(!ParseLoopAdapterSwitch("").enabled);

  {
    const auto sw = ParseLoopAdapterSwitch("/tmp/adapter.safetensors");
    assert(sw.enabled && sw.path == "/tmp/adapter.safetensors");
    assert(!sw.request_mode && sw.max_passes == 2 && sw.cd_omega == 0.0f);
    assert(LoopAdapterSwitchPath("/tmp/adapter.safetensors") == "/tmp/adapter.safetensors");
  }
  {
    const auto sw = ParseLoopAdapterSwitch("/tmp/adapter.safetensors,mode=request,passes=6,omega=0.15");
    assert(sw.enabled && sw.path == "/tmp/adapter.safetensors");
    assert(sw.request_mode && sw.max_passes == 6 && std::fabs(sw.cd_omega - 0.15f) < 1e-6f);
    assert(LoopAdapterSwitchPath("/tmp/adapter.safetensors,mode=request,passes=6") == "/tmp/adapter.safetensors");
  }
  {
    const auto sw = ParseLoopAdapterSwitch("/tmp/adapter.safetensors,request,passes=8");
    assert(sw.enabled && sw.request_mode && sw.max_passes == 8);
  }
  {
    const auto sw = ParseLoopAdapterSwitch("/tmp/adapter.safetensors,mode=all,passes=3,omega=-0.1");
    assert(sw.enabled && !sw.request_mode && sw.max_passes == 3 && std::fabs(sw.cd_omega + 0.1f) < 1e-6f);
  }

  auto expect_bad = [](const char* raw) {
    bool threw = false;
    try {
      (void)ParseLoopAdapterSwitch(raw);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  };
  expect_bad(",mode=request");
  expect_bad("/tmp/a.safetensors,");
  expect_bad("/tmp/a.safetensors,passes=1");
  expect_bad("/tmp/a.safetensors,passes=9");
  expect_bad("/tmp/a.safetensors,passes=abc");
  expect_bad("/tmp/a.safetensors,omega=nan");
  expect_bad("/tmp/a.safetensors,omega=inf");
  expect_bad("/tmp/a.safetensors,mode=request,request");
  expect_bad("/tmp/a.safetensors,passes=2,passes=3");
  expect_bad("/tmp/a.safetensors,unknown=1");

  // EngineAddonCapabilities: combined ablate + loop T=1..4 supported; T=5, named IDs, LoRA, steer rejected.
  EngineAddonCapabilities caps;
  caps.ablate_request = true;
  caps.loop_request = true;
  caps.loop_max_passes = 4;

  assert(caps.Supports(AddonSet::Stock()));
  assert(caps.SupportsLoopPasses(0));
  assert(caps.SupportsLoopPasses(1));
  assert(caps.SupportsLoopPasses(4));
  assert(!caps.SupportsLoopPasses(5));
  assert(!caps.SupportsLoopPasses(-1));

  AddonSet::Spec comb;
  comb.ablate = true;
  comb.loop_passes = 4;
  assert(caps.Supports(AddonSet::Make(comb)));

  comb.loop_passes = 5;
  assert(!caps.Supports(AddonSet::Make(comb)));

  AddonSet::Spec named_loop;
  named_loop.loop_passes = 2;
  named_loop.loop_id = "alt";
  assert(!caps.Supports(AddonSet::Make(named_loop)));

  AddonSet::Spec lora_spec;
  lora_spec.lora_ids = {"math"};
  assert(!caps.Supports(AddonSet::Make(lora_spec)));

  EngineAddonCapabilities loop_only_caps;
  loop_only_caps.ablate_request = false;
  loop_only_caps.loop_request = true;
  loop_only_caps.loop_max_passes = 4;
  AddonSet::Spec abl_loop;
  abl_loop.ablate = true;
  abl_loop.loop_passes = 2;
  assert(!loop_only_caps.Supports(AddonSet::Make(abl_loop)));
  abl_loop.ablate = false;
  assert(loop_only_caps.Supports(AddonSet::Make(abl_loop)));
}

void TestSyntheticLoadAndRefs() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_loop_adapter_test";
  fs::create_directories(dir);
  const fs::path st = dir / "mini.safetensors";
  const fs::path js = dir / "mini.json";
  {
    std::ofstream jf(js);
    jf << R"({"T_max":9,"loop_config":{"core_start":16,"core_end":17,"coda_lora_layers":1,"lora_alpha":32.0,"per_pass_conditioning":true,"mode":"gated_workspace"}})";
  }
  std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>> items;
  auto add = [&](const std::string& n, std::vector<int64_t> sh, float val) {
    size_t sz = 1;
    for (auto d : sh) sz *= (size_t)d;
    items.push_back({n, {std::move(sh), std::vector<float>(sz, val)}});
  };
  auto add_rows = [&](const std::string& n, std::vector<int64_t> sh, const std::vector<float>& row_vals) {
    assert(sh.size() == 2 && (size_t)sh[0] == row_vals.size());
    const size_t cols = (size_t)sh[1];
    std::vector<float> buf((size_t)sh[0] * cols);
    for (int64_t r = 0; r < sh[0]; ++r) {
      std::fill(buf.begin() + (size_t)r * cols, buf.begin() + (size_t)(r + 1) * cols, row_vals[(size_t)r]);
    }
    items.push_back({n, {std::move(sh), std::move(buf)}});
  };
  add("workspace_entry.norm_s.weight", {kWide}, 1.f);
  add("workspace_entry.norm_a.weight", {kWide}, 1.f);
  add("workspace_entry.entry_a", {8, 2 * kWide}, 0.f);
  add("workspace_entry.entry_b", {kWide, 8}, 0.f);
  add("workspace_entry.g_state_base", {kWide}, 0.5f);
  add("workspace_entry.g_mix_base", {kWide}, 0.2f);
  add_rows("workspace_entry.g_state_pass", {7, kWide}, {0.1f, 0.2f, 0.3f, 0.f, 0.f, 0.f, 0.f});
  add_rows("workspace_entry.g_state_rem", {7, kWide}, {0.05f, 0.15f, 0.25f, 0.f, 0.f, 0.f, 0.f});
  add("workspace_entry.g_mix_pass", {7, kWide}, 0.f);
  add("workspace_entry.g_mix_rem", {7, kWide}, 0.f);
  add("core_steps.0.mixer.norm.weight", {kWide}, 1.f);
  add("core_steps.0.mixer.mix_a", {8, kWide}, 0.f);
  add("core_steps.0.mixer.mix_b", {kWide, 8}, 0.f);
  add("core_steps.0.mixer.gamma", {kWide}, 1.f);
  add("core_steps.0.mixer.delta_kappa", {kWide}, 0.25f);
  add_rows("core_steps.0.mixer.gamma_pass", {7, kWide}, {0.1f, 0.2f, 0.3f, 0.f, 0.f, 0.f, 0.f});
  add_rows("core_steps.0.mixer.gamma_rem", {7, kWide}, {0.01f, 0.02f, 0.03f, 0.f, 0.f, 0.f, 0.f});
  add_rows("core_steps.0.mixer.dkappa_pass", {7, kWide}, {0.f, 0.05f, 0.10f, 0.f, 0.f, 0.f, 0.f});
  add_rows("core_steps.0.mixer.dkappa_rem", {7, kWide}, {0.f, 0.01f, 0.02f, 0.f, 0.f, 0.f, 0.f});
  add("core_steps.0.layer.mlp.gate.lora_a", {16, kHidden}, 0.1f);
  add("core_steps.0.layer.mlp.gate.lora_b", {kExperts, 16}, 0.5f);
  add_rows("core_steps.0.layer.mlp.gate.pass_delta", {7, 16}, {0.25f, 0.50f, 0.75f, 0.f, 0.f, 0.f, 0.f});
  add_rows("core_steps.0.layer.mlp.gate.rem_delta", {7, 16}, {0.25f, 0.40f, 0.60f, 0.f, 0.f, 0.f, 0.f});
  add("coda.0.mlp.gate.lora_a", {16, kHidden}, 0.1f);
  add("coda.0.mlp.gate.lora_b", {kExperts, 16}, 0.25f);

  WriteSyntheticSafetensors(st, items);
  const LoopHostAdapter adapter = LoadLoopAdapterHost(st.string(), 4, 0.f);
  assert(adapter.cfg.core_start == 16);
  assert(adapter.cfg.core_end == 17);
  assert(adapter.cfg.coda_lora_layers == 1);
  assert(adapter.cfg.t_max == 9);
  assert(adapter.total_lora_hooks == 2);
  assert(LoopPassSlotCount(4) == 6);
  // T=2, p=1 -> p_idx=0, rem_idx=0: gs = tanh(0.5 + 0.1 + 0.05) = tanh(0.65)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(2, 1)][0] - std::tanh(0.65f)) < 1e-6f);
  // T=3, p=1 -> p_idx=0, rem_idx=1: gs = tanh(0.5 + 0.1 + 0.15) = tanh(0.75)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(3, 1)][0] - std::tanh(0.75f)) < 1e-6f);
  // T=3, p=2 -> p_idx=1, rem_idx=0: gs = tanh(0.5 + 0.2 + 0.05) = tanh(0.75)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(3, 2)][0] - std::tanh(0.75f)) < 1e-6f);
  // T=4, p=1 -> p_idx=0, rem_idx=2: gs = tanh(0.5 + 0.1 + 0.25) = tanh(0.85)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(4, 1)][0] - std::tanh(0.85f)) < 1e-6f);
  // T=4, p=2 -> p_idx=1, rem_idx=1: gs = tanh(0.5 + 0.2 + 0.15) = tanh(0.85)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(4, 2)][0] - std::tanh(0.85f)) < 1e-6f);
  // T=4, p=3 -> p_idx=2, rem_idx=0: gs = tanh(0.5 + 0.3 + 0.05) = tanh(0.85)
  assert(std::fabs(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(4, 3)][0] - std::tanh(0.85f)) < 1e-6f);

  // Mixer g_eff distinguishes (T=2,p=1), (T=3,p=1), (T=4,p=1), (T=4,p=2), (T=4,p=3).
  assert(std::fabs(adapter.mixers[0].g_eff[(size_t)LoopPassSlot(2, 1)][0] - 1.11f) < 1e-6f);
  assert(std::fabs(adapter.mixers[0].g_eff[(size_t)LoopPassSlot(3, 1)][0] - 1.12f) < 1e-6f);
  assert(std::fabs(adapter.mixers[0].g_eff[(size_t)LoopPassSlot(4, 1)][0] - 1.13f) < 1e-6f);
  assert(std::fabs(adapter.mixers[0].g_eff[(size_t)LoopPassSlot(4, 2)][0] - 1.22f) < 1e-6f);
  assert(std::fabs(adapter.mixers[0].g_eff[(size_t)LoopPassSlot(4, 3)][0] - 1.31f) < 1e-6f);

  // Core LoRA b_eff = 0.5 * (32/16) * (1 + pass_delta[p-1] + rem_delta[T-1-p]).
  const LoopHostLora* core_t2 = adapter.CoreLora(2, 1, 16, LoopTarget::kMoeGate);
  const LoopHostLora* core_t3_p1 = adapter.CoreLora(3, 1, 16, LoopTarget::kMoeGate);
  const LoopHostLora* core_t4_p1 = adapter.CoreLora(4, 1, 16, LoopTarget::kMoeGate);
  const LoopHostLora* core_t4_p3 = adapter.CoreLora(4, 3, 16, LoopTarget::kMoeGate);
  assert(core_t2 && core_t3_p1 && core_t4_p1 && core_t4_p3);
  assert(std::fabs(core_t2->b_eff[0] - 1.50f) < 1e-6f);
  assert(std::fabs(core_t3_p1->b_eff[0] - 1.65f) < 1e-6f);
  assert(std::fabs(core_t4_p1->b_eff[0] - 1.85f) < 1e-6f);
  assert(std::fabs(core_t4_p3->b_eff[0] - 2.00f) < 1e-6f);

  // Loading with max_passes=2 must match the T=2 slot of max_passes=4 bit-for-bit.
  const LoopHostAdapter adapter2 = LoadLoopAdapterHost(st.string(), 2, 0.f);
  assert(adapter2.workspace_entry.gs_eff[0] == adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(2, 1)]);
  assert(adapter2.CoreLora(2, 1, 16, LoopTarget::kMoeGate)->b_eff == core_t2->b_eff);

  const LoopHostLora* coda = adapter.CodaLora(17, LoopTarget::kMoeGate);
  assert(coda != nullptr);
  assert(std::fabs(coda->b_eff[0] - 0.5f) < 1e-6f);

  std::vector<float> x(kWide, 1.0f), m_prev(kWide, 2.0f), out(kWide, 0.0f);
  LoopCrossPassMixerRef(x.data(), m_prev.data(), adapter.mixers[0], LoopPassSlot(2, 1), adapter.cfg.mixer_rank,
                        out.data(), 1);
  assert(std::fabs(out[0] - 1.25f) < 1e-5f);

  fs::remove_all(dir);
}

void TestRealCheckpointIfPresent() {
  std::filesystem::path real;
  if (const char* env_ckpt = std::getenv("CRUCIBLE_LOOP_TEST_CKPT"); env_ckpt && *env_ckpt) {
    real = env_ckpt;
  } else if (const char* home = std::getenv("HOME"); home && *home) {
    real = std::filesystem::path(home) / ".cache/crucible-looped/ckpt_final.safetensors";
  }
  if (real.empty() || !std::filesystem::exists(real)) return;
  const LoopHostAdapter adapter = LoadLoopAdapterHost(real.string(), 4, 0.f);
  assert(adapter.cfg.core_start == 16);
  assert(adapter.cfg.core_end == 32);
  assert(adapter.cfg.coda_lora_layers == 8);
  assert(adapter.mixers.size() == 16);
  assert(adapter.total_lora_hooks == 210);
  assert(adapter.workspace_entry.gs_eff.size() == 6);
  assert(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(2, 1)] !=
         adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(3, 1)]);
  assert(adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(3, 1)] !=
         adapter.workspace_entry.gs_eff[(size_t)LoopPassSlot(4, 1)]);
  assert(adapter.CoreLora(2, 1, 16, LoopTarget::kGdnQkv)->b_eff !=
         adapter.CoreLora(4, 1, 16, LoopTarget::kGdnQkv)->b_eff);
  std::printf("loop_adapter_test: verified real checkpoint (%d hooks, 6 (T,p) slots for T=2..4)\n",
              adapter.total_lora_hooks);
}

}  // namespace

int main() {
  TestExl3RotationIdentity();
  TestTenantStateLayerAndScheduleParity();
  TestLoopSwitchParsingAndCapabilities();
  TestSyntheticLoadAndRefs();
  TestRealCheckpointIfPresent();
  std::printf("loop_adapter_test: PASS\n");
  return 0;
}
