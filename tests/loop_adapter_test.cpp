// CPU unit tests for engine/layers/loop_adapter.h, engine/runtime/loop_request.h,
// and Architecture 3 AddonPipeline / BF16 GDN compatibility.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           ("crucible_loop_adapter_" + std::string(tag) + "_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

using SyntheticItems =
    std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>>;

void WriteRawSafetensors(const std::filesystem::path& path, const std::string& hdr,
                         const std::vector<uint8_t>& payload) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  assert(f.good());
  const uint64_t hlen = hdr.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hlen));
  if (!payload.empty()) {
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }
  assert(f.good());
}

void WriteSidecarConfig(const std::filesystem::path& st_path, int core_start, int core_end, int coda_layers) {
  std::filesystem::path js = st_path;
  js.replace_extension(".json");
  std::ofstream jf(js, std::ios::trunc);
  assert(jf.good());
  jf << R"({"T_max":9,"loop_config":{"core_start":)" << core_start << R"(,"core_end":)" << core_end
     << R"(,"coda_lora_layers":)" << coda_layers
     << R"(,"lora_alpha":32.0,"per_pass_conditioning":true,"mode":"gated_workspace"}})";
  assert(jf.good());
}

SyntheticItems MakeMinimalAdapterItems(int core_len = 1, int mixer_rank = 8) {
  SyntheticItems items;
  auto add = [&](const std::string& n, std::vector<int64_t> sh, float val) {
    size_t sz = 1;
    for (int64_t d : sh) sz *= static_cast<size_t>(d);
    items.push_back({n, {std::move(sh), std::vector<float>(sz, val)}});
  };
  add("workspace_entry.norm_s.weight", {kWide}, 1.f);
  add("workspace_entry.norm_a.weight", {kWide}, 1.f);
  add("workspace_entry.entry_a", {8, 2 * kWide}, 0.f);
  add("workspace_entry.entry_b", {kWide, 8}, 0.f);
  add("workspace_entry.g_state_base", {kWide}, 0.5f);
  add("workspace_entry.g_mix_base", {kWide}, 0.2f);
  add("workspace_entry.g_state_pass", {7, kWide}, 0.01f);
  add("workspace_entry.g_state_rem", {7, kWide}, 0.02f);
  add("workspace_entry.g_mix_pass", {7, kWide}, 0.01f);
  add("workspace_entry.g_mix_rem", {7, kWide}, 0.02f);
  for (int i = 0; i < core_len; ++i) {
    const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
    add(pfx + "norm.weight", {kWide}, 1.f);
    add(pfx + "mix_a", {mixer_rank, kWide}, 0.f);
    add(pfx + "mix_b", {kWide, mixer_rank}, 0.f);
    add(pfx + "gamma", {kWide}, 1.f);
    add(pfx + "delta_kappa", {kWide}, 0.25f);
    add(pfx + "gamma_pass", {7, kWide}, 0.01f);
    add(pfx + "gamma_rem", {7, kWide}, 0.02f);
    add(pfx + "dkappa_pass", {7, kWide}, 0.01f);
    add(pfx + "dkappa_rem", {7, kWide}, 0.02f);
  }
  add("core_steps.0.layer.mlp.gate.lora_a", {16, kHidden}, 0.1f);
  add("core_steps.0.layer.mlp.gate.lora_b", {kExperts, 16}, 0.5f);
  add("core_steps.0.layer.mlp.gate.pass_delta", {7, 16}, 0.1f);
  add("core_steps.0.layer.mlp.gate.rem_delta", {7, 16}, 0.1f);
  add("coda.0.mlp.gate.lora_a", {16, kHidden}, 0.1f);
  add("coda.0.mlp.gate.lora_b", {kExperts, 16}, 0.25f);
  return items;
}

void ReplaceTensor(SyntheticItems& items, const std::string& name, std::vector<int64_t> shape, float val = 0.1f) {
  size_t sz = 1;
  for (int64_t d : shape) sz *= static_cast<size_t>(d);
  for (auto& [k, spec] : items) {
    if (k == name) {
      spec.first = std::move(shape);
      spec.second.assign(sz, val);
      return;
    }
  }
  items.push_back({name, {std::move(shape), std::vector<float>(sz, val)}});
}

void RemoveTensor(SyntheticItems& items, const std::string& name) {
  items.erase(std::remove_if(items.begin(), items.end(), [&](const auto& kv) { return kv.first == name; }),
              items.end());
}

template <class Fn>
void ExpectInvalidArg(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::invalid_argument for %s\n", label);
  assert(false);
}

void TestSec01GateAndDeltaShapes() {
  ScopedTempDir tmp("sec01");
  const auto st = tmp.path / "bad.safetensors";
  WriteSidecarConfig(st, 16, 17, 1);

  auto check_mutated = [&](const char* label, auto mutator) {
    SyntheticItems items = MakeMinimalAdapterItems(1, 8);
    mutator(items);
    WriteSyntheticSafetensors(st, items);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 4, 0.f); }, label);
  };

  // SEC-01 exact heap-overflow trigger: g_state_base shape [1] with pass/rem tensors present.
  check_mutated("g_state_base shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_state_base", {1});
  });
  check_mutated("g_mix_base shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_mix_base", {1});
  });
  check_mutated("norm_s.weight 2D [1, kWide]", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.norm_s.weight", {1, kWide});
  });
  check_mutated("g_state_pass shape [0, kWide]", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_state_pass", {0, kWide});
  });
  check_mutated("g_state_pass width mismatch", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_state_pass", {7, kWide - 1});
  });
  check_mutated("g_state_rem slot count mismatch", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_state_rem", {1, kWide});
  });
  check_mutated("g_mix_rem 1D shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.g_mix_rem", {1});
  });
  check_mutated("partial workspace_entry pass/rem set", [](SyntheticItems& it) {
    RemoveTensor(it, "workspace_entry.g_mix_rem");
  });

  // Mixer gate base and pass/rem shape checks.
  check_mutated("mixer gamma shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.mixer.gamma", {1});
  });
  check_mutated("mixer delta_kappa shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.mixer.delta_kappa", {1});
  });
  check_mutated("mixer gamma_pass shape [0, kWide]", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.mixer.gamma_pass", {0, kWide});
  });
  check_mutated("mixer gamma_rem slot count mismatch", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.mixer.gamma_rem", {1, kWide});
  });
  check_mutated("mixer dkappa_rem shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.mixer.dkappa_rem", {1});
  });
  check_mutated("partial mixer pass/rem set", [](SyntheticItems& it) {
    RemoveTensor(it, "core_steps.0.mixer.dkappa_rem");
  });

  // FoldLora pass_delta / rem_delta and half-pair checks.
  check_mutated("lora pass_delta ns == 0", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.pass_delta", {0, 16});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {0, 16});
  });
  check_mutated("lora rem_delta shape [1]", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {1});
  });
  check_mutated("lora rem_delta slot count mismatch", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {1, 16});
  });
  check_mutated("lora pass_delta rank mismatch", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.pass_delta", {7, 8});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {7, 8});
  });
  check_mutated("lora partial pass_delta without rem_delta", [](SyntheticItems& it) {
    RemoveTensor(it, "core_steps.0.layer.mlp.gate.rem_delta");
  });
  check_mutated("lora partial lora_a without lora_b", [](SyntheticItems& it) {
    RemoveTensor(it, "core_steps.0.layer.mlp.gate.lora_b");
  });
}

void TestSec02LoraGeometryAndMixerRank() {
  ScopedTempDir tmp("sec02");
  const auto st = tmp.path / "geom.safetensors";

  // 1. Mismatched in_dim and out_dim (including exact 1,000,000 VRAM OOB trigger).
  WriteSidecarConfig(st, 16, 17, 1);
  auto check_single = [&](const char* label, auto mutator) {
    SyntheticItems items = MakeMinimalAdapterItems(1, 8);
    mutator(items);
    WriteSyntheticSafetensors(st, items);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, label);
  };
  check_single("core LoRA mismatched in_dim (64)", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_a", {16, 64});
  });
  check_single("core LoRA huge in_dim (1000000)", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_a", {1, 1000000});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_b", {kExperts, 1});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.pass_delta", {7, 1});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {7, 1});
  });
  check_single("core LoRA mismatched out_dim (kExperts + 16)", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_b", {kExperts + 16, 16});
  });
  check_single("core LoRA huge out_dim (1000000)", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_a", {1, kHidden});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.lora_b", {1000000, 1});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.pass_delta", {7, 1});
    ReplaceTensor(it, "core_steps.0.layer.mlp.gate.rem_delta", {7, 1});
  });
  check_single("coda LoRA mismatched out_dim", [](SyntheticItems& it) {
    ReplaceTensor(it, "coda.0.mlp.gate.lora_b", {kExperts + 4, 16});
  });
  check_single("QSA target on GDN layer 16", [](SyntheticItems& it) {
    ReplaceTensor(it, "core_steps.0.layer.self_attn.o_proj.lora_a", {8, kQsaOutWidth});
    ReplaceTensor(it, "core_steps.0.layer.self_attn.o_proj.lora_b", {kHidden, 8});
  });
  check_single("entry_rank > kLoopMaxRank", [](SyntheticItems& it) {
    ReplaceTensor(it, "workspace_entry.entry_a", {kLoopMaxRank + 1, 2 * kWide});
    ReplaceTensor(it, "workspace_entry.entry_b", {kWide, kLoopMaxRank + 1});
  });

  // 2. Unequal core mixer ranks across steps (step 0 rank 8 vs step 1 rank 16).
  WriteSidecarConfig(st, 16, 18, 1);
  {
    SyntheticItems items = MakeMinimalAdapterItems(2, 8);
    ReplaceTensor(items, "core_steps.1.mixer.mix_a", {16, kWide});
    ReplaceTensor(items, "core_steps.1.mixer.mix_b", {kWide, 16});
    WriteSyntheticSafetensors(st, items);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "unequal core mixer ranks");
  }

  // 3. Positive check covering all 13 LoopTarget geometries across GDN layer 16 and QSA layer 19.
  WriteSidecarConfig(st, 16, 20, 1);
  {
    SyntheticItems items = MakeMinimalAdapterItems(4, 8);
    auto add_lora = [&](int step, LoopTarget target, int in_d, int out_d) {
      const std::string pfx = "core_steps." + std::to_string(step) + ".layer." + LoopTargetSuffix(target);
      ReplaceTensor(items, pfx + ".lora_a", {4, in_d}, 0.05f);
      ReplaceTensor(items, pfx + ".lora_b", {out_d, 4}, 0.05f);
    };
    add_lora(0, LoopTarget::kGdnQkv, kHidden, kGdnQkvWidth);
    add_lora(0, LoopTarget::kGdnZ, kHidden, kGdnValueWidth);
    add_lora(0, LoopTarget::kGdnA, kHidden, kGdnHeads);
    add_lora(0, LoopTarget::kGdnB, kHidden, kGdnHeads);
    add_lora(0, LoopTarget::kGdnOut, kGdnValueWidth, kHidden);
    add_lora(0, LoopTarget::kShGate, kHidden, kMoeInter);
    add_lora(0, LoopTarget::kShUp, kHidden, kMoeInter);
    add_lora(0, LoopTarget::kShDown, kMoeInter, kHidden);
    add_lora(3, LoopTarget::kQsaQ, kHidden, kQsaQWidth);
    add_lora(3, LoopTarget::kQsaK, kHidden, kQsaKvWidth);
    add_lora(3, LoopTarget::kQsaV, kHidden, kQsaKvWidth);
    add_lora(3, LoopTarget::kQsaO, kQsaOutWidth, kHidden);
    WriteSyntheticSafetensors(st, items);
    const LoopHostAdapter ok = LoadLoopAdapterHost(st.string(), 2, 0.f);
    assert(ok.cfg.mixer_rank == 8);
    assert(ok.CoreLora(2, 1, 16, LoopTarget::kGdnOut)->in_dim == kGdnValueWidth);
    assert(ok.CoreLora(2, 1, 16, LoopTarget::kGdnOut)->out_dim == kHidden);
    assert(ok.CoreLora(2, 1, 19, LoopTarget::kQsaQ)->in_dim == kHidden);
    assert(ok.CoreLora(2, 1, 19, LoopTarget::kQsaQ)->out_dim == kQsaQWidth);
    assert(ok.CoreLora(2, 1, 19, LoopTarget::kQsaO)->in_dim == kQsaOutWidth);
    assert(ok.CoreLora(2, 1, 16, LoopTarget::kShDown)->in_dim == kMoeInter);

    // GDN target on QSA layer 19 must reject.
    add_lora(3, LoopTarget::kGdnOut, kGdnValueWidth, kHidden);
    WriteSyntheticSafetensors(st, items);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "GDN target on QSA layer 19");
  }
}

void TestSec08SafetensorsOverflowAndDuplicates() {
  ScopedTempDir tmp("sec08");
  const auto st = tmp.path / "craft.safetensors";
  WriteSidecarConfig(st, 16, 17, 1);

  // 1. 200-byte file with shape [1000000000000] (4 TB OOM if resized before checking nbytes).
  {
    const std::string hdr =
        R"({"workspace_entry.g_state_base":{"dtype":"F32","shape":[1000000000000],"data_offsets":[0,4]}})";
    WriteRawSafetensors(st, hdr, std::vector<uint8_t>(4, 0));
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "shape [1000000000000] OOM");
  }

  // 2. Wrapping uint64_t product: (2^51 + 1) * 16384 wraps to 16384 (65536 bytes F32).
  // Attach to a valid adapter so unpatched ReadSafetensorsF32 accepts the whole file!
  {
    SyntheticItems items = MakeMinimalAdapterItems(1, 8);
    std::string hdr = "{\"__metadata__\":{\"format\":\"alesha-v3\"}";
    std::vector<uint8_t> payload;
    for (const auto& [name, spec] : items) {
      const size_t begin = payload.size();
      const auto* p = reinterpret_cast<const uint8_t*>(spec.second.data());
      payload.insert(payload.end(), p, p + spec.second.size() * sizeof(float));
      hdr += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t i = 0; i < spec.first.size(); ++i) {
        if (i) hdr += ",";
        hdr += std::to_string(spec.first[i]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
    }
    const size_t wrap_begin = payload.size();
    payload.resize(wrap_begin + 16384u * sizeof(float), 0);
    const std::string wrap_hdr =
        hdr + ",\"extra.wrap\":{\"dtype\":\"F32\",\"shape\":[2251799813685249,16384],\"data_offsets\":[" +
        std::to_string(wrap_begin) + "," + std::to_string(payload.size()) + "]}";
    WriteRawSafetensors(st, wrap_hdr + "}", payload);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "wrapping shape [2^51+1, 16384]");

    // 3. Duplicate tensor key on valid adapter.
    const std::string dup_hdr =
        hdr + ",\"workspace_entry.g_state_base\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}";
    WriteRawSafetensors(st, dup_hdr + "}", payload);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "duplicate tensor key");
  }

  // 4. Tiny standalone wrapping shape [2^51+1, 16384] and odd F16 byte length.
  {
    const std::string hdr =
        R"({"x":{"dtype":"F32","shape":[2251799813685249,16384],"data_offsets":[0,65536]}})";
    WriteRawSafetensors(st, hdr, std::vector<uint8_t>(65536, 0));
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "standalone wrapping shape");
  }
  {
    const std::string hdr = R"({"x":{"dtype":"F16","shape":[1],"data_offsets":[0,3]}})";
    WriteRawSafetensors(st, hdr, std::vector<uint8_t>(3, 0));
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "odd F16 nbytes");
  }
  {
    // Overlapping-offset amplification bomb: 2049 x 1 MiB F32 aliases > 2 GiB decoded budget from 1 MiB file.
    std::string hdr = "{";
    for (int i = 0; i < 2049; ++i) {
      if (i) hdr += ",";
      hdr += "\"alias_" + std::to_string(i) +
             "\":{\"dtype\":\"F32\",\"shape\":[262144],\"data_offsets\":[0,1048576]}";
    }
    hdr += "}";
    WriteRawSafetensors(st, hdr, std::vector<uint8_t>(1048576, 0));
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(st.string(), 2, 0.f); }, "overlapping offset bomb");
  }
}

void TestExl308RotateBounds() {
  const std::vector<float> suh(256, 1.0f);
  const std::vector<uint16_t> suh_f16(256, 0x3c00u);  // 1.0 in IEEE 754 F16
  const std::vector<float> one_row(128, 0.25f);
  const std::vector<float> empty;

  // Empty rank=0 with valid in_dim and empty lora_a returns empty without dereferencing suh.
  assert(RotateLoraAForExl3Xh(empty, 0, 128, nullptr).empty());
  assert(RotateLoraAForExl3F16Scale(empty, 0, 128, nullptr).empty());

  // Negative rank.
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(one_row, -1, 128, suh.data()); }, "Xh rank < 0");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(one_row, -1, 128, suh_f16.data()); }, "F16 rank < 0");

  // Invalid in_dim (0, negative, non-multiple of 128).
  for (int bad_dim : {0, -128, 100}) {
    ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(empty, 0, bad_dim, suh.data()); }, "Xh bad in_dim");
    ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(empty, 0, bad_dim, suh_f16.data()); }, "F16 bad in_dim");
  }

  // Null scale pointer when rank > 0.
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(one_row, 1, 128, nullptr); }, "Xh null suh");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(one_row, 1, 128, nullptr); }, "F16 null suh");

  // lora_a size mismatch (too small, too large, non-empty for rank=0, huge rank overflow).
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(one_row, 2, 128, suh.data()); }, "Xh lora_a too small");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(one_row, 2, 128, suh_f16.data()); }, "F16 lora_a too small");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(std::vector<float>(200, 0.f), 1, 128, suh.data()); },
                   "Xh lora_a too large");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(std::vector<float>(200, 0.f), 1, 128, suh_f16.data()); },
                   "F16 lora_a too large");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(one_row, 0, 128, suh.data()); }, "Xh rank=0 non-empty");
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(one_row, 0, 128, suh_f16.data()); }, "F16 rank=0 non-empty");
  ExpectInvalidArg(
      [&] { (void)RotateLoraAForExl3Xh(empty, std::numeric_limits<int>::max(), 128, suh.data()); }, "Xh huge rank");
  ExpectInvalidArg(
      [&] { (void)RotateLoraAForExl3F16Scale(empty, std::numeric_limits<int>::max(), 128, suh_f16.data()); },
      "F16 huge rank");

  // Zero / NaN / Inf suh entries.
  std::vector<float> zero_suh(128, 1.0f);
  zero_suh[7] = 0.0f;
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3Xh(one_row, 1, 128, zero_suh.data()); }, "Xh zero suh");
  std::vector<uint16_t> inf_suh_f16(128, 0x3c00u);
  inf_suh_f16[3] = 0x7c00u;  // +Inf
  ExpectInvalidArg([&] { (void)RotateLoraAForExl3F16Scale(one_row, 1, 128, inf_suh_f16.data()); }, "F16 inf suh");
}

void TestRsc06BoundedNonBlockingIo() {
  ScopedTempDir tmp("rsc06");
  const auto valid_st = tmp.path / "valid.safetensors";
  WriteSidecarConfig(valid_st, 16, 17, 1);
  WriteSyntheticSafetensors(valid_st, MakeMinimalAdapterItems(1, 8));

  // 1. FIFO at safetensors path must fail immediately without blocking.
  const auto fifo_st = tmp.path / "pipe.safetensors";
  assert(::mkfifo(fifo_st.c_str(), 0600) == 0);
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(fifo_st.string(), 2, 0.f); }, "safetensors FIFO");

  // 2. FIFO at optional sidecar .json path must fail immediately without blocking.
  const auto fifo_json_st = tmp.path / "sidecar_pipe.safetensors";
  std::filesystem::copy_file(valid_st, fifo_json_st);
  const auto fifo_json = tmp.path / "sidecar_pipe.json";
  assert(::mkfifo(fifo_json.c_str(), 0600) == 0);
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(fifo_json_st.string(), 2, 0.f); }, "sidecar JSON FIFO");

  // 3. Symlink at safetensors path and symlink at sidecar .json path must fail closed.
  const auto sym_st = tmp.path / "link.safetensors";
  std::filesystem::create_symlink(valid_st, sym_st);
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(sym_st.string(), 2, 0.f); }, "safetensors symlink");

  const auto sym_json_st = tmp.path / "link_json.safetensors";
  std::filesystem::copy_file(valid_st, sym_json_st);
  const auto valid_json = tmp.path / "valid.json";
  const auto sym_json = tmp.path / "link_json.json";
  std::filesystem::create_symlink(valid_json, sym_json);
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(sym_json_st.string(), 2, 0.f); }, "sidecar JSON symlink");

  // 4. Directory, /dev/zero, oversized sparse files, and missing path must fail immediately.
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(tmp.path.string(), 2, 0.f); }, "directory path");
  if (std::filesystem::exists("/dev/zero")) {
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost("/dev/zero", 2, 0.f); }, "/dev/zero");
  }
  {
    const auto big_st = tmp.path / "oversized.safetensors";
    const int fd = ::open(big_st.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    assert(fd >= 0);
    assert(::ftruncate(fd, static_cast<off_t>(kLoopMaxFileBytes + 1)) == 0);
    ::close(fd);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(big_st.string(), 2, 0.f); }, "oversized safetensors");
  }
  {
    const auto big_json_st = tmp.path / "oversized_json.safetensors";
    std::filesystem::copy_file(valid_st, big_json_st);
    const auto big_json = tmp.path / "oversized_json.json";
    const int fd = ::open(big_json.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    assert(fd >= 0);
    assert(::ftruncate(fd, static_cast<off_t>(kLoopMaxSidecarJsonBytes + 1)) == 0);
    ::close(fd);
    ExpectInvalidArg([&] { (void)LoadLoopAdapterHost(big_json_st.string(), 2, 0.f); }, "oversized sidecar JSON");
  }
  ExpectInvalidArg([&] { (void)LoadLoopAdapterHost((tmp.path / "missing.safetensors").string(), 2, 0.f); },
                   "missing safetensors");
}

}  // namespace

int main() {
  TestExl3RotationIdentity();
  TestTenantStateLayerAndScheduleParity();
  TestLoopSwitchParsingAndCapabilities();
  TestSyntheticLoadAndRefs();
  TestSec01GateAndDeltaShapes();
  TestSec02LoraGeometryAndMixerRank();
  TestSec08SafetensorsOverflowAndDuplicates();
  TestExl308RotateBounds();
  TestRsc06BoundedNonBlockingIo();
  TestRealCheckpointIfPresent();
  std::printf("loop_adapter_test: PASS\n");
  return 0;
}
