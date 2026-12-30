// Host CPU integration tests for Qwen4 / Flash-Next PEFT LoRA PR 3:
//   - Spill, state-disk, PD handoff, and ready-event identity isolation
//   - Zero-delta adapter bit-exact parity (sparse-skip allocates 0 bytes and produces 0 delta)
//   - Zero-recomputation EXL3 shared_expert.down_proj fast path vs general fallback parity (< 5e-4)
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "batch_snapshot_fixture.h"
#include "../engine/layers/peft_lora.h"
#include "../engine/runtime/paged_spill_identity.h"
#include "../engine/runtime/phase_routing.h"
#include "../engine/serve/batch_serve_loop.h"
#include "../engine/serve/batch_state_disk.h"
#include "../engine/serve/pd_handoff.h"

namespace {
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* tag) {
    path = fs::temp_directory_path() /
           ("crucible-peft-pr3-" + std::string(tag) + "-" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void WriteBytes(const fs::path& p, const void* data, size_t size) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  out.flush();
  assert(out.good());
}

uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

uint16_t F32ToF16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
  const uint32_t mant = u & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t full = mant | 0x800000u;
    const int shift = 14 - exp;
    const uint32_t half_lsb = (full >> shift) & 1u;
    const uint32_t rounded = (full + ((1u << (shift - 1)) - 1u) + half_lsb) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  const uint32_t r = mant + 0xfffu + ((mant >> 13) & 1u);
  return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10) + (r >> 13)));
}

float RoundH(float x) { return crucible::Exl3F16BitsToF32(F32ToF16(x)); }

struct TensorSpec {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

std::vector<uint8_t> BuildSafetensors(const std::map<std::string, TensorSpec>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  bool first = true;
  for (const auto& [name, spec] : tensors) {
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << name << "\":{\"dtype\":\"" << spec.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < spec.shape.size(); ++i) {
      if (i) hdr << ",";
      hdr << spec.shape[i];
    }
    const uint64_t end = off + static_cast<uint64_t>(spec.data.size());
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  const std::string h = hdr.str();
  const uint64_t hlen = static_cast<uint64_t>(h.size());
  std::vector<uint8_t> out(8 + h.size() + static_cast<size_t>(off));
  std::memcpy(out.data(), &hlen, 8);
  std::memcpy(out.data() + 8, h.data(), h.size());
  size_t pos = 8 + h.size();
  for (const auto& [name, spec] : tensors) {
    std::memcpy(out.data() + pos, spec.data.data(), spec.data.size());
    pos += spec.data.size();
  }
  return out;
}

std::vector<uint8_t> Bf16Bytes(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    const uint16_t bits = F32ToBf16(v[i]);
    std::memcpy(b.data() + i * 2, &bits, 2);
  }
  return b;
}

// 128-point normalized Walsh-Hadamard transform (matching device Wht128 * kHadNorm).
void Wht128Norm(float* x) {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += len * 2) {
      for (int j = 0; j < len; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  const float norm = 1.f / std::sqrt(128.f);
  for (int i = 0; i < 128; ++i) x[i] *= norm;
}

void TestSpillStateDiskPdAndReadyIdentityIsolation() {
  TempDir tmp("identity");
  const fs::path ckpt = tmp.path / "ckpt";
  fs::create_directories(ckpt);
  WriteBytes(ckpt / "config.json", "{}", 2);
  WriteBytes(ckpt / "model.safetensors", "v1", 2);

  char* empty_env[] = {nullptr};
  crucible::PagedSpillIdentityInput in;
  in.arch = "qwen4_moe";
  in.layers = 40;
  in.hidden = 2048;
  in.checkpoint = ckpt;
  in.state_epoch = std::string(64, '1');
  in.environ_list = empty_env;
  in.prefill_rows = 4096;

  const std::string sha_a(64, 'a');
  const std::string sha_b(64, 'b');

  // 1. Spill identity preserves |lora_sha=<hex> wire key and isolates stock vs A vs B.
  const std::string spill_stock = crucible::BuildPagedSpillIdentityKey(in);
  in.lora_sha256 = sha_a;
  const std::string spill_a = crucible::BuildPagedSpillIdentityKey(in);
  in.lora_sha256 = sha_b;
  const std::string spill_b = crucible::BuildPagedSpillIdentityKey(in);
  assert(spill_stock.find("|lora_sha=|") != std::string::npos);
  assert(spill_a.find("|lora_sha=" + sha_a + "|") != std::string::npos);
  assert(spill_a != spill_stock && spill_b != spill_stock && spill_a != spill_b);

  // 2. State disk setting distinguishes stock, lm_head-only, and trunk-active PEFT LoRA.
  assert(crucible::LoraStateDiskSetting("", false).empty());
  assert(crucible::LoraStateDiskSetting("", true).empty());
  assert(crucible::LoraStateDiskSetting(sha_a, false) == "lm_head_lora=" + sha_a);
  assert(crucible::LoraStateDiskSetting(sha_a, true) == "peft_lora=" + sha_a);

  const auto base_settings = crucible::BatchStateDiskSettings(ckpt.string(), 4096, false, 4096, empty_env);
  auto lm_settings = base_settings;
  lm_settings.push_back(crucible::LoraStateDiskSetting(sha_a, false));
  auto trunk_settings = base_settings;
  trunk_settings.push_back(crucible::LoraStateDiskSetting(sha_a, true));
  const std::string ckpt_sha = crucible::CheckpointSha256(ckpt);
  const auto id_stock = crucible::StateDiskIdentityFor(in.state_epoch, ckpt_sha, base_settings);
  const auto id_lm = crucible::StateDiskIdentityFor(in.state_epoch, ckpt_sha, lm_settings);
  const auto id_trunk = crucible::StateDiskIdentityFor(in.state_epoch, ckpt_sha, trunk_settings);
  assert(id_stock.sha != id_lm.sha && id_stock.sha != id_trunk.sha && id_lm.sha != id_trunk.sha);

  // 3. PD handoff identity isolates stock vs LoRA A vs LoRA B while preserving tail layout.
  crucible::ServeRequest req;
  req.ids = {10, 20, 30, 40};
  ConversationSnapshot snap;
  snap.hist = req.ids;
  snap.qsa_layout = {{3, 64}};
  const std::string pd_id(64, '9');
  const std::string pd_stock = crucible::pd::Prefix(req, snap, 4096, pd_id, false, false);
  const std::string pd_a = crucible::pd::Prefix(req, snap, 4096, pd_id, false, false, sha_a);
  const std::string pd_b = crucible::pd::Prefix(req, snap, 4096, pd_id, false, false, sha_b);
  assert(pd_stock != pd_a && pd_a != pd_b && pd_a.starts_with("PD_META4"));

  // 4. Ready event exposes only safe scalar identity metadata (zero paths).
  crucible::BatchReadyFields ready;
  ready.context = 4096;
  ready.streams = 2;
  ready.prefill_rows = 2048;
  ready.slot_contexts = "4096,4096";
  ready.model = R"("model":{"arch":"qwen4_moe"})";
  const std::string line_stock = crucible::BatchReadyLine(ready);
  assert(line_stock.find("lora_sha256") == std::string::npos);

  ready.lora_sha256 = sha_a;
  ready.lora_rank = 32;
  ready.lora_registered_modules = 190;
  ready.lora_active_modules = 80;
  const std::string line_lora = crucible::BatchReadyLine(ready);
  assert(line_lora.find("\"lora_sha256\":\"" + sha_a + "\"") != std::string::npos);
  assert(line_lora.find("\"lora_rank\":32") != std::string::npos);
  assert(line_lora.find("\"lora_registered_modules\":190") != std::string::npos);
  assert(line_lora.find("\"lora_active_modules\":80") != std::string::npos);
  assert(line_lora.find(tmp.path.string()) == std::string::npos);
}

void TestZeroDeltaAdapterBitExactParityAndZeroGpuBytes() {
  TempDir tmp("zero_delta");
  const crucible::PeftLoraGeometry geom{4, 4, 256, 512, 256, 8, 512, 128, 256, 16, 128, 512};
  const int rank = 8;

  const std::string cfg =
      R"({"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":[)"
      R"("in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","out_proj",)"
      R"("q_proj","k_proj","v_proj","o_proj",)"
      R"("gate","gate_proj","up_proj","down_proj","lm_head"]})";
  WriteBytes(tmp.path / "adapter_config.json", cfg.data(), cfg.size());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::map<std::string, TensorSpec> tensors;
  auto add_pair = [&](const std::string& pfx, int in_dim, int out_dim) {
    std::vector<float> a(static_cast<size_t>(rank) * in_dim);
    for (float& v : a) v = dist(rng);
    std::vector<float> b(static_cast<size_t>(out_dim) * rank, 0.f);  // exact IEEE-754 zero
    tensors[pfx + ".lora_A.weight"] = {"BF16", {rank, in_dim}, Bf16Bytes(a)};
    tensors[pfx + ".lora_B.weight"] = {"BF16", {out_dim, rank}, Bf16Bytes(b)};
  };
  for (int li = 0; li < geom.num_layers; ++li) {
    const std::string lp = "base_model.model.model.layers." + std::to_string(li) + ".";
    for (int t = 0; t < crucible::kPeftLoraTrunkTargetCount; ++t) {
      const auto tgt = static_cast<crucible::PeftLoraTarget>(t);
      if (!geom.TargetMatchesLayer(tgt, li)) continue;
      const auto [in_d, out_d] = geom.TargetDims(tgt);
      add_pair(lp + crucible::PeftLoraTargetSuffix(tgt), in_d, out_d);
    }
  }
  add_pair("base_model.model.lm_head", geom.hidden, geom.vocab);
  const auto st = BuildSafetensors(tensors);
  WriteBytes(tmp.path / "adapter_model.safetensors", st.data(), st.size());

  const crucible::PeftLoraHost host = crucible::LoadPeftLora(tmp.path.string(), geom);
  assert(host.Valid());
  assert(host.registered_modules > 0);
  assert(host.active_modules == 0);
  assert(host.skipped_zero_modules == host.registered_modules);
  assert(!host.HasTrunkTargets());
  assert(!host.HasLmHead());
  assert(host.ActiveWeightBytes(false) == 0);
  assert(host.ActiveWeightBytes(true) == 0);

  // Applying PeftLoraAddRef for every target produces bit-exact zero delta.
  std::vector<float> x(static_cast<size_t>(4) * geom.hidden);
  for (float& v : x) v = dist(rng);
  std::vector<float> y_stock(static_cast<size_t>(4) * geom.vocab);
  for (float& v : y_stock) v = dist(rng);
  std::vector<float> y_lora = y_stock;
  crucible::PeftLoraAddRef(host, -1, crucible::PeftLoraTarget::kLmHead, x.data(), geom.hidden,
                           y_lora.data(), geom.vocab, 4);
  assert(std::memcmp(y_stock.data(), y_lora.data(), y_stock.size() * sizeof(float)) == 0);
  for (int li = 0; li < geom.num_layers; ++li) {
    assert(!host.HasGdnLayer(li) && !host.HasQsaLayer(li) && !host.HasMoeGate(li) &&
           !host.HasSharedGateUp(li) && !host.HasSharedDown(li));
  }
}

void TestSharedDownFastPathVsGeneralFallbackParity() {
  TempDir tmp("sh_fast_vs_fallback");
  // Qwen4-like proportions (128-multiple dims for EXL3 Hadamard block size).
  const crucible::PeftLoraGeometry geom{4, 4, 256, 512, 256, 8, 512, 128, 256, 16, 256, 512};
  const int rank = 16;

  std::mt19937 rng(1337);
  std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
  std::vector<float> a_down(static_cast<size_t>(rank) * geom.moe_inter);
  std::vector<float> b_down(static_cast<size_t>(geom.hidden) * rank);
  for (float& v : a_down) v = dist(rng);
  for (float& v : b_down) v = dist(rng);

  auto load_adapter = [&](bool active_gate) {
    const fs::path d = tmp.path / (active_gate ? "fallback" : "fast");
    fs::create_directories(d);
    const std::string cfg =
        R"({"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":["gate_proj","up_proj","down_proj"]})";
    WriteBytes(d / "adapter_config.json", cfg.data(), cfg.size());
    std::map<std::string, TensorSpec> tensors;
    const std::string lp = "base_model.model.model.layers.0.";
    std::vector<float> zero_a(static_cast<size_t>(rank) * geom.hidden, 0.f);
    std::vector<float> zero_b(static_cast<size_t>(geom.moe_inter) * rank, 0.f);
    if (active_gate) {
      // Non-zero subnormal-safe tiny weight activates general fallback without moving mid meaningfully.
      zero_a[0] = 1e-6f;
      zero_b[0] = 1e-6f;
    }
    tensors[lp + "mlp.shared_expert.gate_proj.lora_A.weight"] = {"BF16", {rank, geom.hidden}, Bf16Bytes(zero_a)};
    tensors[lp + "mlp.shared_expert.gate_proj.lora_B.weight"] = {"BF16", {geom.moe_inter, rank}, Bf16Bytes(zero_b)};
    std::vector<float> zero_up_a(static_cast<size_t>(rank) * geom.hidden, 0.f);
    std::vector<float> zero_up_b(static_cast<size_t>(geom.moe_inter) * rank, 0.f);
    tensors[lp + "mlp.shared_expert.up_proj.lora_A.weight"] = {"BF16", {rank, geom.hidden}, Bf16Bytes(zero_up_a)};
    tensors[lp + "mlp.shared_expert.up_proj.lora_B.weight"] = {"BF16", {geom.moe_inter, rank}, Bf16Bytes(zero_up_b)};
    tensors[lp + "mlp.shared_expert.down_proj.lora_A.weight"] = {"BF16", {rank, geom.moe_inter}, Bf16Bytes(a_down)};
    tensors[lp + "mlp.shared_expert.down_proj.lora_B.weight"] = {"BF16", {geom.hidden, rank}, Bf16Bytes(b_down)};
    const auto st = BuildSafetensors(tensors);
    WriteBytes(d / "adapter_model.safetensors", st.data(), st.size());
    return crucible::LoadPeftLora(d.string(), geom);
  };

  const crucible::PeftLoraHost fast_host = load_adapter(false);
  const crucible::PeftLoraHost fallback_host = load_adapter(true);
  assert(!fast_host.HasSharedGateUp(0) && fast_host.HasSharedDown(0));
  assert(fallback_host.HasSharedGateUp(0) && fallback_host.HasSharedDown(0));

  // Simulate post-SwiGLU mid and EXL3 suh Hadamard transform: fast path (rotated A on xh) vs fallback (unrotated A on mid).
  const int R = 4;
  std::vector<float> mid(static_cast<size_t>(R) * geom.moe_inter);
  for (float& v : mid) v = dist(rng);
  std::vector<uint16_t> suh_f16(geom.moe_inter);
  for (int i = 0; i < geom.moe_inter; ++i) suh_f16[i] = F32ToF16((i & 1) ? 1.f : -1.f);

  std::vector<float> xh_f32(static_cast<size_t>(R) * geom.moe_inter);
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < geom.moe_inter; ++i) {
      const float s = crucible::Exl3F16BitsToF32(suh_f16[i]);
      xh_f32[static_cast<size_t>(r) * geom.moe_inter + i] = RoundH(RoundH(mid[static_cast<size_t>(r) * geom.moe_inter + i]) * s);
    }
    for (int blk = 0; blk < geom.moe_inter; blk += 128) {
      Wht128Norm(&xh_f32[static_cast<size_t>(r) * geom.moe_inter + blk]);
    }
    for (int i = 0; i < geom.moe_inter; ++i) {
      xh_f32[static_cast<size_t>(r) * geom.moe_inter + i] = RoundH(xh_f32[static_cast<size_t>(r) * geom.moe_inter + i]);
    }
  }

  const auto* sd_mod = fast_host.Find(0, crucible::PeftLoraTarget::kShDown);
  assert(sd_mod != nullptr);
  const std::vector<float> rotated_a = crucible::RotatePeftLoraAForExl3F16Scale(*sd_mod, suh_f16.data());

  std::vector<float> out_fast(static_cast<size_t>(R) * geom.hidden, 0.f);
  std::vector<float> out_fallback(static_cast<size_t>(R) * geom.hidden, 0.f);
  crucible::PeftLoraAddRef(*sd_mod, xh_f32.data(), geom.moe_inter, out_fast.data(), geom.hidden, R, rotated_a.data());
  crucible::PeftLoraAddRef(*sd_mod, mid.data(), geom.moe_inter, out_fallback.data(), geom.hidden, R, nullptr);

  float max_abs = 0.f;
  for (size_t i = 0; i < out_fast.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(out_fast[i] - out_fallback[i]));
  }
  assert(max_abs < 5e-4f);
}

void TestPhaseRoutingSharedExpertHostVsDeviceOffsets() {
  // Under serve phase_routing_, capacity (32) exceeds active top_k (8).
  // Device d_jobs is shifted by window.first = R * (capacity - top_k), while host G.dn.jobs is unshifted.
  const int capacities[] = {8, 32};
  const int top_ks[] = {8, 12, 16};
  const int rows_list[] = {1, 2, 4, 8, 9, 16, 32};
  for (int cap : capacities) {
    for (int top_k : top_ks) {
      if (top_k > cap) continue;
      for (int R : rows_list) {
        const auto win = crucible::MoeJobWindowFor(R, top_k, cap);
        const int dev_first_u = crucible::MoeSharedDeviceJobOffset(R, top_k);
        const int host_first_u = crucible::MoeSharedHostJobOffset(R, cap);
        const int chunks = crucible::MoeSharedChunks(R);
        assert(win.first + dev_first_u == host_first_u);
        assert(dev_first_u + chunks == win.count);
        if (cap > top_k) {
          // Indexing host G.dn.jobs by dev_first_u would hit a routed expert slot, never the shared slot.
          assert(dev_first_u < host_first_u);
        }
        // Simulate host G.dn.jobs layout [0..host_first_u) routed, [host_first_u..host_first_u+chunks) shared.
        std::vector<int> host_jobs(static_cast<size_t>(host_first_u + chunks), 0);
        for (int c = 0; c < chunks; ++c) host_jobs[static_cast<size_t>(host_first_u + c)] = 1000 + c;
        const int* dev_jobs = host_jobs.data() + win.first;
        for (int c = 0; c < chunks; ++c) {
          assert(dev_jobs[dev_first_u + c] == 1000 + c);
          assert(host_jobs[static_cast<size_t>(host_first_u + c)] == 1000 + c);
          assert(&dev_jobs[dev_first_u + c] == &host_jobs[static_cast<size_t>(host_first_u + c)]);
        }
      }
    }
  }
}

void TestPeftLoraGeometryEqualityAndMismatch() {
  const crucible::PeftLoraGeometry base = crucible::PeftLoraGeometry::FromCompileTarget();
  assert(base.Valid());
  assert(base == crucible::PeftLoraGeometry::FromCompileTarget());
  auto check_diff = [&](auto mutator) {
    crucible::PeftLoraGeometry other = base;
    mutator(other);
    assert(!(other == base));
  };
  check_diff([](auto& g) { g.num_layers += 1; });
  check_diff([](auto& g) { g.qsa_period += 1; });
  check_diff([](auto& g) { g.hidden += 128; });
  check_diff([](auto& g) { g.gdn_qkv_width += 128; });
  check_diff([](auto& g) { g.gdn_value_width += 128; });
  check_diff([](auto& g) { g.gdn_heads += 4; });
  check_diff([](auto& g) { g.qsa_q_width += 128; });
  check_diff([](auto& g) { g.qsa_kv_width += 128; });
  check_diff([](auto& g) { g.qsa_out_width += 128; });
  check_diff([](auto& g) { g.experts += 8; });
  check_diff([](auto& g) { g.moe_inter += 128; });
  check_diff([](auto& g) { g.vocab += 128; });
}

}  // namespace

int main() {
  TestSpillStateDiskPdAndReadyIdentityIsolation();
  TestZeroDeltaAdapterBitExactParityAndZeroGpuBytes();
  TestSharedDownFastPathVsGeneralFallbackParity();
  TestPhaseRoutingSharedExpertHostVsDeviceOffsets();
  TestPeftLoraGeometryEqualityAndMismatch();
  std::puts("peft_lora_engine_integration_test: ok");
  return 0;
}
