#include "../engine/layers/peft_lora.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

uint16_t F32ToBf16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounded = u + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

uint16_t F32ToF16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -14) return static_cast<uint16_t>(sign);
  return static_cast<uint16_t>(sign | static_cast<uint32_t>((exp + 15) << 10) | (mant >> 13));
}

struct RawTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> raw;
};

RawTensor MakeBf16BitsTensor(const std::string& name, const std::vector<int64_t>& shape,
                             const std::vector<uint16_t>& bits) {
  RawTensor t{name, "BF16", shape, {}};
  t.raw.resize(bits.size() * 2);
  if (!bits.empty()) std::memcpy(t.raw.data(), bits.data(), t.raw.size());
  return t;
}

RawTensor MakeF16BitsTensor(const std::string& name, const std::vector<int64_t>& shape,
                            const std::vector<uint16_t>& bits) {
  RawTensor t{name, "F16", shape, {}};
  t.raw.resize(bits.size() * 2);
  if (!bits.empty()) std::memcpy(t.raw.data(), bits.data(), t.raw.size());
  return t;
}

RawTensor MakeF32BitsTensor(const std::string& name, const std::vector<int64_t>& shape,
                            const std::vector<uint32_t>& bits) {
  RawTensor t{name, "F32", shape, {}};
  t.raw.resize(bits.size() * 4);
  if (!bits.empty()) std::memcpy(t.raw.data(), bits.data(), t.raw.size());
  return t;
}

RawTensor MakeBf16Tensor(const std::string& name, const std::vector<int64_t>& shape,
                         const std::vector<float>& vals) {
  std::vector<uint16_t> bits(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) bits[i] = F32ToBf16(vals[i]);
  return MakeBf16BitsTensor(name, shape, bits);
}

RawTensor MakeF16Tensor(const std::string& name, const std::vector<int64_t>& shape,
                        const std::vector<float>& vals) {
  std::vector<uint16_t> bits(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) bits[i] = F32ToF16(vals[i]);
  return MakeF16BitsTensor(name, shape, bits);
}

RawTensor MakeF32Tensor(const std::string& name, const std::vector<int64_t>& shape,
                        const std::vector<float>& vals) {
  RawTensor t{name, "F32", shape, {}};
  t.raw.resize(vals.size() * 4);
  if (!vals.empty()) std::memcpy(t.raw.data(), vals.data(), t.raw.size());
  return t;
}

std::vector<uint8_t> BuildSafetensors(const std::vector<RawTensor>& tensors,
                                      const std::string& extra_header = "") {
  std::string header = "{";
  size_t total_payload = 0;
  for (const auto& t : tensors) total_payload += t.raw.size();
  std::vector<uint8_t> payload;
  payload.reserve(total_payload);
  for (size_t idx = 0; idx < tensors.size(); ++idx) {
    const RawTensor& t = tensors[idx];
    if (idx > 0) header += ",";
    const size_t begin = payload.size();
    payload.insert(payload.end(), t.raw.begin(), t.raw.end());
    std::string shape_str;
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) shape_str += ",";
      shape_str += std::to_string(t.shape[i]);
    }
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape_str +
              "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
  }
  header += extra_header + "}";
  std::vector<uint8_t> out;
  out.reserve(8 + header.size() + payload.size());
  out.resize(8);
  const uint64_t hlen = header.size();
  std::memcpy(out.data(), &hlen, 8);
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& tag) {
    const fs::path base = fs::temp_directory_path();
    path = base / ("crucible_peft_lora_" + tag + "_" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void WriteBytes(const fs::path& p, const std::vector<uint8_t>& data) {
  std::ofstream f(p, std::ios::binary);
  assert(f.good());
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  assert(f.good());
}

void WriteText(const fs::path& p, const std::string& text) {
  std::ofstream f(p, std::ios::binary);
  assert(f.good());
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
  assert(f.good());
}

template <class Fn>
void ExpectReject(Fn&& fn, const char* needle) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    if (!std::strstr(e.what(), needle)) {
      std::fprintf(stderr, "FAIL: error '%s' does not contain '%s'\n", e.what(), needle);
      assert(false);
    }
    return;
  } catch (const std::runtime_error& e) {
    if (!std::strstr(e.what(), needle)) {
      std::fprintf(stderr, "FAIL: runtime error '%s' does not contain '%s'\n", e.what(), needle);
      assert(false);
    }
    return;
  }
  std::fprintf(stderr, "FAIL: expected rejection containing '%s', but succeeded\n", needle);
  assert(false);
}

crucible::PeftLoraGeometry MakeCompactGeom() {
  crucible::PeftLoraGeometry g;
  g.num_layers = 4;
  g.qsa_period = 4;
  g.hidden = 128;
  g.gdn_qkv_width = 256;
  g.gdn_value_width = 128;
  g.gdn_heads = 16;
  g.qsa_q_width = 256;
  g.qsa_kv_width = 64;
  g.qsa_out_width = 128;
  g.experts = 32;
  g.moe_inter = 128;
  g.vocab = 192;
  return g;
}

crucible::PeftLoraGeometry MakeQwen4Geom() {
  crucible::PeftLoraGeometry g;
  g.num_layers = 40;
  g.qsa_period = 4;
  g.hidden = 2048;
  g.gdn_qkv_width = 8192;
  g.gdn_value_width = 4096;
  g.gdn_heads = 32;
  g.qsa_q_width = 8192;
  g.qsa_kv_width = 512;
  g.qsa_out_width = 4096;
  g.experts = 256;
  g.moe_inter = 512;
  g.vocab = 248320;
  return g;
}

crucible::PeftLoraGeometry MakeFlashNextGeom() {
  crucible::PeftLoraGeometry g;
  g.num_layers = 48;
  g.qsa_period = 4;
  g.hidden = 2560;
  g.gdn_qkv_width = 10240;
  g.gdn_value_width = 6144;
  g.gdn_heads = 48;
  g.qsa_q_width = 12288;
  g.qsa_kv_width = 512;
  g.qsa_out_width = 6144;
  g.experts = 512;
  g.moe_inter = 640;
  g.vocab = 248320;
  return g;
}

std::vector<float> MakePattern(size_t n, float freq, float amp, float phase) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = std::sin(freq * static_cast<float>(i + 1) + phase) * amp;
  }
  return v;
}

void TestGeometryAndTargets() {
  const auto compiled = crucible::PeftLoraGeometry::FromCompileTarget();
  assert(compiled.Valid());
  assert(compiled.num_layers == crucible::kLayers);
  assert(compiled.hidden == crucible::kHidden);
  assert(compiled.vocab == crucible::kVocab);

  const auto q4 = MakeQwen4Geom();
  assert(q4.Valid());
  assert(!q4.IsQsaLayer(0));
  assert(q4.IsQsaLayer(3));
  assert(q4.IsQsaLayer(39));
  assert(q4.TargetDims(crucible::PeftLoraTarget::kGdnQkv) == std::make_pair(2048, 8192));
  assert(q4.TargetDims(crucible::PeftLoraTarget::kGdnOut) == std::make_pair(4096, 2048));
  assert(q4.TargetDims(crucible::PeftLoraTarget::kQsaO) == std::make_pair(4096, 2048));
  assert(q4.TargetDims(crucible::PeftLoraTarget::kShDown) == std::make_pair(512, 2048));
  assert(q4.TargetDims(crucible::PeftLoraTarget::kLmHead) == std::make_pair(2048, 248320));

  const auto fn = MakeFlashNextGeom();
  assert(fn.Valid());
  assert(fn.IsQsaLayer(47));
  assert(fn.TargetDims(crucible::PeftLoraTarget::kGdnQkv) == std::make_pair(2560, 10240));
  assert(fn.TargetDims(crucible::PeftLoraTarget::kQsaQ) == std::make_pair(2560, 12288));
  assert(fn.TargetDims(crucible::PeftLoraTarget::kShDown) == std::make_pair(640, 2560));
}

void TestConfigParsingAndFailClosed() {
  const std::string cyber_cfg = R"({
    "alpha_pattern": {},
    "auto_mapping": null,
    "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
    "bias": "none",
    "corda_config": null,
    "eva_config": null,
    "exclude_modules": null,
    "fan_in_fan_out": false,
    "inference_mode": true,
    "init_lora_weights": true,
    "layer_replication": null,
    "layers_pattern": null,
    "layers_to_transform": null,
    "loftq_config": {},
    "lora_alpha": 64,
    "lora_bias": false,
    "lora_dropout": 0.0,
    "megatron_config": null,
    "megatron_core": "megatron.core",
    "modules_to_save": null,
    "peft_type": "LORA",
    "qalora_group_size": 16,
    "r": 32,
    "rank_pattern": {},
    "revision": null,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"],
    "target_parameters": null,
    "task_type": "CAUSAL_LM",
    "trainable_token_indices": null,
    "use_dora": false,
    "use_qalora": false,
    "use_rslora": false
  })";
  const auto cfg = crucible::ParsePeftLoraConfig(cyber_cfg);
  assert(cfg.r == 32);
  assert(cfg.lora_alpha == 64.0);
  assert(!cfg.use_rslora);
  assert(std::fabs(cfg.scale - 2.0f) < 1e-7f);
  assert(cfg.peft_type == "LORA");
  assert(cfg.target_modules.size() == 8);

  const std::string rslora_cfg = R"({
    "peft_type": "LORA",
    "target_modules": "all-linear",
    "r": 16,
    "lora_alpha": 24.5,
    "use_rslora": true,
    "layers_to_transform": [0, 3],
    "layers_pattern": "layers",
    "bias": null,
    "fan_in_fan_out": null,
    "use_dora": null,
    "dora": false,
    "loftq_config": null,
    "modules_to_save": [],
    "rank_pattern": {},
    "alpha_pattern": {}
  })";
  const auto rscfg = crucible::ParsePeftLoraConfig(rslora_cfg);
  assert(rscfg.r == 16);
  assert(rscfg.use_rslora);
  assert(std::fabs(rscfg.scale - static_cast<float>(24.5 / 4.0)) < 1e-6f);
  assert(rscfg.layers_to_transform.size() == 2 && rscfg.layers_to_transform[0] == 0 && rscfg.layers_to_transform[1] == 3);

  // Fail-closed config rejections.
  ExpectReject([] { crucible::ParsePeftLoraConfig(""); }, "empty");
  ExpectReject([] { crucible::ParsePeftLoraConfig("{bad"); }, "malformed");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"IA3","target_modules":["o_proj"],"r":8,"lora_alpha":8})");
  }, "peft_type");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":[],"r":8,"lora_alpha":8})");
  }, "target_modules");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":"","r":8,"lora_alpha":8})");
  }, "target_modules");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":0,"lora_alpha":8})");
  }, "rank r");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":257,"lora_alpha":8})");
  }, "rank r");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":0})");
  }, "lora_alpha");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":-2})");
  }, "lora_alpha");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":1e-100})");
  }, "underflows");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"use_dora":true})");
  }, "DoRA");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"dora":true})");
  }, "DoRA");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"use_qalora":true})");
  }, "QALoRA");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"fan_in_fan_out":true})");
  }, "fan_in_fan_out");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"bias":"lora_only"})");
  }, "bias");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"lora_bias":true})");
  }, "lora_bias");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"loftq_config":{"loftq_bits":4}})");
  }, "loftq_config");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"rank_pattern":{"o_proj":16}})");
  }, "rank_pattern");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"alpha_pattern":{"o_proj":32}})");
  }, "alpha_pattern");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"modules_to_save":["embed_tokens"]})");
  }, "modules_to_save");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"target_parameters":["mlp.experts.gate_up_proj"]})");
  }, "target_parameters");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"layer_replication":[[0,2]]})");
  }, "layer_replication");
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"r":8,"lora_alpha":8})");
  }, "duplicate key");
}

void TestAll14TargetsDtypesAndCpuRef() {
  const auto geom = MakeCompactGeom();
  constexpr int kRank = 6;

  struct TargetCase {
    int layer;
    crucible::PeftLoraTarget target;
    const char* prefix_a;
    const char* prefix_b;
  };
  const TargetCase cases[14] = {
      {0, crucible::PeftLoraTarget::kGdnQkv, "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
       "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight"},
      {0, crucible::PeftLoraTarget::kGdnZ, "base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_A.default.weight",
       "base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_B.default.weight"},
      {1, crucible::PeftLoraTarget::kGdnA, "model.layers.1.linear_attn.in_proj_a.lora_A.weight",
       "model.layers.1.linear_attn.in_proj_a.lora_B.weight"},
      {1, crucible::PeftLoraTarget::kGdnB, "model.language_model.layers.1.linear_attn.in_proj_b.lora_A.default.weight",
       "model.language_model.layers.1.linear_attn.in_proj_b.lora_B.default.weight"},
      {2, crucible::PeftLoraTarget::kGdnOut, "layers.2.linear_attn.out_proj.lora_A.weight",
       "layers.2.linear_attn.out_proj.lora_B.weight"},
      {3, crucible::PeftLoraTarget::kQsaQ, "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
       "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"},
      {3, crucible::PeftLoraTarget::kQsaK, "model.layers.3.self_attn.k_proj.lora_A.default.weight",
       "model.layers.3.self_attn.k_proj.lora_B.default.weight"},
      {3, crucible::PeftLoraTarget::kQsaV, "base_model.model.model.language_model.layers.3.self_attn.v_proj.lora_A.weight",
       "base_model.model.model.language_model.layers.3.self_attn.v_proj.lora_B.weight"},
      {3, crucible::PeftLoraTarget::kQsaO, "base_model.model.layers.3.self_attn.o_proj.lora_A.default.weight",
       "base_model.model.layers.3.self_attn.o_proj.lora_B.default.weight"},
      {0, crucible::PeftLoraTarget::kMoeGate, "base_model.model.model.layers.0.mlp.gate.lora_A.weight",
       "base_model.model.model.layers.0.mlp.gate.lora_B.weight"},
      {1, crucible::PeftLoraTarget::kShGate, "model.layers.1.mlp.shared_expert.gate_proj.lora_A.weight",
       "model.layers.1.mlp.shared_expert.gate_proj.lora_B.weight"},
      {2, crucible::PeftLoraTarget::kShUp, "model.layers.2.mlp.shared_expert.up_proj.lora_A.default.weight",
       "model.layers.2.mlp.shared_expert.up_proj.lora_B.default.weight"},
      {3, crucible::PeftLoraTarget::kShDown, "base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_A.weight",
       "base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_B.weight"},
      {-1, crucible::PeftLoraTarget::kLmHead, "base_model.model.lm_head.lora_A.default.weight",
       "lm_head.lora_B.weight"},
  };

  for (int mode = 0; mode < 3; ++mode) {
    const bool use_rslora = (mode == 1);
    const double alpha = (mode == 0) ? 12.0 : (mode == 1 ? 15.0 : 9.0);
    const std::string cfg_json =
        std::string(R"({"peft_type":"LORA","target_modules":"all-linear","r":)") + std::to_string(kRank) +
        R"(,"lora_alpha":)" + std::to_string(alpha) + R"(,"use_rslora":)" + (use_rslora ? "true" : "false") + "}";
    const auto cfg = crucible::ParsePeftLoraConfig(cfg_json);

    std::vector<RawTensor> tensors;
    tensors.reserve(28);
    for (int idx = 0; idx < 14; ++idx) {
      const auto [in_dim, out_dim] = geom.TargetDims(cases[idx].target);
      const auto a_vals = MakePattern(static_cast<size_t>(kRank) * in_dim, 0.17f + 0.01f * idx, 0.25f, 0.3f * idx);
      const auto b_vals = MakePattern(static_cast<size_t>(out_dim) * kRank, 0.13f + 0.01f * idx, 0.15f, 0.5f * idx);
      if (mode == 0) {
        tensors.push_back(MakeBf16Tensor(cases[idx].prefix_a, {kRank, in_dim}, a_vals));
        tensors.push_back(MakeBf16Tensor(cases[idx].prefix_b, {out_dim, kRank}, b_vals));
      } else if (mode == 1) {
        tensors.push_back(MakeF16Tensor(cases[idx].prefix_a, {kRank, in_dim}, a_vals));
        tensors.push_back(MakeF16Tensor(cases[idx].prefix_b, {out_dim, kRank}, b_vals));
      } else {
        tensors.push_back(MakeF32Tensor(cases[idx].prefix_a, {kRank, in_dim}, a_vals));
        tensors.push_back(MakeF32Tensor(cases[idx].prefix_b, {out_dim, kRank}, b_vals));
      }
    }
    const auto st_bytes = BuildSafetensors(tensors);
    const auto host = crucible::ParsePeftLoraSafetensors(st_bytes.data(), st_bytes.size(), cfg, geom);
    assert(host.Valid());
    assert(host.registered_modules == 14);
    assert(host.active_modules == 14);
    assert(host.skipped_zero_modules == 0);
    assert(host.HasTrunkTargets());
    assert(host.HasLmHead());
    assert(host.HasGdnLayer(0) && host.HasGdnLayer(1) && host.HasGdnLayer(2) && !host.HasGdnLayer(3));
    assert(!host.HasQsaLayer(0) && host.HasQsaLayer(3));
    assert(host.HasMoeGate(0) && !host.HasMoeGate(1));
    assert(host.HasSharedGateUp(1) && host.HasSharedGateUp(2) && !host.HasSharedGateUp(0));
    assert(host.HasSharedDown(3) && !host.HasSharedDown(0));

    const double expected_scale = use_rslora ? (alpha / std::sqrt(double(kRank))) : (alpha / double(kRank));
    constexpr int kRows = 5;
    for (int idx = 0; idx < 14; ++idx) {
      const auto* mod = host.Find(cases[idx].layer, cases[idx].target);
      assert(mod != nullptr && mod->Active());
      assert(mod->a_is_bf16 == (mode == 0));
      assert(mod->b_is_bf16 == (mode == 0));
      const int in_dim = mod->in_dim;
      const int out_dim = mod->out_dim;
      const int x_ld = in_dim + 5;
      const int out_ld = out_dim + 7;
      std::vector<float> x(static_cast<size_t>(kRows) * x_ld, -999.f);
      std::vector<float> base(static_cast<size_t>(kRows) * out_ld, -777.f);
      for (int t = 0; t < kRows; ++t) {
        for (int d = 0; d < in_dim; ++d) x[t * x_ld + d] = std::sin(0.23f * (t + 1) + 0.05f * d);
        for (int o = 0; o < out_dim; ++o) base[t * out_ld + o] = std::cos(0.11f * (t + 2) + 0.03f * o);
      }

      std::vector<float> got = base;
      crucible::PeftLoraAddRef(host, cases[idx].layer, cases[idx].target, x.data(), x_ld, got.data(), out_ld, kRows);

      double max_err = 0.0;
      for (int t = 0; t < kRows; ++t) {
        for (int o = out_dim; o < out_ld; ++o) assert(got[t * out_ld + o] == -777.f);
        std::vector<double> mid(kRank, 0.0);
        for (int k = 0; k < kRank; ++k) {
          double dot = 0.0;
          for (int d = 0; d < in_dim; ++d) dot += double(x[t * x_ld + d]) * double(mod->a_f32[k * in_dim + d]);
          mid[k] = expected_scale * dot;
        }
        for (int o = 0; o < out_dim; ++o) {
          double delta = 0.0;
          for (int k = 0; k < kRank; ++k) {
            const double bv = mod->b_is_bf16 ? double(crucible::peft_lora_detail::Bf16ToF32(mod->b_bf16_t[k * out_dim + o]))
                                             : double(mod->b_f32_t[k * out_dim + o]);
            delta += mid[k] * bv;
          }
          max_err = std::max(max_err, std::fabs((double(got[t * out_ld + o]) - double(base[t * out_ld + o])) - delta));
        }
      }
      assert(max_err < 1e-5);

      // Row-count invariance: R=1 matches row 0 of R=5 bit-for-bit.
      std::vector<float> single = base;
      crucible::PeftLoraAddRef(*mod, x.data(), x_ld, single.data(), out_ld, 1);
      for (int o = 0; o < out_dim; ++o) assert(single[o] == got[o]);
    }
  }
}

void TestQwen4CyberSparseSkipSimulation() {
  const auto geom = MakeQwen4Geom();
  constexpr int kRank = 32;
  const std::string cfg_json = R"({
    "peft_type": "LORA",
    "r": 32,
    "lora_alpha": 64,
    "use_rslora": false,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
  })";
  const auto cfg = crucible::ParsePeftLoraConfig(cfg_json);

  // Reusable BF16 buffers to keep synthetic 190-module build fast (< 45 MiB total safetensors).
  auto make_nonzero = [](size_t n, uint16_t val) { return std::vector<uint16_t>(n, val); };
  auto make_signed_zeros = [](size_t n) {
    std::vector<uint16_t> z(n, 0x0000u);
    for (size_t i = 1; i < n; i += 2) z[i] = 0x8000u;  // mix +0.0 and -0.0
    return z;
  };
  const uint16_t bf16_quarter = F32ToBf16(0.25f);
  const uint16_t bf16_eighth = F32ToBf16(0.125f);

  const auto a_2048_nz = make_nonzero(size_t(kRank) * 2048, bf16_quarter);
  const auto a_2048_zero = make_signed_zeros(size_t(kRank) * 2048);
  const auto a_4096_nz = make_nonzero(size_t(kRank) * 4096, bf16_quarter);
  const auto a_512_nz = make_nonzero(size_t(kRank) * 512, bf16_quarter);
  const auto b_8192_zero = make_signed_zeros(size_t(8192) * kRank);
  const auto b_512_zero = make_signed_zeros(size_t(512) * kRank);
  const auto b_512_nz = make_nonzero(size_t(512) * kRank, bf16_eighth);
  const auto b_2048_nz = make_nonzero(size_t(2048) * kRank, bf16_eighth);

  std::vector<RawTensor> tensors;
  tensors.reserve(380);
  for (int li = 0; li < geom.num_layers; ++li) {
    const std::string pfx = "base_model.model.model.language_model.layers." + std::to_string(li) + ".";
    if (geom.IsQsaLayer(li)) {
      // 3 zero-masked QSA modules (q_proj, k_proj, v_proj) + 1 active residual-write o_proj.
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.q_proj.lora_A.weight", {kRank, 2048}, a_2048_nz));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.q_proj.lora_B.weight", {8192, kRank}, b_8192_zero));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.k_proj.lora_A.weight", {kRank, 2048}, a_2048_nz));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.k_proj.lora_B.weight", {512, kRank}, b_512_zero));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.v_proj.lora_A.weight", {kRank, 2048}, a_2048_zero));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.v_proj.lora_B.weight", {512, kRank}, b_512_nz));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.o_proj.lora_A.weight", {kRank, 4096}, a_4096_nz));
      tensors.push_back(MakeBf16BitsTensor(pfx + "self_attn.o_proj.lora_B.weight", {2048, kRank}, b_2048_nz));
    } else {
      // 1 active GDN residual-write linear_attn.out_proj.
      tensors.push_back(MakeBf16BitsTensor(pfx + "linear_attn.out_proj.lora_A.weight", {kRank, 4096}, a_4096_nz));
      tensors.push_back(MakeBf16BitsTensor(pfx + "linear_attn.out_proj.lora_B.weight", {2048, kRank}, b_2048_nz));
    }
    // 2 zero-masked shared expert modules (gate_proj, up_proj) + 1 active shared_expert.down_proj.
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.gate_proj.lora_A.weight", {kRank, 2048}, a_2048_nz));
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.gate_proj.lora_B.weight", {512, kRank}, b_512_zero));
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.up_proj.lora_A.weight", {kRank, 2048}, a_2048_zero));
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.up_proj.lora_B.weight", {512, kRank}, b_512_nz));
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.down_proj.lora_A.weight", {kRank, 512}, a_512_nz));
    tensors.push_back(MakeBf16BitsTensor(pfx + "mlp.shared_expert.down_proj.lora_B.weight", {2048, kRank}, b_2048_nz));
  }

  const auto st_bytes = BuildSafetensors(tensors);
  const auto host = crucible::ParsePeftLoraSafetensors(st_bytes.data(), st_bytes.size(), cfg, geom);
  assert(host.Valid());
  assert(host.registered_modules == 190);
  assert(host.active_modules == 80);
  assert(host.skipped_zero_modules == 110);
  assert(host.HasTrunkTargets());
  assert(!host.HasLmHead());

  for (int li = 0; li < geom.num_layers; ++li) {
    assert(!host.HasSharedGateUp(li));
    assert(host.HasSharedDown(li));
    assert(!host.HasMoeGate(li));
    if (geom.IsQsaLayer(li)) {
      assert(host.HasQsaLayer(li));
      assert(!host.HasGdnLayer(li));
      assert(host.Find(li, crucible::PeftLoraTarget::kQsaO) != nullptr);
      assert(host.Find(li, crucible::PeftLoraTarget::kQsaQ) == nullptr);
      const auto* reg_q = host.FindRegistered(li, crucible::PeftLoraTarget::kQsaQ);
      assert(reg_q != nullptr && reg_q->registered && !reg_q->active && reg_q->a_f32.empty() && reg_q->b_bf16_t.empty());
    } else {
      assert(host.HasGdnLayer(li));
      assert(!host.HasQsaLayer(li));
      assert(host.Find(li, crucible::PeftLoraTarget::kGdnOut) != nullptr);
    }
    const auto* reg_sg = host.FindRegistered(li, crucible::PeftLoraTarget::kShGate);
    assert(reg_sg != nullptr && reg_sg->registered && !reg_sg->active && reg_sg->a_f32.empty() && reg_sg->a_bf16.empty());
  }

  // Exact VRAM budget checks: 21.25 MiB (BF16 A + BF16 B_T), 32.50 MiB (EXL3 FP32 rotated A + BF16 B_T).
  assert(host.ActiveWeightBytes(/*exl3_rotated_a=*/false) == size_t(22282240));
  assert(host.ActiveWeightBytes(/*exl3_rotated_a=*/true) == size_t(34078720));

  // Exact zero-skip equivalence: max_abs == 0.0 on skipped targets.
  std::vector<float> x(2048, 1.375f);
  std::vector<float> base_out(512, 2.5f);
  std::vector<float> out = base_out;
  crucible::PeftLoraAddRef(host, 0, crucible::PeftLoraTarget::kShGate, x.data(), 2048, out.data(), 512, 1);
  double max_abs = 0.0;
  for (size_t i = 0; i < out.size(); ++i) max_abs = std::max(max_abs, std::fabs(double(out[i]) - double(base_out[i])));
  assert(max_abs == 0.0);

  // Also test signed -0.0 sparse-skip across BF16, F16, F32 and non-skip for subnormal non-zero values.
  const auto cg = MakeCompactGeom();
  const auto ccfg = crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":"all-linear","r":2,"lora_alpha":4})");
  {
    const auto st = BuildSafetensors({
        MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {2, 128}, std::vector<uint16_t>(256, 0x8000u)),
        MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 2}, std::vector<uint16_t>(256, bf16_quarter)),
        MakeF16BitsTensor("model.layers.1.mlp.shared_expert.down_proj.lora_A.weight", {2, 128}, std::vector<uint16_t>(256, F32ToF16(0.5f))),
        MakeF16BitsTensor("model.layers.1.mlp.shared_expert.down_proj.lora_B.weight", {128, 2}, std::vector<uint16_t>(256, 0x8000u)),
        MakeF32BitsTensor("model.layers.3.self_attn.o_proj.lora_A.weight", {2, 128}, std::vector<uint32_t>(256, 0x80000000u)),
        MakeF32BitsTensor("model.layers.3.self_attn.o_proj.lora_B.weight", {128, 2}, std::vector<uint32_t>(256, 0x3F800000u)),
    });
    const auto all_zero = crucible::ParsePeftLoraSafetensors(st.data(), st.size(), ccfg, cg);
    assert(all_zero.Valid());
    assert(all_zero.registered_modules == 3);
    assert(all_zero.active_modules == 0);
    assert(all_zero.skipped_zero_modules == 3);
    assert(!all_zero.HasTrunkTargets());
    assert(!all_zero.HasLmHead());
  }
  {
    // Subnormal values (0x0001 in BF16/F16, 0x00000001 in F32) are NOT zero and MUST stay active!
    std::vector<uint16_t> bf16_sub(256, 0x8000u);
    bf16_sub[17] = 0x0001u;
    std::vector<uint16_t> f16_sub(256, 0x0000u);
    f16_sub[9] = 0x8001u;
    std::vector<uint32_t> f32_sub(256, 0x80000000u);
    f32_sub[4] = 0x00000001u;
    const auto st = BuildSafetensors({
        MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {2, 128}, bf16_sub),
        MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 2}, bf16_sub),
        MakeF16BitsTensor("model.layers.1.mlp.shared_expert.down_proj.lora_A.weight", {2, 128}, f16_sub),
        MakeF16BitsTensor("model.layers.1.mlp.shared_expert.down_proj.lora_B.weight", {128, 2}, f16_sub),
        MakeF32BitsTensor("model.layers.3.self_attn.o_proj.lora_A.weight", {2, 128}, f32_sub),
        MakeF32BitsTensor("model.layers.3.self_attn.o_proj.lora_B.weight", {128, 2}, f32_sub),
    });
    const auto sub_host = crucible::ParsePeftLoraSafetensors(st.data(), st.size(), ccfg, cg);
    assert(sub_host.active_modules == 3 && sub_host.skipped_zero_modules == 0);
  }
}

void TestSafetensorsFailClosedMatrix() {
  const auto geom = MakeCompactGeom();
  const auto cfg = crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":"all-linear","r":4,"lora_alpha":8})");
  const auto good_a = MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, std::vector<float>(4 * 128, 0.25f));
  const auto good_b = MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, std::vector<float>(128 * 4, 0.25f));

  // Empty safetensors (0 tensors).
  ExpectReject([&] {
    const auto b = BuildSafetensors({});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "no LoRA tensors");

  // Unmatched A or B half of a pair.
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "missing lora_B");
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "missing lora_A");

  // Unknown module name.
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.0.mlp.experts.0.gate_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.f));
    const auto bad_b = MakeF32Tensor("model.layers.0.mlp.experts.0.gate_proj.lora_B.weight", {128, 4}, std::vector<float>(512, 0.f));
    const auto b = BuildSafetensors({bad_a, bad_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "unsupported tensor");

  // Wrong layer index (out of range, leading zero).
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.4.linear_attn.out_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.f));
    const auto bad_b = MakeF32Tensor("model.layers.4.linear_attn.out_proj.lora_B.weight", {128, 4}, std::vector<float>(512, 0.f));
    const auto b = BuildSafetensors({bad_a, bad_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "layer index");
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.00.linear_attn.out_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.f));
    const auto bad_b = MakeF32Tensor("model.layers.00.linear_attn.out_proj.lora_B.weight", {128, 4}, std::vector<float>(512, 0.f));
    const auto b = BuildSafetensors({bad_a, bad_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "unsupported tensor");

  // QSA target on GDN layer (layer 0) and GDN target on QSA layer (layer 3).
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.0.self_attn.o_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.f));
    const auto bad_b = MakeF32Tensor("model.layers.0.self_attn.o_proj.lora_B.weight", {128, 4}, std::vector<float>(512, 0.f));
    const auto b = BuildSafetensors({bad_a, bad_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "does not match layer");
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.3.linear_attn.out_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.f));
    const auto bad_b = MakeF32Tensor("model.layers.3.linear_attn.out_proj.lora_B.weight", {128, 4}, std::vector<float>(512, 0.f));
    const auto b = BuildSafetensors({bad_a, bad_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "does not match layer");

  // Shape mismatch (even when all-zero!).
  ExpectReject([&] {
    const auto bad_a = MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 127}, std::vector<float>(4 * 127, 0.f));
    const auto b = BuildSafetensors({bad_a, good_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "shape mismatch");

  // Duplicate target alias across prefix styles.
  ExpectReject([&] {
    const auto dup_a = MakeF32Tensor("base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, std::vector<float>(512, 0.25f));
    const auto b = BuildSafetensors({good_a, dup_a, good_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
  }, "duplicate");

  // CRITICAL: NaN / Inf inside a zero-partnered tensor MUST STILL FAIL CLOSED before sparse-skip!
  // 1. F32: A all-zero, B has NaN; and B all-zero, A has -Inf.
  {
    std::vector<float> zero(512, 0.f);
    std::vector<float> nan_v(512, 0.f);
    nan_v[42] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> inf_v(512, 0.f);
    inf_v[19] = -std::numeric_limits<float>::infinity();
    ExpectReject([&] {
      const auto b = BuildSafetensors({
          MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, zero),
          MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, nan_v),
      });
      crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    }, "non-finite");
    ExpectReject([&] {
      const auto b = BuildSafetensors({
          MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, inf_v),
          MakeF32Tensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, zero),
      });
      crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    }, "non-finite");
  }
  // 2. BF16: A all-zero (-0.0), B has BF16 NaN (0x7FC0) and Inf (0xFF80).
  {
    std::vector<uint16_t> zero(512, 0x8000u);
    std::vector<uint16_t> bad(512, 0x0000u);
    bad[5] = 0x7FC0u;
    ExpectReject([&] {
      const auto b = BuildSafetensors({
          MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, zero),
          MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, bad),
      });
      crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    }, "non-finite");
    bad[5] = 0xFF80u;
    ExpectReject([&] {
      const auto b = BuildSafetensors({
          MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, bad),
          MakeBf16BitsTensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, zero),
      });
      crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    }, "non-finite");
  }
  // 3. F16: B all-zero, A has F16 NaN (0x7E00).
  {
    std::vector<uint16_t> zero(512, 0x0000u);
    std::vector<uint16_t> bad(512, 0x0000u);
    bad[11] = 0x7E00u;
    ExpectReject([&] {
      const auto b = BuildSafetensors({
          MakeF16BitsTensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, bad),
          MakeF16BitsTensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, zero),
      });
      crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    }, "non-finite");
  }

  // Layer not in layers_to_transform (including unsorted manual config).
  const auto limited_cfg = crucible::ParsePeftLoraConfig(
      R"({"peft_type":"LORA","target_modules":"all-linear","r":4,"lora_alpha":8,"layers_to_transform":[3,1]})");
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a, good_b});
    crucible::ParsePeftLoraSafetensors(b.data(), b.size(), limited_cfg, geom);
  }, "layers_to_transform");

  // Overlapping data_offsets must be rejected fail-closed.
  {
    const std::string hdr =
        R"({"model.layers.0.linear_attn.out_proj.lora_A.weight":{"dtype":"F32","shape":[4,128],"data_offsets":[0,2048]},)"
        R"("model.layers.0.linear_attn.out_proj.lora_B.weight":{"dtype":"F32","shape":[128,4],"data_offsets":[1024,3072]}})";
    std::vector<uint8_t> raw(8 + hdr.size() + 3072, 0);
    const uint64_t hlen = hdr.size();
    std::memcpy(raw.data(), &hlen, 8);
    std::memcpy(raw.data() + 8, hdr.data(), hdr.size());
    ExpectReject([&] { crucible::ParsePeftLoraSafetensors(raw.data(), raw.size(), cfg, geom); }, "overlapping");
  }

  // Non-boolean dora value rejected.
  ExpectReject([] {
    crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":["o_proj"],"r":8,"lora_alpha":8,"dora":{}})");
  }, "boolean or null");

  // PeftLoraAddRef rejects invalid pointers / leading dims on an active module.
  {
    const auto b = BuildSafetensors({good_a, good_b});
    const auto h = crucible::ParsePeftLoraSafetensors(b.data(), b.size(), cfg, geom);
    const auto* m = h.Find(0, crucible::PeftLoraTarget::kGdnOut);
    assert(m != nullptr);
    std::vector<float> buf(128, 0.f);
    ExpectReject([&] { crucible::PeftLoraAddRef(*m, nullptr, 128, buf.data(), 128, 1); }, "invalid pointers");
    ExpectReject([&] { crucible::PeftLoraAddRef(*m, buf.data(), 64, buf.data(), 128, 1); }, "invalid pointers");
  }
}

void TestHadamardPreRotationIdentity() {
  const auto geom = MakeCompactGeom();
  constexpr int kRank = 8;
  constexpr int kDim = 256;
  const auto cfg = crucible::ParsePeftLoraConfig(R"({"peft_type":"LORA","target_modules":"all-linear","r":8,"lora_alpha":16})");
  auto g256 = geom;
  g256.hidden = kDim;
  g256.gdn_value_width = kDim;
  g256.qsa_out_width = kDim;

  const auto a_vals = MakePattern(static_cast<size_t>(kRank) * kDim, 0.19f, 0.2f, 0.1f);
  const auto b_vals = MakePattern(static_cast<size_t>(kDim) * kRank, 0.11f, 0.15f, 0.4f);
  const auto st_bytes = BuildSafetensors({
      MakeBf16Tensor("model.layers.0.linear_attn.out_proj.lora_A.weight", {kRank, kDim}, a_vals),
      MakeBf16Tensor("model.layers.0.linear_attn.out_proj.lora_B.weight", {kDim, kRank}, b_vals),
  });
  const auto host = crucible::ParsePeftLoraSafetensors(st_bytes.data(), st_bytes.size(), cfg, g256);
  const auto* mod = host.Find(0, crucible::PeftLoraTarget::kGdnOut);
  assert(mod != nullptr && mod->Active());

  // Mixed-sign non-unit F16 suh scale vector.
  std::vector<uint16_t> suh_f16(kDim);
  const float scale_choices[6] = {1.0f, -1.0f, 0.5f, -1.5f, 2.25f, -0.75f};
  for (int i = 0; i < kDim; ++i) suh_f16[i] = F32ToF16(scale_choices[i % 6]);

  const std::vector<float> a_rot = crucible::RotatePeftLoraAForExl3F16Scale(*mod, suh_f16.data());
  assert(a_rot.size() == mod->a_f32.size());

  // Build R=4 input vectors x and EXL3-transformed xh = (Wht128 / sqrt(128)) * diag(suh) * x.
  constexpr int kRows = 4;
  std::vector<float> x(static_cast<size_t>(kRows) * kDim);
  std::vector<float> xh(static_cast<size_t>(kRows) * kDim);
  constexpr float kNorm = 0.08838834764831845f;
  for (int t = 0; t < kRows; ++t) {
    for (int i = 0; i < kDim; ++i) x[t * kDim + i] = std::cos(0.07f * i + 0.37f * t);
    for (int b0 = 0; b0 < kDim; b0 += 128) {
      float buf[128];
      for (int i = 0; i < 128; ++i) {
        buf[i] = x[t * kDim + b0 + i] * crucible::Exl3F16BitsToF32(suh_f16[b0 + i]);
      }
      for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += stride * 2) {
          for (int i = 0; i < stride; ++i) {
            const float u = buf[base + i];
            const float v = buf[base + i + stride];
            buf[base + i] = u + v;
            buf[base + i + stride] = u - v;
          }
        }
      }
      for (int i = 0; i < 128; ++i) xh[t * kDim + b0 + i] = buf[i] * kNorm;
    }
  }

  // Direct identity: (H(x) @ Rotate(A)^T) == (x @ A^T) within < 1e-4.
  float max_dot_err = 0.f;
  for (int t = 0; t < kRows; ++t) {
    for (int k = 0; k < kRank; ++k) {
      float d_std = 0.f, d_rot = 0.f;
      for (int i = 0; i < kDim; ++i) {
        d_std = std::fmaf(x[t * kDim + i], mod->a_f32[k * kDim + i], d_std);
        d_rot = std::fmaf(xh[t * kDim + i], a_rot[k * kDim + i], d_rot);
      }
      max_dot_err = std::max(max_dot_err, std::fabs(d_std - d_rot));
    }
  }
  assert(max_dot_err < 1e-4f);

  // Full PeftLoraAddRef parity with standard A vs rotated A on xh.
  std::vector<float> out_std(static_cast<size_t>(kRows) * kDim, 0.5f);
  std::vector<float> out_rot = out_std;
  crucible::PeftLoraAddRef(*mod, x.data(), kDim, out_std.data(), kDim, kRows);
  crucible::PeftLoraAddRef(*mod, xh.data(), kDim, out_rot.data(), kDim, kRows, a_rot.data());
  float max_out_err = 0.f;
  for (size_t i = 0; i < out_std.size(); ++i) max_out_err = std::max(max_out_err, std::fabs(out_std[i] - out_rot[i]));
  assert(max_out_err < 1e-4f);

  // Reject invalid suh (zero / Inf).
  auto zero_suh = suh_f16;
  zero_suh[3] = 0x0000u;
  ExpectReject([&] { (void)crucible::RotatePeftLoraAForExl3F16Scale(*mod, zero_suh.data()); }, "invalid suh");
  auto inf_suh = suh_f16;
  inf_suh[5] = 0x7C00u;
  ExpectReject([&] { (void)crucible::RotatePeftLoraAForExl3F16Scale(*mod, inf_suh.data()); }, "invalid suh");
}

void TestDirectoryLoadingSecurityAndSha256() {
  const auto geom = MakeCompactGeom();
  const std::string cfg_json = R"({"peft_type":"LORA","target_modules":["out_proj"],"r":4,"lora_alpha":8})";
  auto a_vals = std::vector<float>(4 * 128, 0.5f);
  auto b_vals = std::vector<float>(128 * 4, 0.25f);
  const auto st_bytes = BuildSafetensors({
      MakeBf16Tensor("base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, a_vals),
      MakeBf16Tensor("base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, b_vals),
  });

  // 1. Direct root layout + deterministic reload.
  TempDir d_root("root");
  WriteText(d_root.path / "adapter_config.json", cfg_json);
  WriteBytes(d_root.path / "adapter_model.safetensors", st_bytes);
  const auto loaded1 = crucible::LoadPeftLora(d_root.path.string(), geom);
  const auto loaded2 = crucible::LoadPeftLora(d_root.path.string(), geom);
  assert(loaded1.Valid() && loaded1.sha256.size() == 64);
  assert(loaded1.sha256 == loaded2.sha256);

  // 2. DIR/peft layout gives identical sha256.
  TempDir d_peft("peft");
  fs::create_directories(d_peft.path / "peft");
  WriteText(d_peft.path / "peft" / "adapter_config.json", cfg_json);
  WriteBytes(d_peft.path / "peft" / "adapter_model.safetensors", st_bytes);
  const auto loaded_peft = crucible::LoadPeftLora(d_peft.path.string(), geom);
  assert(loaded_peft.sha256 == loaded1.sha256);

  // 3. Hugging Face cache snapshot symlinks to ../../blobs/<oid> load cleanly with identical sha256.
  TempDir d_hf("hf_snap");
  fs::create_directories(d_hf.path / "blobs");
  fs::create_directories(d_hf.path / "snapshots" / "rev1");
  WriteText(d_hf.path / "blobs" / "cfg_blob", cfg_json);
  WriteBytes(d_hf.path / "blobs" / "wt_blob", st_bytes);
  fs::create_symlink("../../blobs/cfg_blob", d_hf.path / "snapshots" / "rev1" / "adapter_config.json");
  fs::create_symlink("../../blobs/wt_blob", d_hf.path / "snapshots" / "rev1" / "adapter_model.safetensors");
  const auto loaded_hf = crucible::LoadPeftLora((d_hf.path / "snapshots" / "rev1").string(), geom);
  assert(loaded_hf.sha256 == loaded1.sha256);

  // 4. sha256 changes on config mutation and on single weight byte mutation.
  TempDir d_mut_cfg("mut_cfg");
  WriteText(d_mut_cfg.path / "adapter_config.json",
            R"({"peft_type":"LORA","target_modules":["out_proj"],"r":4,"lora_alpha":16})");
  WriteBytes(d_mut_cfg.path / "adapter_model.safetensors", st_bytes);
  const auto loaded_mut_cfg = crucible::LoadPeftLora(d_mut_cfg.path.string(), geom);
  assert(loaded_mut_cfg.sha256 != loaded1.sha256);

  TempDir d_mut_wt("mut_wt");
  auto mut_b_vals = b_vals;
  mut_b_vals[13] = 0.5f;
  const auto mut_st_bytes = BuildSafetensors({
      MakeBf16Tensor("base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight", {4, 128}, a_vals),
      MakeBf16Tensor("base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight", {128, 4}, mut_b_vals),
  });
  WriteText(d_mut_wt.path / "adapter_config.json", cfg_json);
  WriteBytes(d_mut_wt.path / "adapter_model.safetensors", mut_st_bytes);
  const auto loaded_mut_wt = crucible::LoadPeftLora(d_mut_wt.path.string(), geom);
  assert(loaded_mut_wt.sha256 != loaded1.sha256);

  // 5. Path validation rejections.
  ExpectReject([&] { crucible::LoadPeftLora("", geom); }, "path");
  ExpectReject([&] { crucible::LoadPeftLora(d_root.path.string() + "/../" + d_root.path.filename().string(), geom); }, "traversal");
  ExpectReject([&] { crucible::LoadPeftLora(d_root.path.string() + "\n", geom); }, "control");

  // 6. Missing files.
  TempDir d_empty("empty");
  ExpectReject([&] { crucible::LoadPeftLora(d_empty.path.string(), geom); }, "missing required file");

  // 7. FIFO (named pipe) rejected immediately without blocking.
  TempDir d_fifo("fifo");
  const fs::path fifo_cfg = d_fifo.path / "adapter_config.json";
  assert(::mkfifo(fifo_cfg.c_str(), 0600) == 0);
  WriteBytes(d_fifo.path / "adapter_model.safetensors", st_bytes);
  ExpectReject([&] { crucible::LoadPeftLora(d_fifo.path.string(), geom); }, "regular file");

  TempDir d_fifo_wt("fifo_wt");
  WriteText(d_fifo_wt.path / "adapter_config.json", cfg_json);
  const fs::path fifo_wt = d_fifo_wt.path / "adapter_model.safetensors";
  assert(::mkfifo(fifo_wt.c_str(), 0600) == 0);
  ExpectReject([&] { crucible::LoadPeftLora(d_fifo_wt.path.string(), geom); }, "regular file");

  // 8. Oversized config (> 1 MiB) and oversized sparse weights (> 512 MiB).
  TempDir d_big_cfg("big_cfg");
  WriteText(d_big_cfg.path / "adapter_config.json", std::string(crucible::kPeftLoraMaxConfigBytes + 1, ' '));
  WriteBytes(d_big_cfg.path / "adapter_model.safetensors", st_bytes);
  ExpectReject([&] { crucible::LoadPeftLora(d_big_cfg.path.string(), geom); }, "size");

  TempDir d_big_wt("big_wt");
  WriteText(d_big_wt.path / "adapter_config.json", cfg_json);
  const fs::path big_wt_path = d_big_wt.path / "adapter_model.safetensors";
  const int fd = ::open(big_wt_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
  assert(fd >= 0);
  assert(::ftruncate(fd, static_cast<off_t>(crucible::kPeftLoraMaxWeightsBytes + 1)) == 0);
  ::close(fd);
  ExpectReject([&] { crucible::LoadPeftLora(d_big_wt.path.string(), geom); }, "size");
}

void TestRandomizedSparseSkipProperty() {
  const auto geom = MakeCompactGeom();
  uint64_t rng = 0x5EEDCAFE12345678ull;
  auto next_u64 = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };

  for (int trial = 0; trial < 12; ++trial) {
    const int rank = 1 + static_cast<int>(next_u64() % 8);
    const bool rslora = (next_u64() & 1u) != 0;
    const std::string cfg_json =
        std::string(R"({"peft_type":"LORA","target_modules":"all-linear","r":)") + std::to_string(rank) +
        R"(,"lora_alpha":12,"use_rslora":)" + (rslora ? "true" : "false") + "}";
    const auto cfg = crucible::ParsePeftLoraConfig(cfg_json);

    std::vector<RawTensor> tensors;
    int expect_reg = 0, expect_act = 0, expect_skip = 0;
    for (int li = 0; li < geom.num_layers; ++li) {
      for (int ti = 0; ti < crucible::kPeftLoraTrunkTargetCount; ++ti) {
        const auto tgt = static_cast<crucible::PeftLoraTarget>(ti);
        if (!geom.TargetMatchesLayer(tgt, li)) continue;
        if ((next_u64() % 3) != 0) continue;  // include ~1/3 of valid slots
        ++expect_reg;
        const auto [in_dim, out_dim] = geom.TargetDims(tgt);
        const int zero_mode = static_cast<int>(next_u64() % 4);  // 0: active, 1: A zero, 2: B zero, 3: both zero
        if (zero_mode == 0) ++expect_act;
        else ++expect_skip;

        const std::string base = "model.layers." + std::to_string(li) + "." + crucible::PeftLoraTargetSuffix(tgt);
        const std::vector<float> a_vals = (zero_mode == 1 || zero_mode == 3)
                                              ? std::vector<float>(static_cast<size_t>(rank) * in_dim, -0.0f)
                                              : MakePattern(static_cast<size_t>(rank) * in_dim, 0.13f, 0.2f, float(trial + li));
        const std::vector<float> b_vals = (zero_mode == 2 || zero_mode == 3)
                                              ? std::vector<float>(static_cast<size_t>(out_dim) * rank, 0.0f)
                                              : MakePattern(static_cast<size_t>(out_dim) * rank, 0.17f, 0.2f, float(trial + ti));
        const int dt = static_cast<int>(next_u64() % 3);
        if (dt == 0) {
          tensors.push_back(MakeBf16Tensor(base + ".lora_A.weight", {rank, in_dim}, a_vals));
          tensors.push_back(MakeBf16Tensor(base + ".lora_B.weight", {out_dim, rank}, b_vals));
        } else if (dt == 1) {
          tensors.push_back(MakeF16Tensor(base + ".lora_A.weight", {rank, in_dim}, a_vals));
          tensors.push_back(MakeF16Tensor(base + ".lora_B.weight", {out_dim, rank}, b_vals));
        } else {
          tensors.push_back(MakeF32Tensor(base + ".lora_A.weight", {rank, in_dim}, a_vals));
          tensors.push_back(MakeF32Tensor(base + ".lora_B.weight", {out_dim, rank}, b_vals));
        }
      }
    }
    if (expect_reg == 0) {
      ++expect_reg;
      ++expect_act;
      tensors.push_back(MakeBf16Tensor("lm_head.lora_A.weight", {rank, geom.hidden}, std::vector<float>(rank * geom.hidden, 0.25f)));
      tensors.push_back(MakeBf16Tensor("lm_head.lora_B.weight", {geom.vocab, rank}, std::vector<float>(geom.vocab * rank, 0.25f)));
    }
    const auto st_bytes = BuildSafetensors(tensors);
    const auto host = crucible::ParsePeftLoraSafetensors(st_bytes.data(), st_bytes.size(), cfg, geom);
    assert(host.registered_modules == expect_reg);
    assert(host.active_modules == expect_act);
    assert(host.skipped_zero_modules == expect_skip);
    assert(host.registered_modules == host.active_modules + host.skipped_zero_modules);
  }
}

void TestEmptyLayersToTransformAndHadamardOverflow() {
  // M1: explicit empty layers_to_transform array must fail closed instead of matching all layers.
  bool empty_layers_rejected = false;
  try {
    (void)crucible::ParsePeftLoraConfig(
        R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["o_proj"],"layers_to_transform":[]})");
  } catch (const std::invalid_argument&) {
    empty_layers_rejected = true;
  }
  assert(empty_layers_rejected);

  // M2: RotatePeftLoraAForExl3F16Scale must reject finite inputs that overflow the WHT butterfly to Inf/NaN.
  crucible::PeftLoraModule mod;
  mod.layer = 3;
  mod.target = crucible::PeftLoraTarget::kQsaO;
  mod.rank = 1;
  mod.in_dim = 128;
  mod.out_dim = 16;
  mod.registered = true;
  mod.active = true;
  mod.a_f32.assign(128, 2.0e38f);
  mod.b_is_bf16 = true;
  mod.b_bf16_t.assign(16, 0x3F80u);
  const std::vector<uint16_t> suh_one(128, 0x3C00u);  // +1.0 in F16
  bool overflow_rejected = false;
  try {
    (void)crucible::RotatePeftLoraAForExl3F16Scale(mod, suh_one.data());
  } catch (const std::invalid_argument&) {
    overflow_rejected = true;
  }
  assert(overflow_rejected);
}

}  // namespace

int main() {
  TestGeometryAndTargets();
  TestConfigParsingAndFailClosed();
  TestAll14TargetsDtypesAndCpuRef();
  TestQwen4CyberSparseSkipSimulation();
  TestSafetensorsFailClosedMatrix();
  TestHadamardPreRotationIdentity();
  TestDirectoryLoadingSecurityAndSha256();
  TestRandomizedSparseSkipProperty();
  TestEmptyLayersToTransformAndHadamardOverflow();
  std::printf("peft_lora_test: OK\n");
  return 0;
}
