#include "../engine/layers/lm_head_lora.h"
#include "../engine/serve/serve_settings.h"
#include "../engine/serve/batched_serve_settings.h"

#include <unistd.h>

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
  // Round-to-nearest-even to BF16.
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

RawTensor MakeBf16Tensor(const std::string& name, const std::vector<int64_t>& shape,
                         const std::vector<float>& vals) {
  RawTensor t{name, "BF16", shape, {}};
  t.raw.resize(vals.size() * 2);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t b = F32ToBf16(vals[i]);
    std::memcpy(t.raw.data() + i * 2, &b, 2);
  }
  return t;
}

RawTensor MakeF16Tensor(const std::string& name, const std::vector<int64_t>& shape,
                        const std::vector<float>& vals) {
  RawTensor t{name, "F16", shape, {}};
  t.raw.resize(vals.size() * 2);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t h = F32ToF16(vals[i]);
    std::memcpy(t.raw.data() + i * 2, &h, 2);
  }
  return t;
}

RawTensor MakeF32Tensor(const std::string& name, const std::vector<int64_t>& shape,
                        const std::vector<float>& vals) {
  RawTensor t{name, "F32", shape, {}};
  t.raw.resize(vals.size() * 4);
  std::memcpy(t.raw.data(), vals.data(), t.raw.size());
  return t;
}

std::vector<uint8_t> BuildSafetensors(const std::vector<RawTensor>& tensors,
                                      const std::string& extra_header = "") {
  std::string header = "{";
  std::vector<uint8_t> payload;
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
  std::vector<uint8_t> out(8);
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
    path = base / ("crucible_lm_head_lora_" + tag + "_" + std::to_string(::getpid()));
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

void TestConfigParsingAndValidation() {
  // Exact real-world adapter_config.json from LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA.
  const std::string real_cfg = R"({
    "auto_mapping": null,
    "base_model_name_or_path": "Qwen/Qwen3.8-Flash-Next",
    "bias": "none",
    "fan_in_fan_out": false,
    "inference_mode": true,
    "init_lora_weights": true,
    "lora_alpha": 37,
    "lora_dropout": 0.0,
    "modules_to_save": null,
    "peft_type": "LORA",
    "r": 37,
    "revision": null,
    "target_modules": ["lm_head"],
    "task_type": null
  })";
  const auto cfg = crucible::ParseLmHeadLoraConfig(real_cfg);
  assert(cfg.r == 37);
  assert(cfg.lora_alpha == 37.0);
  assert(!cfg.use_rslora);
  assert(std::fabs(cfg.scale - 1.0f) < 1e-7f);
  assert(cfg.peft_type == "LORA");
  assert(cfg.base_model_name_or_path == "Qwen/Qwen3.8-Flash-Next");

  // rsLoRA scaling: alpha / sqrt(r), string target_modules, fractional alpha, empty patterns.
  const std::string rslora_cfg = R"({
    "peft_type": "LORA",
    "target_modules": "lm_head",
    "r": 16,
    "lora_alpha": 24.5,
    "use_rslora": true,
    "bias": null,
    "fan_in_fan_out": null,
    "use_dora": false,
    "modules_to_save": [],
    "rank_pattern": {},
    "alpha_pattern": {},
    "layers_to_transform": null,
    "layers_pattern": null
  })";
  const auto rscfg = crucible::ParseLmHeadLoraConfig(rslora_cfg);
  assert(rscfg.r == 16);
  assert(rscfg.use_rslora);
  assert(std::fabs(rscfg.scale - static_cast<float>(24.5 / 4.0)) < 1e-6f);

  // Fail-closed config rejections.
  ExpectReject([] { crucible::ParseLmHeadLoraConfig(""); }, "empty");
  ExpectReject([] { crucible::ParseLmHeadLoraConfig("{invalid"); }, "malformed");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"IA3","target_modules":["lm_head"],"r":8,"lora_alpha":8})");
  }, "peft_type");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["q_proj"],"r":8,"lora_alpha":8})");
  }, "lm_head-only");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head","q_proj"],"r":8,"lora_alpha":8})");
  }, "lm_head-only");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":[],"r":8,"lora_alpha":8})");
  }, "lm_head-only");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":0,"lora_alpha":8})");
  }, "rank r");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":257,"lora_alpha":8})");
  }, "rank r");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":0})");
  }, "lora_alpha");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":-4})");
  }, "lora_alpha");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":1e-100})");
  }, "underflows");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"bias":"all"})");
  }, "bias");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"fan_in_fan_out":true})");
  }, "fan_in_fan_out");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"use_dora":true})");
  }, "DoRA");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"modules_to_save":["embed_tokens"]})");
  }, "modules_to_save");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"rank_pattern":{"lm_head":16}})");
  }, "rank_pattern");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"lora_alpha":8,"alpha_pattern":{"lm_head":32}})");
  }, "alpha_pattern");
  ExpectReject([] {
    crucible::ParseLmHeadLoraConfig(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":8,"r":8,"lora_alpha":8})");
  }, "duplicate key");
}

void TestSafetensorsAndNumericalParity() {
  constexpr int H = 32;
  constexpr int V = 64;
  constexpr int R_RANK = 5;

  std::vector<float> a_vals(R_RANK * H);
  std::vector<float> b_vals(V * R_RANK);
  for (int k = 0; k < R_RANK; ++k) {
    for (int d = 0; d < H; ++d) {
      a_vals[k * H + d] = std::sin(0.19f * (k + 1) * (d + 1)) * 0.25f;
    }
  }
  for (int v = 0; v < V; ++v) {
    for (int k = 0; k < R_RANK; ++k) {
      b_vals[v * R_RANK + k] = std::cos(0.13f * (v + 1) * (k + 1)) * 0.15f;
    }
  }

  // Test BF16, F16, and F32 loaders + exact numerical delta against FP64 reference.
  for (int mode = 0; mode < 3; ++mode) {
    const bool use_rslora = (mode == 1);
    const double alpha = (mode == 0) ? 5.0 : (mode == 1 ? 10.0 : 12.5);
    const std::string cfg_json =
        std::string(R"({"peft_type":"LORA","target_modules":["lm_head"],"r":)") + std::to_string(R_RANK) +
        R"(,"lora_alpha":)" + std::to_string(alpha) + R"(,"use_rslora":)" + (use_rslora ? "true" : "false") + "}";
    const auto cfg = crucible::ParseLmHeadLoraConfig(cfg_json);

    const std::string name_a = (mode == 0) ? "base_model.model.lm_head.lora_A.weight"
                                           : (mode == 1 ? "base_model.model.lm_head.lora_A.default.weight"
                                                        : "lm_head.lora_A.weight");
    const std::string name_b = (mode == 0) ? "base_model.model.lm_head.lora_B.weight"
                                           : (mode == 1 ? "base_model.model.lm_head.lora_B.default.weight"
                                                        : "lm_head.lora_B.weight");
    RawTensor ta = (mode == 0) ? MakeBf16Tensor(name_a, {R_RANK, H}, a_vals)
                               : (mode == 1 ? MakeF16Tensor(name_a, {R_RANK, H}, a_vals)
                                            : MakeF32Tensor(name_a, {R_RANK, H}, a_vals));
    RawTensor tb = (mode == 0) ? MakeBf16Tensor(name_b, {V, R_RANK}, b_vals)
                               : (mode == 1 ? MakeF16Tensor(name_b, {V, R_RANK}, b_vals)
                                            : MakeF32Tensor(name_b, {V, R_RANK}, b_vals));
    const auto st_bytes = BuildSafetensors({ta, tb});
    const auto host = crucible::ParseLmHeadLoraSafetensors(st_bytes.data(), st_bytes.size(), cfg, H, V);
    assert(host.Valid());
    assert(host.b_is_bf16 == (mode == 0));

    // Multi-row numerical delta test with non-trivial strides (x_ld > H, logits_ld > V).
    constexpr int kRows = 6;
    constexpr int x_ld = H + 4;
    constexpr int logits_ld = V + 8;
    std::vector<float> x(kRows * x_ld, -999.f);
    std::vector<float> base_logits(kRows * logits_ld, -777.f);
    for (int t = 0; t < kRows; ++t) {
      for (int d = 0; d < H; ++d) x[t * x_ld + d] = std::sin(0.31f * (t + 1) + 0.07f * d);
      for (int v = 0; v < V; ++v) base_logits[t * logits_ld + v] = std::cos(0.11f * (t + 2) + 0.05f * v) * 2.0f;
    }

    std::vector<float> with_lora = base_logits;
    crucible::LmHeadLoraAddRef(host, x.data(), x_ld, with_lora.data(), logits_ld, kRows);

    // Check padding columns untouched and exact delta == scale * B @ (A @ h) in FP64.
    const double expected_scale = use_rslora ? (alpha / std::sqrt(double(R_RANK))) : (alpha / double(R_RANK));
    double max_err = 0.0;
    for (int t = 0; t < kRows; ++t) {
      for (int v = V; v < logits_ld; ++v) assert(with_lora[t * logits_ld + v] == -777.f);
      std::vector<double> mid(R_RANK, 0.0);
      for (int k = 0; k < R_RANK; ++k) {
        double dot = 0.0;
        for (int d = 0; d < H; ++d) dot += double(x[t * x_ld + d]) * double(host.a[k * H + d]);
        mid[k] = expected_scale * dot;
      }
      for (int v = 0; v < V; ++v) {
        double delta = 0.0;
        for (int k = 0; k < R_RANK; ++k) {
          const double bv = host.b_is_bf16
                                ? double(crucible::lm_head_lora_detail::Bf16ToF32(host.b_bf16_t[k * V + v]))
                                : double(host.b_f32_t[k * V + v]);
          delta += mid[k] * bv;
        }
        const double got_delta = double(with_lora[t * logits_ld + v]) - double(base_logits[t * logits_ld + v]);
        max_err = std::max(max_err, std::fabs(got_delta - delta));
      }
    }
    assert(max_err < 1e-5);

    // Row-count invariance: R=1 matches row 0 of R=6 bit-for-bit.
    std::vector<float> single_row = base_logits;
    crucible::LmHeadLoraAddRef(host, x.data(), x_ld, single_row.data(), logits_ld, 1);
    for (int v = 0; v < V; ++v) {
      assert(single_row[v] == with_lora[v]);
    }
  }

  // Fail-closed safetensors rejections.
  const auto cfg = crucible::ParseLmHeadLoraConfig(
      R"({"peft_type":"LORA","target_modules":["lm_head"],"r":5,"lora_alpha":5})");
  const auto good_a = MakeBf16Tensor("base_model.model.lm_head.lora_A.weight", {R_RANK, H}, a_vals);
  const auto good_b = MakeBf16Tensor("base_model.model.lm_head.lora_B.weight", {V, R_RANK}, b_vals);

  // Extra non-lm_head tensor must be rejected.
  const auto extra_t = MakeBf16Tensor("base_model.model.layers.0.self_attn.q_proj.lora_A.weight", {R_RANK, H}, a_vals);
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a, good_b, extra_t});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "unsupported tensor");

  // Embedding LoRA tensor names must be rejected.
  const auto emb_a = MakeBf16Tensor("base_model.model.lm_head.lora_embedding_A", {R_RANK, V}, std::vector<float>(R_RANK * V, 0.f));
  const auto emb_b = MakeBf16Tensor("base_model.model.lm_head.lora_embedding_B", {H, R_RANK}, std::vector<float>(H * R_RANK, 0.f));
  ExpectReject([&] {
    const auto b = BuildSafetensors({emb_a, emb_b});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "unsupported tensor");

  // Missing lora_B.
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "both lm_head lora_A and lora_B");

  // Shape mismatch (wrong hidden or wrong vocab).
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a, good_b});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H + 1, V);
  }, "shape mismatch");
  ExpectReject([&] {
    const auto b = BuildSafetensors({good_a, good_b});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V + 1);
  }, "shape mismatch");

  // Unsupported dtype (I8).
  RawTensor bad_dtype{"base_model.model.lm_head.lora_A.weight", "I8", {R_RANK, H}, std::vector<uint8_t>(R_RANK * H, 0)};
  ExpectReject([&] {
    const auto b = BuildSafetensors({bad_dtype, good_b});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "unsupported dtype");

  // Non-finite weights (NaN in A, Inf in B).
  auto nan_a_vals = a_vals;
  nan_a_vals[3] = std::numeric_limits<float>::quiet_NaN();
  ExpectReject([&] {
    const auto b = BuildSafetensors({MakeF32Tensor("base_model.model.lm_head.lora_A.weight", {R_RANK, H}, nan_a_vals),
                                     MakeF32Tensor("base_model.model.lm_head.lora_B.weight", {V, R_RANK}, b_vals)});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "non-finite");
  auto inf_b_vals = b_vals;
  inf_b_vals[7] = std::numeric_limits<float>::infinity();
  ExpectReject([&] {
    const auto b = BuildSafetensors({MakeF32Tensor("base_model.model.lm_head.lora_A.weight", {R_RANK, H}, a_vals),
                                     MakeF32Tensor("base_model.model.lm_head.lora_B.weight", {V, R_RANK}, inf_b_vals)});
    crucible::ParseLmHeadLoraSafetensors(b.data(), b.size(), cfg, H, V);
  }, "non-finite");
}

void TestDirectoryLoadingAndSecurity() {
  constexpr int H = 16;
  constexpr int V = 32;
  constexpr int R_RANK = 3;
  const std::string cfg_json = R"({"peft_type":"LORA","target_modules":["lm_head"],"r":3,"lora_alpha":6})";
  const auto st_bytes = BuildSafetensors({
      MakeBf16Tensor("base_model.model.lm_head.lora_A.weight", {R_RANK, H}, std::vector<float>(R_RANK * H, 0.5f)),
      MakeBf16Tensor("base_model.model.lm_head.lora_B.weight", {V, R_RANK}, std::vector<float>(V * R_RANK, 0.25f)),
  });

  // 1. Direct root layout.
  TempDir d_root("root");
  WriteText(d_root.path / "adapter_config.json", cfg_json);
  WriteBytes(d_root.path / "adapter_model.safetensors", st_bytes);
  const auto loaded_root = crucible::LoadLmHeadLora(d_root.path.string(), H, V);
  assert(loaded_root.Valid());
  assert(loaded_root.sha256.size() == 64);

  // 2. Hugging Face peft/ subdirectory layout (LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA).
  TempDir d_peft("peft");
  fs::create_directories(d_peft.path / "peft");
  WriteText(d_peft.path / "peft" / "adapter_config.json", cfg_json);
  WriteBytes(d_peft.path / "peft" / "adapter_model.safetensors", st_bytes);
  const auto loaded_peft = crucible::LoadLmHeadLora(d_peft.path.string(), H, V);
  assert(loaded_peft.Valid());
  assert(loaded_peft.sha256 == loaded_root.sha256);

  // 3. Reject path traversal ('..').
  ExpectReject([&] {
    crucible::LoadLmHeadLora(d_root.path.string() + "/../" + d_root.path.filename().string(), H, V);
  }, "traversal");

  // 4. Reject symlink directory (plain, trailing '/', trailing '/.', and trailing '/./').
  TempDir d_link_parent("symlink_dir");
  const fs::path link_dir = d_link_parent.path / "link_adapter";
  fs::create_directory_symlink(d_root.path, link_dir);
  ExpectReject([&] { crucible::LoadLmHeadLora(link_dir.string(), H, V); }, "symlink");
  ExpectReject([&] { crucible::LoadLmHeadLora(link_dir.string() + "/", H, V); }, "symlink");
  ExpectReject([&] { crucible::LoadLmHeadLora(link_dir.string() + "/.", H, V); }, "symlink");
  ExpectReject([&] { crucible::LoadLmHeadLora(link_dir.string() + "/./", H, V); }, "symlink");

  // 4b. Reject FIFO (named pipe) without blocking.
  TempDir d_fifo("fifo");
  const fs::path fifo_cfg = d_fifo.path / "adapter_config.json";
  assert(::mkfifo(fifo_cfg.c_str(), 0600) == 0);
  WriteBytes(d_fifo.path / "adapter_model.safetensors", st_bytes);
  ExpectReject([&] { crucible::LoadLmHeadLora(d_fifo.path.string(), H, V); }, "regular file");

  // 5. Reject symlink adapter_config.json and adapter_model.safetensors.
  TempDir d_link_cfg("symlink_cfg");
  fs::create_symlink(d_root.path / "adapter_config.json", d_link_cfg.path / "adapter_config.json");
  WriteBytes(d_link_cfg.path / "adapter_model.safetensors", st_bytes);
  ExpectReject([&] { crucible::LoadLmHeadLora(d_link_cfg.path.string(), H, V); }, "symlink");

  TempDir d_link_wt("symlink_wt");
  WriteText(d_link_wt.path / "adapter_config.json", cfg_json);
  fs::create_symlink(d_root.path / "adapter_model.safetensors", d_link_wt.path / "adapter_model.safetensors");
  ExpectReject([&] { crucible::LoadLmHeadLora(d_link_wt.path.string(), H, V); }, "symlink");

  // 6. Reject symlink peft/ subdirectory.
  TempDir d_link_peft("symlink_peft");
  fs::create_directory_symlink(d_root.path, d_link_peft.path / "peft");
  ExpectReject([&] { crucible::LoadLmHeadLora(d_link_peft.path.string(), H, V); }, "symlink");

  // 7. Missing required files.
  TempDir d_empty("empty");
  ExpectReject([&] { crucible::LoadLmHeadLora(d_empty.path.string(), H, V); }, "missing required file");
}

void TestServeSettingsParsing() {
  const std::vector<std::string_view> s_ok{"--lora", "/tmp/my-lora"};
  const auto s = crucible::ParseServeSettings(s_ok);
  assert(s.lora == "/tmp/my-lora");

  const std::vector<std::string_view> b_ok{"--streams", "2", "--lora", "/tmp/my-lora"};
  const auto b = crucible::ParseBatchedServeSettings(b_ok);
  assert(b.lora == "/tmp/my-lora");

  ExpectReject([] {
    const std::vector<std::string_view> bad{"--lora", ""};
    (void)crucible::ParseServeSettings(bad);
  }, "lora");
  ExpectReject([] {
    const std::vector<std::string_view> bad{"--streams", "2", "--lora", ""};
    (void)crucible::ParseBatchedServeSettings(bad);
  }, "lora");
  ExpectReject([] {
    const std::vector<std::string_view> bad{"--streams", "2", "--lora", "/tmp/a\nb"};
    (void)crucible::ParseBatchedServeSettings(bad);
  }, "lora");
}

}  // namespace

int main() {
  TestConfigParsingAndValidation();
  TestSafetensorsAndNumericalParity();
  TestDirectoryLoadingAndSecurity();
  TestServeSettingsParsing();
  std::printf("lm_head_lora_test: OK\n");
  return 0;
}
