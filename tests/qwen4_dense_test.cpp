// Host CPU unit tests for Qwen4-27B dense (model_type "qwen4" / "qwen4_text"):
// config parsing, fail-closed checkpoint validation, decoupled per-tensor EXL3 K2..K8 / BF16 / FP8
// dispatch, QSA idx_heads=16 (idx_dim=128 and 256) scoring, GDN silu/sigmoid output gate, and dense SwiGLU.
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../engine/gfx1151/limits.h"
#include "../engine/layers/cache_storage.h"
#include "../engine/layers/qwen4_dense_ops.h"
#include "../engine/model/flashnext/qwen4_dense.h"

namespace {

using namespace crucible;

struct SyntheticTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

void WriteSafetensors(const std::filesystem::path& dir, const std::vector<SyntheticTensor>& tensors) {
  const std::filesystem::path shard = dir / "model.safetensors";
  std::ostringstream hdr;
  std::ostringstream idx;
  hdr << "{";
  idx << "{\"metadata\":{},\"weight_map\":{";
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i) {
      hdr << ",";
      idx << ",";
    }
    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s) hdr << ",";
      hdr << t.shape[s];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << (offset + t.data.size()) << "]}";
    idx << "\"" << t.name << "\":\"model.safetensors\"";
    offset += t.data.size();
  }
  hdr << "}";
  idx << "}}";
  const std::string header = hdr.str();
  const uint64_t header_len = header.size();
  {
    std::ofstream out(shard, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : tensors) {
      if (!t.data.empty()) {
        out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
      }
    }
  }
  std::ofstream index_out(dir / "model.safetensors.index.json");
  index_out << idx.str();
}

void AddZeroTensor(std::vector<SyntheticTensor>& out, const std::string& name, const std::string& dtype,
                   std::vector<int64_t> shape) {
  size_t elems = 1;
  for (int64_t d : shape) elems *= static_cast<size_t>(d);
  const size_t bytes = elems * st::DtypeBytes(dtype);
  out.push_back({name, dtype, std::move(shape), std::vector<uint8_t>(bytes, 0)});
}

void AddExl3Linear(std::vector<SyntheticTensor>& out, const std::string& prefix, int in_dim, int out_dim, int k,
                   uint32_t mul1_magic = 0x83DCD12Du, int64_t custom_words = 0) {
  const int64_t words = custom_words ? custom_words : static_cast<int64_t>(k) * 16;
  AddZeroTensor(out, prefix + ".trellis", "I16", {in_dim / 16, out_dim / 16, words});
  AddZeroTensor(out, prefix + ".suh", "F16", {in_dim});
  AddZeroTensor(out, prefix + ".svh", "F16", {out_dim});
  std::vector<uint8_t> magic_bytes(4);
  std::memcpy(magic_bytes.data(), &mul1_magic, 4);
  out.push_back({prefix + ".mul1", "I32", {}, std::move(magic_bytes)});
}

void AddBf16Linear(std::vector<SyntheticTensor>& out, const std::string& prefix, int in_dim, int out_dim) {
  AddZeroTensor(out, prefix + ".weight", "BF16", {out_dim, in_dim});
}

void AddFp8Linear(std::vector<SyntheticTensor>& out, const std::string& prefix, int in_dim, int out_dim,
                  bool with_scale = true) {
  AddZeroTensor(out, prefix + ".weight", "F8_E4M3", {out_dim, in_dim});
  if (with_scale) {
    AddZeroTensor(out, prefix + ".weight_scale_inv", "F32",
                  {qwen4::Fp8Grid(out_dim), qwen4::Fp8Grid(in_dim)});
  }
}

void AddHc(std::vector<SyntheticTensor>& out, const std::string& prefix, const Qwen4DenseConfig& cfg, bool inject) {
  const int wide = cfg.Wide();
  AddZeroTensor(out, prefix + "hc_norm.weight", "BF16", {wide});
  AddZeroTensor(out, prefix + "input_mix_weight_down.weight", "BF16", {cfg.hc_lowrank, wide});
  AddZeroTensor(out, prefix + "input_mix_weight_up.weight", "BF16", {wide, cfg.hc_lowrank});
  if (inject) AddZeroTensor(out, prefix + "block_inject_weight.weight", "BF16", {cfg.hc_count, wide});
}

Qwen4DenseConfig TinyDenseConfig() {
  Qwen4DenseConfig cfg = Qwen4_27BConfig();
  cfg.vocab_size = 256;
  cfg.hidden_size = 256;
  cfg.num_hidden_layers = 2;
  cfg.intermediate_size = 512;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 64;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 64;
  cfg.rotary_dim = 32;
  cfg.linear_num_key_heads = 4;
  cfg.linear_num_value_heads = 8;
  cfg.linear_key_head_dim = 32;
  cfg.linear_value_head_dim = 32;
  cfg.linear_conv_kernel_dim = 4;
  cfg.indexer_n_heads = 16;
  cfg.indexer_kv_heads = 1;
  cfg.indexer_head_dim = 128;
  cfg.indexer_budget = 64;
  cfg.indexer_compress_ratio = 4;
  cfg.layer_types = {LayerKind::kGdn, LayerKind::kQsa};
  cfg.output_gate = qwen4::OutputGateType::kSilu;
  return cfg;
}

std::vector<SyntheticTensor> BuildMixedPrecisionDensePack(const Qwen4DenseConfig& cfg) {
  std::vector<SyntheticTensor> t;
  const std::string P = "model.language_model.";
  AddZeroTensor(t, P + "embed_tokens.weight", "BF16", {cfg.vocab_size, cfg.hidden_size});
  AddZeroTensor(t, P + "norm.weight", "BF16", {cfg.hidden_size});
  AddHc(t, P + "hyper_connection_mixer.", cfg, false);
  AddExl3Linear(t, "lm_head", cfg.hidden_size, cfg.vocab_size, 6);

  // Layer 0: GDN with mixed EXL3 K3, K4, K5 + dense SwiGLU with mixed EXL3 K4, K5, FP8.
  {
    const std::string L0 = P + "layers.0.";
    AddHc(t, L0 + "attn_hyper_connection.", cfg, true);
    AddHc(t, L0 + "mlp_hyper_connection.", cfg, true);
    const std::string G = L0 + "linear_attn.";
    AddExl3Linear(t, G + "in_proj_qkv", cfg.hidden_size, cfg.GdnQkvWidth(), 3);
    AddExl3Linear(t, G + "in_proj_z", cfg.hidden_size, cfg.GdnValueWidth(), 4);
    AddExl3Linear(t, G + "out_proj", cfg.GdnValueWidth(), cfg.hidden_size, 5);
    AddZeroTensor(t, G + "in_proj_a.weight", "BF16", {cfg.linear_num_value_heads, cfg.hidden_size});
    AddZeroTensor(t, G + "in_proj_b.weight", "BF16", {cfg.linear_num_value_heads, cfg.hidden_size});
    AddZeroTensor(t, G + "conv1d.weight", "BF16", {cfg.GdnQkvWidth(), 1, cfg.linear_conv_kernel_dim});
    AddZeroTensor(t, G + "A_log", "F32", {cfg.linear_num_value_heads});
    AddZeroTensor(t, G + "dt_bias", "F32", {cfg.linear_num_value_heads});
    AddZeroTensor(t, G + "norm.weight", "F32", {cfg.linear_value_head_dim});
    const std::string M = L0 + "mlp.";
    AddExl3Linear(t, M + "gate_proj", cfg.hidden_size, cfg.intermediate_size, 4);
    AddExl3Linear(t, M + "up_proj", cfg.hidden_size, cfg.intermediate_size, 5);
    AddFp8Linear(t, M + "down_proj", cfg.intermediate_size, cfg.hidden_size);
  }

  // Layer 1: QSA (idx_heads=16) with EXL3 K6, K7, K8, K2, BF16 + dense SwiGLU with BF16, EXL3 K2, EXL3 K8.
  {
    const std::string L1 = P + "layers.1.";
    AddHc(t, L1 + "attn_hyper_connection.", cfg, true);
    AddHc(t, L1 + "mlp_hyper_connection.", cfg, true);
    const std::string A = L1 + "self_attn.";
    AddExl3Linear(t, A + "q_proj", cfg.hidden_size, cfg.QsaQWidth(), 6);
    AddExl3Linear(t, A + "k_proj", cfg.hidden_size, cfg.QsaKvWidth(), 7);
    AddExl3Linear(t, A + "v_proj", cfg.hidden_size, cfg.QsaKvWidth(), 8);
    AddExl3Linear(t, A + "indexer.index_qk_proj", cfg.hidden_size, cfg.QsaIdxWidth(), 2);
    AddBf16Linear(t, A + "o_proj", cfg.QsaOutWidth(), cfg.hidden_size);
    AddZeroTensor(t, A + "q_norm.weight", "BF16", {cfg.head_dim});
    AddZeroTensor(t, A + "k_norm.weight", "BF16", {cfg.head_dim});
    AddZeroTensor(t, A + "indexer.q_layernorm.weight", "BF16", {cfg.indexer_head_dim});
    AddZeroTensor(t, A + "indexer.k_layernorm.weight", "BF16", {cfg.indexer_head_dim});
    const std::string M = L1 + "mlp.";
    AddBf16Linear(t, M + "gate_proj", cfg.hidden_size, cfg.intermediate_size);
    AddExl3Linear(t, M + "up_proj", cfg.hidden_size, cfg.intermediate_size, 2);
    AddExl3Linear(t, M + "down_proj", cfg.intermediate_size, cfg.hidden_size, 8);
  }
  return t;
}

bool ExpectInvalidConfig(const std::string& json_text, const std::string& needle) {
  try {
    (void)ParseQwen4DenseConfig(json_text);
    return false;
  } catch (const std::exception& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
}

void TestDefaultsAndConfigParsing() {
  const Qwen4DenseConfig def = Qwen4_27BConfig();
  assert(def.intermediate_size == kQwen4DenseIntermediate);
  assert(def.indexer_n_heads == kQwen4DenseIdxHeads);
  assert(def.indexer_head_dim == kQwen4DenseIdxDim);
  assert(def.hc_lowrank == kQwen4DenseHcLowrank);
  assert(!def.has_ple);
  assert(def.num_experts == 0);
  assert(def.output_gate == qwen4::OutputGateType::kSilu);

  // Nested multimodal config with mixed indexed_attention + full_attention alias and explicit sigmoid gate.
  const std::string nested = R"({
    "model_type": "qwen4",
    "architectures": ["Qwen4ForConditionalGeneration"],
    "text_config": {
      "model_type": "qwen4_text",
      "hidden_size": 4096,
      "num_hidden_layers": 4,
      "intermediate_size": 12288,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "hc_count": 4,
      "hc_lowrank": 320,
      "indexer_n_heads": 16,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 256,
      "indexer_budget": 2048,
      "indexer_compress_ratio": 4,
      "output_gate_type": "sigmoid",
      "max_position_embeddings": 1048576,
      "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
      "layer_types": ["linear_attention", "linear_attention", "full_attention", "indexed_attention"]
    }
  })";
  const Qwen4DenseConfig parsed = ParseQwen4DenseConfig(nested);
  assert(parsed.hidden_size == 4096);
  assert(parsed.num_hidden_layers == 4);
  assert(parsed.intermediate_size == 12288);
  assert(parsed.indexer_n_heads == 16);
  assert(parsed.indexer_head_dim == 256);
  assert(parsed.QsaIdxWidth() == 17 * 256);
  assert(parsed.rotary_dim == 64);
  assert(parsed.output_gate == qwen4::OutputGateType::kSigmoid);
  assert(parsed.layer_types.size() == 4);
  assert(parsed.layer_types[0] == LayerKind::kGdn);
  assert(parsed.layer_types[2] == LayerKind::kQsa);
  assert(parsed.layer_types[3] == LayerKind::kQsa);

  // Flat text-only config omitting output_gate_type -> defaults to hidden_act ("silu"), idx_dim=128.
  const std::string flat = R"({
    "model_type": "qwen4_text",
    "hidden_size": 2048,
    "num_hidden_layers": 4,
    "intermediate_size": 12288,
    "hidden_act": "silu",
    "indexer_n_heads": 16,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "full_attention_interval": 2
  })";
  const Qwen4DenseConfig flat_cfg = ParseQwen4DenseConfig(flat);
  assert(flat_cfg.output_gate == qwen4::OutputGateType::kSilu);
  assert(flat_cfg.indexer_head_dim == 128);
  assert(flat_cfg.QsaIdxWidth() == 17 * 128);
  assert(flat_cfg.layer_types[0] == LayerKind::kGdn && flat_cfg.layer_types[1] == LayerKind::kQsa);
  assert(flat_cfg.layer_types[2] == LayerKind::kGdn && flat_cfg.layer_types[3] == LayerKind::kQsa);

  // Fail-closed config rejections.
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_moe","hidden_size":2048})", "qwen4"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","output_gate_type":"gelu"})", "output_gate_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","num_hidden_layers":2,"layer_types":["linear_attention","sliding_attention"]})", "layer_types"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","indexer_kv_heads":2})", "indexer_kv_heads"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","indexer_budget":2050,"indexer_compress_ratio":4})", "divisible"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","head_dim":256,"indexer_head_dim":32,"rope_parameters":{"partial_rotary_factor":0.25}})", "rotary_dim"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","ple_layer_ids":[2]})", "ple_layer_ids"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","num_experts":256})", "num_experts"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","intermediate_size":0})", "intermediate_size"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","hc_count":1})", "hc_count"));

  // Regression (H1): signed integer overflow and float-to-int overflow UB in geometry and Fp8Grid.
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","hc_count":1000000,"hidden_size":4096})", "overflow"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","indexer_n_heads":2147483647,"indexer_kv_heads":1,"indexer_head_dim":256})", "overflow"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","num_attention_heads":1000000,"num_key_value_heads":1,"head_dim":4096})", "overflow"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","linear_num_key_heads":1000000,"linear_num_value_heads":1000000,"linear_key_head_dim":4096,"linear_value_head_dim":4096})", "overflow"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","partial_rotary_factor":1e20})", "partial_rotary_factor"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","partial_rotary_factor":0.0})", "partial_rotary_factor"));
  assert(qwen4::Fp8Grid(2147483600) == 16777216);

  // Regression (H2): 64-to-32 integer truncation bypasses.
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","num_experts":4294967296})", "range"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","hidden_size":4294969344})", "range"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","intermediate_size":-4294955008})", "range"));

  // Regression (H3): outer vs nested model_type mismatch, wrong JSON types, empty output_gate_type,
  // non-positive max_position_embeddings, and invalid rope_theta.
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_text"}})", "model_type"));
  assert(ExpectInvalidConfig(R"({"text_config":{"model_type":"qwen4_moe_text"},"model_type":"qwen4"})", "model_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"llama","text_config":{"model_type":"qwen4_text"}})", "model_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4","text_config":"bad"})", "text_config"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","output_gate_type":""})", "output_gate_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","output_gate_type":123})", "output_gate_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","output_gate_type":true})", "output_gate_type"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","hidden_act":123})", "hidden_act"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","layer_types":"invalid"})", "layer_types"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","ple_layer_ids":2})", "ple_layer_ids"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","rope_parameters":"bad"})", "rope_parameters"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","max_position_embeddings":0})", "max_position_embeddings"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","max_position_embeddings":-1})", "max_position_embeddings"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","rope_parameters":{"rope_theta":-1.0}})", "rope_theta"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","rope_parameters":{"rope_theta":1e40}})", "rope_theta"));

  // Regression (L2): unbounded num_hidden_layers and odd rotary_dim.
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","num_hidden_layers":1000000000})", "num_hidden_layers"));
  assert(ExpectInvalidConfig(R"({"model_type":"qwen4_text","head_dim":256,"partial_rotary_factor":0.25390625})", "rotary_dim"));
}

void TestDecoupledPerTensorValidationAndFailClosed() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_qwen4_dense_pack_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  const Qwen4DenseConfig cfg = TinyDenseConfig();
  {
    const auto tensors = BuildMixedPrecisionDensePack(cfg);
    WriteSafetensors(dir, tensors);
    st::Checkpoint ck(dir.string());
    const Qwen4DensePackPlan plan = ValidateQwen4DenseCheckpoint(ck, cfg);
    assert(plan.layers.size() == 2);
    assert(plan.lm_head.kind == DenseWeightKind::kExl3 && plan.lm_head.exl3_k == 6);
    assert(plan.layers[0].gdn_qkv.kind == DenseWeightKind::kExl3 && plan.layers[0].gdn_qkv.exl3_k == 3);
    assert(plan.layers[0].gdn_z.kind == DenseWeightKind::kExl3 && plan.layers[0].gdn_z.exl3_k == 4);
    assert(plan.layers[0].gdn_out.kind == DenseWeightKind::kExl3 && plan.layers[0].gdn_out.exl3_k == 5);
    assert(plan.layers[0].mlp_gate.kind == DenseWeightKind::kExl3 && plan.layers[0].mlp_gate.exl3_k == 4);
    assert(plan.layers[0].mlp_up.kind == DenseWeightKind::kExl3 && plan.layers[0].mlp_up.exl3_k == 5);
    assert(plan.layers[0].mlp_down.kind == DenseWeightKind::kFp8Block128);
    assert(plan.layers[1].qsa_q.exl3_k == 6 && plan.layers[1].qsa_k.exl3_k == 7 && plan.layers[1].qsa_v.exl3_k == 8);
    assert(plan.layers[1].qsa_idx.kind == DenseWeightKind::kExl3 && plan.layers[1].qsa_idx.exl3_k == 2);
    assert(plan.layers[1].qsa_o.kind == DenseWeightKind::kBf16);
    assert(plan.layers[1].mlp_gate.kind == DenseWeightKind::kBf16);
    assert(plan.layers[1].mlp_up.kind == DenseWeightKind::kExl3 && plan.layers[1].mlp_up.exl3_k == 2);
    assert(plan.layers[1].mlp_down.kind == DenseWeightKind::kExl3 && plan.layers[1].mlp_down.exl3_k == 8);
  }

  auto expect_pack_error = [&](const std::vector<SyntheticTensor>& tensors, const std::string& needle) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    WriteSafetensors(dir, tensors);
    int fds[2];
    assert(pipe(fds) == 0);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      close(fds[0]);
      dup2(fds[1], STDERR_FILENO);
      close(fds[1]);
      st::Checkpoint ck(dir.string());
      (void)ValidateQwen4DenseCheckpoint(ck, cfg);
      _exit(0);
    }
    close(fds[1]);
    std::string err;
    char buf[512];
    for (ssize_t n; (n = read(fds[0], buf, sizeof(buf))) > 0;) err.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
    assert(err.find(needle) != std::string::npos);
  };

  // Reject half-integer K2.5 on a dense linear (words = 8 * (2*2 + 1) = 40).
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    for (auto& t : bad) {
      if (t.name == "model.language_model.layers.0.mlp.gate_proj.trellis") {
        t.shape[2] = 40;
        t.data.assign(static_cast<size_t>(t.shape[0] * t.shape[1] * 40 * 2), 0);
      }
    }
    expect_pack_error(bad, "K");
  }

  // Reject .mcg codebook on dense EXL3 linear.
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddZeroTensor(bad, "model.language_model.layers.0.mlp.gate_proj.mcg", "I32", {});
    expect_pack_error(bad, "mul1");
  }

  // Reject wrong QSA indexer width (4 heads instead of 16).
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    for (auto& t : bad) {
      if (t.name == "model.language_model.layers.1.self_attn.indexer.index_qk_proj.trellis") {
        t.shape[1] = (5 * cfg.indexer_head_dim) / 16;
        t.data.assign(static_cast<size_t>(t.shape[0] * t.shape[1] * t.shape[2] * 2), 0);
      }
    }
    expect_pack_error(bad, "shape");
  }

  // Reject unexpected MoE router tensor on a dense checkpoint.
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddZeroTensor(bad, "model.language_model.layers.0.mlp.gate.weight", "BF16", {256, cfg.hidden_size});
    expect_pack_error(bad, "MoE");
  }

  // Reject unexpected PLE tensor when has_ple == false.
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddZeroTensor(bad, "model.language_model.layers.1.ple.embed.weight", "BF16", {16, cfg.hidden_size});
    expect_pack_error(bad, "PLE");
  }

  // Reject FP8 dense linear missing weight_scale_inv.
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    bad.erase(std::remove_if(bad.begin(), bad.end(), [](const SyntheticTensor& s) {
                return s.name == "model.language_model.layers.0.mlp.down_proj.weight_scale_inv";
              }),
              bad.end());
    expect_pack_error(bad, "weight_scale_inv");
  }

  // Regression (H4): reject .out_scales, .scale, .bias, .su, .sv on EXL3 dense linear.
  for (const char* suffix : {".out_scales", ".scale", ".bias", ".su", ".sv"}) {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddZeroTensor(bad, std::string("model.language_model.layers.0.mlp.gate_proj") + suffix, "F16", {cfg.intermediate_size});
    expect_pack_error(bad, "unsupported");
  }

  // Regression (H4): reject EXL3 dense linear with non-128-aligned dimensions (48x48).
  {
    std::vector<SyntheticTensor> small;
    AddExl3Linear(small, "lin", 48, 48, 4);
    fs::remove_all(dir);
    fs::create_directories(dir);
    WriteSafetensors(dir, small);
    int fds[2];
    assert(pipe(fds) == 0);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      close(fds[0]);
      dup2(fds[1], STDERR_FILENO);
      close(fds[1]);
      st::Checkpoint ck(dir.string());
      (void)ValidateDenseLinear(ck, "lin", 48, 48);
      _exit(0);
    }
    close(fds[1]);
    std::string err;
    char buf[512];
    for (ssize_t n; (n = read(fds[0], buf, sizeof(buf))) > 0;) err.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
    assert(err.find("128") != std::string::npos);
  }

  // Regression (M2): reject EXL3 MoE router (.mlp.gate.trellis) and dual .trellis + .weight on same prefix.
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddZeroTensor(bad, "model.language_model.layers.0.mlp.gate.trellis", "I16", {1, 1, 64});
    expect_pack_error(bad, "MoE");
  }
  {
    auto bad = BuildMixedPrecisionDensePack(cfg);
    AddBf16Linear(bad, "model.language_model.layers.0.mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size);
    expect_pack_error(bad, "both");
  }

  fs::remove_all(dir);
}

void TestQsaIdx16GdnGateAndDenseSwiGluMath() {
  // 1. QSA indexer scoring at idx_heads=16 for BOTH idx_dim=128 and idx_dim=256.
  for (int idx_dim : {128, 256}) {
    constexpr int kH = 16;
    std::vector<float> q(static_cast<size_t>(kH * idx_dim));
    std::vector<float> k(static_cast<size_t>(idx_dim));
    for (int h = 0; h < kH; ++h) {
      for (int d = 0; d < idx_dim; ++d) {
        // Make odd heads mostly negative to verify ReLU clamping per head before summation.
        const float sign = (h % 2 == 0) ? 1.0f : -1.0f;
        q[static_cast<size_t>(h * idx_dim + d)] = sign * (0.01f * static_cast<float>((h + d) % 7 + 1));
      }
    }
    for (int d = 0; d < idx_dim; ++d) k[static_cast<size_t>(d)] = 0.02f * static_cast<float>((d % 5) + 1);

    const float got = qwen4::QsaIndexScoreExact(q.data(), k.data(), kH, idx_dim);
    double ref = 0.0;
    for (int h = 0; h < kH; ++h) {
      double dot = 0.0;
      for (int d = 0; d < idx_dim; ++d) {
        dot += static_cast<double>(q[static_cast<size_t>(h * idx_dim + d)]) * static_cast<double>(k[static_cast<size_t>(d)]);
      }
      if (dot > 0.0) ref += dot;
    }
    ref /= std::sqrt(static_cast<double>(idx_dim));
    assert(std::fabs(got - static_cast<float>(ref)) < 1e-5f);
    assert(got > 0.0f);
    // Regression (L1): bit-exact match against multiply-by-(1/sqrt(idx_dim)) kernel scale.
    if (idx_dim == 128) {
      float sum_f32 = 0.0f;
      for (int h = 0; h < kH; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fmaf(q[static_cast<size_t>(h * 128 + d)], k[static_cast<size_t>(d)], dot);
        sum_f32 += dot > 0.0f ? dot : 0.0f;
      }
      assert(got == sum_f32 * 0.08838834764831845f);
    }
  }

  // Regression (M3): QsaIndexScoreExact must propagate NaN and guard idx_dim <= 0.
  {
    std::vector<float> q(4 * 128, 1.0f);
    std::vector<float> k(128, 1.0f);
    q[0] = std::numeric_limits<float>::quiet_NaN();
    assert(std::isnan(qwen4::QsaIndexScoreExact(q.data(), k.data(), 4, 128)));
    assert(std::isnan(qwen4::QsaIndexScoreExact(q.data(), k.data(), 4, 0)));
    assert(std::isnan(qwen4::QsaIndexScoreExact(q.data(), k.data(), 4, -16)));
  }

  // 2. GDN output gate: silu vs sigmoid.
  for (float z : {-3.5f, -0.5f, 0.0f, 0.75f, 4.0f}) {
    const float y = 1.25f;
    const float sig = 1.0f / (1.0f + std::exp(-z));
    const float got_sig = qwen4::ApplyGdnOutputGate(y, z, qwen4::OutputGateType::kSigmoid);
    const float got_silu = qwen4::ApplyGdnOutputGate(y, z, qwen4::OutputGateType::kSilu);
    assert(std::fabs(got_sig - y * sig) < 1e-6f);
    assert(std::fabs(got_silu - y * z * sig) < 1e-6f);
  }

  // 3. Dense SwiGLU exact reference parity: down(silu(gate(x)) * up(x)).
  constexpr int kIn = 8, kInter = 12;
  std::vector<float> x(kIn), w_gate(kInter * kIn), w_up(kInter * kIn), w_down(kIn * kInter);
  for (int i = 0; i < kIn; ++i) x[i] = 0.2f * static_cast<float>(i - 3);
  for (int o = 0; o < kInter; ++o) {
    for (int i = 0; i < kIn; ++i) {
      w_gate[o * kIn + i] = 0.05f * static_cast<float>(((o + 2 * i) % 9) - 4);
      w_up[o * kIn + i] = 0.04f * static_cast<float>(((3 * o + i) % 7) - 3);
      w_down[i * kInter + o] = 0.03f * static_cast<float>(((o + i) % 11) - 5);
    }
  }
  std::vector<float> out(kIn, 0.0f);
  qwen4::DenseSwiGluRowF32(x.data(), w_gate.data(), w_up.data(), w_down.data(), kIn, kInter, out.data());

  std::vector<double> mid(kInter, 0.0);
  for (int o = 0; o < kInter; ++o) {
    double g = 0.0, u = 0.0;
    for (int i = 0; i < kIn; ++i) {
      g += static_cast<double>(w_gate[o * kIn + i]) * static_cast<double>(x[i]);
      u += static_cast<double>(w_up[o * kIn + i]) * static_cast<double>(x[i]);
    }
    mid[o] = (g / (1.0 + std::exp(-g))) * u;
  }
  for (int i = 0; i < kIn; ++i) {
    double acc = 0.0;
    for (int o = 0; o < kInter; ++o) acc += static_cast<double>(w_down[i * kInter + o]) * mid[o];
    assert(std::fabs(out[i] - static_cast<float>(acc)) < 1e-5f);
  }
}

void TestQsaPoolDimOffsets() {
  // Verify IdxDim=128 matches legacy offsets for every (b, d) and IdxDim=256 is a bijection
  // across 2 tiles (64 blocks x 256 dims = 16384 elements) for both FP32 and BF16 pool layouts.
  for (int b = 0; b < 64; ++b) {
    for (int d = 0; d < 128; ++d) {
      assert((QsaPoolOffsetDimOf<false, 128>(b, d) == QsaPoolOffsetOf<false>(b, d)));
      assert((QsaPoolOffsetDimOf<true, 128>(b, d) == QsaPoolOffsetOf<true>(b, d)));
      assert((QsaRawOffsetDim<128>(0, b, d) == QsaRawOffset(0, b, d)));
      assert((QsaRawOffsetDim<128>(16, b, d) == QsaRawOffset(16, b, d)));
      if ((d & 1) == 0) {
        assert((QsaPoolWordOffsetDimOf<false, 128>(b, d) == QsaPoolWordOffsetOf<false>(b, d)));
        assert((QsaPoolWordOffsetDimOf<true, 128>(b, d) == QsaPoolWordOffsetOf<true>(b, d)));
      }
    }
  }
  const size_t total256 = QsaPoolElemsDim<256>(256);
  assert(total256 == 2 * 32 * 256);
  // Regression (R1 L1): non-positive ctx returns 0 and INT_MAX does not overflow signed int.
  assert(QsaPoolElemsDim<256>(0) == 0);
  assert(QsaPoolElemsDim<256>(-128) == 0);
  assert(QsaPoolElemsDim<256>(INT_MAX) == ((size_t(INT_MAX) + 127u) / 128u) * (size_t(32) * 256u));
  std::vector<uint8_t> seen_f32(total256, 0), seen_bf16(total256, 0);
  for (int b = 0; b < 64; ++b) {
    for (int d = 0; d < 256; ++d) {
      const size_t o_f32 = QsaPoolOffsetDimOf<false, 256>(b, d);
      const size_t o_bf16 = QsaPoolOffsetDimOf<true, 256>(b, d);
      assert(o_f32 < total256 && seen_f32[o_f32] == 0);
      assert(o_bf16 < total256 && seen_bf16[o_bf16] == 0);
      seen_f32[o_f32] = 1;
      seen_bf16[o_bf16] = 1;
      if ((d & 1) == 0) {
        assert((QsaPoolWordOffsetDimOf<true, 256>(b, d) * 2 == o_bf16));
        assert((QsaPoolOffsetDimOf<true, 256>(b, d + 1) == o_bf16 + 1));
      }
    }
  }
}

// config.json is a regular file of at most 4 MiB. It can be a link (a Hugging Face snapshot).
void TestDetectReadsABoundedRegularFile() {
  namespace fs = std::filesystem;
  char pattern[] = "/tmp/crucible-qwen4-detect-XXXXXX";
  assert(mkdtemp(pattern));
  const fs::path dir(pattern), config = dir / "config.json", blob = dir / "blob";
  const std::string text = "{\"model_type\":\"qwen4_text\"}";
  auto detect = [&] { return DetectQwen4DenseCheckpoint(dir.string()).has_value(); };
  assert(!detect());
  constexpr size_t kLimit = size_t(4) << 20;
  std::ofstream(blob, std::ios::binary) << text << std::string(kLimit - text.size(), ' ');
  fs::create_symlink("blob", config);
  assert(detect());
  std::ofstream(blob, std::ios::binary | std::ios::app) << ' ';  // one byte above the limit
  assert(!detect());
  fs::remove(config);
  assert(mkfifo(config.c_str(), 0600) == 0);
  alarm(10);  // an open that waits for a writer ends the test
  assert(!detect());
  alarm(0);
  fs::remove(config);
  fs::create_directory(config);
  assert(!detect());
  fs::remove_all(dir);
}

}  // namespace

int main() {
  TestDetectReadsABoundedRegularFile();
  TestDefaultsAndConfigParsing();
  TestDecoupledPerTensorValidationAndFailClosed();
  TestQsaIdx16GdnGateAndDenseSwiGluMath();
  TestQsaPoolDimOffsets();
  std::printf("qwen4_dense_test: ALL PASS\n");
  return 0;
}
