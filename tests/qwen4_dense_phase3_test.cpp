// Phase 3 host CPU tests for Qwen4-27B dense checkpoint detection, 2-layer synthetic pack loading,
// memory-fit budget calculation (matching Rust uma_fit), engine descriptor / ReadyModelJson,
// Round 1 review regressions (H1-H4, M1-M3, L1), and zero regression to qwen4_moe / qwen4_exp.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "../engine/exl3/safetensors.h"
#include "../engine/layers/qwen4_dense_ops.h"
#include "../engine/model/flashnext/qwen4_dense.h"

namespace fs = std::filesystem;

namespace {

fs::path TempDir(const std::string& tag) {
  return fs::temp_directory_path() / ("qwen4_dense_p3_" + std::to_string(getpid()) + "_" + tag);
}

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void WriteSafetensors(const fs::path& path, const std::vector<TensorBlob>& blobs) {
  std::string header = "{";
  size_t off = 0;
  for (size_t i = 0; i < blobs.size(); ++i) {
    const auto& b = blobs[i];
    if (i) header += ",";
    header += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":[";
    for (size_t j = 0; j < b.shape.size(); ++j) {
      if (j) header += ",";
      header += std::to_string(b.shape[j]);
    }
    const size_t end = off + b.bytes.size();
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  header += "}";
  const uint64_t hlen = header.size();
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& b : blobs) {
    if (!b.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(b.bytes.data()), static_cast<std::streamsize>(b.bytes.size()));
    }
  }
  assert(out.good());
}

void AddZero(std::vector<TensorBlob>& blobs, const std::string& name, const std::string& dtype,
             std::vector<int64_t> shape, size_t elem_bytes) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  blobs.push_back({name, dtype, std::move(shape), std::vector<uint8_t>(n * elem_bytes, 0)});
}

void AddExl3Linear(std::vector<TensorBlob>& blobs, const std::string& prefix, int in_dim, int out_dim, int k) {
  AddZero(blobs, prefix + ".trellis", "I16", {in_dim / 16, out_dim / 16, static_cast<int64_t>(k) * 16}, 2);
  AddZero(blobs, prefix + ".suh", "F16", {in_dim}, 2);
  AddZero(blobs, prefix + ".svh", "F16", {out_dim}, 2);
  uint32_t marker = 0x83DCD12Du;
  std::vector<uint8_t> mbytes(4);
  std::memcpy(mbytes.data(), &marker, 4);
  blobs.push_back({prefix + ".mul1", "I32", {}, std::move(mbytes)});
}

void AddFp8Linear(std::vector<TensorBlob>& blobs, const std::string& prefix, int in_dim, int out_dim) {
  AddZero(blobs, prefix + ".weight", "F8_E4M3", {out_dim, in_dim}, 1);
  AddZero(blobs, prefix + ".weight_scale_inv", "F32",
          {crucible::qwen4::Fp8Grid(out_dim), crucible::qwen4::Fp8Grid(in_dim)}, 4);
}

void AddBf16Linear(std::vector<TensorBlob>& blobs, const std::string& prefix, int in_dim, int out_dim) {
  AddZero(blobs, prefix + ".weight", "BF16", {out_dim, in_dim}, 2);
}

void AddHc(std::vector<TensorBlob>& blobs, const std::string& prefix, const crucible::Qwen4DenseConfig& cfg,
           bool inject) {
  const int wide = cfg.Wide();
  AddZero(blobs, prefix + "hc_norm.weight", "BF16", {wide}, 2);
  AddZero(blobs, prefix + "input_mix_weight_down.weight", "BF16", {cfg.hc_lowrank, wide}, 2);
  AddZero(blobs, prefix + "input_mix_weight_up.weight", "BF16", {wide, cfg.hc_lowrank}, 2);
  if (inject) AddZero(blobs, prefix + "block_inject_weight.weight", "BF16", {cfg.hc_count, wide}, 2);
}

crucible::Qwen4DenseConfig MakeTiny2LayerConfig() {
  crucible::Qwen4DenseConfig cfg;
  cfg.model_type = "qwen4_text";
  cfg.vocab_size = 256;
  cfg.eos_token_id = 255;
  cfg.hidden_size = 128;
  cfg.num_hidden_layers = 2;
  cfg.intermediate_size = 256;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 32;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 128;
  cfg.rotary_dim = 32;
  cfg.linear_num_key_heads = 2;
  cfg.linear_num_value_heads = 4;
  cfg.linear_key_head_dim = 64;
  cfg.linear_value_head_dim = 64;
  cfg.linear_conv_kernel_dim = 4;
  cfg.indexer_n_heads = 16;
  cfg.indexer_kv_heads = 1;
  cfg.indexer_head_dim = 256;
  cfg.indexer_budget = 512;
  cfg.indexer_compress_ratio = 4;
  cfg.max_position_embeddings = 262144;
  cfg.output_gate = crucible::qwen4::OutputGateType::kSilu;
  cfg.layer_types = {crucible::LayerKind::kGdn, crucible::LayerKind::kQsa};
  return cfg;
}

fs::path BuildSynthetic2LayerDir(const fs::path& dir, const crucible::Qwen4DenseConfig& cfg, bool use_lm_prefix,
                                 bool with_valid_mtp, bool with_corrupt_mtp) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  {
    std::ofstream cf(dir / "config.json");
    cf << R"({
      "model_type": "qwen4",
      "text_config": {
        "model_type": "qwen4_text",
        "vocab_size": )" << cfg.vocab_size << R"(,
        "eos_token_id": )" << cfg.eos_token_id << R"(,
        "hidden_size": )" << cfg.hidden_size << R"(,
        "num_hidden_layers": 2,
        "intermediate_size": )" << cfg.intermediate_size << R"(,
        "hc_count": )" << cfg.hc_count << R"(,
        "hc_lowrank": )" << cfg.hc_lowrank << R"(,
        "num_attention_heads": )" << cfg.num_attention_heads << R"(,
        "num_key_value_heads": )" << cfg.num_key_value_heads << R"(,
        "head_dim": )" << cfg.head_dim << R"(,
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": )" << cfg.linear_num_key_heads << R"(,
        "linear_num_value_heads": )" << cfg.linear_num_value_heads << R"(,
        "linear_key_head_dim": )" << cfg.linear_key_head_dim << R"(,
        "linear_value_head_dim": )" << cfg.linear_value_head_dim << R"(,
        "linear_conv_kernel_dim": )" << cfg.linear_conv_kernel_dim << R"(,
        "indexer_n_heads": )" << cfg.indexer_n_heads << R"(,
        "indexer_kv_heads": 1,
        "indexer_head_dim": )" << cfg.indexer_head_dim << R"(,
        "indexer_budget": )" << cfg.indexer_budget << R"(,
        "indexer_compress_ratio": )" << cfg.indexer_compress_ratio << R"(,
        "output_gate_type": "silu",
        "layer_types": ["linear_attention", "indexed_attention"],
        "max_position_embeddings": )" << cfg.max_position_embeddings << R"(
      }
    })";
  }

  const std::string P = use_lm_prefix ? "model.language_model." : "model.";
  std::vector<TensorBlob> blobs;
  AddZero(blobs, P + "embed_tokens.weight", "BF16", {cfg.vocab_size, cfg.hidden_size}, 2);
  AddZero(blobs, P + "norm.weight", "BF16", {cfg.hidden_size}, 2);
  AddHc(blobs, P + "hyper_connection_mixer.", cfg, false);
  AddExl3Linear(blobs, "lm_head", cfg.hidden_size, cfg.vocab_size, 6);

  {
    const std::string lp = P + "layers.0.";
    AddHc(blobs, lp + "attn_hyper_connection.", cfg, true);
    AddHc(blobs, lp + "mlp_hyper_connection.", cfg, true);
    const std::string g = lp + "linear_attn.";
    AddExl3Linear(blobs, g + "in_proj_qkv", cfg.hidden_size, cfg.GdnQkvWidth(), 4);
    AddExl3Linear(blobs, g + "in_proj_z", cfg.hidden_size, cfg.GdnValueWidth(), 4);
    AddBf16Linear(blobs, g + "out_proj", cfg.GdnValueWidth(), cfg.hidden_size);
    AddZero(blobs, g + "in_proj_a.weight", "BF16", {cfg.linear_num_value_heads, cfg.hidden_size}, 2);
    AddZero(blobs, g + "in_proj_b.weight", "BF16", {cfg.linear_num_value_heads, cfg.hidden_size}, 2);
    AddZero(blobs, g + "conv1d.weight", "BF16", {cfg.GdnQkvWidth(), 1, cfg.linear_conv_kernel_dim}, 2);
    AddZero(blobs, g + "A_log", "F32", {cfg.linear_num_value_heads}, 4);
    AddZero(blobs, g + "dt_bias", "F32", {cfg.linear_num_value_heads}, 4);
    AddZero(blobs, g + "norm.weight", "F32", {cfg.linear_value_head_dim}, 4);
    const std::string m = lp + "mlp.";
    AddExl3Linear(blobs, m + "gate_proj", cfg.hidden_size, cfg.intermediate_size, 3);
    AddExl3Linear(blobs, m + "up_proj", cfg.hidden_size, cfg.intermediate_size, 5);
    AddExl3Linear(blobs, m + "down_proj", cfg.intermediate_size, cfg.hidden_size, 8);
  }

  {
    const std::string lp = P + "layers.1.";
    AddHc(blobs, lp + "attn_hyper_connection.", cfg, true);
    AddHc(blobs, lp + "mlp_hyper_connection.", cfg, true);
    const std::string a = lp + "self_attn.";
    AddFp8Linear(blobs, a + "q_proj", cfg.hidden_size, cfg.QsaQWidth());
    AddBf16Linear(blobs, a + "k_proj", cfg.hidden_size, cfg.QsaKvWidth());
    AddBf16Linear(blobs, a + "v_proj", cfg.hidden_size, cfg.QsaKvWidth());
    AddExl3Linear(blobs, a + "indexer.index_qk_proj", cfg.hidden_size, cfg.QsaIdxWidth(), 5);
    AddFp8Linear(blobs, a + "o_proj", cfg.QsaOutWidth(), cfg.hidden_size);
    AddZero(blobs, a + "q_norm.weight", "BF16", {cfg.head_dim}, 2);
    AddZero(blobs, a + "k_norm.weight", "BF16", {cfg.head_dim}, 2);
    AddZero(blobs, a + "indexer.q_layernorm.weight", "BF16", {cfg.indexer_head_dim}, 2);
    AddZero(blobs, a + "indexer.k_layernorm.weight", "BF16", {cfg.indexer_head_dim}, 2);
    const std::string m = lp + "mlp.";
    AddFp8Linear(blobs, m + "gate_proj", cfg.hidden_size, cfg.intermediate_size);
    AddFp8Linear(blobs, m + "up_proj", cfg.hidden_size, cfg.intermediate_size);
    AddBf16Linear(blobs, m + "down_proj", cfg.intermediate_size, cfg.hidden_size);
  }

  if (with_valid_mtp || with_corrupt_mtp) {
    AddZero(blobs, "mtp.pre_fc_norm_embedding.weight", "BF16", {cfg.hidden_size}, 2);
    AddZero(blobs, "mtp.pre_fc_norm_hidden.weight", "BF16", {cfg.Wide()}, 2);
    AddBf16Linear(blobs, "mtp.fc_embedding", cfg.hidden_size, cfg.hidden_size);
    AddBf16Linear(blobs, "mtp.fc_hidden", cfg.hidden_size, cfg.hidden_size);
    if (with_valid_mtp) {
      AddHc(blobs, "mtp.hyper_connection_mixer.", cfg, false);
      const std::string lp = "mtp.layers.0.";
      AddHc(blobs, lp + "attn_hyper_connection.", cfg, true);
      AddHc(blobs, lp + "mlp_hyper_connection.", cfg, true);
      const std::string a = lp + "self_attn.";
      AddBf16Linear(blobs, a + "q_proj", cfg.hidden_size, cfg.QsaQWidth());
      AddBf16Linear(blobs, a + "k_proj", cfg.hidden_size, cfg.QsaKvWidth());
      AddBf16Linear(blobs, a + "v_proj", cfg.hidden_size, cfg.QsaKvWidth());
      AddBf16Linear(blobs, a + "indexer.index_qk_proj", cfg.hidden_size, cfg.QsaIdxWidth());
      AddBf16Linear(blobs, a + "o_proj", cfg.QsaOutWidth(), cfg.hidden_size);
      AddZero(blobs, a + "q_norm.weight", "BF16", {cfg.head_dim}, 2);
      AddZero(blobs, a + "k_norm.weight", "BF16", {cfg.head_dim}, 2);
      AddZero(blobs, a + "indexer.q_layernorm.weight", "BF16", {cfg.indexer_head_dim}, 2);
      AddZero(blobs, a + "indexer.k_layernorm.weight", "BF16", {cfg.indexer_head_dim}, 2);
      const std::string m = lp + "mlp.";
      AddBf16Linear(blobs, m + "gate_proj", cfg.hidden_size, cfg.intermediate_size);
      AddBf16Linear(blobs, m + "up_proj", cfg.hidden_size, cfg.intermediate_size);
      AddBf16Linear(blobs, m + "down_proj", cfg.intermediate_size, cfg.hidden_size);
    }
  }

  WriteSafetensors(dir / "model-00001-of-00001.safetensors", blobs);
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < blobs.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << blobs[i].name << "\":\"model-00001-of-00001.safetensors\"";
    }
    idx << "}}";
  }
  return dir;
}

void AssertFrontSplitValid(const crucible::DenseLinearPlan& p) {
  if (p.kind != crucible::DenseWeightKind::kExl3) {
    assert(p.front_split == 0);
  } else if (p.front_split > 0) {
    assert(crucible::FrontFitsShape(p.in_dim / 16, p.out_dim / 16, p.front_split));
  }
}

void TestDetectAndLockstepParityH4() {
  const fs::path base = TempDir("detect");
  fs::remove_all(base);
  fs::create_directories(base);

  for (const char* mt : {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "hy_v4_flash"}) {
    const fs::path d = base / mt;
    fs::create_directories(d);
    std::ofstream(d / "config.json") << R"({"model_type":")" << mt << R"(","hidden_size":2048})";
    assert(!crucible::DetectQwen4DenseCheckpoint(d.string()).has_value());
  }

  const fs::path empty_dir = base / "empty";
  fs::create_directories(empty_dir);
  assert(!crucible::DetectQwen4DenseCheckpoint(empty_dir.string()).has_value());

  // Regression (R1 H4a): duplicate model_type uses last-key-wins matching Rust pyjson.
  {
    const fs::path d1 = base / "dup_moe_then_dense";
    fs::create_directories(d1);
    std::ofstream(d1 / "config.json") << R"({"model_type":"qwen4_moe","model_type":"qwen4","num_hidden_layers":2})";
    const auto det = crucible::DetectQwen4DenseCheckpoint(d1.string());
    assert(det.has_value() && det->num_hidden_layers == 2);

    const fs::path d2 = base / "dup_dense_then_moe";
    fs::create_directories(d2);
    std::ofstream(d2 / "config.json") << R"({"model_type":"qwen4","model_type":"qwen4_moe","hidden_size":2048})";
    assert(!crucible::DetectQwen4DenseCheckpoint(d2.string()).has_value());
  }

  // Regression (R1 H4b): outer num_experts=256 cannot be cleared by text_config.num_experts=0.
  {
    const fs::path d = base / "outer_experts";
    fs::create_directories(d);
    std::ofstream(d / "config.json")
        << R"({"model_type":"qwen4","num_experts":256,"text_config":{"model_type":"qwen4_text","num_experts":0}})";
    bool threw = false;
    try { (void)crucible::DetectQwen4DenseCheckpoint(d.string()); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }

  // Regression (R1 H4c): head_dim=32 without partial_rotary_factor uses default 0.25 -> rotary_dim=8,
  // and outer keys after text_config do not overwrite text_config fields.
  {
    const fs::path d = base / "head32_and_precedence";
    fs::create_directories(d);
    std::ofstream(d / "config.json")
        << R"({"model_type":"qwen4","text_config":{"model_type":"qwen4_text","head_dim":32,"num_hidden_layers":2,"hidden_size":1024},"hidden_size":4096})";
    const auto det = crucible::DetectQwen4DenseCheckpoint(d.string());
    assert(det.has_value());
    assert(det->rotary_dim == 8);
    assert(det->hidden_size == 1024);
  }

  fs::remove_all(base);
}

void TestSynthetic2LayerLoadPlanMemoryAndDescriptor() {
  const auto cfg = MakeTiny2LayerConfig();
  const fs::path dir = TempDir("2layer");
  BuildSynthetic2LayerDir(dir, cfg, /*use_lm_prefix=*/true, /*with_valid_mtp=*/false, /*with_corrupt_mtp=*/false);

  const auto detected = crucible::DetectQwen4DenseCheckpoint(dir.string());
  assert(detected.has_value());
  assert(detected->eos_token_id == 255);
  st::Checkpoint ck(dir.string());
  const auto plan = crucible::BuildQwen4DenseLoadPlan(ck, *detected);
  assert(plan.tensor_prefix == "model.language_model.");
  assert(!plan.has_mtp);
  assert(plan.pack.layers.size() == 2);
  AssertFrontSplitValid(plan.pack.lm_head);
  for (const auto& l : plan.pack.layers) {
    AssertFrontSplitValid(l.mlp_gate);
    AssertFrontSplitValid(l.mlp_up);
    AssertFrontSplitValid(l.mlp_down);
  }

  // Default compact_raw=true (matching CRUCIBLE_COMPACT_STATE=1) equals compact_raw=true and is smaller than full.
  const auto mem_def = crucible::EstimateQwen4DenseMemory(*detected, plan, 262144);
  const auto mem_cmp = crucible::EstimateQwen4DenseMemory(*detected, plan, 262144, false, true);
  const auto mem_full = crucible::EstimateQwen4DenseMemory(*detected, plan, 262144, false, false);
  assert(mem_def.slot_qsa_bytes == mem_cmp.slot_qsa_bytes);
  assert(mem_full.slot_qsa_bytes > mem_def.slot_qsa_bytes);
  assert(mem_def.weights_bytes == mem_cmp.weights_bytes);

  // Exact numeric parity check against Rust slot_state_bytes (hidden=2048, 1 GDN + 1 QSA):
  crucible::Qwen4DenseConfig parity_cfg = crucible::Qwen4_27BConfig();
  parity_cfg.num_hidden_layers = 2;
  parity_cfg.num_attention_heads = 4;
  parity_cfg.num_key_value_heads = 2;
  parity_cfg.head_dim = 256;
  parity_cfg.linear_num_key_heads = 4;
  parity_cfg.linear_num_value_heads = 8;
  parity_cfg.linear_key_head_dim = 128;
  parity_cfg.linear_value_head_dim = 128;
  parity_cfg.linear_conv_kernel_dim = 4;
  parity_cfg.indexer_n_heads = 16;
  parity_cfg.indexer_head_dim = 256;
  parity_cfg.indexer_compress_ratio = 4;
  parity_cfg.layer_types = {crucible::LayerKind::kGdn, crucible::LayerKind::kQsa};
  // QSA non-compact: KV 536,870,912 + raw (262144*256*4 = 268,435,456) + pool FP32 67,108,864 = 872,415,232
  // GDN: state (8*128*128 + 64)*4 = 524,544 + hist (16*2048*4 = 131,072) + pend (8*16*258*4 = 132,096) = 787,712
  const auto p_def = crucible::EstimateQwen4DenseSlotBytes(parity_cfg, 262144, false, false, 0);
  const auto p_cmp = crucible::EstimateQwen4DenseSlotBytes(parity_cfg, 262144, false, true, 0);
  const auto p_mtp = crucible::EstimateQwen4DenseSlotBytes(parity_cfg, 262144, false, false, 262144);
  assert(p_def.qsa == 536870912ull + 268435456ull + 67108864ull);
  assert(p_def.gdn == 524544ull + 131072ull + 132096ull);
  assert(p_def.total == p_def.qsa + p_def.gdn);
  assert(p_cmp.qsa == 536870912ull + 16384ull + 67108864ull);
  assert(p_mtp.qsa == 2ull * p_def.qsa);

  // Regression (R1 M1): eos < vocab validated in MakeQwen4DenseEngineDescriptor / ReadyModelJson.
  const std::string ready = crucible::ReadyModelJson(*detected);
  assert(ready == R"("model":{"arch":"qwen4","vocab":256,"eos":255,"layers":2,"hidden":128})");
  auto bad_eos_cfg = *detected;
  bad_eos_cfg.eos_token_id = 256;
  bool eos_threw = false;
  try { (void)crucible::ReadyModelJson(bad_eos_cfg); } catch (const std::runtime_error&) { eos_threw = true; }
  assert(eos_threw);

  // Optional MTP: valid MTP passes inside NoMappedReads, adds MTP weights + MTP QSA cache; partial fails closed.
  const fs::path mtp_ok = TempDir("mtp_ok");
  BuildSynthetic2LayerDir(mtp_ok, cfg, /*use_lm_prefix=*/false, /*with_valid_mtp=*/true, /*with_corrupt_mtp=*/false);
  {
    st::Checkpoint ck_mtp(mtp_ok.string());
    const auto plan_mtp = crucible::BuildQwen4DenseLoadPlan(ck_mtp, cfg);
    assert(plan_mtp.tensor_prefix == "model.");
    assert(plan_mtp.has_mtp && plan_mtp.mtp_layer.has_value());
    const auto mem_mtp = crucible::EstimateQwen4DenseMemory(cfg, plan_mtp, 262144, false, false);
    assert(mem_mtp.weights_bytes > mem_def.weights_bytes);
    assert(mem_mtp.slot_qsa_bytes == 2ull * mem_full.slot_qsa_bytes);
  }
  const fs::path mtp_bad = TempDir("mtp_bad");
  BuildSynthetic2LayerDir(mtp_bad, cfg, /*use_lm_prefix=*/false, /*with_valid_mtp=*/false, /*with_corrupt_mtp=*/true);
  {
    int fds[2];
    assert(pipe(fds) == 0);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      close(fds[0]);
      dup2(fds[1], STDERR_FILENO);
      close(fds[1]);
      st::Checkpoint ck_bad(mtp_bad.string());
      (void)crucible::BuildQwen4DenseLoadPlan(ck_bad, cfg);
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
    assert(err.find("mtp.hyper_connection_mixer.hc_norm.weight") != std::string::npos);
  }

  fs::remove_all(dir);
  fs::remove_all(mtp_ok);
  fs::remove_all(mtp_bad);
}

void TestOverflowSaturationH1AndFrontSplitH3() {
  // Regression (R1 H1): huge valid 2-layer config must saturate to UINT64_MAX instead of wrapping modulo 2^64.
  crucible::Qwen4DenseConfig huge = crucible::Qwen4_27BConfig();
  huge.num_hidden_layers = 2;
  huge.layer_types = {crucible::LayerKind::kGdn, crucible::LayerKind::kQsa};
  huge.hc_count = 2;
  huge.hidden_size = 1073741760;  // Wide = 2147483520 == kMaxDenseDim
  huge.intermediate_size = 2147483520;
  huge.vocab_size = 2147483520;
  crucible::ValidateQwen4DenseConfig(huge);

  crucible::Qwen4DensePackPlan pack;
  pack.lm_head = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.vocab_size};
  for (int i = 0; i < 2; ++i) {
    crucible::Qwen4DenseLayerPlan lp;
    lp.kind = huge.layer_types[static_cast<size_t>(i)];
    lp.gdn_qkv = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.GdnQkvWidth()};
    lp.gdn_z = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.GdnValueWidth()};
    lp.gdn_out = {crucible::DenseWeightKind::kBf16, 0, huge.GdnValueWidth(), huge.hidden_size};
    lp.qsa_q = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.QsaQWidth()};
    lp.qsa_k = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.QsaKvWidth()};
    lp.qsa_v = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.QsaKvWidth()};
    lp.qsa_idx = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.QsaIdxWidth()};
    lp.qsa_o = {crucible::DenseWeightKind::kBf16, 0, huge.QsaOutWidth(), huge.hidden_size};
    lp.mlp_gate = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.intermediate_size};
    lp.mlp_up = {crucible::DenseWeightKind::kBf16, 0, huge.hidden_size, huge.intermediate_size};
    lp.mlp_down = {crucible::DenseWeightKind::kBf16, 0, huge.intermediate_size, huge.hidden_size};
    pack.layers.push_back(lp);
  }
  const auto mem = crucible::EstimateQwen4DenseMemory(huge, pack, 128);
  assert(mem.weights_bytes == std::numeric_limits<uint64_t>::max());

  // Mismatched pack.layers.size() and negative dims must throw.
  bool bad_size = false;
  pack.layers.pop_back();
  try { (void)crucible::EstimateQwen4DenseMemory(huge, pack, 128); } catch (const std::runtime_error&) { bad_size = true; }
  assert(bad_size);
  bool bad_neg = false;
  try { (void)crucible::DenseLinearWeightBytes({crucible::DenseWeightKind::kBf16, 0, -16, 128}); } catch (const std::runtime_error&) { bad_neg = true; }
  assert(bad_neg);

  // Regression (R1 H3): 128-aligned EXL3 K6 lm_head (1152 x 256, A=72, B=16) has FrontSplitsFor=4 where
  // FrontFitsShape(72, 16, 4) is false -> CheckedDenseFrontSplit must return 0 (engine order), never 4.
  const crucible::DenseLinearPlan lm_odd = {crucible::DenseWeightKind::kExl3, 6, 1152, 256};
  assert(!crucible::FrontFitsShape(1152 / 16, 256 / 16, 4));
  assert(crucible::CheckedDenseFrontSplit(lm_odd) == 0);
  // Valid front-fitting shape (2048 x 248320, K=6) returns a positive valid split.
  const crucible::DenseLinearPlan lm_ok = {crucible::DenseWeightKind::kExl3, 6, 2048, 248320};
  const int s_ok = crucible::CheckedDenseFrontSplit(lm_ok);
  assert(s_ok > 0 && crucible::FrontFitsShape(2048 / 16, 248320 / 16, s_ok));

  // Regression (R1 M2): dynamic GDN scale floats for linear_num_value_heads > 64.
  crucible::Qwen4DenseConfig wide_gdn = crucible::Qwen4_27BConfig();
  wide_gdn.num_hidden_layers = 1;
  wide_gdn.layer_types = {crucible::LayerKind::kGdn};
  wide_gdn.linear_num_value_heads = 96;
  const auto s96 = crucible::EstimateQwen4DenseSlotBytes(wide_gdn, 128);
  const uint64_t expected_gdn = (96ull * 128ull * 128ull + 96ull) * 4ull +
                                16ull * static_cast<uint64_t>(wide_gdn.GdnQkvWidth()) * 4ull +
                                96ull * 16ull * (128ull + 128ull + 2ull) * 4ull;
  assert(s96.gdn == expected_gdn);
}

}  // namespace

int main() {
  TestDetectAndLockstepParityH4();
  TestSynthetic2LayerLoadPlanMemoryAndDescriptor();
  TestOverflowSaturationH1AndFrontSplitH3();
  std::printf("qwen4_dense_phase3_test: PASS\n");
  return 0;
}
