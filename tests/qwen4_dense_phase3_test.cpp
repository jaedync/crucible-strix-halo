// Phase 3 host CPU tests for Qwen4-27B dense checkpoint detection, 2-layer synthetic pack loading,
// memory-fit budget calculation (matching Rust uma_fit), engine descriptor / ReadyModelJson, and
// zero regression to qwen4_moe / qwen4_exp detection.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "../engine/exl3/safetensors.h"
#include "../engine/layers/qwen4_dense_ops.h"
#include "../engine/model/flashnext/qwen4_dense.h"

namespace fs = std::filesystem;

namespace {

uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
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

  // Layer 0: GDN + dense SwiGLU (mixed EXL3 K4/K5/K3 + BF16)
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

  // Layer 1: QSA (idx_heads=16, idx_dim=256) + dense SwiGLU (FP8 E4M3FN block-128 + BF16)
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

void TestDetectQwen4DenseCheckpoint() {
  const fs::path base = fs::temp_directory_path() / "qwen4_dense_p3_detect";
  fs::remove_all(base);
  fs::create_directories(base);

  // Non-dense families return std::nullopt without throwing.
  for (const char* mt : {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "hy_v4_flash"}) {
    const fs::path d = base / mt;
    fs::create_directories(d);
    std::ofstream(d / "config.json") << R"({"model_type":")" << mt << R"(","hidden_size":2048})";
    const auto res = crucible::DetectQwen4DenseCheckpoint(d.string());
    assert(!res.has_value());
  }

  // Missing config.json returns std::nullopt (preserves legacy test folders without config.json).
  const fs::path empty_dir = base / "empty";
  fs::create_directories(empty_dir);
  assert(!crucible::DetectQwen4DenseCheckpoint(empty_dir.string()).has_value());

  // Valid dense config returns parsed Qwen4DenseConfig.
  const fs::path dense_dir = base / "dense";
  fs::create_directories(dense_dir);
  std::ofstream(dense_dir / "config.json")
      << R"({"model_type":"qwen4","text_config":{"model_type":"qwen4_text","num_hidden_layers":2,"layer_types":["linear_attention","indexed_attention"]}})";
  const auto detected = crucible::DetectQwen4DenseCheckpoint(dense_dir.string());
  assert(detected.has_value());
  assert(detected->num_hidden_layers == 2);
  assert(detected->intermediate_size == crucible::kQwen4DenseIntermediate);
  assert(detected->indexer_n_heads == 16);
  assert(detected->indexer_head_dim == 256);
  assert(!detected->has_ple);

  // Invalid dense config MUST fail closed (throw).
  const fs::path bad_dir = base / "bad_dense";
  fs::create_directories(bad_dir);
  std::ofstream(bad_dir / "config.json") << R"({"model_type":"qwen4","num_experts":256})";
  bool threw = false;
  try {
    (void)crucible::DetectQwen4DenseCheckpoint(bad_dir.string());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
  fs::remove_all(base);
}

void TestSynthetic2LayerLoadPlanMemoryAndDescriptor() {
  const auto cfg = MakeTiny2LayerConfig();
  const fs::path dir = fs::temp_directory_path() / "qwen4_dense_p3_2layer";
  BuildSynthetic2LayerDir(dir, cfg, /*use_lm_prefix=*/true, /*with_valid_mtp=*/false, /*with_corrupt_mtp=*/false);

  const auto detected = crucible::DetectQwen4DenseCheckpoint(dir.string());
  assert(detected.has_value());
  st::Checkpoint ck(dir.string());
  const auto plan = crucible::BuildQwen4DenseLoadPlan(ck, *detected);
  assert(plan.tensor_prefix == "model.language_model.");
  assert(!plan.has_mtp);
  assert(plan.pack.layers.size() == 2);
  assert(plan.pack.layers[0].kind == crucible::LayerKind::kGdn);
  assert(plan.pack.layers[1].kind == crucible::LayerKind::kQsa);
  assert(plan.pack.layers[0].mlp_gate.kind == crucible::DenseWeightKind::kExl3);
  assert(plan.pack.layers[0].mlp_gate.exl3_k == 3);
  assert(plan.pack.layers[0].mlp_up.exl3_k == 5);
  assert(plan.pack.layers[0].mlp_down.exl3_k == 8);
  assert(plan.pack.layers[1].mlp_gate.kind == crucible::DenseWeightKind::kFp8Block128);
  assert(plan.pack.layers[1].mlp_down.kind == crucible::DenseWeightKind::kBf16);
  assert(plan.pack.lm_head.kind == crucible::DenseWeightKind::kExl3);
  assert(plan.pack.lm_head.exl3_k == 6);
  // Front split for EXL3 lm_head should be non-negative; BF16/FP8 have 0.
  assert(plan.lm_head_front_split >= 0);

  // Memory estimation parity with Rust slot_state_bytes formula on 262,144 ctx.
  const auto mem_fp32 = crucible::EstimateQwen4DenseMemory(*detected, plan.pack, 262144, false, true);
  const auto mem_bf16 = crucible::EstimateQwen4DenseMemory(*detected, plan.pack, 262144, true, true);
  assert(mem_fp32.weights_bytes > 0);
  assert(mem_fp32.weights_bytes == mem_bf16.weights_bytes);
  assert(mem_fp32.slot_qsa_bytes > mem_bf16.slot_qsa_bytes);
  assert(mem_fp32.slot_gdn_bytes == mem_bf16.slot_gdn_bytes);
  assert(mem_fp32.slot_total_bytes == mem_fp32.slot_qsa_bytes + mem_fp32.slot_gdn_bytes);
  assert(mem_fp32.activation_scratch_bytes > 0);

  // Exact numeric parity check against the Rust test case (hidden=2048, 2 layers: 1 GDN + 1 QSA):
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
  const auto p_fp32 = crucible::EstimateQwen4DenseSlotBytes(parity_cfg, 262144, false, true);
  const auto p_bf16 = crucible::EstimateQwen4DenseSlotBytes(parity_cfg, 262144, true, true);
  assert(p_fp32.total == 536870912ull + 16384ull + 67108864ull + 524544ull + 24576ull);
  assert(p_bf16.total == 536870912ull + 16384ull + (67108864ull / 2) + 524544ull + 24576ull);

  // Engine descriptor & ReadyModelJson
  const auto desc = crucible::MakeQwen4DenseEngineDescriptor(*detected);
  assert(desc.arch == "qwen4");
  assert(desc.vocab == 256);
  assert(desc.eos == crucible::kEos);
  assert(desc.layers == 2);
  assert(desc.hidden == 128);
  assert(desc.intermediate == 256);
  assert(desc.idx_heads == 16);
  assert(desc.idx_dim == 256);
  assert(!desc.has_ple);
  const std::string ready = crucible::ReadyModelJson(*detected);
  assert(ready == R"("model":{"arch":"qwen4","vocab":256,"eos":248044,"layers":2,"hidden":128})");

  // Optional MTP: valid MTP passes with has_mtp=true, partial/corrupt MTP fails closed.
  const fs::path mtp_ok = fs::temp_directory_path() / "qwen4_dense_p3_mtp_ok";
  BuildSynthetic2LayerDir(mtp_ok, cfg, /*use_lm_prefix=*/false, /*with_valid_mtp=*/true, /*with_corrupt_mtp=*/false);
  {
    st::Checkpoint ck_mtp(mtp_ok.string());
    const auto plan_mtp = crucible::BuildQwen4DenseLoadPlan(ck_mtp, cfg);
    assert(plan_mtp.tensor_prefix == "model.");
    assert(plan_mtp.has_mtp);
    assert(plan_mtp.mtp_layer.has_value());
    assert(plan_mtp.mtp_layer->kind == crucible::LayerKind::kQsa);
  }
  const fs::path mtp_bad = fs::temp_directory_path() / "qwen4_dense_p3_mtp_bad";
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

void TestDefault27BMemorySanity() {
  const auto cfg = crucible::Qwen4_27BConfig();
  const auto slot_fp32 = crucible::EstimateQwen4DenseSlotBytes(cfg, 262144, false, true);
  const auto slot_bf16 = crucible::EstimateQwen4DenseSlotBytes(cfg, 262144, true, true);
  // 40-layer Qwen4-27B dense (10 QSA + 30 GDN) at 256K: ~5.68 GiB FP32 pool, ~5.37 GiB BF16 pool.
  assert(slot_fp32.total > (5ull << 30) && slot_fp32.total < (7ull << 30));
  assert(slot_bf16.total < slot_fp32.total);
  // Unused helper sanity to silence any warning on F32ToBf16.
  assert(F32ToBf16(1.0f) == 0x3f80u);
}

}  // namespace

int main() {
  TestDetectQwen4DenseCheckpoint();
  TestSynthetic2LayerLoadPlanMemoryAndDescriptor();
  TestDefault27BMemorySanity();
  std::printf("qwen4_dense_phase3_test: PASS\n");
  return 0;
}
