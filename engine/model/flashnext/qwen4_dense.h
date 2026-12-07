// Host-only Qwen4-27B dense (model_type "qwen4" / "qwen4_text") runtime config parser,
// fail-closed checkpoint validator, and decoupled per-tensor EXL3/BF16/FP8 dispatch plan.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../exl3/decode_support.h"
#include "../../exl3/safetensors.h"
#include "../../layers/qwen4_dense_ops.h"
#include "../../layers/qwen4_math.h"
#include "geometry.h"
#include "load_plan.h"

namespace crucible {

struct Qwen4DenseConfig {
  std::string model_type = kQwen4DenseTextArch;
  int vocab_size = kVocab;
  int hidden_size = kQwen4DenseHidden;
  int num_hidden_layers = kQwen4DenseLayers;
  int intermediate_size = kQwen4DenseIntermediate;
  int hc_count = kQwen4DenseHcCount;
  int hc_lowrank = kQwen4DenseHcLowrank;
  int num_attention_heads = kQwen4DenseQHeads;
  int num_key_value_heads{kQwen4DenseKvHeads};
  int head_dim = kQwen4DenseHeadDim;
  int rotary_dim = kQwen4DenseRotDim;
  float rope_theta = kRopeTheta;
  int linear_num_key_heads{kQwen4DenseGdnKeyHeads};
  int linear_num_value_heads = kQwen4DenseGdnValueHeads;
  int linear_key_head_dim = kQwen4DenseGdnDim;
  int linear_value_head_dim = kQwen4DenseGdnDim;
  int linear_conv_kernel_dim = kQwen4DenseConvKernel;
  int indexer_n_heads = kQwen4DenseIdxHeads;
  int indexer_kv_heads = kQwen4DenseIdxKvHeads;
  int indexer_head_dim = kQwen4DenseIdxDim;
  int indexer_budget = kQwen4DenseIdxBudget;
  int indexer_compress_ratio = kQwen4DenseIdxCompress;
  int max_position_embeddings = kQwen4DenseMaxCtx;
  int num_experts = 0;
  bool has_ple = false;
  qwen4::OutputGateType output_gate = qwen4::OutputGateType::kSilu;
  std::vector<LayerKind> layer_types;

  int Wide() const { return hc_count * hidden_size; }
  int GdnKeyWidth() const { return linear_num_key_heads * linear_key_head_dim; }
  int GdnValueWidth() const { return linear_num_value_heads * linear_value_head_dim; }
  int GdnQkvWidth() const { return 2 * GdnKeyWidth() + GdnValueWidth(); }
  int QsaQWidth() const { return num_attention_heads * 2 * head_dim; }
  int QsaKvWidth() const { return num_key_value_heads * head_dim; }
  int QsaIdxWidth() const { return (indexer_n_heads + indexer_kv_heads) * indexer_head_dim; }
  int QsaOutWidth() const { return num_attention_heads * head_dim; }
};

inline Qwen4DenseConfig Qwen4_27BConfig() {
  Qwen4DenseConfig cfg;
  cfg.layer_types.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    cfg.layer_types.push_back((i + 1) % kQsaPeriod == 0 ? LayerKind::kQsa : LayerKind::kGdn);
  }
  return cfg;
}

inline void ValidateQwen4DenseConfig(const Qwen4DenseConfig& cfg) {
  if (cfg.model_type != kQwen4DenseArch && cfg.model_type != kQwen4DenseTextArch) {
    throw std::runtime_error("unsupported model_type for qwen4 dense: " + cfg.model_type);
  }
  if (cfg.num_experts != 0) {
    throw std::runtime_error("qwen4 dense forbids num_experts > 0");
  }
  if (cfg.has_ple) {
    throw std::runtime_error("qwen4 dense forbids non-empty ple_layer_ids");
  }
  if (cfg.vocab_size <= 0 || cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0) {
    throw std::runtime_error("qwen4 dense requires positive vocab_size, hidden_size, and num_hidden_layers");
  }
  if (cfg.intermediate_size <= 0) {
    throw std::runtime_error("qwen4 dense requires intermediate_size > 0");
  }
  if (cfg.hc_count <= 1 || cfg.hc_lowrank <= 0) {
    throw std::runtime_error("qwen4 dense requires hc_count > 1 and hc_lowrank > 0");
  }
  if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
      cfg.num_attention_heads % cfg.num_key_value_heads != 0 || cfg.head_dim <= 0) {
    throw std::runtime_error("qwen4 dense has invalid attention head geometry");
  }
  if (cfg.linear_num_key_heads <= 0 || cfg.linear_num_value_heads <= 0 ||
      cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0 || cfg.linear_key_head_dim <= 0 ||
      cfg.linear_value_head_dim <= 0 || cfg.linear_conv_kernel_dim <= 0) {
    throw std::runtime_error("qwen4 dense has invalid linear attention geometry");
  }
  if (cfg.indexer_n_heads <= 0 || cfg.indexer_head_dim <= 0 || cfg.indexer_budget <= 0 ||
      cfg.indexer_compress_ratio <= 0) {
    throw std::runtime_error("qwen4 dense QSA indexer fields must be positive");
  }
  if (cfg.indexer_kv_heads != 1) {
    throw std::runtime_error("qwen4 dense QSA requires indexer_kv_heads=1");
  }
  if (cfg.indexer_budget % cfg.indexer_compress_ratio != 0) {
    throw std::runtime_error("qwen4 dense requires indexer_budget divisible by indexer_compress_ratio");
  }
  if (cfg.rotary_dim <= 0 || cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > cfg.indexer_head_dim) {
    throw std::runtime_error("qwen4 dense requires rotary_dim <= indexer_head_dim and head_dim");
  }
  if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) {
    throw std::runtime_error("qwen4 dense layer_types length must equal num_hidden_layers");
  }
}

namespace detail {

struct RawDenseFields {
  Qwen4DenseConfig cfg = Qwen4_27BConfig();
  std::string hidden_act = "silu";
  std::string output_gate_type;
  bool has_layer_types = false;
  int full_attention_interval = kQsaPeriod;
  bool has_partial_rotary = false;
  double partial_rotary_factor = 0.25;
  bool saw_model_type = false;
};

inline void ParseRopeParams(st::Scanner& sc, RawDenseFields& out) {
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    if (key == "partial_rotary_factor") {
      out.partial_rotary_factor = sc.Real();
      out.has_partial_rotary = true;
    } else if (key == "rope_theta") {
      out.cfg.rope_theta = static_cast<float>(sc.Real());
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
}

inline void ParseLayerTypes(st::Scanner& sc, RawDenseFields& out) {
  out.cfg.layer_types.clear();
  out.has_layer_types = true;
  sc.Expect('[');
  while (!sc.Peek(']')) {
    const std::string item = sc.Str();
    if (item == "linear_attention") {
      out.cfg.layer_types.push_back(LayerKind::kGdn);
    } else if (item == "indexed_attention" || item == "full_attention") {
      out.cfg.layer_types.push_back(LayerKind::kQsa);
    } else {
      throw std::runtime_error("unsupported layer_types entry in qwen4 dense config: " + item);
    }
    sc.Separator(']');
  }
  sc.Expect(']');
}

inline void ParseDenseTextObject(st::Scanner& sc, RawDenseFields& out, bool allow_nested_text) {
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    if (key == "text_config" && allow_nested_text && sc.Peek('{')) {
      ParseDenseTextObject(sc, out, false);
    } else if (key == "model_type") {
      out.cfg.model_type = sc.Str();
      out.saw_model_type = true;
    } else if (key == "vocab_size") {
      out.cfg.vocab_size = static_cast<int>(sc.Int());
    } else if (key == "hidden_size") {
      out.cfg.hidden_size = static_cast<int>(sc.Int());
    } else if (key == "num_hidden_layers") {
      out.cfg.num_hidden_layers = static_cast<int>(sc.Int());
    } else if (key == "intermediate_size") {
      out.cfg.intermediate_size = static_cast<int>(sc.Int());
    } else if (key == "hc_count") {
      out.cfg.hc_count = static_cast<int>(sc.Int());
    } else if (key == "hc_lowrank") {
      out.cfg.hc_lowrank = static_cast<int>(sc.Int());
    } else if (key == "num_attention_heads") {
      out.cfg.num_attention_heads = static_cast<int>(sc.Int());
    } else if (key == "num_key_value_heads") {
      out.cfg.num_key_value_heads = static_cast<int>(sc.Int());
    } else if (key == "head_dim") {
      out.cfg.head_dim = static_cast<int>(sc.Int());
    } else if (key == "linear_num_key_heads") {
      out.cfg.linear_num_key_heads = static_cast<int>(sc.Int());
    } else if (key == "linear_num_value_heads") {
      out.cfg.linear_num_value_heads = static_cast<int>(sc.Int());
    } else if (key == "linear_key_head_dim") {
      out.cfg.linear_key_head_dim = static_cast<int>(sc.Int());
    } else if (key == "linear_value_head_dim") {
      out.cfg.linear_value_head_dim = static_cast<int>(sc.Int());
    } else if (key == "linear_conv_kernel_dim") {
      out.cfg.linear_conv_kernel_dim = static_cast<int>(sc.Int());
    } else if (key == "indexer_n_heads") {
      out.cfg.indexer_n_heads = static_cast<int>(sc.Int());
    } else if (key == "indexer_kv_heads") {
      out.cfg.indexer_kv_heads = static_cast<int>(sc.Int());
    } else if (key == "indexer_head_dim") {
      out.cfg.indexer_head_dim = static_cast<int>(sc.Int());
    } else if (key == "indexer_budget") {
      out.cfg.indexer_budget = static_cast<int>(sc.Int());
    } else if (key == "indexer_compress_ratio") {
      out.cfg.indexer_compress_ratio = static_cast<int>(sc.Int());
    } else if (key == "max_position_embeddings") {
      out.cfg.max_position_embeddings = static_cast<int>(sc.Int());
    } else if (key == "full_attention_interval") {
      out.full_attention_interval = static_cast<int>(sc.Int());
    } else if (key == "partial_rotary_factor") {
      out.partial_rotary_factor = sc.Real();
      out.has_partial_rotary = true;
    } else if (key == "rope_parameters" && sc.Peek('{')) {
      ParseRopeParams(sc, out);
    } else if (key == "hidden_act" && sc.Peek('"')) {
      out.hidden_act = sc.Str();
    } else if (key == "output_gate_type") {
      if (sc.Peek('"')) out.output_gate_type = sc.Str();
      else sc.Skip();
    } else if (key == "layer_types" && sc.Peek('[')) {
      ParseLayerTypes(sc, out);
    } else if (key == "num_experts" && !sc.Peek('n')) {
      out.cfg.num_experts = static_cast<int>(sc.Int());
    } else if (key == "ple_layer_ids" && sc.Peek('[')) {
      if (!sc.IntArray().empty()) out.cfg.has_ple = true;
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
}

}  // namespace detail

inline Qwen4DenseConfig ParseQwen4DenseConfig(std::string_view json_text) {
  detail::RawDenseFields raw;
  st::Scanner sc(json_text, "config.json", /*recover=*/true);
  detail::ParseDenseTextObject(sc, raw, true);
  sc.Finish();

  if (!raw.saw_model_type) {
    throw std::runtime_error("config.json is missing model_type for qwen4 dense");
  }
  const std::string effective_gate = raw.output_gate_type.empty() ? raw.hidden_act : raw.output_gate_type;
  if (effective_gate == "sigmoid") {
    raw.cfg.output_gate = qwen4::OutputGateType::kSigmoid;
  } else if (effective_gate == "silu") {
    raw.cfg.output_gate = qwen4::OutputGateType::kSilu;
  } else {
    throw std::runtime_error("unsupported output_gate_type in qwen4 dense config: " + effective_gate);
  }
  if (!raw.has_layer_types) {
    if (raw.full_attention_interval <= 0) {
      throw std::runtime_error("full_attention_interval must be positive");
    }
    raw.cfg.layer_types.clear();
    raw.cfg.layer_types.reserve(static_cast<size_t>(std::max(0, raw.cfg.num_hidden_layers)));
    for (int i = 0; i < raw.cfg.num_hidden_layers; ++i) {
      raw.cfg.layer_types.push_back((i + 1) % raw.full_attention_interval == 0 ? LayerKind::kQsa
                                                                                : LayerKind::kGdn);
    }
  }
  if (raw.has_partial_rotary) {
    raw.cfg.rotary_dim = static_cast<int>(std::floor(raw.cfg.head_dim * raw.partial_rotary_factor));
  }
  ValidateQwen4DenseConfig(raw.cfg);
  return raw.cfg;
}

enum class DenseWeightKind {
  kExl3,
  kBf16,
  kFp8Block128,
};

struct DenseLinearPlan {
  DenseWeightKind kind = DenseWeightKind::kBf16;
  int exl3_k = 0;  // 2..8 when kind == kExl3; 0 otherwise
  int in_dim = 0;
  int out_dim = 0;
};

struct Qwen4DenseLayerPlan {
  LayerKind kind = LayerKind::kGdn;
  DenseLinearPlan gdn_qkv;
  DenseLinearPlan gdn_z;
  DenseLinearPlan gdn_out;
  DenseLinearPlan qsa_q;
  DenseLinearPlan qsa_k;
  DenseLinearPlan qsa_v;
  DenseLinearPlan qsa_idx;
  DenseLinearPlan qsa_o;
  DenseLinearPlan mlp_gate;
  DenseLinearPlan mlp_up;
  DenseLinearPlan mlp_down;
};

struct Qwen4DensePackPlan {
  DenseLinearPlan lm_head;
  std::vector<Qwen4DenseLayerPlan> layers;
};

// Decoupled per-tensor dense weight validator: resolves EXL3 (integer K2..K8), BF16, or
// FP8 E4M3 128x128 block-scaled independently for each linear projection.
inline DenseLinearPlan ValidateDenseLinear(st::Checkpoint& ck, const std::string& prefix, int in_dim,
                                           int out_dim) {
  if (ck.Has(prefix + ".trellis")) {
    if (in_dim % 16 != 0 || out_dim % 16 != 0) {
      ck.Error(prefix + ".trellis", "EXL3 dense linear dimensions must be multiples of 16");
    }
    const std::string name = prefix + ".trellis";
    const auto& ti = ck.Info(name);
    const int k = ti.shape.size() == 3 ? TrellisK(ti.shape[2]) : 0;
    if (k == 0 || !LoadableDecodeK(k)) {
      ck.Error(name, "dense EXL3 linear requires integer K2..K8 (half-integer widths are not supported)");
    }
    ck.Require(name, {"I16"}, {in_dim / 16, out_dim / 16, static_cast<int64_t>(k) * 16});
    ck.Require(prefix + ".suh", {"F16"}, {in_dim});
    ck.Require(prefix + ".svh", {"F16"}, {out_dim});
    ck.Require(prefix + ".mul1", {"I32"}, {});
    if (ck.Has(prefix + ".mcg")) ck.Error(prefix + ".mcg", "only the mul1 codebook is supported");
    uint32_t marker = 0;
    ck.ReadBytes(prefix + ".mul1", &marker, sizeof(marker));
    if (marker != 0x83DCD12Du) ck.Error(prefix + ".mul1", "unsupported mul1 codebook constant");
    return {DenseWeightKind::kExl3, k, in_dim, out_dim};
  }
  if (!ck.Has(prefix + ".weight")) {
    ck.Error(prefix, "missing dense linear tensor (.trellis or .weight)");
  }
  const auto& wi = ck.Info(prefix + ".weight");
  if (wi.dtype == "F8_E4M3") {
    ck.Require(prefix + ".weight", {"F8_E4M3"}, {out_dim, in_dim});
    ck.Require(prefix + ".weight_scale_inv", {"F32", "BF16", "F16"},
               {qwen4::Fp8Grid(out_dim), qwen4::Fp8Grid(in_dim)});
    return {DenseWeightKind::kFp8Block128, 0, in_dim, out_dim};
  }
  ck.Require(prefix + ".weight", {"BF16"}, {out_dim, in_dim});
  return {DenseWeightKind::kBf16, 0, in_dim, out_dim};
}

inline void ValidateDenseHc(st::Checkpoint& ck, const std::string& prefix, const Qwen4DenseConfig& cfg,
                            bool inject) {
  const int wide = cfg.Wide();
  ck.Require(prefix + "hc_norm.weight", {"F16", "BF16"}, {wide});
  ck.Require(prefix + "input_mix_weight_down.weight", {"F16", "BF16"}, {cfg.hc_lowrank, wide});
  ck.Require(prefix + "input_mix_weight_up.weight", {"F16", "BF16"}, {wide, cfg.hc_lowrank});
  if (inject) ck.Require(prefix + "block_inject_weight.weight", {"F16", "BF16"}, {cfg.hc_count, wide});
}

inline Qwen4DenseLayerPlan ValidateQwen4DenseLayer(st::Checkpoint& ck, const std::string& lp,
                                                   const Qwen4DenseConfig& cfg, LayerKind kind) {
  ValidateDenseHc(ck, lp + "attn_hyper_connection.", cfg, true);
  ValidateDenseHc(ck, lp + "mlp_hyper_connection.", cfg, true);

  Qwen4DenseLayerPlan layer_plan;
  layer_plan.kind = kind;
  if (kind == LayerKind::kQsa) {
    const std::string a = lp + "self_attn.";
    layer_plan.qsa_q = ValidateDenseLinear(ck, a + "q_proj", cfg.hidden_size, cfg.QsaQWidth());
    layer_plan.qsa_k = ValidateDenseLinear(ck, a + "k_proj", cfg.hidden_size, cfg.QsaKvWidth());
    layer_plan.qsa_v = ValidateDenseLinear(ck, a + "v_proj", cfg.hidden_size, cfg.QsaKvWidth());
    layer_plan.qsa_idx = ValidateDenseLinear(ck, a + "indexer.index_qk_proj", cfg.hidden_size, cfg.QsaIdxWidth());
    layer_plan.qsa_o = ValidateDenseLinear(ck, a + "o_proj", cfg.QsaOutWidth(), cfg.hidden_size);
    ck.Require(a + "q_norm.weight", {"F16", "BF16"}, {cfg.head_dim});
    ck.Require(a + "k_norm.weight", {"F16", "BF16"}, {cfg.head_dim});
    ck.Require(a + "indexer.q_layernorm.weight", {"F16", "BF16"}, {cfg.indexer_head_dim});
    ck.Require(a + "indexer.k_layernorm.weight", {"F16", "BF16"}, {cfg.indexer_head_dim});
  } else {
    const std::string g = lp + "linear_attn.";
    layer_plan.gdn_qkv = ValidateDenseLinear(ck, g + "in_proj_qkv", cfg.hidden_size, cfg.GdnQkvWidth());
    layer_plan.gdn_z = ValidateDenseLinear(ck, g + "in_proj_z", cfg.hidden_size, cfg.GdnValueWidth());
    layer_plan.gdn_out = ValidateDenseLinear(ck, g + "out_proj", cfg.GdnValueWidth(), cfg.hidden_size);
    ck.Require(g + "in_proj_a.weight", {"F16", "BF16"}, {cfg.linear_num_value_heads, cfg.hidden_size});
    ck.Require(g + "in_proj_b.weight", {"F16", "BF16"}, {cfg.linear_num_value_heads, cfg.hidden_size});
    ck.Require(g + "conv1d.weight", {"F16", "BF16"}, {cfg.GdnQkvWidth(), 1, cfg.linear_conv_kernel_dim});
    ck.Require(g + "A_log", {"F16", "BF16", "F32"}, {cfg.linear_num_value_heads});
    ck.Require(g + "dt_bias", {"F16", "BF16", "F32"}, {cfg.linear_num_value_heads});
    ck.Require(g + "norm.weight", {"F16", "BF16", "F32"}, {cfg.linear_value_head_dim});
  }

  const std::string m = lp + "mlp.";
  layer_plan.mlp_gate = ValidateDenseLinear(ck, m + "gate_proj", cfg.hidden_size, cfg.intermediate_size);
  layer_plan.mlp_up = ValidateDenseLinear(ck, m + "up_proj", cfg.hidden_size, cfg.intermediate_size);
  layer_plan.mlp_down = ValidateDenseLinear(ck, m + "down_proj", cfg.intermediate_size, cfg.hidden_size);
  return layer_plan;
}

inline Qwen4DensePackPlan ValidateQwen4DenseCheckpoint(st::Checkpoint& ck, const Qwen4DenseConfig& cfg) {
  ValidateQwen4DenseConfig(cfg);
  const std::string P = ck.Has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

  // Fail closed if any PLE or MoE tensor is present on a dense checkpoint.
  for (const auto& [name, _] : ck.IndexMap()) {
    if (name.find(".ple.") != std::string::npos || name.find("ngram_embedding") != std::string::npos) {
      ck.Error(name, "unexpected PLE tensor in qwen4 dense checkpoint");
    }
    if (name.find(".mlp.experts.") != std::string::npos || name.find(".mlp.shared_expert") != std::string::npos ||
        (name.size() >= 16 && name.compare(name.size() - 16, 16, ".mlp.gate.weight") == 0)) {
      ck.Error(name, "unexpected MoE tensor in qwen4 dense checkpoint");
    }
  }

  ck.Require(P + "embed_tokens.weight", {"F16", "BF16"}, {cfg.vocab_size, cfg.hidden_size});
  ck.Require(P + "norm.weight", {"F16", "BF16"}, {cfg.hidden_size});
  ValidateDenseHc(ck, P + "hyper_connection_mixer.", cfg, false);

  Qwen4DensePackPlan plan;
  plan.lm_head = ValidateDenseLinear(ck, "lm_head", cfg.hidden_size, cfg.vocab_size);
  plan.layers.reserve(static_cast<size_t>(cfg.num_hidden_layers));

  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string lp = P + "layers." + std::to_string(i) + ".";
    plan.layers.push_back(ValidateQwen4DenseLayer(ck, lp, cfg, cfg.layer_types[static_cast<size_t>(i)]));
  }
  return plan;
}

}  // namespace crucible
