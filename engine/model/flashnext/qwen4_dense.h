// Host-only Qwen4-27B dense (model_type "qwen4" / "qwen4_text") runtime config parser,
// fail-closed checkpoint validator, and decoupled per-tensor EXL3/BF16/FP8 dispatch plan.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../exl3/decode_support.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/limits.h"
#include "../../layers/qwen4_dense_ops.h"
#include "../../layers/qwen4_math.h"
#include "geometry.h"
#include "load_plan.h"

namespace crucible {

inline constexpr int64_t kMaxDenseDim =
    static_cast<int64_t>(std::numeric_limits<int>::max()) - qwen4::kFp8Block + 1;
inline constexpr int kMaxDenseLayers = 1024;
inline constexpr size_t kMaxDenseConfigBytes = size_t(4) << 20;
inline constexpr int kExl3Align = 128;

struct Qwen4DenseConfig {
  std::string model_type = kQwen4DenseTextArch;
  int vocab_size = kVocab;
  int eos_token_id = kEos;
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

inline void CheckDimRange(int64_t val, const char* name) {
  if (val <= 0 || val > kMaxDenseDim) {
    throw std::runtime_error(std::string("qwen4 dense dimension overflow or non-positive: ") + name);
  }
}

inline void ValidateQwen4DenseConfig(const Qwen4DenseConfig& cfg) {
  if (cfg.model_type != kQwen4DenseArch && cfg.model_type != kQwen4DenseTextArch) {
    throw std::runtime_error("unsupported model_type for qwen4 dense: " + cfg.model_type);
  }
  if (cfg.num_experts != 0) throw std::runtime_error("qwen4 dense forbids num_experts > 0");
  if (cfg.has_ple) throw std::runtime_error("qwen4 dense forbids non-empty ple_layer_ids");
  if (cfg.num_hidden_layers <= 0 || cfg.num_hidden_layers > kMaxDenseLayers) {
    throw std::runtime_error("qwen4 dense num_hidden_layers must be in [1, 1024]");
  }
  if (cfg.max_position_embeddings <= 0) {
    throw std::runtime_error("qwen4 dense requires max_position_embeddings > 0");
  }
  if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f) {
    throw std::runtime_error("qwen4 dense requires finite rope_theta > 0");
  }
  if (cfg.intermediate_size <= 0 || cfg.intermediate_size > kMaxDenseDim) {
    throw std::runtime_error("qwen4 dense requires intermediate_size in (0, kMaxDenseDim]");
  }
  if (cfg.hc_count <= 1 || cfg.hc_lowrank <= 0 || cfg.hc_lowrank > kMaxDenseDim) {
    throw std::runtime_error("qwen4 dense requires hc_count > 1 and valid hc_lowrank");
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
  // Check all derived widths in int64_t before rotary bounds to prevent signed overflow in geometry helpers and Fp8Grid.
  CheckDimRange(cfg.vocab_size, "vocab_size");
  CheckDimRange(cfg.hidden_size, "hidden_size");
  CheckDimRange(static_cast<int64_t>(cfg.hc_count) * cfg.hidden_size, "Wide");
  const int64_t gdn_key = static_cast<int64_t>(cfg.linear_num_key_heads) * cfg.linear_key_head_dim;
  const int64_t gdn_val = static_cast<int64_t>(cfg.linear_num_value_heads) * cfg.linear_value_head_dim;
  CheckDimRange(gdn_key, "GdnKeyWidth");
  CheckDimRange(gdn_val, "GdnValueWidth");
  CheckDimRange(2 * gdn_key + gdn_val, "GdnQkvWidth");
  CheckDimRange(static_cast<int64_t>(cfg.num_attention_heads) * 2 * cfg.head_dim, "QsaQWidth");
  CheckDimRange(static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim, "QsaKvWidth");
  CheckDimRange((static_cast<int64_t>(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * cfg.indexer_head_dim,
                "QsaIdxWidth");
  CheckDimRange(static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim, "QsaOutWidth");
  if (cfg.rotary_dim <= 0 || cfg.rotary_dim % 2 != 0 || cfg.rotary_dim > cfg.head_dim ||
      cfg.rotary_dim > cfg.indexer_head_dim) {
    throw std::runtime_error("qwen4 dense requires positive even rotary_dim <= head_dim and indexer_head_dim");
  }
  if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) {
    throw std::runtime_error("qwen4 dense layer_types length must equal num_hidden_layers");
  }
}

namespace detail {

struct RawDenseFields {
  Qwen4DenseConfig cfg = Qwen4_27BConfig();
  std::string model_type;
  bool has_model_type = false;
  bool has_eos = false;
  std::string hidden_act = "silu";
  std::string output_gate_type;
  bool has_output_gate_type = false;
  bool has_layer_types = false;
  int full_attention_interval = kQsaPeriod;
  double partial_rotary_factor = 0.25;
  double rope_theta = kRopeTheta;
};

inline int ReadInt32(st::Scanner& sc, const char* key) {
  const int64_t v = sc.Int();
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string("qwen4 dense config integer out of int32 range: ") + key);
  }
  return static_cast<int>(v);
}

inline void ConsumeNull(st::Scanner& sc, const char* key) {
  if (!sc.Peek('n')) throw std::runtime_error(std::string("unexpected JSON type for ") + key);
  sc.Skip();
}

inline void ParseRopeParams(st::Scanner& sc, RawDenseFields& out) {
  if (sc.Peek('n')) {
    sc.Skip();
    return;
  }
  if (!sc.Peek('{')) throw std::runtime_error("rope_parameters must be an object or null");
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    if (key == "partial_rotary_factor") {
      out.partial_rotary_factor = sc.Real();
    } else if (key == "rope_theta") {
      out.rope_theta = sc.Real();
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
}

inline void ParseLayerTypes(st::Scanner& sc, RawDenseFields& out) {
  if (sc.Peek('n')) {
    sc.Skip();
    return;
  }
  if (!sc.Peek('[')) throw std::runtime_error("layer_types must be an array or null");
  out.cfg.layer_types.clear();
  out.has_layer_types = true;
  sc.Expect('[');
  while (!sc.Peek(']')) {
    if (!sc.Peek('"')) throw std::runtime_error("layer_types elements must be strings");
    const std::string item = sc.Str();
    if (item == "linear_attention") {
      out.cfg.layer_types.push_back(LayerKind::kGdn);
    } else if (item == "indexed_attention" || item == "full_attention") {
      out.cfg.layer_types.push_back(LayerKind::kQsa);
    } else {
      throw std::runtime_error("unsupported layer_types entry in qwen4 dense config: " + item);
    }
    if (static_cast<int>(out.cfg.layer_types.size()) > kMaxDenseLayers) {
      throw std::runtime_error("qwen4 dense layer_types exceeds maximum layer count");
    }
    sc.Separator(']');
  }
  sc.Expect(']');
}

inline void ParseDenseIntField(const std::string& key, st::Scanner& sc, RawDenseFields& out, bool& matched) {
  matched = true;
  if (key == "vocab_size") out.cfg.vocab_size = ReadInt32(sc, "vocab_size");
  else if (key == "hidden_size") out.cfg.hidden_size = ReadInt32(sc, "hidden_size");
  else if (key == "num_hidden_layers") out.cfg.num_hidden_layers = ReadInt32(sc, "num_hidden_layers");
  else if (key == "intermediate_size") out.cfg.intermediate_size = ReadInt32(sc, "intermediate_size");
  else if (key == "hc_count") out.cfg.hc_count = ReadInt32(sc, "hc_count");
  else if (key == "hc_lowrank") out.cfg.hc_lowrank = ReadInt32(sc, "hc_lowrank");
  else if (key == "num_attention_heads") out.cfg.num_attention_heads = ReadInt32(sc, "num_attention_heads");
  else if (key == "num_key_value_heads") out.cfg.num_key_value_heads = ReadInt32(sc, "num_key_value_heads");
  else if (key == "head_dim") out.cfg.head_dim = ReadInt32(sc, "head_dim");
  else if (key == "linear_num_key_heads") out.cfg.linear_num_key_heads = ReadInt32(sc, "linear_num_key_heads");
  else if (key == "linear_num_value_heads") out.cfg.linear_num_value_heads = ReadInt32(sc, "linear_num_value_heads");
  else if (key == "linear_key_head_dim") out.cfg.linear_key_head_dim = ReadInt32(sc, "linear_key_head_dim");
  else if (key == "linear_value_head_dim") out.cfg.linear_value_head_dim = ReadInt32(sc, "linear_value_head_dim");
  else if (key == "linear_conv_kernel_dim") out.cfg.linear_conv_kernel_dim = ReadInt32(sc, "linear_conv_kernel_dim");
  else if (key == "indexer_n_heads") out.cfg.indexer_n_heads = ReadInt32(sc, "indexer_n_heads");
  else if (key == "indexer_kv_heads") out.cfg.indexer_kv_heads = ReadInt32(sc, "indexer_kv_heads");
  else if (key == "indexer_head_dim") out.cfg.indexer_head_dim = ReadInt32(sc, "indexer_head_dim");
  else if (key == "indexer_budget") out.cfg.indexer_budget = ReadInt32(sc, "indexer_budget");
  else if (key == "indexer_compress_ratio") out.cfg.indexer_compress_ratio = ReadInt32(sc, "indexer_compress_ratio");
  else if (key == "max_position_embeddings") out.cfg.max_position_embeddings = ReadInt32(sc, "max_position_embeddings");
  else if (key == "full_attention_interval") out.full_attention_interval = ReadInt32(sc, "full_attention_interval");
  else matched = false;
}

inline void ParseDenseTextObject(st::Scanner& sc, RawDenseFields& out, std::optional<RawDenseFields>* text_sub) {
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    bool matched_int = false;
    ParseDenseIntField(key, sc, out, matched_int);
    if (matched_int) {
      // handled
    } else if (key == "text_config" && text_sub != nullptr) {
      if (sc.Peek('n')) {
        sc.Skip();
      } else if (sc.Peek('{')) {
        text_sub->emplace();
        ParseDenseTextObject(sc, **text_sub, nullptr);
      } else {
        throw std::runtime_error("text_config must be an object or null");
      }
    } else if (key == "model_type") {
      if (!sc.Peek('"')) throw std::runtime_error("model_type must be a string");
      out.model_type = sc.Str();
      out.has_model_type = true;
    } else if (key == "eos_token_id") {
      if (sc.Peek('n')) {
        sc.Skip();
      } else if (sc.Peek('[')) {
        const auto ids = sc.IntArray();
        if (!ids.empty()) {
          if (ids[0] < std::numeric_limits<int>::min() || ids[0] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("qwen4 dense eos_token_id out of int32 range");
          }
          out.cfg.eos_token_id = static_cast<int>(ids[0]);
          out.has_eos = true;
        }
      } else {
        out.cfg.eos_token_id = ReadInt32(sc, "eos_token_id");
        out.has_eos = true;
      }
    } else if (key == "partial_rotary_factor") {
      out.partial_rotary_factor = sc.Real();
    } else if (key == "rope_theta") {
      out.rope_theta = sc.Real();
    } else if (key == "rope_parameters") {
      ParseRopeParams(sc, out);
    } else if (key == "hidden_act") {
      if (!sc.Peek('"')) throw std::runtime_error("hidden_act must be a string");
      out.hidden_act = sc.Str();
    } else if (key == "output_gate_type") {
      if (sc.Peek('"')) {
        out.output_gate_type = sc.Str();
        out.has_output_gate_type = true;
      } else {
        ConsumeNull(sc, "output_gate_type");
      }
    } else if (key == "layer_types") {
      ParseLayerTypes(sc, out);
    } else if (key == "num_experts") {
      if (sc.Peek('n')) sc.Skip();
      else {
        const int ne = ReadInt32(sc, "num_experts");
        if (ne != 0) out.cfg.num_experts = ne;  // sticky across outer and text_config
      }
    } else if (key == "ple_layer_ids") {
      if (sc.Peek('n')) {
        sc.Skip();
      } else if (sc.Peek('[')) {
        if (!sc.IntArray().empty()) out.cfg.has_ple = true;
      } else {
        throw std::runtime_error("ple_layer_ids must be an array or null");
      }
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
}

}  // namespace detail

inline Qwen4DenseConfig ParseQwen4DenseConfig(std::string_view json_text) {
  detail::RawDenseFields outer;
  std::optional<detail::RawDenseFields> text_sub;
  st::Scanner sc(json_text, "config.json", /*recover=*/true);
  detail::ParseDenseTextObject(sc, outer, &text_sub);
  sc.Finish();

  if (!outer.has_model_type) throw std::runtime_error("config.json is missing outer model_type for qwen4 dense");
  if (outer.model_type != kQwen4DenseArch && outer.model_type != kQwen4DenseTextArch) {
    throw std::runtime_error("unsupported outer model_type for qwen4 dense: " + outer.model_type);
  }
  if (text_sub && text_sub->has_model_type &&
      text_sub->model_type != kQwen4DenseTextArch && text_sub->model_type != kQwen4DenseArch) {
    throw std::runtime_error("unsupported text_config.model_type for qwen4 dense: " + text_sub->model_type);
  }
  detail::RawDenseFields& raw = text_sub ? *text_sub : outer;
  if (text_sub) {
    if (outer.cfg.num_experts != 0) raw.cfg.num_experts = outer.cfg.num_experts;
    if (outer.cfg.has_ple) raw.cfg.has_ple = true;
    if (!raw.has_eos && outer.has_eos) raw.cfg.eos_token_id = outer.cfg.eos_token_id;
  }
  raw.cfg.model_type = (text_sub && text_sub->has_model_type) ? text_sub->model_type : outer.model_type;

  const std::string effective_gate = raw.has_output_gate_type ? raw.output_gate_type : raw.hidden_act;
  if (effective_gate == "sigmoid") raw.cfg.output_gate = qwen4::OutputGateType::kSigmoid;
  else if (effective_gate == "silu") raw.cfg.output_gate = qwen4::OutputGateType::kSilu;
  else throw std::runtime_error("unsupported output_gate_type in qwen4 dense config: " + effective_gate);

  if (!std::isfinite(raw.rope_theta) || raw.rope_theta <= 0.0 ||
      raw.rope_theta > static_cast<double>(std::numeric_limits<float>::max())) {
    throw std::runtime_error("qwen4 dense requires finite rope_theta > 0");
  }
  raw.cfg.rope_theta = static_cast<float>(raw.rope_theta);

  if (raw.cfg.num_hidden_layers <= 0 || raw.cfg.num_hidden_layers > kMaxDenseLayers) {
    throw std::runtime_error("qwen4 dense num_hidden_layers must be in [1, 1024]");
  }
  if (!raw.has_layer_types) {
    if (raw.full_attention_interval <= 0) throw std::runtime_error("full_attention_interval must be positive");
    raw.cfg.layer_types.clear();
    raw.cfg.layer_types.reserve(static_cast<size_t>(raw.cfg.num_hidden_layers));
    for (int i = 0; i < raw.cfg.num_hidden_layers; ++i) {
      raw.cfg.layer_types.push_back((i + 1) % raw.full_attention_interval == 0 ? LayerKind::kQsa : LayerKind::kGdn);
    }
  }
  if (!std::isfinite(raw.partial_rotary_factor) || raw.partial_rotary_factor <= 0.0 ||
      raw.partial_rotary_factor > 1.0) {
    throw std::runtime_error("qwen4 dense requires partial_rotary_factor in (0, 1]");
  }
  raw.cfg.rotary_dim = static_cast<int>(std::floor(static_cast<double>(raw.cfg.head_dim) * raw.partial_rotary_factor));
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
  int front_split = 0;  // > 0 when FrontFitsShape succeeds for EXL3 decode split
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

// Decoupled per-tensor dense weight validator: resolves EXL3 (integer K2..K8, 128-aligned), BF16,
// or FP8 E4M3 128x128 block-scaled independently for each linear projection.
inline DenseLinearPlan ValidateDenseLinear(st::Checkpoint& ck, const std::string& prefix, int in_dim,
                                           int out_dim) {
  const bool has_trellis = ck.Has(prefix + ".trellis");
  const bool has_weight = ck.Has(prefix + ".weight");
  if (has_trellis && has_weight) {
    ck.Error(prefix, "ambiguous dense linear: both .trellis and .weight exist");
  }
  if (has_trellis) {
    if (in_dim % kExl3Align != 0 || out_dim % kExl3Align != 0) {
      ck.Error(prefix + ".trellis", "EXL3 dense linear dimensions must be multiples of 128");
    }
    for (const char* forbidden : {".mcg", ".out_scales", ".scale", ".bias", ".su", ".sv"}) {
      if (ck.Has(prefix + forbidden)) {
        const std::string msg = std::string(forbidden) == ".mcg"
                                    ? "only the mul1 codebook is supported"
                                    : std::string("unsupported EXL3 dense tensor suffix ") + forbidden;
        ck.Error(prefix + forbidden, msg);
      }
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
    uint32_t marker = 0;
    ck.ReadBytes(prefix + ".mul1", &marker, sizeof(marker));
    if (marker != 0x83DCD12Du) ck.Error(prefix + ".mul1", "unsupported mul1 codebook constant");
    return {DenseWeightKind::kExl3, k, in_dim, out_dim};
  }
  if (!has_weight) {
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
  st::NoMappedReads small_reads_only(ck);
  ck.Prefetch(ck.NamesEndingWith(".mul1"));
  const std::string P = ck.Has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

  // Fail closed if any PLE or MoE tensor (including EXL3 .mlp.gate.trellis) is present on a dense checkpoint.
  for (const auto& [name, _] : ck.IndexMap()) {
    if (name.find(".ple.") != std::string::npos || name.find("ngram_embedding") != std::string::npos) {
      ck.Error(name, "unexpected PLE tensor in qwen4 dense checkpoint");
    }
    if (name.find(".mlp.experts.") != std::string::npos || name.find(".mlp.shared_expert") != std::string::npos ||
        name.find(".mlp.gate.") != std::string::npos) {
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

inline constexpr int kQwen4DenseRawSlots = 16;

struct Qwen4DenseSlotBytes {
  uint64_t qsa = 0;
  uint64_t gdn = 0;
  uint64_t total = 0;
};

struct Qwen4DenseMemoryBudget {
  uint64_t weights_bytes = 0;
  uint64_t slot_qsa_bytes = 0;
  uint64_t slot_gdn_bytes = 0;
  uint64_t slot_total_bytes = 0;
  uint64_t activation_scratch_bytes = 0;
};

struct Qwen4DenseEngineDescriptor {
  std::string arch = kQwen4DenseArch;
  int vocab = kVocab;
  int eos = kEos;
  int layers = kQwen4DenseLayers;
  int hidden = kQwen4DenseHidden;
  int intermediate = kQwen4DenseIntermediate;
  int idx_heads = kQwen4DenseIdxHeads;
  int idx_dim = kQwen4DenseIdxDim;
  int max_position_embeddings = kQwen4DenseMaxCtx;
  qwen4::OutputGateType output_gate = qwen4::OutputGateType::kSilu;
  bool has_ple = false;
};

struct Qwen4DenseLoadPlan {
  std::string tensor_prefix;
  Qwen4DensePackPlan pack;
  int lm_head_front_split = 0;
  bool has_mtp = false;
  DenseLinearPlan mtp_fc_embedding;
  DenseLinearPlan mtp_fc_hidden;
  std::optional<Qwen4DenseLayerPlan> mtp_layer;
};

// Detect whether `dir/config.json` describes a Qwen4 dense checkpoint ("qwen4" / "qwen4_text").
// Returns std::nullopt for non-dense families (qwen4_moe, qwen4_exp, hy_v4_flash) and for a config.json that is missing,
// not a regular file or larger than kMaxDenseConfigBytes.
// Throws std::runtime_error if model_type is qwen4 / qwen4_text and validation fails.
inline std::optional<Qwen4DenseConfig> DetectQwen4DenseCheckpoint(const std::string& dir) {
  const std::optional<std::string> config =
      st::ReadRegularFileBounded((std::filesystem::path(dir) / "config.json").string(), kMaxDenseConfigBytes);
  if (!config) return std::nullopt;
  const std::string& text = *config;

  std::string outer_type;
  try {
    st::Scanner sc(text, "config.json", /*recover=*/true);
    if (!sc.Peek('{')) return std::nullopt;
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (key == "model_type" && sc.Peek('"')) {
        outer_type = sc.Str();  // last-key-wins to match ParseQwen4DenseConfig and Rust pyjson
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (...) {
    return std::nullopt;
  }
  if (outer_type != kQwen4DenseArch && outer_type != kQwen4DenseTextArch) return std::nullopt;
  return ParseQwen4DenseConfig(text);
}

inline uint64_t DenseSatAdd(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

inline uint64_t DenseSatMul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > std::numeric_limits<uint64_t>::max() / b ? std::numeric_limits<uint64_t>::max() : a * b;
}

inline uint64_t DenseQsaLayerSlotBytes(const Qwen4DenseConfig& cfg, int rows, bool qsa_pool_bf16, bool compact_raw) {
  const uint64_t r = static_cast<uint64_t>(rows);
  const uint64_t kv = DenseSatMul(DenseSatMul(2ull, r), DenseSatMul(static_cast<uint64_t>(cfg.QsaKvWidth()), 2ull));
  const uint64_t raw_rows = static_cast<uint64_t>(compact_raw ? kQwen4DenseRawSlots : rows);
  const uint64_t raw = DenseSatMul(DenseSatMul(raw_rows, static_cast<uint64_t>(cfg.indexer_head_dim)), sizeof(float));
  const uint64_t pool_grain = DenseSatMul(32ull, static_cast<uint64_t>(cfg.indexer_compress_ratio));
  const uint64_t pool_tiles = DenseSatAdd(r, pool_grain - 1ull) / pool_grain;
  const uint64_t pool = DenseSatMul(
      DenseSatMul(pool_tiles, DenseSatMul(32ull, static_cast<uint64_t>(cfg.indexer_head_dim))),
      qsa_pool_bf16 ? 2ull : 4ull);
  return DenseSatAdd(kv, DenseSatAdd(raw, pool));
}

// Per-slot KV, QSA indexer raw/pool (plus optional MTP QSA cache), and GDN state/ghist/gpend bytes.
// Defaults compact_raw=true to match engine default CRUCIBLE_COMPACT_STATE=1.
inline Qwen4DenseSlotBytes EstimateQwen4DenseSlotBytes(const Qwen4DenseConfig& cfg, int ctx,
                                                       bool qsa_pool_bf16 = false, bool compact_raw = true,
                                                       int mtp_rows = 0) {
  ValidateQwen4DenseConfig(cfg);
  if (ctx <= 0) throw std::runtime_error("qwen4 dense context length must be positive");
  if (mtp_rows < 0) throw std::runtime_error("qwen4 dense mtp_rows must be non-negative");
  uint64_t qsa_layers = 0, gdn_layers = 0;
  for (LayerKind kind : cfg.layer_types) {
    if (kind == LayerKind::kQsa) ++qsa_layers;
    else ++gdn_layers;
  }
  const uint64_t scale_floats = std::max<uint64_t>(kGdnScaleFloats, static_cast<uint64_t>(cfg.linear_num_value_heads));
  const uint64_t gdn_state_elems = DenseSatAdd(
      DenseSatMul(DenseSatMul(static_cast<uint64_t>(cfg.linear_num_value_heads),
                              static_cast<uint64_t>(cfg.linear_key_head_dim)),
                  static_cast<uint64_t>(cfg.linear_value_head_dim)),
      scale_floats);
  const uint64_t gdn_state = DenseSatMul(gdn_state_elems, sizeof(float));
  // Match fixed_state.h kGdnHistBytes (16 rows) and SequenceState::PendBytes (2*kMaxRows * (kdim+vdim+2)).
  const uint64_t gdn_hist = DenseSatMul(DenseSatMul(16ull, static_cast<uint64_t>(cfg.GdnQkvWidth())), sizeof(float));
  const uint64_t pend_cols = DenseSatAdd(
      DenseSatAdd(static_cast<uint64_t>(cfg.linear_key_head_dim), static_cast<uint64_t>(cfg.linear_value_head_dim)), 2ull);
  const uint64_t gdn_pend = DenseSatMul(
      DenseSatMul(static_cast<uint64_t>(cfg.linear_num_value_heads), static_cast<uint64_t>(2 * kMaxRows)),
      DenseSatMul(pend_cols, sizeof(float)));

  uint64_t qsa_total = DenseSatMul(qsa_layers, DenseQsaLayerSlotBytes(cfg, ctx, qsa_pool_bf16, compact_raw));
  if (mtp_rows > 0) {
    const int eff_mtp = std::min(ctx, mtp_rows);
    qsa_total = DenseSatAdd(qsa_total, DenseQsaLayerSlotBytes(cfg, eff_mtp, qsa_pool_bf16, compact_raw));
  }
  const uint64_t gdn_total = DenseSatMul(gdn_layers, DenseSatAdd(gdn_state, DenseSatAdd(gdn_hist, gdn_pend)));
  return {qsa_total, gdn_total, DenseSatAdd(qsa_total, gdn_total)};
}

inline uint64_t DenseLinearWeightBytes(const DenseLinearPlan& p) {
  if (p.in_dim <= 0 || p.out_dim <= 0 || p.exl3_k < 0) {
    throw std::runtime_error("qwen4 dense linear plan has non-positive dimensions or negative exl3_k");
  }
  const uint64_t in = static_cast<uint64_t>(p.in_dim), out = static_cast<uint64_t>(p.out_dim);
  switch (p.kind) {
    case DenseWeightKind::kExl3: {
      if (p.exl3_k <= 0 || p.in_dim % 16 != 0 || p.out_dim % 16 != 0) {
        throw std::runtime_error("qwen4 dense EXL3 linear requires positive exl3_k and 16-aligned dimensions");
      }
      const uint64_t tiles = DenseSatMul(DenseSatMul(in / 16ull, out / 16ull),
                                         DenseSatMul(static_cast<uint64_t>(p.exl3_k), 32ull));
      return DenseSatAdd(tiles, DenseSatMul(DenseSatAdd(in, out), 2ull));
    }
    case DenseWeightKind::kFp8Block128: {
      const uint64_t scales = DenseSatMul(
          DenseSatMul(static_cast<uint64_t>(qwen4::Fp8Grid(p.out_dim)), static_cast<uint64_t>(qwen4::Fp8Grid(p.in_dim))),
          sizeof(float));
      return DenseSatAdd(DenseSatMul(in, out), scales);
    }
    case DenseWeightKind::kBf16:
    default:
      return DenseSatMul(DenseSatMul(in, out), 2ull);
  }
}

inline uint64_t DenseHcWeightBytes(const Qwen4DenseConfig& cfg, bool inject) {
  const uint64_t wide = static_cast<uint64_t>(cfg.Wide()), rank = static_cast<uint64_t>(cfg.hc_lowrank);
  const uint64_t norm = DenseSatMul(wide, sizeof(float));
  const uint64_t down_up = DenseSatMul(4ull, DenseSatMul(wide, rank));
  const uint64_t inj = inject ? DenseSatMul(2ull, DenseSatMul(static_cast<uint64_t>(cfg.hc_count), wide)) : 0ull;
  return DenseSatAdd(norm, DenseSatAdd(down_up, inj));
}

inline uint64_t DenseLayerWeightBytes(const Qwen4DenseConfig& cfg, const Qwen4DenseLayerPlan& layer) {
  uint64_t w = DenseSatMul(2ull, DenseHcWeightBytes(cfg, true));
  if (layer.kind == LayerKind::kQsa) {
    for (const DenseLinearPlan* p : {&layer.qsa_q, &layer.qsa_k, &layer.qsa_v, &layer.qsa_idx, &layer.qsa_o})
      w = DenseSatAdd(w, DenseLinearWeightBytes(*p));
    const uint64_t norms = DenseSatMul(
        DenseSatAdd(DenseSatMul(2ull, static_cast<uint64_t>(cfg.head_dim)),
                    DenseSatMul(2ull, static_cast<uint64_t>(cfg.indexer_head_dim))),
        sizeof(float));
    w = DenseSatAdd(w, norms);
  } else {
    for (const DenseLinearPlan* p : {&layer.gdn_qkv, &layer.gdn_z, &layer.gdn_out})
      w = DenseSatAdd(w, DenseLinearWeightBytes(*p));
    w = DenseSatAdd(w, DenseSatMul(4ull, DenseSatMul(static_cast<uint64_t>(cfg.linear_num_value_heads),
                                                     static_cast<uint64_t>(cfg.hidden_size))));
    w = DenseSatAdd(w, DenseSatMul(DenseSatMul(static_cast<uint64_t>(cfg.GdnQkvWidth()),
                                               static_cast<uint64_t>(cfg.linear_conv_kernel_dim)),
                                   sizeof(float)));
    w = DenseSatAdd(w, DenseSatMul(DenseSatAdd(DenseSatMul(2ull, static_cast<uint64_t>(cfg.linear_num_value_heads)),
                                               static_cast<uint64_t>(cfg.linear_value_head_dim)),
                                   sizeof(float)));
  }
  for (const DenseLinearPlan* p : {&layer.mlp_gate, &layer.mlp_up, &layer.mlp_down})
    w = DenseSatAdd(w, DenseLinearWeightBytes(*p));
  return w;
}

inline Qwen4DenseMemoryBudget EstimateQwen4DenseMemory(const Qwen4DenseConfig& cfg, const Qwen4DensePackPlan& pack,
                                                       int ctx, bool qsa_pool_bf16 = false, bool compact_raw = true,
                                                       int mtp_rows = 0) {
  const Qwen4DenseSlotBytes slots = EstimateQwen4DenseSlotBytes(cfg, ctx, qsa_pool_bf16, compact_raw, mtp_rows);
  if (pack.layers.size() != static_cast<size_t>(cfg.num_hidden_layers)) {
    throw std::runtime_error("qwen4 dense pack.layers.size() does not match cfg.num_hidden_layers");
  }
  uint64_t weights = DenseSatMul(2ull, DenseSatMul(static_cast<uint64_t>(cfg.vocab_size),
                                                   static_cast<uint64_t>(cfg.hidden_size)));
  weights = DenseSatAdd(weights, DenseSatMul(static_cast<uint64_t>(cfg.hidden_size), sizeof(float)));
  weights = DenseSatAdd(weights, DenseHcWeightBytes(cfg, false));
  weights = DenseSatAdd(weights, DenseLinearWeightBytes(pack.lm_head));
  for (size_t i = 0; i < pack.layers.size(); ++i) {
    if (pack.layers[i].kind != cfg.layer_types[i]) {
      throw std::runtime_error("qwen4 dense pack layer kind mismatches cfg.layer_types");
    }
    weights = DenseSatAdd(weights, DenseLayerWeightBytes(cfg, pack.layers[i]));
  }
  const uint64_t scratch = DenseSatMul(
      static_cast<uint64_t>(kPackedRows),
      DenseSatMul(DenseSatAdd(static_cast<uint64_t>(cfg.Wide()),
                              DenseSatMul(2ull, static_cast<uint64_t>(cfg.intermediate_size))),
                  sizeof(float)));
  return {weights, slots.qsa, slots.gdn, slots.total, scratch};
}

inline Qwen4DenseMemoryBudget EstimateQwen4DenseMemory(const Qwen4DenseConfig& cfg, const Qwen4DenseLoadPlan& plan,
                                                       int ctx, bool qsa_pool_bf16 = false, bool compact_raw = true,
                                                       int mtp_rows = 0) {
  const int eff_mtp = plan.has_mtp ? (mtp_rows > 0 ? mtp_rows : ctx) : 0;
  Qwen4DenseMemoryBudget out = EstimateQwen4DenseMemory(cfg, plan.pack, ctx, qsa_pool_bf16, compact_raw, eff_mtp);
  if (plan.has_mtp && plan.mtp_layer) {
    out.weights_bytes = DenseSatAdd(out.weights_bytes,
                                    DenseSatMul(DenseSatAdd(static_cast<uint64_t>(cfg.hidden_size),
                                                            static_cast<uint64_t>(cfg.Wide())),
                                                sizeof(float)));
    out.weights_bytes = DenseSatAdd(out.weights_bytes, DenseLinearWeightBytes(plan.mtp_fc_embedding));
    out.weights_bytes = DenseSatAdd(out.weights_bytes, DenseLinearWeightBytes(plan.mtp_fc_hidden));
    out.weights_bytes = DenseSatAdd(out.weights_bytes, DenseHcWeightBytes(cfg, false));
    out.weights_bytes = DenseSatAdd(out.weights_bytes, DenseLayerWeightBytes(cfg, *plan.mtp_layer));
  }
  return out;
}

inline Qwen4DenseEngineDescriptor MakeQwen4DenseEngineDescriptor(const Qwen4DenseConfig& cfg) {
  ValidateQwen4DenseConfig(cfg);
  if (cfg.eos_token_id < 0 || cfg.eos_token_id >= cfg.vocab_size) {
    throw std::runtime_error("qwen4 dense eos_token_id must be in [0, vocab_size)");
  }
  Qwen4DenseEngineDescriptor desc;
  desc.arch = kQwen4DenseArch;
  desc.vocab = cfg.vocab_size;
  desc.eos = cfg.eos_token_id;
  desc.layers = cfg.num_hidden_layers;
  desc.hidden = cfg.hidden_size;
  desc.intermediate = cfg.intermediate_size;
  desc.idx_heads = cfg.indexer_n_heads;
  desc.idx_dim = cfg.indexer_head_dim;
  desc.max_position_embeddings = cfg.max_position_embeddings;
  desc.output_gate = cfg.output_gate;
  desc.has_ple = false;
  return desc;
}

inline std::string ReadyModelJson(const Qwen4DenseConfig& cfg) {
  const auto desc = MakeQwen4DenseEngineDescriptor(cfg);
  return std::string("\"model\":{\"arch\":\"") + desc.arch + "\",\"vocab\":" + std::to_string(desc.vocab) +
         ",\"eos\":" + std::to_string(desc.eos) + ",\"layers\":" + std::to_string(desc.layers) +
         ",\"hidden\":" + std::to_string(desc.hidden) + "}";
}

inline int CheckedDenseFrontSplit(const DenseLinearPlan& p) {
  if (p.kind != DenseWeightKind::kExl3) return 0;
  const int a = p.in_dim / 16, b = p.out_dim / 16;
  const auto splits = FrontSplitsFor({{a, b, p.exl3_k}});
  const int s = splits.empty() ? 0 : splits[0];
  return (s > 0 && FrontFitsShape(a, b, s)) ? s : 0;
}

inline void PopulateLayerFrontSplits(Qwen4DenseLayerPlan& layer) {
  if (layer.kind == LayerKind::kQsa) {
    for (DenseLinearPlan* p : {&layer.qsa_q, &layer.qsa_k, &layer.qsa_v, &layer.qsa_idx, &layer.qsa_o})
      p->front_split = CheckedDenseFrontSplit(*p);
  } else {
    for (DenseLinearPlan* p : {&layer.gdn_qkv, &layer.gdn_z, &layer.gdn_out})
      p->front_split = CheckedDenseFrontSplit(*p);
  }
  for (DenseLinearPlan* p : {&layer.mlp_gate, &layer.mlp_up, &layer.mlp_down})
    p->front_split = CheckedDenseFrontSplit(*p);
}

inline Qwen4DenseLoadPlan BuildQwen4DenseLoadPlan(st::Checkpoint& ck, const Qwen4DenseConfig& cfg) {
  st::NoMappedReads small_reads_only(ck);
  Qwen4DenseLoadPlan out;
  out.tensor_prefix = ck.Has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
  out.pack = ValidateQwen4DenseCheckpoint(ck, cfg);
  out.pack.lm_head.front_split = CheckedDenseFrontSplit(out.pack.lm_head);
  out.lm_head_front_split = out.pack.lm_head.front_split;
  for (auto& layer : out.pack.layers) PopulateLayerFrontSplits(layer);
  bool any_mtp = false;
  for (const auto& [name, _] : ck.IndexMap()) {
    if (name.starts_with("mtp.")) { any_mtp = true; break; }
  }
  if (any_mtp) {
    ck.Require("mtp.pre_fc_norm_embedding.weight", {"F16", "BF16"}, {cfg.hidden_size});
    ck.Require("mtp.pre_fc_norm_hidden.weight", {"F16", "BF16"}, {cfg.Wide()});
    out.mtp_fc_embedding = ValidateDenseLinear(ck, "mtp.fc_embedding", cfg.hidden_size, cfg.hidden_size);
    out.mtp_fc_hidden = ValidateDenseLinear(ck, "mtp.fc_hidden", cfg.hidden_size, cfg.hidden_size);
    out.mtp_fc_embedding.front_split = CheckedDenseFrontSplit(out.mtp_fc_embedding);
    out.mtp_fc_hidden.front_split = CheckedDenseFrontSplit(out.mtp_fc_hidden);
    ValidateDenseHc(ck, "mtp.hyper_connection_mixer.", cfg, false);
    out.mtp_layer = ValidateQwen4DenseLayer(ck, "mtp.layers.0.", cfg, LayerKind::kQsa);
    PopulateLayerFrontSplits(*out.mtp_layer);
    out.has_mtp = true;
  }
  return out;
}

}  // namespace crucible
