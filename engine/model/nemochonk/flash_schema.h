#pragma once

#include "loader.h"
#include <array>
#include <filesystem>
#include <map>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace crucible::nemochonk::flash {
#ifdef __HIPCC__
inline constexpr hipStream_t g_flash_stream = nullptr;
#endif
inline constexpr std::string_view kLayers =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
inline constexpr int kDim = 5632, kDense = 22528, kExpert = 7168, kRank = 1536;
inline constexpr int kGdpHeads = 40, kQueryHeads = 32, kIndexHeads = 8;
inline constexpr int kQWidth = kGdpHeads * 128, kKWidth = kQWidth * 3;
inline constexpr int kGateWidth = kGdpHeads * 64, kVWidth = kGateWidth * 3;
inline constexpr int kConvChannels = kQWidth + kKWidth + kVWidth;
inline constexpr int Count(char kind) { return std::count(kLayers.begin(), kLayers.end(), kind); }
static_assert(Count('M') == 40 && Count('*') == 12 && Count('E') == 36 && kLayers.size() == 92);

// Both the flat and HF files describe the same graph. Count mixers, not sublayers,
// for HF layer numbers. A dense FFN has its own number only in Megatron.
struct Layer {
  int index;
  int mixer;
  char kind;
  std::string Prefix(bool hf) const {
    int id = hf ? mixer : index - (kind == 'E');
    return std::string(hf ? "model.language_model.layers." : "layers.") + std::to_string(id) + ".";
  }
};
inline constexpr auto Layers() {
  std::array<Layer, kLayers.size()> layers{};
  int mixer = -1;
  for (int i = 0; i < int(kLayers.size()); ++i) {
    const auto kind = kLayers[i];
    if (kind == 'M' || kind == '*') ++mixer;
    layers[i] = {i, mixer, kind};
  }
  return layers;
}

inline int ExpertWidth(int64_t in, int64_t mid, int64_t back, int64_t out, bool compact) {
  Require(in == kRank/16 && out == in && mid == back && mid >= 8 && mid <= kExpert/16 &&
          mid % 8 == 0 && (compact || mid == kExpert/16), "incompatible Flash expert pair");
  return int(mid) * 16;
}

// Keep views only while the bounded config string is live. Reject duplicate fields
// even when a later value would otherwise satisfy the geometry checks.
class Config {
 public:
  explicit Config(std::string_view text) {
    st::Scanner s(text, "config", true);
    Object(s, [&](const std::string& key) {
      s.Ws();
      const size_t start = s.pos();
      s.Skip();
      values_.emplace(key, text.substr(start, s.pos() - start));
    });
    s.Finish();
  }
  std::string_view Get(const std::string& key) const {
    if (auto it = values_.find(key); it != values_.end()) return it->second;
    throw std::runtime_error("Flash: missing config field " + key);
  }
  void Check(const std::string& key, std::string_view value) const {
    if (Get(key) != value) throw std::runtime_error("Flash: incompatible " + key);
  }
  void Number(const std::string& key, double value) const {
    st::Scanner s(Get(key), "config", true);
    if (s.Real() != value) throw std::runtime_error("Flash: incompatible " + key);
    s.Finish();
  }
  bool Has(const std::string& key) const { return values_.contains(key); }
 private:
  std::map<std::string, std::string_view> values_;
};

inline void CheckMixerConfig(const Config& c, bool hf) {
  c.Number(hf ? "gdp_n_qk_heads" : "linear_num_key_heads", kGdpHeads);
  c.Number(hf ? "gdp_n_v_heads" : "linear_num_value_heads", kGdpHeads);
  c.Number(hf ? "gdp_qk_head_dim" : "linear_key_head_dim", 128);
  c.Number(hf ? "gdp_v_head_dim" : "linear_value_head_dim", 64);
  c.Number(hf ? "gdp_conv_kernel_size" : "linear_conv_kernel_dim", 4);
  c.Number(hf ? "gdp_num_householder" : "linear_num_householder", 3);
  c.Number(hf ? "gdp_decay_lower_bound" : "linear_decay_lower_bound", -20);
  c.Number(hf ? "moe_num_experts" : "n_routed_experts", kExperts);
  c.Number(hf ? "moe_num_experts_per_tok" : "num_experts_per_tok", kTop);
  c.Number(hf ? "moe_num_shared_experts" : "n_shared_experts", 1);
  c.Number(hf ? "moe_expert_latent_dim" : "moe_latent_size", kRank);
  c.Number(hf ? "moe_expert_hidden_dim" : "moe_intermediate_size", kExpert);
  c.Number(hf ? "moe_routed_scale" : "routed_scaling_factor", 3.16);
  c.Check(hf ? "moe_router_bias_space" : "router_bias_space", R"("logit")");
  c.Check(hf ? "moe_shortcut_pos1" : "shortcut_moe_pos1", "true");
  c.Number(hf ? "wide_residual_num_streams" : "num_residual_streams", 3);
  c.Number("wide_residual_max_forget", 0.1);
  c.Number(hf ? "squared_relu_tanh_clamp_scale" : "activation_tanh_clamp_scale", 16);
}

inline bool ParseConfig(std::string_view text) {
  Config root(text);
  const bool hf = root.Get("model_type") == R"("nemochonk")";
  if (!hf) root.Check("model_type", R"("mistral_large5")");
  const Config c(hf ? root.Get("text_config") : text);
  if (hf) {
    c.Check("model_type", R"("nemochonk_text")");
    c.Number("num_hidden_layers", 52);
    c.Check("ffn_type", R"("squared_relu")");
    c.Check("moe_expert_latent_rms_norm", "true");
  }
  c.Number("hidden_size", kDim);
  c.Number("vocab_size", kVocab);
  c.Number("max_position_embeddings", kNemoContext);
  c.Number("rms_norm_eps", 1e-5);
  c.Number("eos_token_id", 2);
  c.Number("bos_token_id", 1);
  c.Check("tie_word_embeddings", "false");
  c.Check("hybrid_layer_pattern", "\"" + std::string(kLayers) + "\"");
  c.Number("intermediate_size", kDense);
  c.Number("num_attention_heads", kQueryHeads);
  c.Number("num_key_value_heads", 1);
  c.Number("head_dim", 256);
  c.Number(hf ? "dsa_n_heads" : "index_n_heads", kIndexHeads);
  c.Number(hf ? "dsa_head_dim" : "index_head_dim", 128);
  c.Number(hf ? "dsa_topk" : "index_topk", 2048);
  c.Number(hf ? "dsa_norm_eps" : "indexer_norm_eps", 1e-6);
  CheckMixerConfig(c, hf);
  const Config q(root.Get("quantization_config"));
  q.Check("quant_method", R"("exl3")");
  q.Check("codebook", R"("mul1")");
  q.Check("out_scales", R"("auto")");
  q.Number("head_bits", 6);
  if (hf) q.Check("per_expert_hidden_dim", "true");
  else {
    c.Check("dsa_fp8_indexer", "true");
    c.Check("dsa_fp8_kv_cache", "true");
    const Config draft(c.Get("mtp"));
    draft.Number("depth", 3);
    draft.Number("n_layers", 1);
    draft.Check("is_moe", "true");
    draft.Check("norm_strategy", R"("megatron")");
    if (draft.Has("shortcut_moe")) draft.Check("shortcut_moe", "false");
  }
  return hf;
}
}  // namespace crucible::nemochonk::flash
