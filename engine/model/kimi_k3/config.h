// Reads a Kimi K3 or K3.1 config.json into a descriptor. Each field that selects arithmetic must be present and known.
#pragma once

#include "geometry.h"
#include "json_fields.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

enum class Variant { kK3, kK31 };

struct KimiK3Descriptor {
  Variant variant = Variant::kK3;
  KimiK3Geometry geometry;
  KimiK3Schedule schedule;
  bool has_vision = false;
  bool mxfp4_experts = false;  // the routed experts are packed MXFP4; no other expert format has an inventory
  // Text fields that the reader does not use. A release check must be empty or explain each name.
  std::vector<std::string> unrecognized_fields;
};

// What must agree in each descriptor, from a file or from a caller. The schedule builder alone also takes other layer
// orders, for tests of one part.
inline void RequireDescriptor(const KimiK3Descriptor& d) {
  RequireMatches(d.geometry, d.schedule);
  if (d.geometry.HasDsa() != (d.variant == Variant::kK31))
    throw std::invalid_argument("kimi_k3 descriptor: K3.1 needs a token index and K3 has none");
  if (d.schedule.attention.back() == AttentionKind::kKda)
    throw std::invalid_argument("kimi_k3 descriptor: the last layer must be global");
}

namespace detail {

inline Variant ReadVariant(JsonFields& top) {
  const JsonValue& type = top.Require({"model_type"});
  const bool pro = type.text == "kimi_k31";
  if (type.kind != JsonValue::Kind::kString || (!pro && type.text != "kimi_k3")) {
    top.Refuse("model_type", "must be kimi_k3 or kimi_k31");
  }
  const std::string want = pro ? "KimiK31ForConditionalGeneration" : "KimiK3ForConditionalGeneration";
  const JsonValue& names = top.Require({"architectures"});
  if (names.kind != JsonValue::Kind::kArray || names.items.size() != 1 || names.items[0].text != want) {
    top.Refuse("architectures", "must be [" + want + "]");
  }
  return pro ? Variant::kK31 : Variant::kK3;
}

inline void ReadTextDimensions(JsonFields& text, KimiK3Geometry& g) {
  g.hidden = text.Int({"hidden_size"});
  g.layers = text.Int({"num_hidden_layers"});
  g.vocab = text.Int({"vocab_size"});
  g.max_positions = text.Int({"max_position_embeddings"});
  g.rms_eps = text.Real({"rms_norm_eps"});
  g.dense_intermediate = text.Int({"intermediate_size"});
  g.first_k_dense = text.Int({"first_k_dense_replace"});
  g.moe_layer_freq = text.Int({"moe_layer_freq"});
  g.attn_res_block = text.Int({"attn_res_block_size"});
  g.mla_heads = text.Int({"num_attention_heads"});
  text.AllowOnlyInt("num_key_value_heads", g.mla_heads);
  g.q_rank = text.Int({"q_lora_rank"});
  g.kv_rank = text.Int({"kv_lora_rank"});
  g.qk_nope_dim = text.Int({"qk_nope_head_dim"});
  g.qk_extra_dim = text.Int({"qk_rope_head_dim"});  // K3 keeps the older name and applies no rotation
  g.v_dim = text.Int({"v_head_dim"});
  text.RequireTrue("mla_use_nope");
  text.RequireTrue("mla_use_output_gate");
  text.RequireText("hidden_act", "situ");
  g.situ_gate_cap = text.Real({"activation_situ_beta"});
  g.situ_up_cap = text.Real({"activation_situ_linear_beta"});
  text.AllowOnlyInt("num_nextn_predict_layers", 0);
  if (text.Find({"tie_word_embeddings"}) && text.Bool({"tie_word_embeddings"}))
    text.Refuse("tie_word_embeddings", "must be false");
}

inline void ReadMoe(JsonFields& text, KimiK3Geometry& g) {
  g.experts = text.Int({"num_experts", "n_routed_experts"});
  g.experts_per_token = text.Int({"num_experts_per_token", "num_experts_per_tok"});
  g.shared_experts = text.Int({"num_shared_experts", "n_shared_experts"});
  g.latent_dim = text.Int({"routed_expert_hidden_size"});
  g.moe_intermediate = text.Int({"moe_intermediate_size"});
  g.renormalize_routes = text.Bool({"moe_renormalize"});
  g.route_scale = text.Real({"routed_scaling_factor"});
  text.RequireText("moe_router_activation_func", "sigmoid");
  text.RequireTrue("latent_moe_use_norm");
  text.AllowOnlyInt("num_expert_group", 1);
  text.AllowOnlyInt("topk_group", 1);
  text.Ignore({"use_grouped_topk"});  // one group of all experts is the plain top-k
  if (text.Find({"topk_method"})) text.RequireText("topk_method", "noaux_tc");
}

// Some loaders keep copies of the index fields beside dsa_config or at the top level. A copy must agree.
inline void RequireEqualCopies(JsonFields& fields, const KimiK3Geometry& g) {
  fields.AllowOnlyInt("index_num_heads", g.index_heads);
  fields.AllowOnlyInt("index_n_heads", g.index_heads);
  fields.AllowOnlyInt("index_head_dim", g.index_head_dim);
  fields.AllowOnlyInt("index_topk", g.index_topk);
  fields.AllowOnlyInt("index_topk_freq", 1);
  fields.AllowOnlyInt("index_rope_dim", 0);
  if (fields.Find({"index_k_norm_type"})) fields.RequireText("index_k_norm_type", "layernorm");
}

inline std::vector<int> ReadIndexer(JsonFields& top, JsonFields& text, KimiK3Geometry& g) {
  JsonFields dsa(text.Require({"dsa_config"}), "text_config.dsa_config");
  g.index_heads = dsa.Int({"index_num_heads", "index_n_heads"});
  g.index_head_dim = dsa.Int({"index_head_dim"});
  g.index_topk = dsa.Int({"index_topk"});
  // Zero means "no index" in the geometry, and a K3.1 pack without an index would run as dense attention.
  if (g.index_heads < 1) dsa.Refuse("index_num_heads", "must be positive");
  if (g.index_head_dim < 1) dsa.Refuse("index_head_dim", "must be positive");
  if (g.index_topk < 1) dsa.Refuse("index_topk", "must be positive");
  dsa.Require({"index_topk_freq"});
  dsa.AllowOnlyInt("index_topk_freq", 1);
  dsa.Require({"index_rope_dim"});
  dsa.AllowOnlyInt("index_rope_dim", 0);
  dsa.RequireText("index_k_norm_type", "layernorm");
  // A storage hint, and an offset that has no effect at the frequency 1.
  dsa.Ignore({"indexer_use_fp8", "index_skip_topk_offset"});
  const std::vector<int> layers = dsa.Ints({"dsa_layers", "layers"});
  dsa.RefuseUnread();
  RequireEqualCopies(top, g);
  RequireEqualCopies(text, g);
  return layers;
}

inline bool ReadQuantization(JsonFields& top, JsonFields& text) {
  const JsonValue* outer = top.Find({"quantization_config"});
  const JsonValue* inner = text.Find({"quantization_config"});
  if (!outer && !inner) return false;
  if (outer && inner && !(*outer == *inner)) text.Refuse("quantization_config", "is not equal to the top-level field");
  JsonFields quant(outer ? *outer : *inner, "quantization_config");
  quant.RequireText("quant_method", "compressed-tensors");
  quant.RequireText("format", "mxfp4-pack-quantized");
  return true;
}

}  // namespace detail

inline KimiK3Descriptor ParseKimiK3Config(std::string_view json) {
  const JsonValue root = ParseJson(json);
  JsonFields top(root, "");
  KimiK3Descriptor d;
  d.variant = detail::ReadVariant(top);
  d.has_vision = top.Find({"vision_config"}) != nullptr;
  JsonFields text(top.Require({"text_config"}), "text_config");
  KimiK3Geometry& g = d.geometry;
  detail::ReadTextDimensions(text, g);
  detail::ReadMoe(text, g);

  JsonFields linear(text.Require({"linear_attn_config"}), "text_config.linear_attn_config");
  const std::vector<int> kda_layers = linear.Ints({"kda_layers"}), global_layers = linear.Ints({"full_attn_layers"});
  g.kda_heads = linear.Int({"num_heads"});
  g.kda_head_dim = linear.Int({"head_dim"});
  g.kda_conv_taps = linear.Int({"short_conv_kernel_size"});
  g.kda_gate_lower_bound = linear.Real({"gate_lower_bound"});
  linear.RequireTrue("use_full_rank_gate");
  linear.RefuseUnread();

  std::vector<int> dsa_layers;
  if (d.variant == Variant::kK31) {
    dsa_layers = detail::ReadIndexer(top, text, g);
  } else if (text.Find({"dsa_config"})) {
    text.Refuse("dsa_config", "is not a field of kimi_k3");
  }
  d.mxfp4_experts = detail::ReadQuantization(top, text);
  d.schedule = BuildKimiK3Schedule(g, kda_layers, global_layers, dsa_layers);
  RequireDescriptor(d);
  d.unrecognized_fields = text.UnreadNames();
  return d;
}

}  // namespace crucible::kimi_k3
