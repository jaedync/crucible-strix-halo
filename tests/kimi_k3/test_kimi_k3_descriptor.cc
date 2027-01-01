// Kimi K3 descriptor: layer schedules, the config reader and the tensor inventory. All inputs are synthetic.
#include "../../engine/model/kimi_k3/config.h"
#include "../../engine/model/kimi_k3/inventory.h"
#include "fixture.h"

#include <limits>
#include <map>
#include <numeric>

using namespace kimi_k3_test;
using k3::AttentionKind;
using k3::MlpKind;

namespace {

void TestSchedule() {
  const auto dense = TinySchedule(TinyGeometry(false));
  const auto sparse = TinySchedule(TinyGeometry(true));
  CHECK(dense.attention.size() == 9 && dense.mlp.size() == 9);
  for (int l = 0; l < 9; ++l) {
    const bool global = l == 3 || l == 7 || l == 8;
    CHECK(dense.attention[size_t(l)] == (global ? AttentionKind::kGatedMla : AttentionKind::kKda));
    CHECK(sparse.attention[size_t(l)] == (global ? AttentionKind::kGatedDsa : AttentionKind::kKda));
    CHECK(dense.mlp[size_t(l)] == (l == 0 ? MlpKind::kDense : MlpKind::kLatentMoe));
  }
  CHECK(dense.kda_layers == 6 && dense.global_layers == 3 && dense.moe_layers == 8);

  // The published count: 23 groups of three KDA and one global layer, then one more global layer.
  const auto published = PublishedSchedule(PublishedGeometry(true));
  CHECK(published.kda_layers == 69 && published.global_layers == 24 && published.moe_layers == 92);
  CHECK(published.attention[91] == AttentionKind::kGatedDsa && published.attention[92] == AttentionKind::kGatedDsa);

  const auto g = TinyGeometry(false), d = TinyGeometry(true);
  using List = std::vector<int>;
  const auto build = [](const k3::KimiK3Geometry& geom, List kda, List global, List dsa = {}) {
    return k3::BuildKimiK3Schedule(geom, kda, global, dsa);
  };
  CHECK_REFUSES(build(g, kTinyKda, {4, 8}), "layer 9 has no attention kind");  // a stride of four misses the last layer
  CHECK_REFUSES(build(g, {1, 2, 3, 5, 6}, kTinyGlobal), "layer 7 has no attention kind");
  CHECK_REFUSES(build(g, {1, 2, 3, 5, 6, 7, 7}, kTinyGlobal), "layer 7 is listed twice");
  CHECK_REFUSES(build(g, {1, 2, 3, 4, 5, 6, 7}, kTinyGlobal), "layer 4 is listed twice");
  CHECK_REFUSES(build(g, {0, 1, 2, 4, 5, 6}, {3, 7, 8}), "layer 0 is not in 1..9");  // zero-based lists
  CHECK_REFUSES(build(g, kTinyKda, {4, 8, 9, 10}), "layer 10 is not in 1..9");
  CHECK_REFUSES(build(g, kTinyKda, {4, 8, -9}), "layer -9 is not in 1..9");
  CHECK_REFUSES(build(d, kTinyKda, kTinyGlobal), "DSA layers must equal the global layers");
  CHECK_REFUSES(build(d, kTinyKda, kTinyGlobal, {4, 8}), "DSA layers must equal the global layers");
  CHECK_REFUSES(build(d, kTinyKda, kTinyGlobal, {4, 8, 8}), "DSA layers must equal the global layers");
  CHECK_REFUSES(build(g, kTinyKda, kTinyGlobal, kTinyGlobal), "DSA layers without an index geometry");
  CHECK(build(d, {7, 6, 5, 3, 2, 1}, {9, 4, 8}, {8, 9, 4}).attention == sparse.attention);  // the order has no meaning

  // The MLP kind does not follow the attention kind.
  auto sparse_moe = g;
  sparse_moe.first_k_dense = 3;
  sparse_moe.moe_layer_freq = 2;
  const auto mixed = TinySchedule(sparse_moe);
  for (int l = 0; l < 9; ++l) CHECK((mixed.mlp[size_t(l)] == MlpKind::kLatentMoe) == (l >= 3 && l % 2 == 0));
}

void TestGeometryBounds() {
  const auto broken = [](auto edit) {
    auto g = TinyGeometry(true);
    edit(g);
    return [g] { k3::RequireValid(g); };
  };
  k3::RequireValid(TinyGeometry(false));
  k3::RequireValid(TinyGeometry(true));
  k3::RequireValid(PublishedGeometry(true));
  CHECK_REFUSES(broken([](auto& g) { g.hidden = 0; })(), "hidden");
  CHECK_REFUSES(broken([](auto& g) { g.layers = 5000; })(), "layers");
  CHECK_REFUSES(broken([](auto& g) {
                  g.kda_heads = 1 << 20;
                  g.kda_head_dim = 1 << 20;
                })(),
                "kda_heads x kda_head_dim");
  CHECK_REFUSES(broken([](auto& g) {
                  g.mla_heads = 1 << 20;
                  g.v_dim = 1 << 20;
                })(),
                "mla_heads x v_dim");
  CHECK_REFUSES(broken([](auto& g) {
                  g.index_heads = 1 << 20;
                  g.index_head_dim = 1 << 20;
                })(),
                "index_heads x index_head_dim");
  CHECK_REFUSES(broken([](auto& g) { g.index_heads = 0; })(), "index");  // half an index geometry
  CHECK_REFUSES(broken([](auto& g) { g.index_topk = 0; })(), "index");
  CHECK_REFUSES(broken([](auto& g) { g.qk_extra_dim = 0; })(), "qk_extra_dim");
  CHECK_REFUSES(broken([](auto& g) { g.experts_per_token = 13; })(), "experts_per_token");
  CHECK_REFUSES(broken([](auto& g) { g.kda_gate_lower_bound = 0.0f; })(), "kda_gate_lower_bound");
  CHECK_REFUSES(broken([](auto& g) { g.kda_gate_lower_bound = -INFINITY; })(), "kda_gate_lower_bound");
  CHECK_REFUSES(broken([](auto& g) { g.situ_gate_cap = NAN; })(), "situ_gate_cap");
  CHECK_REFUSES(broken([](auto& g) { g.situ_up_cap = 0.0f; })(), "situ_up_cap");
  CHECK_REFUSES(broken([](auto& g) { g.route_scale = -1.0f; })(), "route_scale");
  CHECK_REFUSES(broken([](auto& g) { g.rms_eps = NAN; })(), "rms_eps");
  CHECK_REFUSES(broken([](auto& g) { g.attn_res_block = 0; })(), "attn_res_block");
}

using Fields = std::map<std::string, std::string>;

std::string Object(const Fields& fields) {
  std::string out = "{";
  for (const auto& [key, value] : fields) out += (out.size() > 1 ? ",\"" : "\"") + key + "\":" + value;
  return out + "}";
}

struct ConfigText {
  Fields top, text, linear, dsa;
  std::string Json() const {
    Fields t = text, all = top;
    t["linear_attn_config"] = Object(linear);
    if (!dsa.empty()) t["dsa_config"] = Object(dsa);
    all["text_config"] = Object(t);
    return Object(all);
  }
};

ConfigText TinyConfig(bool pro) {
  ConfigText c;
  c.top = {{"model_type", pro ? "\"kimi_k31\"" : "\"kimi_k3\""},
           {"architectures", pro ? "[\"KimiK31ForConditionalGeneration\"]" : "[\"KimiK3ForConditionalGeneration\"]"},
           {"quantization_config", "{\"quant_method\":\"compressed-tensors\",\"format\":\"mxfp4-pack-quantized\"}"}};
  c.text = {{"hidden_size", "16"},
            {"num_hidden_layers", "9"},
            {"vocab_size", "11"},
            {"max_position_embeddings", "4096"},
            {"rms_norm_eps", "1e-03"},
            {"intermediate_size", "10"},
            {"first_k_dense_replace", "1"},
            {"moe_layer_freq", "1"},
            {"attn_res_block_size", "4"},
            {"num_attention_heads", "2"},
            {"q_lora_rank", "6"},
            {"kv_lora_rank", "5"},
            {"qk_nope_head_dim", "4"},
            {"qk_rope_head_dim", "3"},
            {"v_head_dim", "5"},
            {"mla_use_nope", "true"},
            {"mla_use_output_gate", "true"},
            {"num_experts", "12"},
            {"num_experts_per_token", "3"},
            {"num_shared_experts", "2"},
            {"routed_expert_hidden_size", "8"},
            {"moe_intermediate_size", "6"},
            {"moe_renormalize", "true"},
            {"moe_router_activation_func", "\"sigmoid\""},
            {"routed_scaling_factor", "1.5"},
            {"latent_moe_use_norm", "true"},
            {"hidden_act", "\"situ\""},
            {"activation_situ_beta", "4"},
            {"activation_situ_linear_beta", "25.0"}};
  c.linear = {{"kda_layers", "[1,2,3,5,6,7]"},
              {"full_attn_layers", "[4,8,9]"},
              {"num_heads", "3"},
              {"head_dim", "4"},
              {"short_conv_kernel_size", "4"},
              {"gate_lower_bound", "-5.0"},
              {"use_full_rank_gate", "true"}};
  if (pro) {
    c.dsa = {{"dsa_layers", "[4,8,9]"},
             {"index_topk", "5"},
             {"index_num_heads", "2"},
             {"index_head_dim", "4"},
             {"index_topk_freq", "1"},
             {"index_rope_dim", "0"},
             {"index_k_norm_type", "\"layernorm\""}};
  }
  return c;
}

void TestConfig() {
  for (const bool pro : {false, true}) {
    const auto d = k3::ParseKimiK3Config(TinyConfig(pro).Json());
    CHECK(d.geometry == TinyGeometry(pro));
    CHECK(d.schedule.attention == TinySchedule(TinyGeometry(pro)).attention);
    CHECK(d.schedule.mlp == TinySchedule(TinyGeometry(pro)).mlp);
    CHECK(d.variant == (pro ? k3::Variant::kK31 : k3::Variant::kK3));
    CHECK(d.mxfp4_experts && !d.has_vision && d.unrecognized_fields.empty());
  }
  const auto edited = [](bool pro, auto edit) {
    ConfigText c = TinyConfig(pro);
    edit(c);
    return [text = c.Json()] { return k3::ParseKimiK3Config(text); };
  };
  // Each required field must be present: a constructor default of another runtime is not an observation.
  for (const bool pro : {false, true}) {
    const ConfigText whole = TinyConfig(pro);
    for (const auto& [key, value] : whole.text) CHECK_REFUSES(edited(pro, [&](auto& c) { c.text.erase(key); })(), key);
    for (const auto& [key, value] : whole.linear)
      CHECK_REFUSES(edited(pro, [&](auto& c) { c.linear.erase(key); })(), key);
    for (const auto& [key, value] : whole.dsa) CHECK_REFUSES(edited(pro, [&](auto& c) { c.dsa.erase(key); })(), key);
  }
  // Unknown tags.
  CHECK_REFUSES(edited(false, [](auto& c) { c.top["model_type"] = "\"kimi_k32\""; })(), "model_type");
  CHECK_REFUSES(edited(false, [](auto& c) { c.top["architectures"] = "[\"KimiK31ForConditionalGeneration\"]"; })(),
                "architectures");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["hidden_act"] = "\"silu\""; })(), "hidden_act");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["moe_router_activation_func"] = "\"softmax\""; })(),
                "moe_router_activation_func");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["topk_method"] = "\"greedy\""; })(), "topk_method");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["index_k_norm_type"] = "\"rmsnorm\""; })(), "index_k_norm_type");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["index_topk_freq"] = "2"; })(), "index_topk_freq");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["index_rope_dim"] = "4"; })(), "index_rope_dim");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["index_window"] = "4"; })(), "index_window");
  CHECK_REFUSES(edited(false, [](auto& c) { c.linear["gate_rank"] = "4"; })(), "gate_rank");
  CHECK_REFUSES(edited(false, [](auto& c) { c.linear["use_full_rank_gate"] = "false"; })(), "use_full_rank_gate");
  CHECK_REFUSES(edited(false,
                       [](auto& c) {
                         c.top["quantization_config"] =
                             "{\"quant_method\":\"compressed-tensors\",\"format\":\"nvfp4\"}";
                       })(),
                "format");
  // Unsupported shapes and modes.
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["mla_use_output_gate"] = "false"; })(), "mla_use_output_gate");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["mla_use_nope"] = "false"; })(), "mla_use_nope");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["latent_moe_use_norm"] = "false"; })(), "latent_moe_use_norm");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["num_expert_group"] = "4"; })(), "num_expert_group");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["num_key_value_heads"] = "1"; })(), "num_key_value_heads");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["num_nextn_predict_layers"] = "1"; })(), "num_nextn_predict_layers");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["tie_word_embeddings"] = "true"; })(), "tie_word_embeddings");
  // K3 has no indexer and K3.1 must have one.
  CHECK_REFUSES(edited(false, [](auto& c) { c.dsa = TinyConfig(true).dsa; })(), "dsa_config");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa.clear(); })(), "dsa_config");
  // K3.1 without an index would run as dense attention.
  CHECK_REFUSES(edited(true,
                       [](auto& c) {
                         c.dsa["index_num_heads"] = c.dsa["index_head_dim"] = c.dsa["index_topk"] = "0";
                         c.dsa["dsa_layers"] = "[]";
                       })(),
                "index_num_heads");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["dsa_layers"] = "[]"; })(), "DSA layers must equal the global layers");
  // Aliases: equal values pass, other values stop. One loader writes the index fields beside dsa_config.
  CHECK(edited(true,
               [](auto& c) {
                 c.text["index_n_heads"] = "2";
                 c.text["index_topk"] = "5";
               })()
            .unrecognized_fields.empty());
  CHECK_REFUSES(edited(true, [](auto& c) { c.text["index_n_heads"] = "123"; })(), "index_n_heads");
  CHECK_REFUSES(edited(true, [](auto& c) { c.text["index_topk"] = "6"; })(), "index_topk");
  CHECK_REFUSES(edited(true, [](auto& c) { c.top["index_topk"] = "7"; })(), "index_topk");
  CHECK_REFUSES(edited(true, [](auto& c) { c.text["index_k_norm_type"] = "\"rmsnorm\""; })(), "index_k_norm_type");
  CHECK_REFUSES(edited(true, [](auto& c) { c.top["index_k_norm_type"] = "\"rmsnorm\""; })(), "index_k_norm_type");
  CHECK(edited(true, [](auto& c) { c.dsa["index_n_heads"] = "2"; })().geometry.index_heads == 2);
  CHECK(edited(true,
               [](auto& c) {
                 c.dsa["index_n_heads"] = "2";
                 c.dsa.erase("index_num_heads");
               })()
            .geometry.index_heads == 2);
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["index_n_heads"] = "4"; })(), "index_n_heads");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["num_experts_per_tok"] = "4"; })(), "num_experts_per_tok");
  CHECK_REFUSES(edited(true, [](auto& c) { c.dsa["layers"] = "[4,8]"; })(), "layers");
  // Numbers and types.
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["hidden_size"] = "4294967312"; })(), "hidden_size");  // 2^32 + 16
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["hidden_size"] = "99999999999999999999"; })(), "hidden_size");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["hidden_size"] = "16.5"; })(), "hidden_size");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["hidden_size"] = "\"16\""; })(), "hidden_size");
  CHECK_REFUSES(edited(false, [](auto& c) { c.text["rms_norm_eps"] = "1e300"; })(), "rms_norm_eps");
  CHECK_REFUSES(edited(false, [](auto& c) { c.linear["kda_layers"] = "[1,2,3,5,6,\"7\"]"; })(), "kda_layers");
  CHECK_REFUSES(edited(false, [](auto& c) { c.linear["full_attn_layers"] = "[4,8]"; })(),
                "layer 9 has no attention kind");
  // A field that the reader does not know is reported for the release check, not hidden.
  const auto extra = edited(false, [](auto& c) {
    c.text["new_gate"] = "{\"a\":[1,{\"b\":null}]}";
    c.top["vision_config"] = "{}";
  })();
  CHECK(extra.unrecognized_fields == std::vector<std::string>{"text_config.new_gate"} && extra.has_vision);
  // The last layer is global in both models. Without it, a K3.1 file could list no indexed layer at all.
  for (const bool pro : {false, true}) {
    const auto schedule = [&](const char* kda, const char* global) {
      return edited(pro, [&](auto& c) {
        c.linear["kda_layers"] = kda;
        c.linear["full_attn_layers"] = global;
        if (pro) c.dsa["dsa_layers"] = global;
      });
    };
    CHECK_REFUSES(schedule("[1,2,3,4,5,6,7,8,9]", "[]")(), "the last layer must be global");
    CHECK_REFUSES(schedule("[1,2,3,5,6,7,9]", "[4,8]")(), "the last layer must be global");
    CHECK(schedule("[1,2,3,4,5,6,7,8]", "[9]")().schedule.global_layers == 1);
  }
  // The two copies of the quantization fields are equal when their keys are in another order. An array has an order.
  const auto copies = [&](const char* outer, const char* inner) {
    return edited(false, [&](auto& c) {
      const std::string common = "\"quant_method\":\"compressed-tensors\",\"format\":\"mxfp4-pack-quantized\"";
      c.top["quantization_config"] = "{" + common + ",\"groups\":" + outer + "}";
      c.text["quantization_config"] = std::string("{\"groups\":") + inner + "," + common + "}";
    });
  };
  CHECK(copies("{\"a\":1,\"b\":[2,{\"c\":3,\"d\":4}]}", "{\"b\":[2,{\"d\":4,\"c\":3}],\"a\":1}")().mxfp4_experts);
  CHECK_REFUSES(copies("[1,2]", "[2,1]")(), "quantization_config");
  CHECK_REFUSES(copies("{\"a\":1,\"b\":2}", "{\"a\":2,\"b\":1}")(), "quantization_config");
  CHECK_REFUSES(copies("{\"a\":1}", "{\"b\":1}")(), "quantization_config");
  CHECK_REFUSES(copies("{\"a\":1,\"b\":2}", "{\"a\":1}")(), "quantization_config");
  CHECK_REFUSES(copies("{\"a\":1}", "{\"a\":1,\"b\":2}")(), "quantization_config");
  CHECK_REFUSES(copies("\"1\"", "1")(), "quantization_config");
  // Damaged text.
  const std::string good = TinyConfig(false).Json();
  CHECK_REFUSES(k3::ParseKimiK3Config(good + "x"), "trailing");
  CHECK_REFUSES(k3::ParseKimiK3Config("{\"model_type\":\"kimi_k3\",\"model_type\":\"kimi_k31\"}"), "model_type");
  CHECK_REFUSES(k3::ParseKimiK3Config(std::string(200, '[')), "nesting");
  for (size_t cut = 0; cut < good.size(); cut += 7) CHECK_REFUSES(k3::ParseKimiK3Config(good.substr(0, cut)), "");
}

k3::KimiK3Descriptor PackDescriptor(bool dsa) {
  k3::KimiK3Descriptor d;
  d.variant = dsa ? k3::Variant::kK31 : k3::Variant::kK3;
  d.geometry = TinyGeometry(dsa);
  d.geometry.latent_dim = 64;  // MXFP4 groups 32 input values
  d.geometry.moe_intermediate = 32;
  d.schedule = TinySchedule(d.geometry);
  d.mxfp4_experts = true;
  return d;
}

// Headers that match the descriptor, packed back to back in shards of 100 tensors.
std::vector<k3::TensorHeader> Headers(const k3::KimiK3Descriptor& d) {
  std::vector<k3::TensorHeader> out;
  uint64_t at = 0;
  k3::ForEachTensorSpec(d, [&](const k3::TensorSpec& spec) {
    if (out.size() % 100 == 0) at = 0;
    const bool byte = spec.role == k3::TensorRole::kMxfp4Codes || spec.role == k3::TensorRole::kMxfp4Scales;
    uint64_t bytes = byte ? 1 : 2;
    for (int64_t n : spec.shape) bytes *= uint64_t(n);
    out.push_back(
        {spec.name, byte ? "U8" : "BF16", "s" + std::to_string(out.size() / 100), spec.shape, at, at + bytes});
    at += bytes;
  });
  return out;
}

// Gives each tensor the next byte range of its shard.
void Repack(std::vector<k3::TensorHeader>& all) {
  std::map<std::string, uint64_t> at;
  for (auto& h : all) {
    uint64_t bytes = h.dtype == "F32" ? 4 : h.dtype == "BF16" ? 2 : 1;
    for (int64_t n : h.shape) bytes *= uint64_t(n);
    h.begin = at[h.shard];
    h.end = at[h.shard] += bytes;
  }
}

void TestInventory() {
  for (const bool dsa : {false, true}) {
    const auto d = PackDescriptor(dsa);
    const auto headers = Headers(d);
    const auto sum = k3::ValidateInventory(d, headers);
    uint64_t bytes = 0;
    for (const auto& h : headers) bytes += h.end - h.begin;
    CHECK(sum.tensors == headers.size() && sum.payload_bytes == bytes);
    CHECK(sum.mxfp4_weights == 8ull * 12 * 3 * 64 * 32);
    CHECK(sum.largest_shard_bytes > 0 && sum.largest_shard_bytes < bytes &&
          sum.largest_tensor_bytes <= sum.largest_shard_bytes);
  }
  const auto d = PackDescriptor(true);
  const auto good = Headers(d);
  const auto find = [&](std::vector<k3::TensorHeader>& all, const std::string& suffix) -> k3::TensorHeader& {
    for (auto& h : all)
      if (h.name.ends_with(suffix)) return h;
    throw std::runtime_error("the fixture has no tensor " + suffix);
  };
  const auto damaged = [&](auto edit) {  // keeps the byte ranges
    auto copy = good;
    edit(copy);
    return [&d, copy] { return k3::ValidateInventory(d, copy); };
  };
  const auto edited = [&](auto edit) {
    return damaged([&](auto& all) {
      edit(all);
      Repack(all);
    });
  };
  const auto without = [&](const std::string& suffix) {
    return edited([&](auto& all) { std::erase_if(all, [&](const auto& h) { return h.name.ends_with(suffix); }); });
  };
  CHECK_REFUSES(without("layers.3.block_sparse_moe.experts.7.w3.weight_scale")(),
                "experts.7.w3.weight_scale has no header");
  CHECK_REFUSES(without("layers.0.self_attn.g_proj.weight")(), "layers.0.self_attn.g_proj.weight has no header");
  CHECK_REFUSES(without("layers.8.self_attn.indexer.k_norm.bias")(), "k_norm.bias has no header");
  CHECK_REFUSES(without("output_attn_res_proj.weight")(), "output_attn_res_proj.weight has no header");
  CHECK_REFUSES(edited([&](auto& all) { all.push_back(all.front()); })(), "twice");
  CHECK_REFUSES(edited([&](auto& all) {
                  find(all, "layers.0.self_attn.g_proj.weight").name =
                      "language_model.model.layers.0.self_attn.g_a_proj.weight";
                })(),
                "g_a_proj.weight is not in the inventory");
  CHECK_REFUSES(edited([&](auto& all) {
                  auto h = all.front();
                  h.name = "language_model.model.layers.9.input_layernorm.weight";
                  all.push_back(h);
                })(),
                "is not in the inventory");
  CHECK_REFUSES(edited([&](auto& all) { find(all, "w1.weight_packed").dtype = "I8"; })(), "dtype I8");
  CHECK_REFUSES(edited([&](auto& all) { find(all, "w1.weight_scale").dtype = "F32"; })(), "dtype F32");
  CHECK_REFUSES(edited([&](auto& all) { find(all, "q_a_proj.weight").dtype = "F8_E4M3"; })(), "dtype F8_E4M3");
  CHECK_REFUSES(edited([&](auto& all) {
                  auto& h = find(all, "q_a_proj.weight");
                  std::swap(h.shape[0], h.shape[1]);
                })(),
                "shape");
  CHECK_REFUSES(damaged([&](auto& all) { find(all, "q_a_proj.weight").end += 2; })(), "byte range");
  CHECK_REFUSES(damaged([&](auto& all) {
                  auto& h = find(all, "q_a_proj.weight");
                  std::swap(h.begin, h.end);
                })(),
                "byte range");
  CHECK_REFUSES(damaged([&](auto& all) {
                  all[1].begin -= 2;
                  all[1].end -= 2;
                })(),
                "overlaps");
  // A shard has no holes, so the last range also gives the size that the shard file must have.
  CHECK_REFUSES(damaged([&](auto& all) {
                  auto& h = all.back();
                  h.begin = UINT64_MAX - (h.end - h.begin);
                  h.end = UINT64_MAX;
                })(),
                "gap");
  CHECK_REFUSES(damaged([&](auto& all) { all.erase(all.begin()); })(), "gap");
  CHECK_REFUSES(damaged([&](auto& all) {
                  auto h = all.front();
                  h.name = "vision_tower.a";
                  h.shape = {int64_t(1) << 62, 8};
                  all.push_back(h);
                })(),
                "overflow");
  CHECK_REFUSES(damaged([&](auto& all) {
                  auto h = all.front();
                  h.name = "vision_tower.a";
                  h.shape = {-1, -32};
                  all.push_back(h);
                })(),
                "shape");

  // Both upstream loaders also read layers without the inner "model." prefix.
  const auto shorten = [](auto& all) {
    for (auto& h : all)
      if (h.name.starts_with("language_model.model.layers.")) h.name.erase(15, 6);
  };
  CHECK(edited(shorten)().tensors == good.size());
  CHECK_REFUSES(edited([&](auto& all) {
                  auto h = find(all, "layers.0.input_layernorm.weight");
                  h.name.erase(15, 6);
                  all.push_back(h);
                })(),
                "twice");

  // A_log has one value for each head, or one for each head channel with an unused tail. Filters have an optional axis.
  const auto a_log = edited([&](auto& all) {
    auto& h = find(all, "layers.0.self_attn.A_log");
    h.shape = {4};
  });
  CHECK(a_log().tensors == good.size());
  CHECK_REFUSES(edited([&](auto& all) {
                  auto& h = find(all, "layers.0.self_attn.A_log");
                  h.shape = {12};
                })(),
                "shape");
  CHECK(edited([&](auto& all) { find(all, "q_conv1d.weight").shape = {12, 1, 4}; })().tensors == good.size());

  // Media tensors are counted, and the caller must refuse media until the vision path has a parity test.
  const auto media =
      edited([&](auto& all) { all.push_back({"vision_tower.patch_embed.proj.weight", "BF16", "v", {3, 5}, 0, 30}); })();
  CHECK(media.media_tensors == 1 && media.media_bytes == 30 && media.tensors == good.size() + 1);

  auto uneven = d;
  uneven.geometry.moe_intermediate = 48;
  CHECK_REFUSES(k3::ForEachTensorSpec(uneven, [](const k3::TensorSpec&) {}), "32");
  auto dense_experts = d;
  dense_experts.mxfp4_experts = false;
  CHECK_REFUSES(k3::ValidateInventory(dense_experts, good), "MXFP4");
}

// The variant, the index geometry and the schedule of a descriptor must agree, also when a caller builds it by hand.
void TestDescriptorAgreement() {
  const auto refuses = [](bool dsa, auto edit, const char* why) {
    auto d = PackDescriptor(dsa);
    const auto headers = Headers(d);
    edit(d);
    CHECK_REFUSES(k3::ValidateInventory(d, headers), why);
  };
  refuses(false, [](auto& d) { d.variant = k3::Variant::kK31; }, "token index");
  refuses(true, [](auto& d) { d.variant = k3::Variant::kK3; }, "token index");
  for (const bool dsa : {false, true}) {
    const auto recurrent_end = [](auto& d) {
      const std::vector<int> kda = {1, 2, 3, 5, 6, 7, 9}, global = {4, 8};
      d.schedule = k3::BuildKimiK3Schedule(d.geometry, kda, global, d.geometry.HasDsa() ? global : std::vector<int>{});
    };
    refuses(dsa, recurrent_end, "the last layer must be global");
    refuses(dsa, [](auto& d) { d.schedule.kda_layers = 7; }, "schedule");
  }
}

// Each size is in its range, and only the logical weight count is past 64 bits: the payload is half as many bytes.
void TestCountOverflow() {
  auto d = PackDescriptor(false);
  d.geometry.layers = 1;
  d.geometry.first_k_dense = 0;
  d.geometry.latent_dim = d.geometry.moe_intermediate = 1 << 24;
  const auto count = [&](int experts) {
    d.geometry.experts = experts;
    d.schedule = k3::BuildKimiK3Schedule(d.geometry, {}, std::vector<int>{1}, {});
    return k3::ValidateInventory(d, Headers(d)).mxfp4_weights;
  };
  CHECK(count(21845) == 3ull * 21845 << 48);
  CHECK_REFUSES(count(21846), "overflow");
}

// Two published counts that the inventory must reproduce from shapes alone.
void TestPublishedCounts() {
  uint64_t count[2] = {0, 0}, routed = 0;
  for (const bool dsa : {false, true}) {
    k3::KimiK3Descriptor d;
    d.variant = dsa ? k3::Variant::kK31 : k3::Variant::kK3;
    d.geometry = PublishedGeometry(dsa);
    d.schedule = PublishedSchedule(d.geometry);
    d.mxfp4_experts = true;
    routed = 0;
    k3::ForEachTensorSpec(d, [&](const k3::TensorSpec& s) {
      const uint64_t n = std::accumulate(s.shape.begin(), s.shape.end(), uint64_t(1),
                                         [](uint64_t a, int64_t b) { return a * uint64_t(b); });
      if (s.role == k3::TensorRole::kMxfp4Codes) routed += 2 * n;
      if (s.role == k3::TensorRole::kDense) count[dsa] += n;
    });
  }
  CHECK(routed == 2722740830208ull);
  CHECK(count[1] - count[0] == 57358410752ull - 57179884544ull);
}

}  // namespace

int main() {
  TestSchedule();
  TestGeometryBounds();
  TestConfig();
  TestInventory();
  TestDescriptorAgreement();
  TestCountOverflow();
  TestPublishedCounts();
  return Report("kimi_k3_descriptor");
}
