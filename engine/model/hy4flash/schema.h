// Both versions use hy_v4_flash. Check geometry and the draft ABI before opening weights.
#pragma once

#include <array>
#include <numeric>
#include <span>

#include "../../exl3/safetensors.h"
#include "../../layers/engram_hash.h"

namespace crucible::hy4flash {

inline constexpr std::array<int, 4> kEngramLayers{1, 11, 21, 31};
inline constexpr std::array<int, 5> kDraftSources{25, 29, 33, 37, 41};
inline constexpr int kVocab = 120832, kPad = 120002, kImage = 120120, kMask = 120009;
inline constexpr int kLayers = 42, kHidden = 3072, kExperts = 512, kTop = 16, kLatent = 1536;
inline constexpr int kGroup = 4, kGroups = 512, kWindow = 512, kStreams = 4;
inline constexpr int kEngramHeads = 16, kChannels = 96, kRank = 128, kSlots = 7;
inline constexpr float kRouteScale = 3.998f, kSwiGluLimit = 10.f;
inline constexpr bool Sparse(int i) { return i == 0 || i % 4 == 1; }
using Moduli = std::array<int64_t, kEngramHeads>;

struct Hy4FlashConfig {
  std::array<Moduli, 4> primes{};
  bool exl3 = false;
  double bits = 16;
  std::string out_scales;

  int64_t Rows(size_t slot) const {
    const auto& sizes = primes.at(slot);
    return std::accumulate(sizes.begin(), sizes.end(), int64_t{0});
  }
};

inline void Require(bool ok, const std::string& field) {
  if (!ok) throw std::runtime_error("Hy4.1: invalid or missing " + field);
}

inline std::string ReadConfig(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  Require(length > 0 && length <= (1 << 20), "config.json size");
  std::string data(static_cast<size_t>(length), char{});
  file.seekg(0);
  Require(bool(file.read(data.data(), length)), "config.json");
  return data;
}

namespace config {
// Views point into the caller's JSON. Scanner validates skipped values and caps nesting.
class Fields {
 public:
  explicit Fields(std::string_view data) {
    st::Scanner sc(data, "config.json", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      auto key = sc.Str();
      sc.Expect(':');
      sc.Ws();
      const auto start = sc.pos();
      sc.Skip();
      Require(values_.emplace(key, data.substr(start, sc.pos() - start)).second, "duplicate " + key);
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  }
  bool Has(const std::string& key) const { return values_.contains(key); }
  std::string_view Get(const std::string& key) const {
    Require(Has(key), key);
    return values_.at(key);
  }
  st::Scanner Reader(const std::string& key) const { return st::Scanner(Get(key), key, true); }
  void Text(const std::string& key, const std::string& value) const { Require(Reader(key).Str() == value, key); }
  void Flag(const std::string& key, bool value) const { Require(Get(key) == (value ? "true" : "false"), key); }
  void Number(const std::string& key, double value) const { Require(Reader(key).Real() == value, key); }
  void List(const std::string& key, const std::vector<int64_t>& values) const {
    Require(Reader(key).IntArray() == values, key);
  }
  void Schedule(const std::string& key, bool mlp) const {
    auto sc = Reader(key);
    sc.Expect('[');
    for (int i = 0; i < kLayers; ++i) {
      if (i) sc.Expect(',');
      const auto type = mlp ? (i ? "sparse" : "dense") : (Sparse(i) ? "deepseek_sparse_attention" : "sliding_attention");
      Require(sc.Str() == type, key);
    }
    sc.Expect(']');
  }
 private:
  std::unordered_map<std::string, std::string_view> values_;
};

inline void CheckText(const Fields& t) {
  t.Text("model_type", "hy_v4_flash");
  t.Text("hidden_act", "silu");
  t.Text("gating_type", "elementwise");
  t.Flag("enable_ihc", true);
  t.Flag("sandwich_norm", true);
  t.Flag("learnable_sink", true);
  t.Flag("norm_topk_prob", true);
  t.Flag("moe_router_use_sigmoid", true);
  t.Flag("moe_router_enable_expert_bias", true);
  t.Flag("use_mla", true);
  t.Flag("use_dsa", true);
  t.Flag("gated_mla", true);
  t.Flag("qk_norm", true);
  t.Flag("tie_word_embeddings", false);
  t.Number("num_hidden_layers", 42);
  t.Number("max_position_embeddings", 1048576);
  t.Number("vocab_size", 120832);
  t.Number("hidden_size", 3072);
  t.Number("rms_norm_eps", 0.00001);
  t.Number("bos_token_id", 120000);
  t.Number("eos_token_id", 120025);
  t.Number("pad_token_id", 120002);
  t.Number("hc_mult", 4);
  t.Number("hc_eps", 0.000001);
  t.Number("hc_magnitude", 2);
  t.Number("first_k_dense_replace", 1);
  t.Number("intermediate_size", 13824);
  t.Number("routed_expert_hidden_size", 1536);
  t.Number("moe_intermediate_size", 1536);
  t.Number("n_routed_experts", 512);
  t.Number("n_shared_experts", 1);
  t.Number("num_experts_per_tok", 16);
  t.Number("n_group", 1);
  t.Number("topk_group", 1);
  t.Number("routed_scaling_factor", 3.998);
  t.Number("swiglu_limit", 10);
  t.Schedule("mlp_layer_types", true);
  t.Schedule("layer_types", false);
}

inline void CheckAttention(const Fields& t) {
  t.Flag("attention_bias", false);
  t.Flag("use_compressed_indexer", true);
  t.Flag("compressed_indexer_skip_fine_select", true);
  t.Text("compressed_indexer_key_pooling", "gated");
  t.Number("compressed_indexer_compress_ratio", 4);
  t.Number("compressed_indexer_group_topk", 512);
  t.Number("compressed_indexer_candidate_topk", 2048);
  t.Number("compressed_indexer_head_dim", 128);
  t.Number("compressed_indexer_num_attention_heads", 16);
  t.Number("index_topk", 2048);
  t.Number("index_head_dim", 128);
  t.Number("index_n_heads", 16);
  t.Number("q_lora_rank", 1024);
  t.Number("kv_lora_rank", 512);
  t.Number("sliding_window", 512);
  t.List("window_size", {511, 0});
  std::vector<int64_t> pattern;
  for (int i = 0; i < kLayers; ++i) pattern.push_back(!Sparse(i));
  t.List("swa_pattern", pattern);
  const Fields rp(t.Get("rope_parameters"));
  for (bool sliding : {false, true}) {
    const std::string p = sliding ? "swa_" : "";
    t.Number(p + "num_attention_heads", sliding ? 64 : 32);
    t.Number(p + "qk_head_dim", 256);
    t.Number(p + "qk_nope_head_dim", 192);
    t.Number(p + "qk_rope_head_dim", 64);
    t.Number(p + "v_head_dim", 256);
    const Fields rope(rp.Get(sliding ? "sliding_attention" : "deepseek_sparse_attention"));
    rope.Number("rope_theta", sliding ? 1e4 : 1e7);
    rope.List("mrope_section", {12, 10, 10});
    rope.Flag("mrope_interleaved", true);
    rope.Text("rope_type", "default");
  }
}

inline void CheckDraft(const Fields& t) {
  t.Flag("dfly_enable_logit_correction", true);
  t.Flag("dfly_confidence_head_with_lc", true);
  t.Flag("dfly_enable_confidence_head", true);
  t.Flag("dfly_sample_from_anchor", true);
  t.Flag("dfly_attn_causal", true);
  t.Flag("dfly_attn_post_proj_norm", true);
  t.Flag("dfly_use_mtp_fuse012", true);
  t.Flag("dfly_has_own_lm_head", false);
  t.Flag("dfly_enable_ihc", false);
  t.Flag("dfly_enable_hidden_correction", false);
  t.Number("dfly_num_hidden_layers", 5);
  t.Number("dfly_block_size", 8);
  t.Number("dfly_rms_norm_eps", 0.00001);
  t.Number("dfly_logit_correction_rank", 128);
  t.Number("dfly_logit_correction_intermediate_size", 3072);
  t.Number("dfly_logit_correction_num_slots", 7);
  t.Number("dfly_intermediate_size", 9216);
  t.Number("dfly_target_index_topk", 2048);
  t.Number("dfly_mask_token_id", 120009);
  t.Text("dfly_mtp_fusion", "fuse012");
  t.Text("dfly_mlp_type", "dense");
  const std::vector<int64_t> sources(kDraftSources.begin(), kDraftSources.end());
  t.List("dfly_target_kv_layers", sources);
  t.List("dfly_target_index_layer", sources);
}

inline void ReadModuli(const Fields& t, Hy4FlashConfig& cfg) {
  t.List("engram_layer_ids", {2, 12, 22, 32});
  t.List("engram_vocab_size", {10312000, 10312000});
  t.Number("engram_seed", 0);
  t.Number("engram_max_ngram_size", 3);
  t.Number("engram_n_head_per_ngram", 8);
  t.Number("engram_n_embed_per_ngram", 768);
  t.Number("engram_pad_id", 120002);
  t.Flag("engram_fp8_embedding", false);
  Fields heads(t.Get("engram_layer_head_vocab_sizes"));
  int64_t prime = 10312000;
  std::unordered_set<int64_t> seen;
  for (size_t slot = 0; slot < kEngramLayers.size(); ++slot) {
    auto sc = heads.Reader(std::to_string(kEngramLayers[slot] + 1));
    sc.Expect('[');
    for (int order = 0; order < 2; ++order) {
      if (order) sc.Expect(',');
      const auto sizes = sc.IntArray();
      Require(sizes.size() == 8, "Engram heads");
      for (int h = 0; h < 8; ++h) {
        prime = engram::FindNextPrime(prime, seen);
        Require(sizes[h] == prime, "Engram modulus");
        cfg.primes[slot][order * 8 + h] = sizes[h];
      }
    }
    sc.Expect(']');
  }
}
}  // namespace config

inline Hy4FlashConfig ParseConfig(std::string_view json) {
  config::Fields root(json);
  root.Text("model_type", "hy_v4_flash");
  auto arch = root.Reader("architectures");
  arch.Expect('[');
  Require(arch.Str() == "HYV4FlashForConditionalGeneration", "architecture");
  arch.Expect(']');
  root.Number("image_token_id", kImage);
  const config::Fields vision(root.Get("vision_config"));
  vision.Number("num_hidden_layers", 27);
  vision.Number("num_attention_heads", 16);
  vision.Number("hidden_size", 1152);
  vision.Number("intermediate_size", 4304);
  vision.Number("patch_size", 16);
  vision.Number("out_hidden_size", 3072);
  vision.Number("spatial_merge_size", 2);
  const config::Fields text(root.Get("text_config"));
  config::CheckText(text);
  config::CheckAttention(text);
  config::CheckDraft(root);
  Hy4FlashConfig cfg;
  config::ReadModuli(text, cfg);
  if (root.Has("quantization_config")) {
    const config::Fields q(root.Get("quantization_config"));
    q.Text("quant_method", "exl3");
    q.Text("codebook", "mul1");
    q.Number("head_bits", 6);
    q.Number("vision_bits", 6);
    cfg.bits = q.Reader("bits").Real();
    cfg.out_scales = q.Reader("out_scales").Str();
    Require(cfg.bits == 4.07 || cfg.bits == 4.1, "EXL3 bits");
    Require(cfg.out_scales == "auto", "out_scales");
    cfg.exl3 = true;
  }
  return cfg;
}

}  // namespace crucible::hy4flash
