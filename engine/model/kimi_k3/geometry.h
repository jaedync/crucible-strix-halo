// Kimi K3 and K3.1 text geometry and the layer schedule. Standard library only.
//
// All values come from a checkpoint configuration: a field that stays zero is refused, so a default can never pass as
// an observed value.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::kimi_k3 {

struct KimiK3Geometry {
  int hidden = 0, layers = 0, vocab = 0, max_positions = 0;
  float rms_eps = 0.0f;
  int dense_intermediate = 0, first_k_dense = 0, moe_layer_freq = 0;
  int attn_res_block = 0;  // layers in one Attention Residual block
  // Kimi Delta Attention: a fixed-size recurrent state for each head.
  int kda_heads = 0, kda_head_dim = 0, kda_conv_taps = 0;
  float kda_gate_lower_bound = 0.0f;  // smallest log decay of one token; negative
  // Gated MLA without positions. qk_extra_dim key channels come from the hidden row and skip the latent space.
  int mla_heads = 0, q_rank = 0, kv_rank = 0, qk_nope_dim = 0, qk_extra_dim = 0, v_dim = 0;
  // The DSA indexer of K3.1. All three are zero in K3, where the global layers read all earlier tokens.
  int index_heads = 0, index_head_dim = 0, index_topk = 0;
  int experts = 0, experts_per_token = 0, shared_experts = 0, latent_dim = 0, moe_intermediate = 0;
  bool renormalize_routes = false;
  float route_scale = 0.0f;
  float situ_gate_cap = 0.0f, situ_up_cap = 0.0f;

  bool HasDsa() const { return index_heads > 0; }
  int KdaWidth() const { return kda_heads * kda_head_dim; }
  int QkDim() const { return qk_nope_dim + qk_extra_dim; }
  bool operator==(const KimiK3Geometry&) const = default;
};

inline constexpr int kMaxLayers = 4096;
inline constexpr int kMaxDimension = 1 << 24;
inline constexpr int64_t kMaxWidth = int64_t(1) << 26;  // a product of two dimensions

// Rows of the Attention Residual sources at the output: each block sum, the embedding row and the open sum.
inline int AttnResRows(int layers, int block) {
  if (layers < 1 || block < 1)
    throw std::invalid_argument("kimi_k3 geometry: the layer count and the residual block must be positive");
  return (layers - 1) / block + 2;
}

inline void RequireValid(const KimiK3Geometry& g) {
  const auto refuse = [](const std::string& why) { throw std::invalid_argument("kimi_k3 geometry: " + why); };
  const auto in_range = [&](const char* name, int64_t value, int64_t low, int64_t high) {
    if (value >= low && value <= high) return;
    refuse(std::string(name) + " = " + std::to_string(value) + " is not in " + std::to_string(low) + ".." +
           std::to_string(high));
  };
  in_range("layers", g.layers, 1, kMaxLayers);
  const std::pair<const char*, int> positive[] = {{"hidden", g.hidden},
                                                  {"vocab", g.vocab},
                                                  {"max_positions", g.max_positions},
                                                  {"dense_intermediate", g.dense_intermediate},
                                                  {"moe_layer_freq", g.moe_layer_freq},
                                                  {"attn_res_block", g.attn_res_block},
                                                  {"kda_heads", g.kda_heads},
                                                  {"kda_head_dim", g.kda_head_dim},
                                                  {"kda_conv_taps", g.kda_conv_taps},
                                                  {"mla_heads", g.mla_heads},
                                                  {"q_rank", g.q_rank},
                                                  {"kv_rank", g.kv_rank},
                                                  {"qk_nope_dim", g.qk_nope_dim},
                                                  {"qk_extra_dim", g.qk_extra_dim},
                                                  {"v_dim", g.v_dim},
                                                  {"experts", g.experts},
                                                  {"shared_experts", g.shared_experts},
                                                  {"latent_dim", g.latent_dim},
                                                  {"moe_intermediate", g.moe_intermediate}};
  for (const auto& [name, value] : positive) in_range(name, value, 1, kMaxDimension);
  in_range("first_k_dense", g.first_k_dense, 0, kMaxLayers);
  in_range("experts_per_token", g.experts_per_token, 1, g.experts);
  const bool no_index = g.index_heads == 0 && g.index_head_dim == 0 && g.index_topk == 0;
  if (!no_index && (g.index_heads < 1 || g.index_head_dim < 1 || g.index_topk < 1)) {
    refuse("index_heads, index_head_dim and index_topk must be all zero or all positive");
  }
  in_range("kda_heads x kda_head_dim", int64_t(g.kda_heads) * g.kda_head_dim, 1, kMaxWidth);
  in_range("mla_heads x v_dim", int64_t(g.mla_heads) * g.v_dim, 1, kMaxWidth);
  in_range("mla_heads x (qk_nope_dim + qk_extra_dim)", int64_t(g.mla_heads) * g.QkDim(), 1, kMaxWidth);
  in_range("index_heads x index_head_dim", int64_t(g.index_heads) * g.index_head_dim, 0, kMaxWidth);
  in_range("shared_experts x moe_intermediate", int64_t(g.shared_experts) * g.moe_intermediate, 1, kMaxWidth);
  const std::pair<const char*, float> reals[] = {{"rms_eps", g.rms_eps},
                                                 {"route_scale", g.route_scale},
                                                 {"situ_gate_cap", g.situ_gate_cap},
                                                 {"situ_up_cap", g.situ_up_cap}};
  for (const auto& [name, value] : reals) {
    if (!(value > 0.0f) || !std::isfinite(value)) refuse(std::string(name) + " must be finite and positive");
  }
  if (!(g.kda_gate_lower_bound < 0.0f) || !std::isfinite(g.kda_gate_lower_bound)) {
    refuse("kda_gate_lower_bound must be finite and negative");
  }
}

enum class AttentionKind { kKda, kGatedMla, kGatedDsa };
enum class MlpKind { kDense, kLatentMoe };

namespace detail {

// For a geometry that RequireValid accepts.
inline MlpKind MlpKindAt(const KimiK3Geometry& g, int layer) {
  return layer >= g.first_k_dense && layer % g.moe_layer_freq == 0 ? MlpKind::kLatentMoe : MlpKind::kDense;
}

}  // namespace detail

struct KimiK3Schedule {
  std::vector<AttentionKind> attention;  // zero-based layer index
  std::vector<MlpKind> mlp;
  int kda_layers = 0, global_layers = 0, moe_layers = 0;
  bool operator==(const KimiK3Schedule&) const = default;
};

// The checkpoint lists are one-based. They are the only source of the schedule: a rule such as "each fourth layer" misses
// the last global layer. dsa_layers is empty for K3 and equal to global_layers for K3.1.
inline KimiK3Schedule BuildKimiK3Schedule(const KimiK3Geometry& g, std::span<const int> kda_layers,
                                          std::span<const int> global_layers, std::span<const int> dsa_layers) {
  RequireValid(g);
  const auto refuse = [](const std::string& why) { throw std::invalid_argument("kimi_k3 schedule: " + why); };
  if (!g.HasDsa() && !dsa_layers.empty()) refuse("DSA layers without an index geometry");
  if (g.HasDsa() &&
      !std::is_permutation(dsa_layers.begin(), dsa_layers.end(), global_layers.begin(), global_layers.end())) {
    refuse("the DSA layers must equal the global layers");
  }
  KimiK3Schedule s;
  s.attention.resize(size_t(g.layers));
  std::vector<char> listed(size_t(g.layers), 0);
  const auto assign = [&](std::span<const int> list, AttentionKind kind) {
    for (const int layer : list) {
      const std::string name = "layer " + std::to_string(layer);
      if (layer < 1 || layer > g.layers) refuse(name + " is not in 1.." + std::to_string(g.layers));
      if (std::exchange(listed[size_t(layer - 1)], char(1))) refuse(name + " is listed twice");
      s.attention[size_t(layer - 1)] = kind;
    }
  };
  assign(kda_layers, AttentionKind::kKda);
  assign(global_layers, g.HasDsa() ? AttentionKind::kGatedDsa : AttentionKind::kGatedMla);
  for (int l = 0; l < g.layers; ++l) {
    if (!listed[size_t(l)]) refuse("layer " + std::to_string(l + 1) + " has no attention kind");
    s.mlp.push_back(detail::MlpKindAt(g, l));
    s.moe_layers += s.mlp.back() == MlpKind::kLatentMoe;
  }
  s.kda_layers = int(kda_layers.size());
  s.global_layers = int(global_layers.size());
  return s;
}

// A schedule that a caller built or edited by hand must still agree with the geometry and with its own counts.
inline void RequireMatches(const KimiK3Geometry& g, const KimiK3Schedule& s) {
  RequireValid(g);
  const AttentionKind global = g.HasDsa() ? AttentionKind::kGatedDsa : AttentionKind::kGatedMla;
  bool ok = s.attention.size() == size_t(g.layers) && s.mlp.size() == size_t(g.layers);
  int kda = 0, moe = 0;
  for (int l = 0; ok && l < g.layers; ++l) {
    const AttentionKind attention = s.attention[size_t(l)];
    ok = (attention == AttentionKind::kKda || attention == global) && s.mlp[size_t(l)] == detail::MlpKindAt(g, l);
    kda += attention == AttentionKind::kKda;
    moe += s.mlp[size_t(l)] == MlpKind::kLatentMoe;
  }
  ok = ok && s.kda_layers == kda && s.global_layers == g.layers - kda && s.moe_layers == moe;
  if (!ok) throw std::invalid_argument("kimi_k3: the schedule does not match the geometry");
}

}  // namespace crucible::kimi_k3
