// Synthetic geometry, weights and check helpers for the Kimi K3 CPU tests. No value here comes from a model package.
#pragma once

#include "../../engine/model/kimi_k3/geometry.h"
#include "../../engine/model/kimi_k3/ref_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace kimi_k3_test {

namespace k3 = crucible::kimi_k3;

inline int failures = 0;
inline int checks = 0;

inline void Check(bool ok, const char* file, int line, const std::string& what) {
  ++checks;
  if (ok) return;
  std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, what.c_str());
  ++failures;
}
#define CHECK(cond) ::kimi_k3_test::Check((cond), __FILE__, __LINE__, #cond)

// True when fn throws an exception whose text contains `needle`: a refusal must name its cause.
inline bool Refuses(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return true;
    std::fprintf(stderr, "refused with '%s', expected '%s'\n", e.what(), needle.c_str());
    return false;
  }
  std::fprintf(stderr, "accepted, expected '%s'\n", needle.c_str());
  return false;
}
#define CHECK_REFUSES(expr, needle) \
  ::kimi_k3_test::Check(::kimi_k3_test::Refuses([&] { (void)(expr); }, needle), __FILE__, __LINE__, #expr)

inline int Report(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, checks, failures);
  return failures == 0 && checks > 0 ? 0 : 1;
}

class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return state_;
  }
  int Below(int n) { return int(Next() % uint64_t(n)); }
  float Uniform(float scale) { return (float(Next() >> 40) / float(1 << 23) - 1.0f) * scale; }
  std::vector<float> Values(size_t n, float scale) {
    std::vector<float> out(n);
    for (float& x : out) x = Uniform(scale);
    return out;
  }

 private:
  uint64_t state_;
};

inline float MaxDiff(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size()) return INFINITY;
  float worst = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) return INFINITY;
    worst = std::max(worst, d);
  }
  return worst;
}

// Nine layers with the K3 shape of schedule: groups of three KDA and one global layer, then one more global layer that
// a stride of four does not reach.
inline const std::vector<int> kTinyKda = {1, 2, 3, 5, 6, 7};
inline const std::vector<int> kTinyGlobal = {4, 8, 9};

inline k3::KimiK3Geometry TinyGeometry(bool dsa) {
  k3::KimiK3Geometry g;
  g.hidden = 16;
  g.layers = 9;
  g.vocab = 11;
  g.max_positions = 4096;
  g.rms_eps = 1e-3f;  // far from the fixed epsilons of KDA, so a mix-up shows
  g.dense_intermediate = 10;
  g.first_k_dense = 1;
  g.moe_layer_freq = 1;
  g.attn_res_block = 4;
  g.kda_heads = 3;
  g.kda_head_dim = 4;
  g.kda_conv_taps = 4;
  g.kda_gate_lower_bound = -5.0f;
  g.mla_heads = 2;
  g.q_rank = 6;
  g.kv_rank = 5;
  g.qk_nope_dim = 4;
  g.qk_extra_dim = 3;
  g.v_dim = 5;
  if (dsa) {
    g.index_heads = 2;
    g.index_head_dim = 4;
    g.index_topk = 5;
  }
  g.experts = 12;
  g.experts_per_token = 3;
  g.shared_experts = 2;
  g.latent_dim = 8;
  g.moe_intermediate = 6;
  g.renormalize_routes = true;
  g.route_scale = 1.5f;
  g.situ_gate_cap = 4.0f;
  g.situ_up_cap = 25.0f;
  return g;
}

inline k3::KimiK3Schedule TinySchedule(const k3::KimiK3Geometry& g) {
  return k3::BuildKimiK3Schedule(g, kTinyKda, kTinyGlobal, g.HasDsa() ? kTinyGlobal : std::vector<int>{});
}

// The published K3 dimensions of arXiv 2607.24653 (Table 1) and the pinned Apache-2.0 paths. The paper does not state
// the dense MLP width, so that value is synthetic. Byte tests use it; no runtime path does.
inline k3::KimiK3Geometry PublishedGeometry(bool dsa) {
  k3::KimiK3Geometry g;
  g.hidden = 7168;
  g.layers = 93;
  g.vocab = 163840;
  g.max_positions = 1048576;
  g.rms_eps = 1e-5f;
  g.dense_intermediate = 16384;
  g.first_k_dense = 1;
  g.moe_layer_freq = 1;
  g.attn_res_block = 12;
  g.kda_heads = 96;
  g.kda_head_dim = 128;
  g.kda_conv_taps = 4;
  g.kda_gate_lower_bound = -5.0f;
  g.mla_heads = 96;
  g.q_rank = 1536;
  g.kv_rank = 512;
  g.qk_nope_dim = 128;
  g.qk_extra_dim = 64;
  g.v_dim = 128;
  if (dsa) {
    g.index_heads = 32;
    g.index_head_dim = 128;
    g.index_topk = 2048;
  }
  g.experts = 896;
  g.experts_per_token = 16;
  g.shared_experts = 2;
  g.latent_dim = 3584;
  g.moe_intermediate = 3072;
  g.renormalize_routes = true;
  g.route_scale = 1.0f;
  g.situ_gate_cap = 4.0f;
  g.situ_up_cap = 25.0f;
  return g;
}

inline k3::KimiK3Schedule PublishedSchedule(const k3::KimiK3Geometry& g) {
  std::vector<int> kda, global;
  for (int one_based = 1; one_based <= g.layers; ++one_based) {
    (one_based % 4 == 0 || one_based == g.layers ? global : kda).push_back(one_based);
  }
  return k3::BuildKimiK3Schedule(g, kda, global, g.HasDsa() ? global : std::vector<int>{});
}

inline k3::GluMlp RandomMlp(Random& rng, int in, int mid) {
  const size_t n = size_t(in) * size_t(mid);
  return {in, mid, rng.Values(n, 0.5f), rng.Values(n, 0.5f), rng.Values(n, 0.5f)};
}

inline k3::KdaWeights RandomKda(Random& rng, const k3::KimiK3Geometry& g) {
  const size_t h = size_t(g.hidden), width = size_t(g.KdaWidth()), heads = size_t(g.kda_heads);
  k3::KdaWeights w;
  w.q = rng.Values(width * h, 0.6f);
  w.k = rng.Values(width * h, 0.6f);
  w.v = rng.Values(width * h, 0.6f);
  w.g = rng.Values(width * h, 0.6f);
  w.b = rng.Values(heads * h, 0.6f);
  w.f_a = rng.Values(size_t(g.kda_head_dim) * h, 0.6f);
  w.f_b = rng.Values(width * size_t(g.kda_head_dim), 0.6f);
  w.o = rng.Values(h * width, 0.6f);
  const size_t taps = width * size_t(g.kda_conv_taps);
  w.conv = k3::PackConvFilters(rng.Values(taps, 0.7f), rng.Values(taps, 0.7f), rng.Values(taps, 0.7f));
  w.a_log = rng.Values(heads, 0.5f);
  w.dt_bias = rng.Values(width, 1.0f);
  w.o_norm = rng.Values(size_t(g.kda_head_dim), 1.0f);
  return w;
}

inline k3::MlaWeights RandomMla(Random& rng, const k3::KimiK3Geometry& g) {
  const size_t h = size_t(g.hidden), heads = size_t(g.mla_heads), q = size_t(g.q_rank), kv = size_t(g.kv_rank);
  k3::MlaWeights w;
  w.q_a = rng.Values(q * h, 0.6f);
  w.q_a_norm = rng.Values(q, 1.0f);
  w.q_b = rng.Values(heads * size_t(g.QkDim()) * q, 0.8f);
  w.kv_a = rng.Values((kv + size_t(g.qk_extra_dim)) * h, 0.6f);
  w.kv_a_norm = rng.Values(kv, 1.0f);
  w.kv_b = rng.Values(heads * size_t(g.qk_nope_dim + g.v_dim) * kv, 0.8f);
  w.gate = rng.Values(heads * size_t(g.v_dim) * h, 0.6f);
  w.o = rng.Values(h * heads * size_t(g.v_dim), 0.6f);
  return w;
}

inline k3::IndexerWeights RandomIndexer(Random& rng, const k3::KimiK3Geometry& g) {
  const size_t h = size_t(g.hidden), heads = size_t(g.index_heads), d = size_t(g.index_head_dim);
  k3::IndexerWeights w;
  w.wq_b = rng.Values(heads * d * size_t(g.q_rank), 0.8f);
  w.wk = rng.Values(d * h, 0.6f);
  w.weights_proj = rng.Values(heads * h, 0.6f);
  w.k_norm_gain = rng.Values(d, 1.0f);
  w.k_norm_bias = rng.Values(d, 0.5f);
  return w;
}

inline k3::LatentMoeWeights RandomMoe(Random& rng, const k3::KimiK3Geometry& g) {
  const size_t h = size_t(g.hidden), latent = size_t(g.latent_dim);
  k3::LatentMoeWeights w;
  w.router = rng.Values(size_t(g.experts) * h, 0.5f);
  w.correction_bias = rng.Values(size_t(g.experts), 0.1f);
  w.reduce = rng.Values(latent * h, 0.6f);
  w.norm = rng.Values(latent, 1.0f);
  w.expand = rng.Values(h * latent, 0.6f);
  w.shared = RandomMlp(rng, g.hidden, g.moe_intermediate * g.shared_experts);
  for (int e = 0; e < g.experts; ++e) w.experts.push_back(RandomMlp(rng, g.latent_dim, g.moe_intermediate));
  return w;
}

inline k3::KimiK3RefWeights RandomWeights(const k3::KimiK3Geometry& g, uint64_t seed) {
  Random rng(seed);
  const size_t h = size_t(g.hidden);
  k3::KimiK3RefWeights w;
  w.geometry = g;
  w.schedule = TinySchedule(g);
  w.embed = rng.Values(size_t(g.vocab) * h, 1.0f);
  for (int l = 0; l < g.layers; ++l) {
    k3::LayerWeights layer;
    layer.input_norm = rng.Values(h, 1.0f);
    layer.post_attention_norm = rng.Values(h, 1.0f);
    layer.attention_read = {rng.Values(h, 1.0f), rng.Values(h, 0.4f)};
    layer.mlp_read = {rng.Values(h, 1.0f), rng.Values(h, 0.4f)};
    if (w.schedule.attention[size_t(l)] == k3::AttentionKind::kKda) {
      layer.kda = RandomKda(rng, g);
    } else {
      layer.mla = RandomMla(rng, g);
      if (g.HasDsa()) layer.indexer = RandomIndexer(rng, g);
    }
    if (w.schedule.mlp[size_t(l)] == k3::MlpKind::kDense) {
      layer.dense = RandomMlp(rng, g.hidden, g.dense_intermediate);
    } else {
      layer.moe = RandomMoe(rng, g);
    }
    w.layers.push_back(std::move(layer));
  }
  w.output_read = {rng.Values(h, 1.0f), rng.Values(h, 0.4f)};
  w.final_norm = rng.Values(h, 1.0f);
  w.lm_head = rng.Values(size_t(g.vocab) * h, 0.6f);
  return w;
}

inline std::vector<int> RandomTokens(Random& rng, int count, int vocab) {
  std::vector<int> out(static_cast<size_t>(count));
  for (int& t : out) t = rng.Below(vocab);
  return out;
}

}  // namespace kimi_k3_test
