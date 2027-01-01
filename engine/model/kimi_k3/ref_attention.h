// The global layers: gated MLA without positions, over all earlier tokens (K3) or over the tokens that a per-layer index
// selects for each query (K3.1).
#pragma once

#include "geometry.h"
#include "ref_ops.h"

#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

// qk = qk_nope_dim + qk_extra_dim. Only the first qk_nope_dim key channels come from the latent row. The extra channels
// come from the hidden row without a norm, and all heads share them.
struct MlaWeights {
  std::vector<float> q_a, q_a_norm;    // [q_rank, hidden], [q_rank]
  std::vector<float> q_b;              // [heads x qk, q_rank]
  std::vector<float> kv_a, kv_a_norm;  // [kv_rank + qk_extra_dim, hidden], [kv_rank]
  std::vector<float> kv_b;             // [heads x (qk_nope_dim + v_dim), kv_rank]
  std::vector<float> gate;             // [heads x v_dim, hidden]
  std::vector<float> o;                // [hidden, heads x v_dim]
};

struct IndexerWeights {
  std::vector<float> wq_b;          // [index_heads x index_head_dim, q_rank], on the normalized MLA query row
  std::vector<float> wk;            // [index_head_dim, hidden]
  std::vector<float> weights_proj;  // [index_heads, hidden], from the query token
  std::vector<float> k_norm_gain, k_norm_bias;  // [index_head_dim]
};

// What one global layer keeps for each token.
struct GlobalCache {
  std::vector<float> rows;   // [tokens, kv_rank + qk_extra_dim]: normalized latent, then the extra key
  std::vector<float> index;  // [tokens, index_head_dim]; empty without DSA
  bool operator==(const GlobalCache&) const = default;
};

// kDecompressed expands each cached row. kAbsorbed moves the query into the latent space.
enum class AttentionPath { kDecompressed, kAbsorbed };

inline size_t CacheRowWidth(const KimiK3Geometry& g) { return size_t(g.kv_rank) + size_t(g.qk_extra_dim); }

namespace detail {

inline void RequireMla(const MlaWeights& w, std::string_view at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), heads = size_t(g.mla_heads), out = heads * size_t(g.v_dim);
  const size_t q_rank = size_t(g.q_rank), kv_rank = size_t(g.kv_rank);
  RequireShape(w.q_a, at, "q_a", q_rank, hidden);
  RequireShape(w.q_a_norm, at, "q_a_norm", q_rank);
  RequireShape(w.q_b, at, "q_b", heads * size_t(g.QkDim()), q_rank);
  RequireShape(w.kv_a, at, "kv_a", CacheRowWidth(g), hidden);
  RequireShape(w.kv_a_norm, at, "kv_a_norm", kv_rank);
  RequireShape(w.kv_b, at, "kv_b", heads * (size_t(g.qk_nope_dim) + size_t(g.v_dim)), kv_rank);
  RequireShape(w.gate, at, "gate", out, hidden);
  RequireShape(w.o, at, "o", hidden, out);
}

inline void RequireIndexer(const IndexerWeights& w, std::string_view at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), heads = size_t(g.index_heads), d = size_t(g.index_head_dim);
  RequireShape(w.wq_b, at, "wq_b", heads * d, size_t(g.q_rank));
  RequireShape(w.wk, at, "wk", d, hidden);
  RequireShape(w.weights_proj, at, "weights_proj", heads, hidden);
  RequireShape(w.k_norm_gain, at, "k_norm_gain", d);
  RequireShape(w.k_norm_bias, at, "k_norm_bias", d);
}

// What each operation of a global layer checks first. Returns the number of tokens in the cache.
inline size_t RequireGlobalLayer(const MlaWeights& w, const IndexerWeights& indexer, const KimiK3Geometry& g,
                                 std::span<const float> x, const GlobalCache& cache) {
  RequireValid(g);
  RequireMla(w, "", g);
  if (g.HasDsa()) RequireIndexer(indexer, "", g);
  RequireSize(x.size(), size_t(g.hidden), "the input of the global layer");
  const size_t width = CacheRowWidth(g), tokens = cache.rows.size() / width;
  if (cache.rows.size() != tokens * width || cache.index.size() != tokens * size_t(g.index_head_dim))
    throw std::invalid_argument("kimi_k3 reference: the cache needs one row and one index row for each token");
  return tokens;
}

}  // namespace detail

inline void AppendGlobalRow(const MlaWeights& w, const IndexerWeights& indexer, const KimiK3Geometry& g,
                            std::span<const float> x, GlobalCache& cache) {
  detail::RequireGlobalLayer(w, indexer, g, x, cache);
  const std::vector<float> kv = Multiply(w.kv_a, x);
  const std::vector<float> latent = RmsNorm(std::span(kv).first(size_t(g.kv_rank)), w.kv_a_norm, g.rms_eps);
  cache.rows.insert(cache.rows.end(), latent.begin(), latent.end());
  cache.rows.insert(cache.rows.end(), kv.begin() + g.kv_rank, kv.end());
  if (!g.HasDsa()) return;
  const std::vector<float> key =
      LayerNorm(Multiply(indexer.wk, x), indexer.k_norm_gain, indexer.k_norm_bias, g.rms_eps);
  cache.index.insert(cache.index.end(), key.begin(), key.end());
}

// The tokens 0..position that the query reads, in ascending order. The rank key is the scaled score as one FP32 value, the
// precision of a kernel: scores that differ only below that precision are a tie, and the lower token ID stays.
inline std::vector<int> SelectTokens(const IndexerWeights& indexer, const KimiK3Geometry& g, std::span<const float> x,
                                     std::span<const float> query_latent, const GlobalCache& cache, int position) {
  RequireValid(g);
  if (!g.HasDsa()) throw std::invalid_argument("kimi_k3 reference: the geometry has no token index");
  detail::RequireIndexer(indexer, "", g);
  detail::RequireSize(x.size(), size_t(g.hidden), "the input of the token index");
  detail::RequireSize(query_latent.size(), size_t(g.q_rank), "the query row of the token index");
  const size_t heads = size_t(g.index_heads), d = size_t(g.index_head_dim);
  if (position < 0 || cache.index.size() % d != 0 || cache.index.size() / d <= size_t(position))
    throw std::invalid_argument("kimi_k3 reference: the query position has no index row");
  const std::vector<float> query = Multiply(indexer.wq_b, query_latent),
                           head_weight = Multiply(indexer.weights_proj, x);
  return BestIds(position + 1, g.index_topk, [&](int token) {
    double score = 0.0;
    for (size_t h = 0; h < heads; ++h) {
      const double hit = detail::Dot(&query[h * d], &cache.index[size_t(token) * d], d);
      score += double(head_weight[h]) * (hit < 0.0 ? 0.0 : hit);
    }
    return float(score / std::sqrt(double(heads * d)));
  });
}

namespace detail {

inline void Softmax(std::vector<double>& score) {
  const double top = *std::max_element(score.begin(), score.end());
  double total = 0.0;
  for (double& p : score) total += p = std::exp(p - top);
  for (double& p : score) p /= total;
}

// One head over the selected rows. query is [qk_nope_dim | qk_extra_dim]; expand is the head part of kv_b.
inline std::vector<double> DecompressedHead(const KimiK3Geometry& g, std::span<const float> query,
                                            std::span<const float> expand, const GlobalCache& cache,
                                            const std::vector<int>& tokens) {
  const size_t rank = size_t(g.kv_rank), nope = size_t(g.qk_nope_dim), extra = size_t(g.qk_extra_dim);
  std::vector<double> score, out(size_t(g.v_dim), 0.0);
  std::vector<std::vector<float>> wide;
  for (const int token : tokens) {
    const float* row = &cache.rows[size_t(token) * (rank + extra)];
    wide.push_back(Multiply(expand, {row, rank}));
    score.push_back((Dot(query.data(), wide.back().data(), nope) + Dot(&query[nope], row + rank, extra)) /
                    std::sqrt(double(g.QkDim())));
  }
  Softmax(score);
  for (size_t s = 0; s < tokens.size(); ++s) {
    for (size_t i = 0; i < out.size(); ++i) out[i] += score[s] * double(wide[s][nope + i]);
  }
  return out;
}

inline std::vector<double> AbsorbedHead(const KimiK3Geometry& g, std::span<const float> query,
                                        std::span<const float> expand, const GlobalCache& cache,
                                        const std::vector<int>& tokens) {
  const size_t rank = size_t(g.kv_rank), nope = size_t(g.qk_nope_dim), extra = size_t(g.qk_extra_dim);
  std::vector<double> latent_query(rank, 0.0), context(rank, 0.0), score, out(size_t(g.v_dim), 0.0);
  for (size_t i = 0; i < nope; ++i) {
    for (size_t r = 0; r < rank; ++r) latent_query[r] += double(query[i]) * double(expand[i * rank + r]);
  }
  for (const int token : tokens) {
    const float* row = &cache.rows[size_t(token) * (rank + extra)];
    double sum = Dot(&query[nope], row + rank, extra);
    for (size_t r = 0; r < rank; ++r) sum += latent_query[r] * double(row[r]);
    score.push_back(sum / std::sqrt(double(g.QkDim())));
  }
  Softmax(score);
  for (size_t s = 0; s < tokens.size(); ++s) {
    for (size_t r = 0; r < rank; ++r)
      context[r] += score[s] * double(cache.rows[size_t(tokens[s]) * (rank + extra) + r]);
  }
  for (size_t i = 0; i < out.size(); ++i) {
    for (size_t r = 0; r < rank; ++r) out[i] += double(expand[(nope + i) * rank + r]) * context[r];
  }
  return out;
}

}  // namespace detail

// Attention of the token at `position`, whose own row is in the cache. Rows after it can be there too (a prefill block
// appends all its rows first), and they stay out of sight.
inline std::vector<float> GlobalAttention(const MlaWeights& w, const IndexerWeights& indexer, const KimiK3Geometry& g,
                                          std::span<const float> x, const GlobalCache& cache, int position,
                                          AttentionPath path, std::vector<int>* selected = nullptr) {
  const size_t cached = detail::RequireGlobalLayer(w, indexer, g, x, cache);
  if (position < 0 || size_t(position) >= cached)
    throw std::invalid_argument("kimi_k3 reference: the query position has no cached row");
  const std::vector<float> query_latent = RmsNorm(Multiply(w.q_a, x), w.q_a_norm, g.rms_eps);
  const std::vector<float> query = Multiply(w.q_b, query_latent), gate = Multiply(w.gate, x);
  std::vector<int> tokens;
  if (g.HasDsa()) {
    tokens = SelectTokens(indexer, g, x, query_latent, cache, position);
  } else {
    tokens.resize(size_t(position) + 1);
    std::iota(tokens.begin(), tokens.end(), 0);
  }
  const size_t qk = size_t(g.QkDim()), v = size_t(g.v_dim), head_size = (size_t(g.qk_nope_dim) + v) * size_t(g.kv_rank);
  std::vector<float> mixed;
  for (size_t h = 0; h < size_t(g.mla_heads); ++h) {
    const auto head_query = std::span(query).subspan(h * qk, qk);
    const auto expand = std::span(w.kv_b).subspan(h * head_size, head_size);
    const std::vector<double> head = path == AttentionPath::kAbsorbed
                                         ? detail::AbsorbedHead(g, head_query, expand, cache, tokens)
                                         : detail::DecompressedHead(g, head_query, expand, cache, tokens);
    for (size_t i = 0; i < v; ++i) mixed.push_back(float(head[i] * Sigmoid(gate[h * v + i])));
  }
  if (selected) *selected = std::move(tokens);
  return Multiply(w.o, mixed);
}

}  // namespace crucible::kimi_k3
