#pragma once

#include "latent_moe.h"

namespace crucible::hy4flash {

// Text positions agree on all three M-RoPE axes. The rotary pairs occupy the trailing channels.
inline void Rotate(std::span<float> tail, int position, double theta) {
  Require(tail.size() % 2 == 0, "RoPE pairs");
  for (size_t i = 0; i < tail.size(); i += 2) {
    const double phase = position * std::pow(theta, -double(i) / double(tail.size()));
    const float c = float(std::cos(phase)), s = float(std::sin(phase));
    const float a = tail[i], b = tail[i + 1];
    tail[i] = c * a - s * b;
    tail[i + 1] = s * a + c * b;
  }
}

inline void RotateHeads(Vec& q, int heads, int rope, int pos, double theta) {
  Require(heads > 0 && q.size() % heads == 0 && q.size() / heads >= size_t(rope), "RoPE heads");
  for (int i = 1; i <= heads; ++i) Rotate(std::span(q).subspan(q.size() / heads * i - rope, rope), pos, theta);
}

inline Vec Softmax(View x) {
  Require(!x.empty(), "softmax scores");
  const auto maximum = *std::max_element(x.begin(), x.end());
  Vec weights;
  for (float s : x) weights.push_back(std::exp(s - maximum));
  const float sum = Sum(weights);
  for (auto& w : weights) w /= sum;
  return weights;
}

inline Vec PoolGroup(const Rows& values, const Rows& logits, const Rows& ape) {
  Vec pooled(values.at(0).size());
  for (size_t d = 0; d < pooled.size(); ++d) {
    std::array<float, kGroup> scores;
    for (int i = 0; i < kGroup; ++i) scores[i] = logits.at(i).at(d) + ape.at(i).at(d);
    const auto weights = Softmax(scores);
    for (int i = 0; i < kGroup; ++i) pooled[d] += weights[i] * values.at(i).at(d);
  }
  return pooled;
}

inline float IndexScore(View q, View key, View weights) {
  const size_t d = key.size();
  Require(!q.empty() && q.size() == d * weights.size(), "index heads");
  float score = 0;
  for (size_t i = 0; i < weights.size(); ++i)
    score += weights[i] * std::max(0.f, Dot(q.subspan(i * d, d), key));
  return score / std::sqrt(float(q.size()));
}

inline std::vector<int> SelectGroups(View scores, int pos, int budget = kGroups) {
  Require(pos >= 0 && budget > 0 && size_t(pos / kGroup) <= scores.size(), "index history");
  const int own = pos / kGroup;
  auto groups = TopIds(scores.first(own), std::min(own, budget - 1));
  std::vector<int> tokens;
  for (int g : groups) {
    for (int j = 0; j < kGroup; ++j) tokens.push_back(g * kGroup + j);
  }
  // Even at a group boundary the current group owns one slot, and competes only on the next token.
  for (int j = own * kGroup; j <= pos; ++j) tokens.push_back(j);
  return tokens;
}

inline std::vector<int> Sliding(int pos) {
  std::vector<int> ids(std::min(pos + 1, kWindow));
  std::iota(ids.begin(), ids.end(), pos + 1 - int(ids.size()));
  return ids;
}

struct IndexState {
  Rows tail, groups;
};

struct CompressedIndexer {
  Matrix token_key, key_gate, key_value, query, head_weight;
  Vec token_norm, key_norm;
  Rows ape;
  int budget = kGroups;

  Vec Compress(const Rows& tail, int start, int rope) const {
    Rows values, gates;
    for (const auto& key : tail) {
      values.push_back(key_value(key));
      gates.push_back(key_gate(key));
    }
    auto pooled = Norm(PoolGroup(values, gates, ape), key_norm);
    RotateHeads(pooled, 1, rope, start, 1e7);
    return pooled;
  }

  std::vector<int> Select(View x, View q_resid, int pos, int rope, IndexState& cache) const {
    const auto weights = head_weight(x);
    auto q = query(q_resid);
    RotateHeads(q, int(weights.size()), rope, pos, 1e7);
    Vec scores;
    for (const auto& group : cache.groups) scores.push_back(IndexScore(q, group, weights));
    auto ids = SelectGroups(scores, pos, budget);
    cache.tail.push_back(Norm(token_key(x), token_norm));
    if (cache.tail.size() == kGroup) {
      cache.groups.push_back(Compress(cache.tail, pos - kGroup + 1, rope));
      cache.tail.clear();
    }
    return ids;
  }
};

struct MlaRow {
  Vec latent, rotary;
};
struct LayerCache {
  std::vector<MlaRow> kv;
  IndexState index;
  std::vector<int> selected;
};

struct Mla {
  int heads, nope, rope, value_dim;
  Matrix qa, qb, kva, kvb, gate, output;
  Vec q_norm, kv_norm, sinks;

  MlaRow ProjectKv(View x, int pos, double theta) const {
    const auto raw = kva(x);
    Require(raw.size() == kv_norm.size() + rope, "KV-A");
    MlaRow row{Norm(View(raw).first(kv_norm.size()), kv_norm), Vec(raw.end() - rope, raw.end())};
    Rotate(row.rotary, pos, theta);
    return row;
  }

  // Expand selected keys only. This order is independent of the GPU's absorbed dot product.
  Vec Attend(View q, View gates, const LayerCache& cache, const LayerCache* target = nullptr) const {
    const size_t past = target ? target->kv.size() : 0;
    const auto kv = [&](size_t i) -> const MlaRow& {
      return i < past ? target->kv.at(i) : cache.kv.at(i - past);
    };
    const int d = nope + rope;
    Require(q.size() == size_t(heads * d) && gates.size() == size_t(heads * value_dim) &&
            kvb.out == heads * (nope + value_dim), "MLA");
    Rows expanded;
    for (int i : cache.selected) expanded.push_back(kvb(kv(i).latent));
    Vec y(gates.size());
    for (int h = 0; h < heads; ++h) {
      const int base = h * (nope + value_dim);
      Vec scores;
      for (size_t j = 0; j < expanded.size(); ++j) {
        float dot = Dot(q.subspan(h * d, nope), View(expanded[j]).subspan(base, nope));
        dot += Dot(q.subspan(h * d + nope, rope), kv(cache.selected[j]).rotary);
        scores.push_back(dot / std::sqrt(float(d)));
      }
      scores.push_back(sinks.at(h));  // denominator only: the sink has value zero
      const auto probs = Softmax(scores);
      for (int v = 0; v < value_dim; ++v) {
        float sum = 0;
        for (size_t j = 0; j < expanded.size(); ++j) sum += probs[j] * expanded[j][base + nope + v];
        y[h * value_dim + v] = sum * Sigmoid(gates[h * value_dim + v]);
      }
    }
    return y;
  }

  Vec Apply(View x, LayerCache& cache, const CompressedIndexer* indexer, const LayerCache* draft = nullptr) const {
    const int pos = int(cache.kv.size() + (draft ? draft->kv.size() : 0));
    const double theta = (indexer || draft) ? 1e7 : 1e4;
    const auto residual = Norm(qa(x), q_norm);
    auto q = qb(residual);
    RotateHeads(q, heads, rope, pos, theta);
    cache.kv.push_back(ProjectKv(x, pos, theta));
    if (draft) cache.selected.push_back(pos);
    else cache.selected = indexer ? indexer->Select(x, residual, pos, rope, cache.index) : Sliding(pos);
    return output(Attend(q, gate(x), cache, draft));
  }
};

}  // namespace crucible::hy4flash
