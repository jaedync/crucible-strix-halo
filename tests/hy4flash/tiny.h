#pragma once

#include "../../engine/model/hy4flash/dfly2.h"

#include <random>

namespace crucible::hy4flash::test {

// Small projection widths, real layer schedule, Engram row format, rank and draft depth.
struct Tiny {
  std::mt19937 rng;
  static constexpr int d = 8, vocab = 17;
  explicit Tiny(unsigned seed) : rng(seed) {}

  Vec Random(int n, float amplitude = 1) {
    Vec a(n);
    for (float& x : a) x = float(int(rng() % 2049) - 1024) * (amplitude / 1024);
    return a;
  }
  Rows Batch(int n, int width) {
    Rows rows;
    for (int i = 0; i < n; ++i) rows.push_back(Random(width));
    return rows;
  }
  Matrix Mat(int in, int out) { return {in, out, Random(in * out, 1.f / std::sqrt(float(in))), {}}; }
  Vec Gain(int n = d) { return Vec(n, 1.f); }
  Mlp Feed(int in, int mid, int out) { return {Mat(in, mid), Mat(in, mid), Mat(mid, out)}; }
  LatentMoE MoE(int experts = 8, int top = 2) {
    LatentMoE m{Mat(d, experts), Mat(d, 4), Mat(4, d), Random(experts, 0.25f), Feed(d, 4, d), {}, top};
    for (int i = 0; i < experts; ++i) m.experts.push_back(Feed(4, 4, 4));
    return m;
  }
  HyperConnection HC(int outputs = 8) {
    return {Mat(4 * d, outputs), Random(outputs), Random(outputs / 4)};
  }
  Sandwich Norms() { return {HC(), Gain(), Gain()}; }
  EngramMix Memory() {
    EngramMix w;
    w.head_norm.fill(Gain(kChannels));
    w.key = Mat(kEngramHeads * kChannels, 4 * d);
    w.value = Mat(kEngramHeads * kChannels, d);
    w.key_bias = Random(4 * d);
    w.value_bias = Random(d);
    w.gamma = Gain();
    w.norm_key.fill(Gain());
    w.norm_query.fill(Gain());
    for (auto& b : w.branch) b = Random(d);
    return w;
  }
  Mla Attention(int heads = 2) {
    return {heads, 4, 2, 4, Mat(d, 4), Mat(4, 6 * heads), Mat(d, 6), Mat(4, 8 * heads),
            Mat(d, heads * 4), Mat(heads * 4, d), Gain(4), Gain(4), Random(heads)};
  }
  CompressedIndexer Indexer() {
    return {Mat(d, 4), Mat(4, 4), Mat(4, 4), Mat(4, 8), Mat(d, 2), Gain(4), Gain(4), Batch(4, 4), 2};
  }
  DFly2 Draft() {
    DFly2 draft;
    draft.mask = vocab - 1;
    draft.final_norm = Gain();
    draft.fusion = {Gain(), Gain(), Mat(d * 2, d), {Random(d), Random(d), Random(d)}};
    for (auto& layer : draft.layers) layer = {Gain(), Gain(), Gain(), Attention(), Feed(d, d * 3, d)};
    draft.correction = {Gain(), Gain(), Feed(d * 2, d, kRank), Mat(kRank, vocab),
                        {1.f, 2.f, -1.f, 0.5f, 1.25f, 1.f, 0.25f}, Random(d + kRank), 0.15f};
    return draft;
  }
  Target Model() {
    Target model;
    model.embedding = Batch(vocab, d);
    model.head = HC(4);
    model.norm = Gain();
    model.lm_head = Mat(d, vocab);
    for (int i = 0; i < kLayers; ++i) {
      auto& l = model.layers[i];
      l.attention = Norms();
      l.feed_forward = Norms();
      l.mla = Attention(Sparse(i) ? 2 : 4);
      if (Sparse(i)) l.indexer = Indexer();
      if (i) l.mlp = MoE();
      else l.mlp = Feed(d, d * 4, d);
    }
    for (int i : kEngramLayers) model.layers[i].engram = Memory();
    model.lookup = [](size_t slot, TokenWindow w) {
      EngramRows rows;
      std::mt19937 gen(unsigned(slot * 101 + w[0] + w[1] * 17 + w[2] * 289));
      for (auto& row : rows) for (auto& v : row) v = float(int(gen() % 17) - 8) / 8.f;
      return rows;
    };
    return model;
  }
};

}  // namespace crucible::hy4flash::test
