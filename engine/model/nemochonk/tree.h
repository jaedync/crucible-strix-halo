#pragma once
#include "../../layers/keyed_noise.h"
#include "kernels/tree_layout.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace crucible::nemochonk {
// A draft and its target race with the same noise at each absolute position.
// Only the target draw can emit a token. A zero temperature disables the race.
struct Race {
  double temperature = 0, margin = 0;
  uint64_t seed = 0;
  // Only an unmodified greedy or compact min-p draw can skip logits.
  bool screen = false;
};
struct Packet {
  static constexpr int capacity = 1024;
  int count;
  struct Item { int id; float value; } items[capacity];
};

struct DraftPair {
  int first = -1, second = -1;
  float primary = 0, alternate = 0;
};

// The target shares the draft noise, so rank *perturbed* scores. Temper
// the race to estimate the chance of agreement, with less confidence at
// greater depth. Shift by the best score before exponentiating to avoid
// underflow/overflow at any temperature. The target sampler never uses these.
inline DraftPair RankDraft(const Packet& p, Race race, int position, int step) {
  if (p.count <= 0) return {};
  const int n = std::min(p.count, Packet::capacity);
  double peak = -INFINITY;
  for (int i = 0; i < n; ++i) peak = std::max(peak, double(p.items[i].value));
  struct Entry { int id = -1; double score = -INFINITY; } first, second;
  auto better = [](Entry a, Entry b) { return a.score > b.score || (a.score == b.score && a.id < b.id); };
  std::array<double, Packet::capacity> scores;
  for (int i = 0; i < n; ++i) {
    const auto [id, value] = p.items[i];
    double score = value - peak;
    if (race.temperature > 0) {
      const double u = sampling::KeyedUniform(race.seed, position, id);
      score = score / race.temperature - std::log(-std::log(u));
    }
    scores[i] = score;
    const Entry item{id, score};
    if (better(item, first)) { second = first; first = item; }
    else if (better(item, second)) second = item;
  }
  if (first.id < 0 || !std::isfinite(first.score)) return {};
  const double beta = std::max(0.25, 0.7 - 0.1 * step);
  const double best = first.score;
  double mass = 0;
  for (int i = 0; i < n; ++i) mass += std::exp(beta * (scores[i] - best));
  if (!(mass > 0)) return {};
  const double w1 = second.id >= 0 ? std::exp(beta * (second.score - best)) : 0.0;
  return {first.id, second.id, float(1.0 / mass), float(w1 / mass)};
}

struct TreeWindow {
  std::array<int, kTreeMaxRows> tokens{};
  int count = 1;
  TreeFork fork{};
  std::span<const int> Input() const { return {tokens.data(), size_t(count)}; }
  void Append(int id) { Add(count - 1, id); }
  void Add(int parent, int id) {
    if (parent != count - 1) fork.branched = true;
    fork.parent[count] = int8_t(parent);
    tokens[count++] = id;
  }
  void Split(int parent, int id) { Add(parent, id); }
  bool Valid() const {
    if (count < 1 || count > kTreeMaxRows || fork.parent[0] != -1) return false;
    for (int r = 1; r < count; ++r) {
      const int p = fork.Parent(r);
      if (p < 0 || p >= r) return false;
      if (!fork.Branched() && p != r - 1) return false;
      if (fork.Depth(r) > kTreeDepth) return false;
    }
    return true;
  }
};

// Score each candidate node by its unconditional path reach probability.
// A sibling reuses a draft score. Extending a chain also costs a draft pass.
template<class Propose>
TreeWindow PlanTree(int root, Propose propose, int depth = 3, int budget = 4) {
  TreeWindow w;
  w.tokens[0] = root;
  budget = std::min(budget, int(w.tokens.size()));
  depth = std::min({depth, kTreeDepth, budget - 1});
  if (depth < 1) return w;
  const auto a = propose(0, root);
  constexpr float first = .25f, extend = .45f, extra = .22f;
  if (a.first < 0 || a.primary < first) return w;
  w.Append(a.first);
  const auto b = depth >= 2 && a.primary >= extend ? propose(1, a.first) : DraftPair{};
  float path = a.primary * b.primary;
  if (b.first < 0 || path < extra) {
    if (w.count < budget && a.second >= 0 && a.alternate >= first) w.Split(0, a.second);
    return w;
  }
  w.Append(b.first);
  const float child = a.primary * b.alternate, side = std::max(a.alternate, child);
  for (int j = 2; j < depth && path >= extend; ++j) {
    const bool last = w.count + 1 == budget;
    if (last && path * .5f < side) break;
    const auto next = propose(j, w.tokens[w.count - 1]);
    path *= next.primary;
    if (next.first < 0 || path < extra || (last && path < side)) break;
    w.Append(next.first);
  }
  auto branch = [&](int parent) {
    const int tok = parent ? b.second : a.second;
    const float p = parent ? child : a.alternate;
    if (w.count < budget && tok >= 0 && p >= extra) w.Split(parent, tok);
  };
  const int best = child >= a.alternate;
  branch(best);
  if (depth >= 3) branch(1 - best);
  return w;
}

// Two-branch tree planner with batched step-1 drafting: when the root has a
// competitive alternate (d1_alt), step 1 drafts both d1 -> d2a and d1_alt -> d2b
// in one m=2 draft pass, allowing a true 2-branch subtree [r0->d1->d2->d3, r0->d1_alt->d2b]
// within the fast R<=6 verify budget.
template<class ProposeOne, class ProposePair>
TreeWindow PlanTree2(int root, ProposeOne propose_one, ProposePair propose_pair,
                     int depth = 3, int budget = 6, bool allow_pair = true) {
  TreeWindow w;
  w.tokens[0] = root;
  budget = std::min(budget, int(w.tokens.size()));
  depth = std::min({depth, kTreeDepth, budget - 1});
  if (depth < 1) return w;

  const auto a = propose_one(0, root);
  constexpr float kFirst = .25f, kExtend = .45f, kExtra = .22f, kExtraWide = .28f, kAltDraft = .26f;
  if (a.first < 0 || a.primary < kFirst) return w;
  w.Append(a.first);

  const bool want_b1 = depth >= 2 && a.primary >= kExtend;
  const bool want_b2 = allow_pair && want_b1 && budget >= 5 && a.second >= 0 && a.alternate >= kAltDraft;
  DraftPair b1{}, b2{};
  if (want_b2) {
    auto [p0, p1] = propose_pair(a.first, a.second);
    b1 = p0;
    b2 = p1;
  } else if (want_b1) {
    b1 = propose_one(1, a.first);
  }

  float path = a.primary * b1.primary;
  if (b1.first < 0 || path < kExtra) {
    if (w.count < budget && a.second >= 0 && a.alternate >= kFirst) {
      const int alt_row = w.count;
      w.Add(0, a.second);
      if (w.count < budget && want_b2 && b2.first >= 0 && a.alternate * b2.primary >= kExtra)
        w.Add(alt_row, b2.first);
    }
    return w;
  }
  w.Append(b1.first);

  const float p_alt1 = a.second >= 0 ? a.alternate : 0.f;
  const float p_alt2 = b1.second >= 0 ? a.primary * b1.alternate : 0.f;
  const float p_d2b = want_b2 && b2.first >= 0 ? a.alternate * b2.primary : 0.f;
  const float side = std::max(p_alt1, p_alt2);

  for (int j = 2; j < depth && path >= kExtend; ++j) {
    const bool last = w.count + 1 == budget;
    if (last && path * .5f < side) break;
    // Above R=6 (R=7,8), require a strong continuation to clear the wider pass cost.
    const float floor = w.count >= 6 ? .34f : (w.count >= 4 ? kExtraWide : kExtra);
    const auto next = propose_one(j, w.tokens[w.count - 1]);
    path *= next.primary;
    if (next.first < 0 || path < floor || (last && path < side)) break;
    w.Append(next.first);
  }

  // Attach lateral branches up to R <= min(budget, 6) (or budget for depth > 3 when very strong).
  const int branch_cap = std::min(budget, depth > 3 ? budget : 6);
  auto bar = [&]() { return w.count >= 6 ? .34f : (w.count >= 4 ? kExtraWide : kExtra); };
  int alt1_row = -1;
  auto try_alt1 = [&]() {
    if (alt1_row < 0 && w.count < branch_cap && a.second >= 0 && p_alt1 >= bar()) {
      alt1_row = w.count;
      w.Add(0, a.second);
    }
  };
  auto try_alt2 = [&]() {
    if (w.count < branch_cap && b1.second >= 0 && p_alt2 >= bar()) w.Add(1, b1.second);
  };
  auto try_d2b = [&]() {
    if (alt1_row >= 0 && w.count < branch_cap && want_b2 && b2.first >= 0 && p_d2b >= bar())
      w.Add(alt1_row, b2.first);
  };

  if (p_alt1 >= p_alt2) {
    try_alt1();
    if (p_d2b >= p_alt2) { try_d2b(); try_alt2(); }
    else { try_alt2(); try_d2b(); }
  } else {
    try_alt2();
    try_alt1();
    try_d2b();
  }
  return w;
}
}  // namespace crucible::nemochonk
