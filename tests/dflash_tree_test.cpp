// SPDX-License-Identifier: Apache-2.0
#include "../engine/runtime/dflash_tree.h"
#include "../engine/runtime/dflash_accept.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible::dflash;

namespace {
std::mt19937 rng(70245);
int Pick(int n) { return int(rng() % n); }

void CheckTree(int n, int run) {
  Tree tree;
  std::vector<std::vector<int>> path{{0}};
  for (int r = 1; r < n; ++r) {
    const int p = run % 17 == 0 ? r - 1 : run % 19 == 0 ? 0 : Pick(r);
    tree.Add(p, 201818 + r);
    path.push_back(path[p]);
    path.back().push_back(r);
  }
  assert(tree.Valid());
  const auto paths = Layout(tree);
  for (int r = 0; r < n; ++r) {
    const int depth = int(path[r].size()) - 1;
    assert(paths.depth[r] == depth);
    uint32_t mask = 0;
    for (int j = 0; j <= depth; ++j) {
      mask |= uint32_t{1} << path[r][j];
      assert(paths.key[r][j] == path[r][j]);
      assert(tree.fork.Key(r, j) == path[r][j]);
    }
    assert(paths.mask[r] == mask);
    for (int k = 0; k < n; ++k) {
      const bool visible = std::find(path[r].begin(), path[r].end(), k) != path[r].end();
      assert(tree.fork.IsAncestor(k, r) == visible);
      assert(bool(paths.mask[r] & (uint32_t{1} << k)) == visible);
    }
    for (int lag = 1; lag <= 5; ++lag)
      assert(paths.History(r, lag) == (lag > depth ? depth - lag : path[r][depth - lag]));
  }

  // The independent serial target selects a random path, then misses every child.
  const int end = Pick(n);
  std::vector<int> serial;
  for (int row : path[end]) if (row) serial.push_back(tree.tokens[row]);
  serial.push_back(202047);
  const int limit = 1 + Pick(int(serial.size()));
  std::vector<int> emitted;
  int last = Walk(tree, [&](int row, int offset) {
    assert(row == path[end][offset]);
    return serial[offset];
  }, [&](int token, bool matched) {
    assert(matched == (emitted.size() + 1 < serial.size()));
    emitted.push_back(token);
    return int(emitted.size()) == limit;
  });
  assert(last == path[end][limit - 1]);
  assert(std::equal(emitted.begin(), emitted.end(), serial.begin(), serial.begin() + limit));

  // Compact in place. Commit into a wrapping KV ring and a two-row history.
  std::array<int, 32> staged;
  std::iota(staged.begin(), staged.end(), 100);
  const auto before = staged;
  paths.Compact(last, [&](int dst, int src) { staged[dst] = staged[src]; });
  std::array<int, 11> ring{}, golden{};
  std::array<int, 2> history{}, expected{};
  for (int j = 0; j < limit; ++j) {
    const int actual = staged[j], want = before[path[end][j]];
    assert(actual == want);
    ring[(run + j) % 11] = actual;
    golden[(run + j) % 11] = want;
    history = {history[1], actual};
    expected = {expected[1], want};
  }
  assert(ring == golden && history == expected);
  for (int j = limit; j < n; ++j) assert(staged[j] == before[j]);
}

void CheckPlanner() {
  std::array<int, 15> spine;
  std::array<int, 15 * 16> candidates;
  std::iota(candidates.begin(), candidates.end(), 201000);
  for (int j = 0; j < 15; ++j) spine[j] = candidates[j * 16 + 1];
  for (int n = 2; n <= 16; ++n) {
    const auto tree = Plan(201818, std::span(spine).first(n - 1), candidates, 16);
    assert(tree.Valid() && tree.count == std::min(32, 1 + (n - 1) * 16));
    for (int j = 1; j < n; ++j) assert(tree.tokens[j] == spine[j - 1]);
    for (int r = 1; r < tree.count; ++r)
      assert(tree.Child(tree.fork.Parent(r), tree.tokens[r]) == r);
  }
  Tree bad;
  bad.Add(1, 42);
  assert(!bad.Valid());
  try {
    (void)Layout(bad);
    assert(false);
  } catch (const std::invalid_argument&) {
  }
}

void CheckSampling() {
  // Measure the joint law at two levels. Include a residual that hits a sibling,
  // a zero-mass target, and tokens that have no support in the draft.
  constexpr int V = 5, trials = 100000;
  const int ids[] = {0, 2, 4};
  double max_tv = 0, max_chi = 0;
  // Repeated IDs do not define a valid sparse proposal with per-index q.
  const float mass[] = {.5f, .5f};
  const int repeated[] = {1, 1};
  std::vector<double> scratch;
  try {
    (void)RejectSample(mass, repeated, mass, 0, .5, .5, scratch);
    assert(false);
  } catch (const std::invalid_argument&) {
  }
  for (int run = 0; run < 16; ++run) {
    float p[V + 1][V], q[V + 1][3];
    auto fill = [](auto& a) {
      float sum = 0;
      for (auto& x : a) sum += x = float(1 + Pick(100));
      for (auto& x : a) x /= sum;
    };
    for (int i = 0; i <= V; ++i) {
      fill(p[i]); fill(q[i]);
      if (run % 2) { p[i][3] += p[i][2]; p[i][2] = 0; }
    }
    std::array<int, V * V> counts{};
    std::vector<double> residual;
    auto u = [] { return std::generate_canonical<double, 53>(rng); };
    Tree tree;
    for (int i = 0; i < V; ++i) tree.Add(0, i);
    for (int r = 1; r <= V; ++r) for (int i = 0; i < V; ++i) tree.Add(r, i);
    for (int t = 0; t < trials; ++t) {
      int pair = 0, draws = 0;
      Walk(tree, [&](int row, int) {
        const double draw = u();
        const int c = draw < q[row][0] ? 0 : draw < q[row][0] + q[row][1] ? 1 : 2;
        return RejectSample(p[row], ids, q[row], c, u(), u(), residual);
      }, [&](int token, bool matched) {
        assert(matched);
        pair = pair * V + token;
        return ++draws == 2;
      });
      ++counts[pair];
    }
    double tv = 0, chi = 0;
    for (int i = 0; i < V * V; ++i) {
      const double want = double(trials) * p[0][i / V] * p[i / V + 1][i % V];
      const double err = counts[i] - want;
      tv += std::abs(err) / (2 * trials);
      if (want) chi += err * err / want;
      else assert(counts[i] == 0);
    }
    max_tv = std::max(tv, max_tv);
    max_chi = std::max(chi, max_chi);
    assert(tv < .015 && chi < 70);
  }
  std::printf("16 joint laws x %d: max TV %.6f, max chi-square %.3f\n", trials, max_tv, max_chi);

  // M2 regressions: NaN/non-finite/out-of-range inputs fail closed; 1-ULP rounding falls back to p.
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const int pair_ids[] = {0, 1};
  const float valid_p[] = {0.5f, 0.5f};
  const float valid_q[] = {0.5f, 0.5f};
  auto expect_invalid = [&](auto fn) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  };
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, valid_q, 0, nan_d, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, valid_q, 0, 0.5, nan_d, scratch); });
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, valid_q, 0, -0.1, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, valid_q, 0, 0.5, 1.1, scratch); });
  const float q_nan[] = {0.5f, nan_f};
  const float q_inf[] = {inf_f, 0.5f};
  const float q_neg[] = {0.5f, -0.1f};
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, q_nan, 0, 0.9, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, q_inf, 0, 0.9, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(valid_p, pair_ids, q_neg, 0, 0.9, 0.5, scratch); });
  const float p_nan0[] = {nan_f, 0.5f};
  const float p_nan1[] = {0.5f, nan_f};
  const float p_neg[] = {0.5f, -0.1f};
  expect_invalid([&] { return RejectSample(p_nan0, pair_ids, valid_q, 0, 0.0, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(p_nan1, pair_ids, valid_q, 0, 0.0, 0.5, scratch); });
  expect_invalid([&] { return RejectSample(p_neg, pair_ids, valid_q, 0, 0.0, 0.5, scratch); });
  assert(!DFlashAcceptDraft(nan_f, 0.5f, 0.1));
  assert(!DFlashAcceptDraft(0.5f, nan_f, 0.1));
  assert(!DFlashAcceptDraft(0.5f, 0.5f, nan_d));

  // 1-ULP rounding: p[v] <= q(v) everywhere so residual is zero after rejecting u * q >= p.
  const float p_ulp[] = {std::nextafter(0.5f, 0.0f), std::nextafter(0.5f, 0.0f)};
  assert(RejectSample(p_ulp, pair_ids, valid_q, 0, 0.99999999, 0.25, scratch) == 0);
  assert(RejectSample(p_ulp, pair_ids, valid_q, 0, 0.99999999, 0.75, scratch) == 1);
  // Zero-mass candidate with 1-ULP rounded other entry must never emit the zero-mass token.
  const float p_zero_c[] = {0.0f, std::nextafter(1.0f, 0.0f)};
  const float q_dom[] = {1e-7f, 1.0f};
  assert(RejectSample(p_zero_c, pair_ids, q_dom, 0, 0.5, 0.0, scratch) == 1);
  assert(RejectSample(p_zero_c, pair_ids, q_dom, 0, 0.5, 1.0, scratch) == 1);
  // All-zero target distribution still fails closed with domain_error.
  const float p_all_zero[] = {0.0f, 0.0f};
  bool threw_domain = false;
  try {
    (void)RejectSample(p_all_zero, pair_ids, valid_q, 0, 0.5, 0.5, scratch);
  } catch (const std::domain_error&) {
    threw_domain = true;
  }
  assert(threw_domain);
}

void CheckCompactBounds() {
  Tree tree;
  tree.tokens[0] = 7;
  const auto paths = Layout(tree);
  for (int bad : {-1, kTreeRows}) {
    bool threw = false;
    try {
      paths.Compact(bad, [](int, int) {});
    } catch (const std::out_of_range&) {
      threw = true;
    }
    assert(threw);
  }
}
}  // namespace

int main() {
  for (int run = 0; run < 12000; ++run) CheckTree(1 + Pick(32), run);
  CheckPlanner();
  CheckSampling();
  CheckCompactBounds();
  std::puts("12000 rooted trees passed");
}
