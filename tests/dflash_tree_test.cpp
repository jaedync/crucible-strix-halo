// SPDX-License-Identifier: Apache-2.0
#include "../engine/runtime/dflash_tree.h"
#include "../engine/runtime/dflash_accept.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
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
}
}  // namespace

int main() {
  for (int run = 0; run < 12000; ++run) CheckTree(1 + Pick(32), run);
  CheckPlanner();
  CheckSampling();
  std::puts("12000 rooted trees passed");
}
