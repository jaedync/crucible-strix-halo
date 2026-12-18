// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <span>

namespace crucible::nemochonk {
inline constexpr int kTreeDepth = 5;
inline constexpr int kTreeMaxRows = 8;
// Depth 3..5 can reserve up to two extra branch rows (up to 6 rows at depth 3,
// staying inside the R<=6 specialized fused decode and head screen paths).
inline constexpr int TreeRows(int depth) {
  return depth <= 0 ? 1 : (depth <= 2 ? 1 + depth : std::min(kTreeMaxRows, 1 + depth + 2));
}

// General rooted verification tree over up to 8 nodes in topological order:
// parent[0] == -1, and for 1 <= r < count, parent[r] in [0, r - 1] (or -1 for
// independent draft siblings sharing the same prefix).
struct TreeFork {
  int8_t parent[kTreeMaxRows] = {-1, 0, 1, 2, 3, 4, 5, 6};
  bool branched = false;

  constexpr TreeFork() = default;
  // Construct a legacy spine+1..2-leaf fork: spine [0..leaf-1], leaf attaches
  // to p0, and optional leaf+1 attaches to p1.
  static constexpr TreeFork Legacy(int p0, int leaf, int p1 = -1) {
    TreeFork f;
    f.branched = leaf >= 0;
    if (leaf >= 0 && leaf < kTreeMaxRows) {
      f.parent[leaf] = int8_t(p0);
      if (p1 >= 0 && leaf + 1 < kTreeMaxRows) f.parent[leaf + 1] = int8_t(p1);
    }
    return f;
  }
  // Construct a sibling mask for batched draft attention: every row is an
  // independent child of the prefix [0..pos-1] and attends only to itself.
  static constexpr TreeFork Siblings() {
    TreeFork f;
    f.branched = true;
    for (int i = 0; i < kTreeMaxRows; ++i) f.parent[i] = -1;
    return f;
  }

  bool operator==(const TreeFork&) const = default;
  bool Branched() const { return branched; }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Parent(int row) const {
    return (row >= 0 && row < kTreeMaxRows) ? int(parent[row]) : -1;
  }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Depth(int row) const {
    if (!branched) return row;
    int d = 0;
    for (int cur = row; cur >= 0 && d < kTreeMaxRows; cur = Parent(cur)) {
      if (Parent(cur) < 0) break;
      ++d;
    }
    return d;
  }

  bool Lateral(int row) const { return branched && Depth(row) != row; }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Path(int row, int8_t (&out)[kTreeMaxRows]) const {
    const int d = std::min(Depth(row), kTreeMaxRows - 1);
    int cur = row;
    for (int i = d; i >= 0; --i) {
      out[i] = int8_t(cur);
      cur = Parent(cur);
    }
    return d;
  }

  int Child(std::span<const int> input, int row, int token) const {
    for (int r = row + 1; r < int(input.size()); ++r) {
      if (Parent(r) == row && input[r] == token) return r;
    }
    return -1;
  }

  // Dense attention indexes by logical rank. Return the ancestor physical row
  // at window rank (0..Depth(row)), or -1 past Depth(row) with no inner holes.
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Key(int row, int rank) const {
    if (!branched || rank < 0) return rank;
    const int d = Depth(row);
    if (rank > d) return -1;
    int cur = row;
    for (int step = d - rank; step > 0; --step) cur = Parent(cur);
    return cur;
  }

#ifdef __HIPCC__
  __host__ __device__
#endif
  bool IsAncestor(int cand, int row) const {
    if (cand < 0 || cand > row) return false;
    if (!branched) return true;
    int cur = row;
    for (int step = 0; step < kTreeMaxRows && cur >= cand; ++step) {
      if (cur == cand) return true;
      cur = Parent(cur);
    }
    return false;
  }

  // Conv1d history slot indices in snap_hist[0..9] AFTER processing node u:
  // snap_hist[0] = pre-window middle, snap_hist[1] = pre-window latest,
  // snap_hist[k + 2] = raw QKV of node k.
#ifdef __HIPCC__
  __host__ __device__
#endif
  void HistorySlots(int u, int& h0, int& h1, int& h2) const {
    h2 = u + 2;
    const int p1 = Parent(u);
    h1 = p1 >= 0 ? p1 + 2 : 1;
    const int p2 = p1 >= 0 ? Parent(p1) : -1;
    h0 = p2 >= 0 ? p2 + 2 : (p1 >= 0 ? 1 : 0);
  }
};

}  // namespace crucible::nemochonk
