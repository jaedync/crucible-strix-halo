// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace crucible::dflash {
// One WMMA tile for a linear block, two for a tree including the anchor.
inline constexpr int kBlockRows = 16;
inline constexpr int kTreeRows = 2 * kBlockRows;

// General rooted verification tree in topological order:
// parent[0] == -1, and for 1 <= r < count, parent[r] in [0, r - 1] (or -1 for
// independent draft siblings sharing the same prefix).
template<int Rows>
struct TreeFork {
  static_assert(Rows > 0 && Rows <= 32);
  int8_t parent[Rows]{};
  bool branched = false;

  constexpr TreeFork() {
    for (int i = 0; i < Rows; ++i) parent[i] = int8_t(i - 1);
  }
  // Construct a legacy spine+1..2-leaf fork: spine [0..leaf-1], leaf attaches
  // to p0, and optional leaf+1 attaches to p1.
  static constexpr TreeFork Legacy(int p0, int leaf, int p1 = -1) {
    TreeFork f;
    f.branched = leaf >= 0;
    if (leaf >= 0 && leaf < Rows) {
      f.parent[leaf] = int8_t(p0);
      if (p1 >= 0 && leaf + 1 < Rows) f.parent[leaf + 1] = int8_t(p1);
    }
    return f;
  }
  // Construct a sibling mask for batched draft attention: every row is an
  // independent child of the prefix [0..pos-1] and attends only to itself.
  static constexpr TreeFork Siblings() {
    TreeFork f;
    f.branched = true;
    for (int i = 0; i < Rows; ++i) f.parent[i] = -1;
    return f;
  }

  bool operator==(const TreeFork&) const = default;
  bool Branched() const { return branched; }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Parent(int row) const {
    return (row >= 0 && row < Rows) ? int(parent[row]) : -1;
  }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Depth(int row) const {
    if (!branched) return row;
    int d = 0;
    for (int cur = row; cur >= 0 && d < Rows; cur = Parent(cur)) {
      if (Parent(cur) < 0) break;
      ++d;
    }
    return d;
  }

  bool Lateral(int row) const { return branched && Depth(row) != row; }

#ifdef __HIPCC__
  __host__ __device__
#endif
  int Path(int row, int8_t (&out)[Rows]) const {
    const int d = std::min(Depth(row), Rows - 1);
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
    for (int step = 0; step < Rows && cur >= cand; ++step) {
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

template<int Rows, int MaxDepth>
struct TreeWindow {
  std::array<int, Rows> tokens{};
  int count = 1;
  TreeFork<Rows> fork{};
  std::span<const int> Inputs() const { return {tokens.data(), size_t(count)}; }
  int Child(int row, int token) const { return fork.Child(Inputs(), row, token); }
  void Append(int id) { Add(count - 1, id); }
  void Add(int parent, int id) {
    if (count >= Rows) throw std::length_error("draft tree exceeds row budget");
    if (parent != count - 1) fork.branched = true;
    fork.parent[count] = int8_t(parent);
    tokens[count++] = id;
  }
  void Split(int parent, int id) { Add(parent, id); }
  bool Valid() const {
    if (count < 1 || count > Rows || fork.parent[0] != -1) return false;
    for (int r = 1; r < count; ++r) {
      const int p = fork.Parent(r);
      if (p < 0 || p >= r) return false;
      if (!fork.Branched() && p != r - 1) return false;
      if (fork.Depth(r) > MaxDepth) return false;
    }
    return true;
  }
};

using Tree = TreeWindow<kTreeRows, kTreeRows - 1>;

// Only the tree pass uploads this table. Logical rank keeps attention reductions
// in serial order and negative history indices refer to the pre-window ring.
struct TreePaths {
  uint32_t mask[kTreeRows]{};
  int8_t depth[kTreeRows]{};
  int8_t key[kTreeRows][kTreeRows]{};

#ifdef __HIPCC__
  __host__ __device__
#endif
  int History(int row, int lag) const {
    const int rank = depth[row] - lag;
    return rank < 0 ? rank : key[row][rank];
  }

  // Ancestors precede children, so ascending copies cannot overwrite a later source.
  template<class Copy>
  void Compact(int row, Copy copy) const {
    if (row < 0 || row >= kTreeRows) throw std::out_of_range("tree compaction row out of range");
    for (int j = 1; j <= depth[row]; ++j)
      if (key[row][j] != j) copy(j, key[row][j]);
  }
};

inline TreePaths Layout(const Tree& tree) {
  if (tree.count < 1 || tree.count > kTreeRows || tree.fork.Parent(0) != -1)
    throw std::invalid_argument("invalid verification tree root or size");
  TreePaths out;
  out.mask[0] = 1;
  for (int r = 1; r < tree.count; ++r) {
    const int p = tree.fork.Parent(r);
    if (p < 0 || p >= r) throw std::invalid_argument("verification parent must precede child");
    const int depth = out.depth[p] + 1;
    out.depth[r] = int8_t(depth);
    std::copy_n(out.key[p], depth, out.key[r]);
    out.key[r][depth] = int8_t(r);
    out.mask[r] = (uint32_t{1} << r) | out.mask[p];
  }
  return out;
}

// Keep the selector's walk. Spend spare rows on alternatives in candidate
// rank order across depths. A sibling never changes the proposal on the spine.
inline Tree Plan(int anchor, std::span<const int> spine, std::span<const int> candidates, int k) {
  if (spine.size() >= kBlockRows || k < 1 || candidates.size() / size_t(k) < spine.size())
    throw std::invalid_argument("invalid DFlash candidate shape");
  Tree tree;
  tree.tokens[0] = anchor;
  for (int id : spine) tree.Append(id);
  for (int c = 0; c < k && tree.count < kTreeRows; ++c) {
    for (int j = 0; j < int(spine.size()) && tree.count < kTreeRows; ++j) {
      const int id = candidates[size_t(j) * k + c];
      if (id >= 0 && tree.Child(j, id) < 0) tree.Split(j, id);
    }
  }
  return tree;
}
}  // namespace crucible::dflash
