// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <span>

namespace crucible::nemochonk {
inline constexpr int kTreeDepth=5;
// A depth of three retains the four-row ABI limit. Deeper requests
// reserve two extra target rows, not two extra emitted tokens.
inline constexpr int TreeRows(int depth) { return 1+depth+(depth>3 ? 2 : 0); }

// The spine comes first. Up to two terminal siblings follow it. Both
// parents are on the spine, so every commit needs at most one row move.
struct TreeFork {
  int parent=-1, leaf=-1, second=-1;  // second is the parent of leaf+1
  bool operator==(const TreeFork&) const = default;
  bool Branched() const { return leaf>=0; }
  bool Lateral(int row) const { return Branched() && row>=leaf; }
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Parent(int row) const {
    return leaf<0 || row<leaf ? row-1 : row==leaf ? parent : second;
  }
  int Depth(int row) const { return Parent(row)+1; }
  int Child(std::span<const int> input,int row,int token) const {
    if (row+1<int(input.size()) && !Lateral(row+1) && input[row+1]==token) return row+1;
    if (row==parent && input[leaf]==token) return leaf;
    if (row==second && input[leaf+1]==token) return leaf+1;
    return -1;
  }
  // Dense attention indexes by logical rank. Replace the sibling's
  // missing ancestors with its own KV, then pad, never leave an inner hole.
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Key(int row,int rank) const {
    if (leaf<0 || row<leaf || rank<=Parent(row)) return rank;
    return rank==Parent(row)+1 ? row : -1;
  }
};

}  // namespace crucible::nemochonk
