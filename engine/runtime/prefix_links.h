// Links from each state of an index to the longest other state that is a prefix of it.
//
// A cache scans its states for "is this key a prefix of that key". Two states of one conversation share up to all of
// their tokens, so each answer can cost a compare of a whole key. The links hold these answers. The prefixes of a state
// are the chain of its links, because two prefixes of one key are prefixes of each other. Each link comes from an exact
// compare of the tokens: there is no hash, so no false match.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace crucible {

// Whether `prefix` starts `longer`. The last tokens go first: conversations that share a long system prompt differ
// there, so the compare ends early.
inline bool IsTokenPrefix(std::span<const int> prefix, std::span<const int> longer) {
  if (prefix.size() > longer.size()) return false;
  constexpr size_t kFirst = 8, kBlock = 1024;
  size_t block = kFirst;
  for (size_t end = prefix.size(); end;) {
    const size_t n = std::min(end, block);
    if (std::memcmp(prefix.data() + end - n, longer.data() + end - n, n * sizeof(int)) != 0) return false;
    end -= n;
    block = kBlock;
  }
  return true;
}

// The number of tokens that `a` and `b` share from the start.
inline size_t CommonPrefix(std::span<const int> a, std::span<const int> b) {
  const size_t limit = std::min(a.size(), b.size());
  size_t shared = 0;
  // Whole blocks go to memcmp. The small blocks then find the place of the first difference in a few steps.
  for (const size_t block : {size_t(1024), size_t(32)})
    while (limit - shared >= block && !std::memcmp(a.data() + shared, b.data() + shared, block * sizeof(int)))
      shared += block;
  while (shared < limit && a[shared] == b[shared]) ++shared;
  return shared;
}

// The link of a state in an index. It belongs to that place: a copy of the state has no link.
template<class Node>
class PrefixLink {
 public:
  PrefixLink() = default;
  PrefixLink(const PrefixLink&) noexcept {}
  PrefixLink& operator=(const PrefixLink&) noexcept { node_ = nullptr; return *this; }
  const Node* Get() const noexcept { return node_; }
  void Set(const Node* node) noexcept { node_ = node; }

 private:
  const Node* node_ = nullptr;
};

// The operations on the links of one index. `Node` has a member `PrefixLink<Node> prefix` and keeps its address and its
// key while it is in the index, and no two nodes have the same key and group.
//   Traits::Key(node)            the tokens
//   Traits::SameGroup(node, g)   whether a node can match a query of the group `g` (its policy)
//   Traits::Group(node)          the group of a node
// `each(visit)` calls visit(node) for every node of the index. No operation allocates.
template<class Node, class Traits>
struct PrefixLinks {
  // Whether `prefix` is a proper prefix of `longer`. Both are in the index.
  static bool Extends(const Node& longer, const Node& prefix) noexcept {
    const size_t size = Traits::Key(prefix).size();
    if (size >= Traits::Key(longer).size()) return false;
    return Reaches(longer.prefix.Get(), &prefix, size);
  }
  // Whether `node` is in the chain that starts at `from` (it can be `from`).
  static bool OnChain(const Node* from, const Node& node) noexcept {
    return Reaches(from, &node, Traits::Key(node).size());
  }

  // The longest node of the group with at most `limit` tokens that starts `key`, or null. The other nodes that start
  // `key` are its chain.
  template<class Each, class Group>
  static const Node* Longest(Each&& each, std::span<const int> key, const Group& group, size_t limit) {
    const Node* best = nullptr;
    size_t covered = 0;
    limit = std::min(limit, key.size());
    each([&](const Node& node) {
      const std::span<const int> tokens = Traits::Key(node);
      if (tokens.size() > limit || (best && tokens.size() <= covered) || !Traits::SameGroup(node, group)) return;
      // A longer match extends the best one, so the best one is on its chain, and only the tokens after it are open.
      if (best && !Reaches(node.prefix.Get(), best, covered)) return;
      if (!IsTokenPrefix(tokens.subspan(covered), key.subspan(covered))) return;
      best = &node;
      covered = tokens.size();
    });
    return best;
  }

  // Links a node that is new in the index.
  template<class Each>
  static void LinkNode(Each&& each, Node& node) {
    const std::span<const int> key = Traits::Key(node);
    const Node* const below = key.empty() ? nullptr : Longest(each, key, Traits::Group(node), key.size() - 1);
    const size_t covered = below ? Traits::Key(*below).size() : 0;
    node.prefix.Set(below);
    // A node that extends this one extended `below` before, with nothing between.
    each([&](Node& other) {
      if (&other == &node || other.prefix.Get() != below) return;
      const std::span<const int> tokens = Traits::Key(other);
      if (tokens.size() > key.size() && Traits::SameGroup(other, Traits::Group(node)) &&
          IsTokenPrefix(key.subspan(covered), tokens.subspan(covered)))
        other.prefix.Set(&node);
    });
  }

  // Takes a node out of the links. Call it before the node leaves the index.
  template<class Each>
  static void UnlinkNode(Each&& each, Node& node) {
    const Node* const below = node.prefix.Get();
    each([&](Node& other) {
      if (other.prefix.Get() == &node) other.prefix.Set(below);
    });
    node.prefix.Set(nullptr);
  }

  // Whether a node of the index extends `node`.
  template<class Each>
  static bool Extended(Each&& each, const Node& node) {
    bool extended = false;
    each([&](const Node& other) { extended |= other.prefix.Get() == &node; });
    return extended;
  }

 private:
  static bool Reaches(const Node* from, const Node* node, size_t size) noexcept {
    // The lengths fall along a chain.
    while (from && from != node && Traits::Key(*from).size() > size) from = from->prefix.Get();
    return from == node;
  }
};

}  // namespace crucible
