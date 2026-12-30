// Prior outputs of one batch decoder. The decoder owns the tree on its serve thread.
#pragma once
#include "draft_policy.h"
#include "tenant.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace crucible {
// Each tenant has a compressed suffix tree. Paths stop after one context plus a draft,
// and never span outputs. The preferred child has the most visits (latest on ties).
class SuffixTree {
 public:
  static constexpr int kTenants = 16, kTokens = 4096, kContext = 32, kDraft = 16;
  struct Owner {
    StateTenant wire{}, effective{};
    bool operator==(const Owner&) const = default;
  };

  // Keep the local copy policy, including its stricter match threshold after a miss.
  std::vector<int> Lookup(const Owner& owner, const LookupIndex& history, int minimum, int depth,
                          int first = -1) const {
    if (depth < 2) return {};
    auto local = first < 0 ? history.StackedDraft(depth) : history.Continue(depth, first);
    if (!local.empty() || owner.wire == kLocalTenant) return local;
    std::array<int, kContext> tail;
    return Draft(owner, history.Tail(tail), std::max(minimum, history.StackedMin()), depth, first);
  }

  // Allocate lazily. Replace tenants in FIFO order. When a tenant fills its arena,
  // start its next generation with the last kTokens of this output.
  void Publish(const Owner& owner, std::span<const int> output) {
    if (owner.wire == kLocalTenant || output.size() < 3) return;
    output = output.last(std::min(output.size(), size_t(kTokens)));
    auto* tree = Find(owner);
    if (!tree) {
      auto& slot = tenants_[next_];
      if (!slot) slot = std::make_unique<Arena>();
      next_ = (next_ + 1) % kTenants;
      tree = slot.get();
      tree->Reset(owner);
    } else if (tree->used + output.size() > kTokens) {
      tree->Reset(owner);
    }
    const int start = tree->used;
    std::copy(output.begin(), output.end(), tree->tokens.begin() + start);
    tree->used += int(output.size());
    for (int i = start; i < tree->used; ++i) tree->Insert(i, std::min(i + kContext + kDraft, tree->used));
  }

  // Prefer the longest matching suffix that supplies a useful chain. A neural first
  // token, when present, constrains the first edge after the context.
  std::vector<int> Draft(const Owner& owner, std::span<const int> history, int minimum, int depth,
                         int first = -1) const {
    if (depth < 2) return {};
    const auto* tree = Find(owner);
    if (!tree) return {};
    const int limit = std::min(depth, kDraft);
    std::array<int, kDraft> tokens;
    for (int n = int(std::min(history.size(), size_t(kContext))); n >= std::max(minimum, 1); --n) {
      const int count = tree->Continue(history.last(size_t(n)), tokens, limit, first);
      if (count >= 2) return {tokens.begin(), tokens.begin() + count};
    }
    return {};
  }

  size_t MemoryBytes() const {
    size_t bytes = sizeof(*this);
    for (const auto& tree : tenants_) if (tree) bytes += sizeof(Arena);
    return bytes;
  }

 private:
  // One inserted suffix adds at most one split and one leaf. Node 0 is the root
  // and can never be a child. The edge table thus stays at most half full.
  using Id = uint16_t;
  static_assert(2 * kTokens <= UINT16_MAX);
  struct Node { Id begin, length, best, visits; };
  struct Edge { Id parent, child; };
  struct Arena {
    Owner owner;
    int used;
    Id count;
    std::array<int, kTokens> tokens;
    std::array<Node, 2 * kTokens + 1> nodes;
    std::array<Edge, 4 * kTokens> edges;

    void Reset(const Owner& key) {
      owner = key;
      used = count = 0;
      nodes[0] = {};
      edges.fill({});
    }
    size_t Slot(Id parent, int token) const {
      const uint32_t hash = (uint32_t(token) ^ (uint32_t(parent) * 0x9e3779b9u)) * 0x85ebca6bu;
      size_t pos = (hash ^ (hash >> 16)) % edges.size();
      while (const Id child = edges[pos].child) {
        if (edges[pos].parent == parent && tokens[nodes[child].begin] == token) break;
        pos = (pos + 1) % edges.size();
      }
      return pos;
    }
    void Insert(int pos, int end) {
      Id parent = 0;
      while (pos < end) {
        auto& edge = edges[Slot(parent, tokens[pos])];
        auto& best = nodes[parent].best;
        if (!edge.child) {
          edge = {parent, ++count};
          nodes[edge.child] = {Id(pos), Id(end - pos), 0, 0};
        } else {
          auto& old = nodes[edge.child];
          Id common = 1;
          while (common < old.length && pos + common < end && tokens[old.begin + common] == tokens[pos + common])
            ++common;
          if (common < old.length) {
            // Keep the old subtree under a new common prefix, including its visit count.
            const Id child = edge.child;
            edge.child = ++count;
            nodes[count] = {old.begin, common, child, old.visits};
            old.begin += common;
            old.length -= common;
            edges[Slot(count, tokens[old.begin])] = {count, child};
            if (best == child) best = count;
          }
        }
        auto& node = nodes[edge.child];
        if (++node.visits >= nodes[best].visits) best = edge.child;
        pos += node.length;
        parent = edge.child;
      }
    }
    int Continue(std::span<const int> context, std::array<int, kDraft>& out, int limit, int first) const {
      Id id = 0;
      int offset = 0;
      for (int token : context) {
        if (offset == nodes[id].length) {
          id = edges[Slot(id, token)].child;
          if (!id) return 0;
          offset = 0;
        }
        if (tokens[nodes[id].begin + offset++] != token) return 0;
      }
      int n = 0;
      while (n < limit) {
        if (offset == nodes[id].length) {
          id = n == 0 && first >= 0 ? edges[Slot(id, first)].child : nodes[id].best;
          if (!id) break;
          offset = 0;
        }
        const int token = tokens[nodes[id].begin + offset++];
        if (n == 0 && first >= 0 && first != token) return 0;
        out[n++] = token;
      }
      return n;
    }
  };
  Arena* Find(const Owner& owner) const {
    for (const auto& tree : tenants_) if (tree && tree->owner == owner) return tree.get();
    return nullptr;
  }
  std::array<std::unique_ptr<Arena>, kTenants> tenants_;
  size_t next_ = 0;
};
}  // namespace crucible
