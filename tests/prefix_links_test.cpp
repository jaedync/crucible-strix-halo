// The prefix links of an index (engine/runtime/prefix_links.h) against the full scans that they replace: random states
// enter and leave, and after each step every answer equals the answer of a compare with every state.
#include "../engine/runtime/conversation_cache.h"
#include "../engine/runtime/prefix_links.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

using namespace crucible;

namespace {

bool Starts(std::span<const int> prefix, std::span<const int> longer) {
  return prefix.size() <= longer.size() && std::equal(prefix.begin(), prefix.end(), longer.begin());
}

void PrefixCompareFindsEachDifference() {
  for (const size_t size : {0u, 1u, 7u, 8u, 9u, 1031u, 1032u, 1033u, 3000u}) {
    std::vector<int> longer(size + 5);
    for (size_t i = 0; i < longer.size(); ++i) longer[i] = int(i * 7);
    std::vector<int> prefix(longer.begin(), longer.begin() + size);
    assert(IsTokenPrefix(prefix, longer) && IsTokenPrefix(prefix, prefix));
    if (size) assert(!IsTokenPrefix(longer, prefix));
    longer.back() ^= 1;  // past the prefix
    assert(IsTokenPrefix(prefix, longer));
    for (size_t i = 0; i < size; i += 1 + size / 97) {
      prefix[i] ^= 1;
      assert(!IsTokenPrefix(prefix, longer));
      prefix[i] ^= 1;
    }
  }
}

struct Node {
  std::vector<int> key;
  int group = 0;
  PrefixLink<Node> prefix{};
};
struct Traits {
  static std::span<const int> Key(const Node& node) { return node.key; }
  static int Group(const Node& node) { return node.group; }
  static bool SameGroup(const Node& node, int group) { return node.group == group; }
};
using Links = PrefixLinks<Node, Traits>;

// Few tokens and short keys, so that most keys are a prefix of another key.
std::vector<int> RandomKey(std::mt19937& random, size_t longest) {
  std::vector<int> key(random() % (longest + 1));
  for (int& token : key) token = random() % 6 ? 1 : 2;
  return key;
}

bool BranchOf(const Node& longer, const Node& prefix) {
  return longer.group == prefix.group && longer.key.size() > prefix.key.size() && Starts(prefix.key, longer.key);
}

void CheckLinks(const std::list<Node>& nodes) {
  for (const Node& node : nodes) {
    const Node* below = nullptr;
    bool extended = false;
    for (const Node& other : nodes) {
      const bool extends = BranchOf(node, other);
      assert(Links::Extends(node, other) == extends);
      assert(Links::OnChain(&node, other) == (extends || &other == &node));
      if (extends && (!below || other.key.size() > below->key.size())) below = &other;
      extended |= BranchOf(other, node);
    }
    assert(node.prefix.Get() == below);
    const auto each = [&](auto visit) { for (const Node& other : nodes) visit(other); };
    assert(Links::Extended(each, node) == extended);
  }
}

void LinksEqualFullScans(uint32_t seed) {
  std::mt19937 random(seed);
  std::list<Node> nodes;
  const auto each = [&](auto visit) { for (Node& node : nodes) visit(node); };
  for (int step = 0; step < 150; ++step) {
    if (!nodes.empty() && random() % 3 == 0) {
      const auto gone = std::next(nodes.begin(), long(random() % nodes.size()));
      Links::UnlinkNode(each, *gone);
      nodes.erase(gone);
    } else {
      Node node{RandomKey(random, 12), int(random() % 2)};
      const bool known = std::any_of(nodes.begin(), nodes.end(), [&](const Node& other) {
        return other.group == node.group && other.key == node.key;
      });
      if (known) continue;
      // The place in the index does not matter.
      const auto at = nodes.insert(std::next(nodes.begin(), long(random() % (nodes.size() + 1))), node);
      Links::LinkNode(each, *at);
    }
    CheckLinks(nodes);
    const std::vector<int> query = RandomKey(random, 14);
    const int group = int(random() % 2);
    const size_t limit = random() % 3 ? query.size() : random() % 14;
    const Node* longest = nullptr;
    for (const Node& node : nodes)
      if (node.group == group && node.key.size() <= limit && Starts(node.key, query) &&
          (!longest || node.key.size() > longest->key.size())) longest = &node;
    assert(Links::Longest(each, query, group, limit) == longest);
  }
}

struct Snapshot { int value; };

// The cache against a list of the same entries with full compares: hits, marks, evictions and the LRU order.
void CacheEqualsFullScans(uint32_t seed) {
  using Cache = PrefixCache<Snapshot>;
  struct Row { std::vector<int> ids; int policy; int value; bool superseded; };
  std::mt19937 random(seed);
  Cache cache(12);
  std::vector<Row> rows;  // newest first
  const auto even = [](const Snapshot& snapshot) { return snapshot.value % 2 == 0; };
  const auto find = [&](const std::vector<int>& ids, int policy, size_t limit, bool only_even) {
    size_t best = rows.size();
    for (size_t i = 0; i < rows.size(); ++i)
      if (rows[i].policy == policy && rows[i].ids.size() <= limit && Starts(rows[i].ids, ids) &&
          (!only_even || rows[i].value % 2 == 0) && (best == rows.size() || rows[i].ids.size() > rows[best].ids.size()))
        best = i;
    return best;
  };
  for (int step = 0; step < 400; ++step) {
    const std::vector<int> ids = RandomKey(random, 12);
    const int policy = int(random() % 2);
    const size_t limit = random() % 2 ? SIZE_MAX : random() % 12;
    const bool only_even = random() % 2;
    switch (random() % 4) {
      case 0: {
        const size_t best = find(ids, policy, limit, only_even);
        const auto accept = [&](const Snapshot& snapshot) { return !only_even || even(snapshot); };
        assert(cache.Longest(ids, policy, limit, accept) == (best < rows.size() ? rows[best].ids.size() : 0));
        const Cache::Entry* hit = cache.FindEntry(ids, policy, limit, accept);
        assert((hit != nullptr) == (best < rows.size()));
        if (hit) {
          assert(hit->snapshot->value == rows[best].value);
          rows[best].superseded = false;
          std::rotate(rows.begin(), rows.begin() + long(best), rows.begin() + long(best) + 1);
        }
        break;
      }
      case 1: {
        size_t marked = 0;
        for (Row& row : rows)
          if (!row.superseded && row.policy == policy && row.ids.size() < ids.size() && Starts(row.ids, ids) &&
              row.value % 2 == 0) row.superseded = true, ++marked;
        assert(cache.Supersede(ids, policy, even) == marked);
        break;
      }
      default: {
        const bool inserted = cache.Insert(ids, policy, 1, std::make_shared<Snapshot>(Snapshot{step}));
        assert(inserted == !ids.empty());
        if (!inserted) break;
        std::erase_if(rows, [&](const Row& row) { return row.policy == policy && row.ids == ids; });
        while (rows.size() + 1 > cache.Budget()) {
          const auto oldest = std::find_if(rows.rbegin(), rows.rend(), [](const Row& row) { return row.superseded; });
          rows.erase(oldest == rows.rend() ? rows.end() - 1 : std::next(oldest).base());
        }
        rows.insert(rows.begin(), Row{ids, policy, step, false});
      }
    }
    size_t at = 0;
    std::optional<size_t> wrong;
    cache.ForEach([&](const Cache::Entry& entry) {
      if (at >= rows.size() || entry.ids != rows[at].ids || entry.policy != rows[at].policy ||
          entry.snapshot->value != rows[at].value || entry.superseded != rows[at].superseded) wrong = at;
      ++at;
    });
    assert(!wrong && at == rows.size());
  }
}

}  // namespace

int main() {
  PrefixCompareFindsEachDifference();
  for (uint32_t seed = 1; seed <= 60; ++seed) LinksEqualFullScans(seed);
  for (uint32_t seed = 1; seed <= 60; ++seed) CacheEqualsFullScans(seed);
  std::puts("prefix_links_test passed");
}
