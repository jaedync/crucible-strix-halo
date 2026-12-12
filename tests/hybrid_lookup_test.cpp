// Compare bounded speculative copies with an independent cyclic suffix search.
#include "../engine/runtime/draft_policy.h"
#include <cassert>
#include <random>

using namespace crucible;

static std::vector<int> Reference(const std::vector<int>& ids, int minimum, int depth) {
  const int n = int(ids.size());
  for (int length = std::min(n - 1, 32); length >= minimum; --length) {
    for (int end = n - 1; end >= length; --end) {
      if (!std::equal(ids.end() - length, ids.end(), ids.begin() + end - length)) continue;
      std::vector<int> result;
      for (int i = 0; i < depth; ++i) result.push_back(ids[end + i % (n - end)]);
      return result;
    }
  }
  return {};
}

int main() {
  LookupIndex index(3);
  index.Append(std::vector<int>{9, 1, 2, 3, 8, 7, 6, 0, 1, 2, 3, 4, 1, 2, 3});
  // The first neural token disambiguates two matches. A query must not commit it.
  assert(index.Continue(3, 8) == std::vector<int>({8, 7, 6}));
  assert(index.Continue(3, 5).empty());
  assert(index.Size() == 15 && index.Back() == 3);
  assert(index.Continue(0).empty());
  assert(index.Continue(3) == std::vector<int>({4, 1, 2}));
  LookupIndex repeat(8);
  repeat.Append(std::vector<int>(1 << 20, 12));
  assert(repeat.Continue(12) == std::vector<int>(12, 12));
  // Reject an unmatched neural hint without traversing an entire million-token chain.
  assert(repeat.Continue(7, 13).empty());
  LookupIndex alternatives(2);
  alternatives.Append(std::vector<int>{1, 2, 99});
  for (int i = 0; i < 16; ++i) alternatives.Append(std::vector<int>{1, 2, 42});
  alternatives.Append(std::vector<int>{1, 2});
  assert(alternatives.Continue(4, 99).empty());
  // The full reference is cheap and the probe bound cannot bind on short histories.
  std::mt19937 rng(987);
  for (int trial = 0; trial < 4000; ++trial) {
    const int minimum = 1 + rng() % 8;
    LookupIndex incremental(minimum);
    std::vector<int> ids;
    for (int j = 0; j < 16; ++j) {
      const int id = int(rng() % 3), depth = int(rng() % 13);
      ids.push_back(id);
      incremental.Append({&id, 1});
      assert(incremental.Continue(depth) == Reference(ids, minimum, depth));
    }
  }
  // A failed copy suppresses direct reuse. A later match can re-enable it.
  LookupIndex mixed(8);
  const std::vector<int> phrase{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19};
  mixed.Append(phrase);
  mixed.Append(std::span(phrase).first(16));
  assert(mixed.Direct(3) == std::vector<int>({17,18,19}));
  mixed.ObserveCopy(3, 0);
  assert(mixed.Direct(3).empty());
  assert(mixed.Continue(3, 17) == std::vector<int>({17,18,19}));
  mixed.ObserveCopy(3, 3);
  assert(!mixed.Direct(3).empty());
}
