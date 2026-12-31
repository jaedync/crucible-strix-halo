#include "../engine/runtime/batch_contract.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <new>
#include <random>
#include <span>
#include <string>
#include <vector>

static size_t allocations = 0;
void* operator new(size_t bytes) {
  ++allocations;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

// The rules in their order, with one mark for each slot.
static std::string Rules(const std::vector<int>& streams, const std::vector<int>& tokens,
                         const std::vector<size_t>& lengths, const std::vector<int>& capacities, int max_rows, int vocab) {
  if (capacities.size() != lengths.size()) return "batch capacities must match stream state";
  if (streams.empty() || streams.size() != tokens.size() || streams.size() > size_t(max_rows))
    return "batch needs one token per stream and a supported row count";
  std::vector<bool> seen(lengths.size());
  for (size_t r = 0; r < streams.size(); ++r) {
    const int s = streams[r];
    if (s < 0 || size_t(s) >= lengths.size()) return "batch stream ID is out of range";
    if (seen[s]) return "batch stream IDs must be unique";
    seen[s] = true;
    if (tokens[r] < 0 || tokens[r] >= vocab) return "batch token ID is out of range";
    if (capacities[s] <= 0 || lengths[s] >= size_t(capacities[s])) return "batch stream context is full";
  }
  return "";
}

// Random batches with zero, one or more broken rules: the same text for each, and no heap memory for a good batch.
static void MatchesRules() {
  std::mt19937 rng(3);
  size_t good = 0;
  for (int trial = 0; trial < 200000; ++trial) {
    const size_t slots = rng() % 17;
    std::vector<size_t> lengths(slots);
    std::vector<int> capacities(slots + (rng() % 64 == 0));
    for (auto& length : lengths) length = rng() % 30;
    for (auto& capacity : capacities) capacity = rng() % 20 ? 30 : int(rng() % 32) - 1;
    std::vector<int> ids(slots);
    for (size_t s = 0; s < slots; ++s) ids[s] = int(s);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(slots ? rng() % (slots + 1) : 0);
    std::vector<int> tokens(ids.size() + (rng() % 64 == 0));
    for (auto& token : tokens) token = rng() % 100 ? int(rng() % 50) : int(rng() % 60) - 5;
    if (!ids.empty() && rng() % 8 == 0) ids[rng() % ids.size()] = int(rng() % 20) - 1;
    const int max_rows = rng() % 16 ? 16 : int(rng() % 16);
    const std::string want = Rules(ids, tokens, lengths, capacities, max_rows, 50);
    assert(crucible::BatchError(ids, tokens, lengths, capacities, max_rows, 50) == want);
    if (capacities.size() != lengths.size()) continue;
    const size_t before = allocations;
    const std::string got = crucible::BatchError(
        std::span<const int>(ids), std::span<const int>(tokens), slots, [&](size_t s) { return lengths[s]; },
        [&](size_t s) { return capacities[s]; }, max_rows, 50);
    if (want.empty()) assert(allocations == before), ++good;
    assert(got == want);
  }
  assert(good > 10000);
}

int main() {
  MatchesRules();
  using crucible::BatchError;
  const std::vector<size_t> lengths{0, 14, 23};
  assert(BatchError({1, 2}, {7, 8}, lengths, 32, 8, 100).empty());
  assert(BatchError({2, 0}, {99, 0}, lengths, 32, 8, 100).empty());
  assert(!BatchError({}, {}, lengths, 32, 8, 100).empty());
  assert(!BatchError({0}, {}, lengths, 32, 8, 100).empty());
  assert(!BatchError({0, 0}, {1, 2}, lengths, 32, 8, 100).empty());
  assert(!BatchError({-1}, {1}, lengths, 32, 8, 100).empty());
  assert(!BatchError({3}, {1}, lengths, 32, 8, 100).empty());
  assert(!BatchError({0}, {-1}, lengths, 32, 8, 100).empty());
  assert(!BatchError({0}, {100}, lengths, 32, 8, 100).empty());
  assert(!BatchError({2}, {1}, lengths, 23, 8, 100).empty());
  assert(BatchError({2}, {1}, lengths, 24, 8, 100).empty());
  assert(!BatchError({0, 1, 2}, {1, 2, 3}, lengths, 32, 2, 100).empty());
  assert(!BatchError({2}, {1}, lengths, std::vector<int>{32, 32, 23}, 8, 100).empty());
  assert(BatchError({2}, {1}, lengths, std::vector<int>{1, 15, 24}, 8, 100).empty());
  assert(!BatchError({0}, {1}, lengths, std::vector<int>{0, 15, 24}, 8, 100).empty());
  assert(!BatchError({0}, {1}, lengths, std::vector<int>{32}, 8, 100).empty());
}
