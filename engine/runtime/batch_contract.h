// CPU boundary checks run before any stream advances its retained prefix.
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace crucible {
// The first broken rule of a batch, or "". Runs at every decode step: a good batch needs no heap memory, and only the
// slots that the batch names are read. `length_of(slot)` and `capacity_of(slot)` are the tokens and the context of a slot.
template <class LengthOf, class CapacityOf>
std::string BatchError(std::span<const int> streams, std::span<const int> tokens, size_t slots,
                       const LengthOf& length_of, const CapacityOf& capacity_of, int max_rows, int vocab) {
  if (streams.empty() || streams.size() != tokens.size() || streams.size() > size_t(max_rows))
    return "batch needs one token per stream and a supported row count";
  for (size_t r = 0; r < streams.size(); ++r) {
    const int s = streams[r];
    if (s < 0 || size_t(s) >= slots) return "batch stream ID is out of range";
    const auto earlier = streams.first(r);  // max_rows bounds it
    if (std::find(earlier.begin(), earlier.end(), s) != earlier.end()) return "batch stream IDs must be unique";
    if (tokens[r] < 0 || tokens[r] >= vocab) return "batch token ID is out of range";
    const int capacity = capacity_of(size_t(s));
    if (capacity <= 0 || length_of(size_t(s)) >= size_t(capacity)) return "batch stream context is full";
  }
  return "";
}
inline std::string BatchError(const std::vector<int>& streams, const std::vector<int>& tokens,
                              const std::vector<size_t>& lengths, const std::vector<int>& capacities,
                              int max_rows, int vocab) {
  if (capacities.size() != lengths.size()) return "batch capacities must match stream state";
  return BatchError(std::span(streams), std::span(tokens), lengths.size(), [&](size_t s) { return lengths[s]; },
                    [&](size_t s) { return capacities[s]; }, max_rows, vocab);
}
inline std::string BatchError(const std::vector<int>& streams, const std::vector<int>& tokens,
                              const std::vector<size_t>& lengths, int ctx, int max_rows, int vocab) {
  return BatchError(std::span(streams), std::span(tokens), lengths.size(), [&](size_t s) { return lengths[s]; },
                    [&](size_t) { return ctx; }, max_rows, vocab);
}
}  // namespace crucible
