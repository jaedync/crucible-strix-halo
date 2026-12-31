// The cache key of one prompt, and the tokens that it shares with the states of the slots.
//
// An open asks the same question many times: the slot rank, the resume, the points of this and other slots, and the
// miss ledger all compare the prompt with the same states. Two keys of one conversation share up to all of their tokens,
// so each compare can read a whole key. This object counts the shared tokens of a state once.
#pragma once
#include "../runtime/prefix_links.h"
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace crucible {
class PromptMatches {
 public:
  // Borrows `key`: the prompt must stay unchanged while this object lives.
  explicit PromptMatches(std::span<const int> key) : key_(key) {}
  // Holds `key` (image rows have substitutions, so the prompt itself is not the key).
  explicit PromptMatches(std::vector<int>&& key) : held_(std::move(key)), key_(held_) {}
  PromptMatches(const PromptMatches&) = delete;
  PromptMatches& operator=(const PromptMatches&) = delete;

  std::span<const int> Key() const noexcept { return key_; }
  size_t Size() const noexcept { return key_.size(); }
  // The tokens that `state` and the prompt share from the start. The answer belongs to the address of `state`: the
  // state must keep its tokens and its place while this object lives.
  size_t Shared(std::span<const int> state) const noexcept {
    for (size_t i = 0; i < counted_; ++i)
      if (counts_[i].state == state.data() && counts_[i].size == state.size()) return counts_[i].shared;
    const size_t shared = CommonPrefix(state, key_);
    if (counted_ < counts_.size()) counts_[counted_++] = {state.data(), state.size(), shared};
    return shared;
  }
  // Whether `state` starts the prompt (it can be the whole prompt).
  bool StartsWith(std::span<const int> state) const noexcept {
    return state.size() <= key_.size() && Shared(state) == state.size();
  }

 private:
  struct Count {
    const int* state;
    size_t size, shared;
  };
  const std::vector<int> held_;
  const std::span<const int> key_;
  // No allocation: a compare must not fail. States past the room are counted again each time.
  mutable std::array<Count, 64> counts_;
  mutable size_t counted_ = 0;
};
}  // namespace crucible
