// Host proposal selection between consecutive HIP draft steps. The model layer has no sampling policy.
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {
struct Glm5NextMtpDraftResult {
  int draft_token = 0;
  std::vector<float> logits;
};

struct Glm5NextMtpDraftChainResult {
  std::vector<int> tokens;
  std::vector<float> probs;
};

struct Glm5NextMtpDraftBatchChainResult {
  std::vector<std::vector<int>> tokens;
  std::vector<std::vector<float>> probs;
};

struct DraftSelector {
  virtual ~DraftSelector() = default;
  virtual bool NeedsLogits(float top_probability) const = 0;
  virtual int Select(size_t step, int greedy, std::span<const float> logits) = 0;
};
using DraftSelectors = std::span<DraftSelector* const>;

// Transfer only the requested rows. Even a skipped draw must count the greedy ID in the next
// draft's provisional history. Null entries keep the device choice for greedy requests.
template<class Copy, class Sync>
bool SelectDraftRows(DraftSelectors selectors, size_t step, std::span<int> tokens, std::span<const float> top,
                     int vocab, std::vector<float>& scratch, Copy copy, Sync sync) {
  if (selectors.size() != tokens.size() || tokens.size() != top.size() || vocab <= 0)
    throw std::invalid_argument("glm5next draft: invalid batch shape");
  std::vector<size_t> rows;
  for (size_t i = 0; i < selectors.size(); ++i)
    if (selectors[i] && tokens[i] >= 0 && selectors[i]->NeedsLogits(top[i])) rows.push_back(i);
  const size_t width = size_t(vocab);
  scratch.resize(rows.size() * width);
  auto row = [&](size_t j) { return std::span(scratch).subspan(j * width, width); };
  for (size_t j = 0; j < rows.size(); ++j) copy(rows[j], row(j));
  if (!rows.empty()) sync();
  bool changed = false;
  size_t j = 0;
  for (size_t i = 0; i < selectors.size(); ++i) {
    if (!selectors[i] || tokens[i] < 0) continue;
    std::span<const float> logits;
    if (j < rows.size() && rows[j] == i) logits = row(j++);
    const int selected = selectors[i]->Select(step, tokens[i], logits);
    if (selected < 0 || selected >= vocab) throw std::logic_error("glm5next draft: invalid sampled token");
    changed |= tokens[i] != selected;
    tokens[i] = selected;
  }
  return changed;
}
}  // namespace crucible::glm5next
