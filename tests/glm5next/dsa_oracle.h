#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

namespace glm5next_test {

// Transformers 228fb4590c2b, modeling_glm5_next.py:select_compression_indices,
// for one unpadded sequence. Rank physical positions, not blocks, to check both
// selectors independently. Stable order implements Crucible's smaller-ID tie break.
inline std::vector<int> DsaOracle(const float* scores, int visible, int pool, int budget, bool include_tail) {
  const int history = visible - visible % pool;
  std::vector<int> ids(static_cast<size_t>(history));
  std::iota(ids.begin(), ids.end(), 0);
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return scores[a / pool] > scores[b / pool]; });
  ids.resize(static_cast<size_t>(std::min(history, budget - budget % pool)));
  std::sort(ids.begin(), ids.end());
  if (include_tail) {
    for (int i = history; i < visible; ++i) ids.push_back(i);
  }
  return ids;
}

}  // namespace glm5next_test
