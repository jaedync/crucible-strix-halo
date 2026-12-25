// The draft rows that each speculative request of one packed verify pass may propose.
#pragma once
#include "../gfx1151/limits.h"
#include "../runtime/packed_rows_option.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace crucible {
// Spare rows of a packed verify pass, after one row per request, go to speculative requests in equal shares;
// `turn` rotates the remainder. A cap changes only how many drafts a request proposes, never its output. One span
// holds at most kMaxRows rows (SpecSpansError), so no cap exceeds kMaxRows - 1; that binds only above 8 rows.
inline std::vector<int> DraftCaps(const std::vector<bool>& speculative, int rows, uint64_t turn) {
  std::vector<int> caps(speculative.size(), 0);
  std::vector<size_t> order;
  for (size_t i = 0; i < speculative.size(); ++i) if (speculative[i]) order.push_back(i);
  const int spare = rows - int(speculative.size());
  if (order.empty() || spare <= 0) return caps;
  const int share = spare / int(order.size()), extra = spare % int(order.size());
  for (size_t k = 0; k < order.size(); ++k) {
    const size_t index = order[(k + turn) % order.size()];
    caps[index] = std::min(kMaxRows - 1, share + (int(k) < extra ? 1 : 0));
  }
  return caps;
}

// DraftCaps with priority: requests that want copy rows (want > 0) take spare rows first, longest want first
// (index order on ties), each up to its want. The rows left go to the other speculative requests as DraftCaps does.
inline std::vector<int> DraftCapsFor(const std::vector<bool>& speculative, const std::vector<int>& want, int rows,
                                     uint64_t turn) {
  std::vector<int> caps(speculative.size(), 0);
  int spare = rows - int(speculative.size());
  std::vector<size_t> order;
  for (size_t i = 0; i < speculative.size(); ++i) if (speculative[i] && want[i] > 0) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return want[a] > want[b]; });
  // A suffix match can fail its first MTP check. In a wide batch, protect one
  // first draft per speculative stream before assigning extra rows to copies.
  int reserved = speculative.size() >= kBatchedMtpDecoders
                     ? int(std::count(speculative.begin(), speculative.end(), true)) : 0;
  if (reserved > spare) reserved = 0;
  for (const size_t i : order) {
    if (reserved > 0) --reserved;
    caps[i] = std::max(0, std::min({want[i], spare - reserved, kMaxRows - 1}));
    spare -= caps[i];
  }
  std::vector<bool> rest(speculative.size(), false);
  for (size_t i = 0; i < speculative.size(); ++i) rest[i] = speculative[i] && want[i] <= 0;
  // DraftCaps reserves one row per listed request; every request here already holds its row.
  const auto shared = DraftCaps(rest, std::max(0, spare) + int(rest.size()), turn);
  for (size_t i = 0; i < caps.size(); ++i) if (rest[i]) caps[i] = shared[i];
  return caps;
}
}  // namespace crucible
