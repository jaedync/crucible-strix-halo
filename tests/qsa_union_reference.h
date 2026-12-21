// Independent host oracle for the byte-mask builders, without the LDS size limit.
#pragma once
#include "../engine/layers/qsa_top_plan.h"
#include <array>
#include <vector>

namespace qsa_test {
template<int Rows>
std::vector<int> ReferenceUnion(int start, int rows, const int* counts, const int* sel) {
  std::vector<unsigned> mask((start + rows + 3) / 4);
  for (int r = 0; r < rows; ++r) {
    const int p = start + r;
    for (int i = 0; i < counts[r]; ++i) mask[sel[r * crucible::kQsaTopSelBlocks + i]] |= 1u << r;
    for (int b = counts[r] < 0 ? 0 : (p + 1) / 4; b <= p / 4; ++b) mask[b] |= 1u << r;
  }
  std::array<std::vector<int>, 16> buckets;
  for (unsigned b = 0; b < mask.size(); ++b) {
    if (!mask[b]) continue;
    unsigned bucket = 0;
    for (int r = 0; r < Rows; ++r)
      if (mask[b] & (1u << r)) bucket |= 1u << (Rows == 8 ? r / 2 : r);
    buckets[bucket].push_back(int(b | (mask[b] << 24)));
  }
  std::vector<int> out;
  for (int i = 15; i > 0; --i) out.insert(out.end(), buckets[i].begin(), buckets[i].end());
  return out;
}
}  // namespace qsa_test
