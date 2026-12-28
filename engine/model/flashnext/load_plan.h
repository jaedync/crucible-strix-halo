// Pure load decisions of the Loader (model.h): a matrix's width, a dense group's front order and
// the n-gram row width. Host-only, so tests/load_plan_test.cpp checks them against the e80d21cc
// decisions on the real pack headers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../../exl3/decode_split.h"
#include "../../exl3/decode_support.h"
#include "geometry.h"

namespace crucible {

// Width of a trellis with `words` int16 words per 16x16 tile; 0: not a width of this engine. A half
// width KA + 0.5 has 8 (2 KA + 1) words and returns its code 10 KA + 5 (routed experts only:
// ValidateLinear rejects it elsewhere).
inline int TrellisK(int64_t words) {
  if (words <= 0 || words > kMaxWideDecodeK * 16) return 0;  // also keeps the int casts below exact
  if (words % 16 == 8) {
    const int code = int(words / 8 - 1) / 2 * 10 + 5;
    return HalfDecodeK(code) ? code : 0;
  }
  if (words % 16) return 0;
  const int k = int(words / 16);
  return LoadableDecodeK(k) ? k : 0;
}

// Width of an n-gram table row with `words` int16 words (PleGatherKernel); 0: not supported.
inline int PleRowK(int64_t words) {
  constexpr int kG = kPleRowDim / 16;
  if (words == kG * 4 + 1 || words == kG * 5 + 1 || words == kG * 6 + 1 || words == kG * 8 + 1)
    return int((words - 1) / kG);
  return 0;
}

// *sum = bytes + term. False, with *sum unchanged, when the sum does not fit.
inline bool CheckedBytesAdd(uint64_t bytes, uint64_t term, uint64_t* sum) {
  if (term > std::numeric_limits<uint64_t>::max() - bytes) return false;
  *sum = bytes + term;
  return true;
}

// The size of the n-gram table over its shards.
struct PleTableSize {
  uint64_t bytes = 0;
  int64_t rows = 0;
  // One shard: its file range [begin, end) and its rows. False, with no change, for a reversed range, a negative row
  // count or a sum that does not fit.
  bool Add(uint64_t begin, uint64_t end, int64_t shard_rows) {
    if (end < begin || shard_rows < 0 || shard_rows > std::numeric_limits<int64_t>::max() - rows) return false;
    if (!CheckedBytesAdd(bytes, end - begin, &bytes)) return false;
    rows += shard_rows;
    return true;
  }
};

struct GroupShape {
  int A, B, K;  // row tiles (I / 16), column tiles (O / 16), width
};

// Decode split of each matrix of a dense group in front order (front_order.h), or all 0 for engine
// order: the engine's rule (decode_split.h FrontGroupSplits, which Loader::FrontSplits calls through
// FrontLoadSplits). K7 and K8 groups load in front order too (the wide ring, MaxK 8).
inline std::vector<int> FrontSplitsFor(const std::vector<GroupShape>& group) {
  std::vector<DenseMatrix> dense;
  for (const GroupShape& g : group) dense.push_back({g.A * 16, g.B * 16, g.K});
  return FrontGroupSplits(dense);
}

}  // namespace crucible
