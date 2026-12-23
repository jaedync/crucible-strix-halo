// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include "../../../runtime/dflash_tree.h"

namespace crucible::nemochonk {
inline constexpr int kTreeDepth = 5;
inline constexpr int kTreeMaxRows = 8;
// Depth 3..5 can reserve up to two extra branch rows (up to 6 rows at depth 3,
// staying inside the R<=6 specialized fused decode and head screen paths).
inline constexpr int TreeRows(int depth) {
  return depth <= 0 ? 1 : (depth <= 2 ? 1 + depth : std::min(kTreeMaxRows, 1 + depth + 2));
}

using TreeFork = dflash::TreeFork<kTreeMaxRows>;

}  // namespace crucible::nemochonk
