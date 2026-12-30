// SPDX-License-Identifier: Apache-2.0
#include "../engine/exl3/rabitq_policy.h"
#include <cassert>
#include <optional>

int main() {
  using namespace crucible;
  using namespace crucible::rabitq;
  constexpr int d = 2048, n = 248320, rank = 128;
  constexpr size_t base = size_t(n) * (d / 4 + rank + 64) + (64u << 20) + kHeadScreenMinHeadroomBytes;
  constexpr size_t exact = base + HeadScreenScratchBytes(d, n);
  assert(IndexFitsMemory(d, n, rank, true, exact, exact));
  assert(!IndexFitsMemory(d, n, rank, true, exact - 1, exact));
  assert(!IndexFitsMemory(d, n, rank, true, exact, exact - 1));
  assert(!IndexFitsMemory(d, n, rank, true, base, std::nullopt));
  assert(IndexFitsMemory(d, n, rank, false, base, std::nullopt));
  assert(!IndexFitsMemory(d, n, rank, false, base, base - 1));
}
