// SPDX-License-Identifier: Apache-2.0
#include "../bench/rabitq/audit.h"
#include <cassert>
#include <cfenv>

int main() {
  using namespace crucible::rabitq::bench;
  // An exact score at every row has a constant standardized residual.
  queries = 1;
  for (auto& tail : tails) {
    tail.Add(0);
    tail.Add(0);
  }
  std::feclearexcept(FE_ALL_EXCEPT);
  Report();
  assert(!std::fetestexcept(FE_DIVBYZERO | FE_INVALID));
}
