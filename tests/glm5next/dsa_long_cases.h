#pragma once

#include <cmath>
#include <random>

namespace glm5next_test {

// Include the first full pool beyond each register capacity. A single extra
// token must stay in the unranked tail, even when its score is very large.
inline constexpr int kLongDsaLengths[] = {32767, 32768, 32769, 32772, 65536, 65540, 122880, 131076, 262144};
inline constexpr int kDsaPatterns = 6;

inline float DsaTestScore(std::mt19937& gen, int pattern) {
  switch (pattern % kDsaPatterns) {
    case 0: return -INFINITY;
    case 1: return gen() % 2 ? -0.0f : +0.0f;
    case 2: return float(int(gen() % 73) - 70);
    case 3: return -float(gen() % 10000000);
    case 4: return gen() % 113 ? -INFINITY : float(gen() % 17);
    default: return float(int(gen() % 100000) - 50000);
  }
}

}  // namespace glm5next_test
