// A packet describes the native head logits, never an estimate from the Q2 projection.
#pragma once
#include <array>
#include <cmath>

namespace crucible::sampling {

inline constexpr unsigned kSupportCapacity = 1024;
inline constexpr unsigned kSupportBlocks = 128;
inline constexpr double kSupportGap = 10;
inline constexpr double kSupportEnd = 40;

struct HeadSupport {
  double temperature;
  unsigned count, invalid;
  float peak;
  struct Item { int token; float value; } items[kSupportCapacity];
  double tail[kSupportBlocks];
};

// Bound the omitted mass only. The sampler recomputes every retained weight with std::exp.
// For z in [0,40/128], the alternating remainder is <= z^11/11!; seven squarings
// give relative error < 2e-11 including double rounding. The verifier allows 1e-8.
#ifdef __HIPCC__
__host__ __device__
#endif
inline double SupportTailWeight(double gap) {
#ifdef __HIP_DEVICE_COMPILE__
  const double z = gap / 128;
  double w = 1;
  for (int i = 10; i > 0; --i) w = 1 - (z / i) * w;
  for (int i = 0; i < 7; ++i) w *= w;
  return w;
#else
  // Tabulate exp at multiples of 1/64. The fourth-order remainder on a
  // single interval is at most (1/64)^5 / 120, smaller than 8e-12.
  static const auto table = [] {
    std::array<double, int(kSupportEnd * 64) + 1> t{};
    for (unsigned i = 0; i < t.size(); ++i) t[i] = std::exp(-double(i) / 64);
    return t;
  }();
  const unsigned i = unsigned(gap * 64);
  const double x = double(i) / 64 - gap;
  return table[i] * (1 + x * (1 + x * (.5 + x * (1. / 6 + x / 24))));
#endif
}

}  // namespace crucible::sampling
