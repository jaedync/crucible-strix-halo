// A packet describes the native head logits, never an estimate from the Q2 projection.
#pragma once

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
  const double z = gap / 128;
  double w = 1;
  for (int i = 10; i > 0; --i) w = 1 - (z / i) * w;
  for (int i = 0; i < 7; ++i) w *= w;
  return w;
}

}  // namespace crucible::sampling
