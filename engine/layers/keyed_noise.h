#pragma once

#include <cstdint>

namespace crucible::sampling {

// Keyed sampling law (G6b). A draw depends only on (seed, absolute position, token),
// so a sampled request's output does not depend on speculation depth, spec=0, or batch packing.
#ifdef __HIPCC__
__host__ __device__
#endif
inline uint64_t Mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
#ifdef __HIPCC__
__host__ __device__
#endif
inline double KeyedUniform(uint64_t seed, uint64_t position, int token) {
  const uint64_t hash = Mix64(Mix64(Mix64(seed) ^ position) ^ uint64_t(uint32_t(token)));
  // 52 bits keep k + 0.5 exact, so U lies in [2^-53, 1 - 2^-53] and both logarithms stay finite.
  return (double(hash >> 12) + 0.5) * 0x1p-52;
}

}  // namespace crucible::sampling
