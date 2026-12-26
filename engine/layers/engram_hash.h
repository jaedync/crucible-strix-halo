// Shared by Engram table layouts with NumPy-generated hash parameters.
#pragma once

#include <cstdint>
#include <unordered_set>

namespace crucible::engram {

inline bool IsPrime64(int64_t n) noexcept {
  if (n < 2) return false;
  if (n == 2 || n == 3) return true;
  if ((n % 2) == 0 || (n % 3) == 0) return false;
  for (int64_t d = 5; d <= n / d; d += 6) {
    if ((n % d) == 0 || (n % (d + 2)) == 0) return false;
  }
  return true;
}

inline int64_t FindNextPrime(int64_t start, std::unordered_set<int64_t>& seen) {
  int64_t cand = start + 1;
  while (!IsPrime64(cand) || seen.count(cand) != 0) ++cand;
  seen.insert(cand);
  return cand;
}

// Exact NumPy SeedSequence(seed).generate_state(8, dtype=uint32) for single non-negative integer seed.
inline void NumPySeedSequenceGenerateU32(uint64_t seed, uint32_t out[8]) noexcept {
  constexpr uint32_t kInitA = 0x43B0D7E5u;
  constexpr uint32_t kMultA = 0x931E8875u;
  constexpr uint32_t kInitB = 0x8B51F9DDu;
  constexpr uint32_t kMultB = 0x58F38DEDu;
  constexpr uint32_t kMixL = 0xCA01F9DDu;
  constexpr uint32_t kMixR = 0x4973F715u;

  uint32_t ent[2] = {static_cast<uint32_t>(seed & 0xFFFFFFFFu), static_cast<uint32_t>(seed >> 32)};
  const int ent_len = (ent[1] != 0u) ? 2 : 1;

  uint32_t pool[4] = {0, 0, 0, 0};
  uint32_t hc = kInitA;
  auto hashmix = [&](uint32_t val) noexcept -> uint32_t {
    val ^= hc;
    hc *= kMultA;
    val *= hc;
    val ^= (val >> 16);
    return val;
  };
  auto mix = [&](uint32_t x, uint32_t y) noexcept -> uint32_t {
    uint32_t r = kMixL * x - kMixR * y;
    r ^= (r >> 16);
    return r;
  };

  for (int i = 0; i < 4; ++i) pool[i] = hashmix(i < ent_len ? ent[i] : 0u);
  for (int src = 0; src < 4; ++src) {
    for (int dst = 0; dst < 4; ++dst) {
      if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src]));
    }
  }

  hc = kInitB;
  for (int i = 0; i < 8; ++i) {
    uint32_t val = pool[i & 3];
    val ^= hc;
    hc *= kMultB;
    val *= hc;
    val ^= (val >> 16);
    out[i] = val;
  }
}

struct NumPyPcg64 {
  __uint128_t state = 0;
  __uint128_t inc = 0;

  explicit NumPyPcg64(uint64_t seed) noexcept {
    uint32_t u32[8];
    NumPySeedSequenceGenerateU32(seed, u32);
    const uint64_t g0 = static_cast<uint64_t>(u32[0]) | (static_cast<uint64_t>(u32[1]) << 32);
    const uint64_t g1 = static_cast<uint64_t>(u32[2]) | (static_cast<uint64_t>(u32[3]) << 32);
    const uint64_t g2 = static_cast<uint64_t>(u32[4]) | (static_cast<uint64_t>(u32[5]) << 32);
    const uint64_t g3 = static_cast<uint64_t>(u32[6]) | (static_cast<uint64_t>(u32[7]) << 32);
    const __uint128_t init_state = (static_cast<__uint128_t>(g0) << 64) | g1;
    const __uint128_t init_seq = (static_cast<__uint128_t>(g2) << 64) | g3;
    inc = (init_seq << 1) | 1u;
    state = 0;
    Step();
    state += init_state;
    Step();
  }

  static constexpr __uint128_t kMult =
      (static_cast<__uint128_t>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

  void Step() noexcept { state = state * kMult + inc; }

  uint64_t NextU64() noexcept {
    Step();
    const uint64_t x = static_cast<uint64_t>((state >> 64) ^ state);
    const unsigned rot = static_cast<unsigned>(state >> 122);
    return (rot == 0u) ? x : ((x >> rot) | (x << (64u - rot)));
  }

  // Matches NumPy random_bounded_uint64 (Lemire) for [0, bound).
  uint64_t BoundedU64(uint64_t bound) noexcept {
    if (bound <= 1u) return 0u;
    __uint128_t m = static_cast<__uint128_t>(NextU64()) * bound;
    uint64_t low = static_cast<uint64_t>(m);
    if (low < bound) {
      const uint64_t thresh = (0u - bound) % bound;
      while (low < thresh) {
        m = static_cast<__uint128_t>(NextU64()) * bound;
        low = static_cast<uint64_t>(m);
      }
    }
    return static_cast<uint64_t>(m >> 64);
  }
};

}  // namespace crucible::engram
