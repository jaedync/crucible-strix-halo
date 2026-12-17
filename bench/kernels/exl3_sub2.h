// Exact mul1 experiments for 1, 1.5 and 2 bpw. The CPU test uses the same pair arithmetic as the LDS path.
#pragma once

#include <cstddef>

#include "../../engine/exl3/kernels/codebook.h"
#include "../../engine/exl3/kernels/sub2_mul1.h"

#ifdef __HIPCC__
#define SUB2_HD __host__ __device__ __forceinline__
#else
#define SUB2_HD inline
#endif

namespace crucible::sub2 {

// Each packet covers eight tiles of one column block. Storing the same packet
// index from 32 blocks together removes the power-of-two pitch between waves.
constexpr int kStripe = 32;
SUB2_HD constexpr int StripeWidth(int column, int blocks, int width = kStripe) {
  const int remaining = blocks - column / width * width;
  return remaining < width ? remaining : width;
}

SUB2_HD constexpr size_t StripeBase(int column, int count, int width = kStripe) {
  return size_t(column / width) * count * width + column % width;
}

template <>
struct PairedWindow<15> {
  SUB2_HD static int First(int lane) { return lane & 3; }
  SUB2_HD static int Second(int lane) { return lane & 3; }

  // K1.5: odd state i and even state i + 11 are 16 bits apart. The source of
  // even state 2*j is one or two lanes back, with the pair index rotated by two.
  SUB2_HD static int Peer(int lane, int j) { return (lane + (j < 2 ? 30 : 31)) & 31; }

  SUB2_HD static uint32_t Word(const uint32_t* tile, int lane, int j) {
    constexpr int T = TileDwords(15);
    const int start = T * 32 + 12 * lane + 1 - 16 + Offset<15>(2 * j + 1);
    const int d = ((start - 1) / 32) % T;
    return AlignBit(tile[d], tile[(d + 1) % T], (-start) & 31);
  }
};

// Two adjacent states span 16 + step bits. Split each into bytes. The same table maps
// either overlapping byte pair to its two products, with unsigned wrap modulo 2^32.
// This costs 4 or 8 KiB per workgroup instead of a 128 KiB table of individual halves.
template <int K>
struct PairTable {
  static constexpr int step = Offset<K>(1);
  static constexpr unsigned size = 256u << step;
  struct alignas(8) Entry { uint32_t x, y; };

  SUB2_HD static Entry Make(uint32_t i) { return {(i >> step) * kMul1, (i & 255u) * kMul1}; }

  SUB2_HD static Entry Products(const Entry* table, uint32_t pair) {
    const Entry lo = table[pair & (size - 1)];
    const Entry hi = table[(pair >> 8) & (size - 1)];
    return {(hi.x << 8) + lo.x, (hi.y << 8) + lo.y};
  }
};

}  // namespace crucible::sub2
#undef SUB2_HD
