// Exact mul1 experiments for 1, 1.5 and 2 bpw. The CPU test uses the same pair arithmetic as the LDS path.
#pragma once

#include "../../engine/exl3/kernels/codebook.h"
#include "../../engine/exl3/kernels/lane_window.h"

#ifdef __HIPCC__
#define SUB2_HD __host__ __device__ __forceinline__
#else
#define SUB2_HD inline
#endif

namespace crucible::sub2 {

template <int K>
SUB2_HD constexpr int Offset(int j) {
  static_assert(K == 1 || K == 15 || K == 2);
  return K == 15 ? j + (j + 1) / 2 : j * K;
}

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
