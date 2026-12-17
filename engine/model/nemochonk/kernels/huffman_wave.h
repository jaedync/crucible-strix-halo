#pragma once

#include "huffman.h"

#ifdef __HIPCC__
#define HUFFMAN_HD __host__ __device__ __forceinline__
#else
#define HUFFMAN_HD inline
#endif

namespace crucible::nemochonk::kernels::huffman {

// One dword-aligned B128 read supplies all 12 pairs. The packer limits the
// initial skip to 31 bits and each subsequent code to 10 + 16 bits.
struct Window {
  uint32_t a, b, c, d;

  HUFFMAN_HD static uint32_t Join(uint32_t hi, uint32_t lo, unsigned n) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_alignbit(hi, lo, n);
#else
    return static_cast<uint32_t>(((uint64_t{hi} << 32) | lo) >> n);
#endif
  }

  HUFFMAN_HD void Advance(unsigned n) {
    a = Join(b, a, n);
    b = Join(c, b, n);
    c = Join(d, c, n);
    d >>= n;
  }

  HUFFMAN_HD uint32_t Next(const uint32_t* table, unsigned escape_bits, uint32_t low, unsigned half) {
    const uint32_t entry = table[a & (kTableSize - 1)];
    const uint32_t high = (entry & 16) ? a >> escape_bits : entry >> 16;
    Advance(entry & 31);
#ifdef __HIP_DEVICE_COMPILE__
    // v_perm: bytes 0..3 select low and 4..7 select high.
    return __builtin_amdgcn_perm(high, low, half ? 0x05030402u : 0x05010400u);
#else
    low >>= half * 16;
    return (low & 255) | ((high & 255) << 8) | ((low & 0xff00) << 8) | ((high & 0xff00) << 16);
#endif
  }
};
static_assert(sizeof(Window) == 16);

}  // namespace crucible::nemochonk::kernels::huffman

#undef HUFFMAN_HD
