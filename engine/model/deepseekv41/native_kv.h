// The stored value is an E2M1 nibble times a group scale. Even the largest
// E4M3 x E2M1 significand needs fewer than eight bits, so BF16 is exact.
#pragma once
#include <cstdint>
#include "kv_paging.h"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <array>
#endif

namespace crucible::deepseekv41 {

#if defined(__HIPCC__)
#define DSV41_KV_INLINE __host__ __device__ __forceinline__
using Dsv41KvOctet = uint4;
#else
#define DSV41_KV_INLINE inline
using Dsv41KvOctet = std::array<uint32_t, 4>;
#endif

DSV41_KV_INLINE uint8_t Dsv41Fp4Code(float x) {
  const float a = __builtin_fabsf(x);
  const int mag = a <= .25f ? 0 : a < .75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 :
                  a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
  return static_cast<uint8_t>(mag | (__builtin_signbit(x) ? 8 : 0));
}

DSV41_KV_INLINE float Dsv41Fp4Value(unsigned code) {
  // Each nibble in this constant is twice the corresponding magnitude.
  const unsigned twice = (0xc8643210u >> ((code & 7u) * 4)) & 15u;
  return static_cast<float>(twice) * ((code & 8u) ? -.5f : .5f);
}

DSV41_KV_INLINE float Dsv41F8E4M3FnToF32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  uint32_t bits = 0;
  if (exp == 0x0Fu && man == 0x07u) {
    bits = sign | 0x7FC00000u;
  } else if (exp == 0u) {
    if (man == 0u) {
      bits = sign;
    } else {
      const float val = static_cast<float>(man) * 0.001953125f;  // 2^-9
      bits = sign | __builtin_bit_cast(uint32_t, val);
    }
  } else {
    bits = sign | ((exp + 120u) << 23) | (man << 20);
  }
  return __builtin_bit_cast(float, bits);
}

DSV41_KV_INLINE uint8_t Dsv41KvScaleCode(float amax) {
  // A zero group uses the minimum positive subnormal, never a zero divisor.
  const float x = amax * (1.0f / 6.0f);
  if (!(x > 0x1p-9f)) return 1;
  if (x >= 448.0f) return 126;
  if (x < 0x1p-6f) return static_cast<uint8_t>(__builtin_rintf(x * 512.0f));
  const uint32_t bits = __builtin_bit_cast(uint32_t, x);
  const uint32_t rounded = bits + 0x7ffffu + ((bits >> 20) & 1u);
  return static_cast<uint8_t>((rounded >> 20) - (120u << 3));
}

// The candidate mask can have an unaligned row stride and no readable tail padding.
DSV41_KV_INLINE bool Dsv41IndexTileActive(const uint8_t* mask, int rem) {
  if (rem <= 0) return false;
  if (!mask) return true;
  if (rem >= 8) {
    uint64_t bytes;
    __builtin_memcpy(&bytes, mask, sizeof(bytes));
    return bytes != 0;
  }
  for (int i = 0; i < rem; ++i) {
    if (mask[i]) return true;
  }
  return false;
}

// A packed row holds the nibbles in dimension order, then the scales. The unquantized tier uses BF16.
struct Dsv41KvBank {
  const uint8_t* data;
  bool native;
  Dsv41KvPaging pg{};

  DSV41_KV_INLINE Dsv41KvBank(const uint8_t* p, bool packed, Dsv41KvPaging paging = {})
      : data(p), native(packed), pg(paging) {}
  DSV41_KV_INLINE Dsv41KvBank(const uint16_t* p) : data(reinterpret_cast<const uint8_t*>(p)), native(false) {}

  bool CanStage(int rows, size_t words) const {
    constexpr size_t words_per_key = 512 * sizeof(uint16_t) / sizeof(float);
    return (pg.Paged() || (native && data)) && rows > 0 && size_t(rows) <= words / words_per_key;
  }

  template <bool Index>
  DSV41_KV_INLINE size_t Stride(int width) const {
    constexpr int group = Index ? 32 : 16;
    return native ? size_t(width / 2 + width / group) : size_t(width) * 2;
  }

  template <bool Index>
  DSV41_KV_INLINE const uint8_t* Row(int row, int width) const {
    return Dsv41RowPtr(const_cast<uint8_t*>(data), pg, row, Stride<Index>(width));
  }

  // Aligned 8-key tiles fit in a 32- or 64-row page. Smaller legal pages need per-key resolution.
  DSV41_KV_INLINE const uint8_t* IndexTileBase(int first) const {
    return pg.Paged() && pg.rows_shift < 3 ? nullptr : Row<true>(first, 128);
  }

  DSV41_KV_INLINE const uint8_t* IndexTileRow(const uint8_t* base, int first, int i) const {
    return base ? base + i * Stride<true>(128) : Row<true>(first + i, 128);
  }

  template <bool Index>
  DSV41_KV_INLINE float Load(const uint8_t* p, int width, int d) const {
    if (!native) {
      uint16_t bits;
      __builtin_memcpy(&bits, p + 2 * d, sizeof(bits));
      return __builtin_bit_cast(float, uint32_t(bits) << 16);
    }
    constexpr int group = Index ? 32 : 16;
    const uint8_t s = p[width / 2 + d / group];
    const float scale = Index ? __builtin_bit_cast(float, unsigned(s) << 23) : Dsv41F8E4M3FnToF32(s);
    return Dsv41Fp4Value(p[d / 2] >> ((d & 1) * 4)) * scale;
  }

  // Aligned octets never straddle a scale group. E4M3 times E2M1 is exact in BF16.
  DSV41_KV_INLINE Dsv41KvOctet Load8From(const uint8_t* p, int d) const {
    if (!native) {
      Dsv41KvOctet out;
      __builtin_memcpy(&out, __builtin_assume_aligned(p + 2 * d, 16), sizeof(out));
      return out;
    }
    uint32_t word;
    __builtin_memcpy(&word, __builtin_assume_aligned(p + d / 2, 4), sizeof(word));
    const float scale = Dsv41F8E4M3FnToF32(p[256 + d / 16]);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = Dsv41Fp4Value(word >> (8 * i)) * scale;
      const float b = Dsv41Fp4Value(word >> (8 * i + 4)) * scale;
      out[i] = (__builtin_bit_cast(unsigned, a) >> 16) | (__builtin_bit_cast(unsigned, b) & 0xffff0000u);
    }
    return {out[0], out[1], out[2], out[3]};
  }

  DSV41_KV_INLINE Dsv41KvOctet Load8(int row, int d) const {
    return Load8From(Row<false>(row, 512), d);
  }
};

#undef DSV41_KV_INLINE
}  // namespace crucible::deepseekv41
