// The stored value is an E2M1 nibble times a group scale. Even the largest
// E4M3 x E2M1 significand needs fewer than eight bits, so BF16 is exact.
#pragma once
#include <cstdint>

namespace crucible::deepseekv41 {

#if defined(__HIPCC__)
#define DSV41_KV_INLINE __host__ __device__ __forceinline__
#else
#define DSV41_KV_INLINE inline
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

#undef DSV41_KV_INLINE
}  // namespace crucible::deepseekv41
