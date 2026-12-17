// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstdint>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NEMO_FORMAT __host__ __device__ inline
#else
#define NEMO_FORMAT inline
#endif

namespace crucible::nemochonk::kernels::format {
NEMO_FORMAT float Expand(uint16_t b) {
  return __builtin_bit_cast(float, uint32_t(b) << 16);
}

NEMO_FORMAT uint16_t Bfloat(float x) {
  uint32_t bits = __builtin_bit_cast(uint32_t, x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 64;
  return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

NEMO_FORMAT float Scale(uint8_t e) {
  // UE8M0 has a finite exponent below the IEEE normal range and one NaN.
  uint32_t bits = !e ? 0x00400000u : e == 255 ? 0x7fc00000u : uint32_t(e) << 23;
  return __builtin_bit_cast(float, bits);
}

NEMO_FORMAT float Weight(uint8_t pair, int column, uint8_t exponent) {
  unsigned c = (pair >> (4 * (column & 1))) & 15;
  unsigned twice = (0xc8643210u >> ((c & 7) * 4)) & 15;
  return ((c & 8) ? -.5f : .5f) * float(twice) * Scale(exponent);
}

NEMO_FORMAT bool ValidQScale(float s) {
  uint32_t bits = __builtin_bit_cast(uint32_t, s);
  return !(bits & 0x807fffffu) && bits && bits < 0x7f800000u;
}

// E4M3FN saturates at 448. Subnormals have a fixed quantum of 2^-9.
NEMO_FORMAT float RoundE4(float x) {
  const float a = fminf(fabsf(x), 448.f);
  if (a < 0x1p-6f) return copysignf(nearbyintf(a * 512.f) / 512.f, x);
  uint32_t bits = __builtin_bit_cast(uint32_t, a);
  bits = (bits + 0x7ffffu + ((bits >> 20) & 1)) & 0xfff00000u;
  return copysignf(__builtin_bit_cast(float, bits), x);
}

// Only MXFP8 targets use this conversion. Plain BF16 targets use the original
// bits. Multiplying the source BF16 by qscale_weight would scale it twice.
NEMO_FORMAT uint16_t Prepare(uint16_t w, float validated_scale) {
  return Bfloat(RoundE4(Expand(w) / validated_scale) * validated_scale);
}

NEMO_FORMAT float ClampedSquare(float x) {
  const float z = fmaxf(0.f, Expand(Bfloat(16.f * tanhf(x / 16.f))));
  return Expand(Bfloat(z * z));
}
}  // namespace crucible::nemochonk::kernels::format
#undef NEMO_FORMAT
