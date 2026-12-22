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

// Reject overflow at load time. A scale of 2^127 can encode magnitudes
// below 2, and 2^126 can encode magnitudes below 4. Signs do not matter.
NEMO_FORMAT bool ValidBlock(const uint8_t* packed, uint8_t exponent) {
  if (exponent<253) return true;
  if (exponent==255) return false;
  const unsigned limit=exponent==254 ? 4 : 6;
  for (int i=0;i<16;++i) {
    if ((packed[i]&7u)>=limit || ((packed[i]>>4)&7u)>=limit) return false;
  }
  return true;
}

// Build two eight-byte tables per block. Each permutation decodes four
// magnitudes. The lower byte alternates with exponent parity. At e=0 or 1
// some codes are BF16 subnormals and need separate low-byte entries.
struct BfTable {
  uint32_t lo0,lo1,hi0,hi1;
  NEMO_FORMAT explicit BfTable(unsigned e) {
    lo0=(e&1) ? 0xc0800000u : 0x40008000u;
    lo1=(e&1) ? 0xc0804000u : 0x4000c080u;
    if (e<2) lo0=e ? 0xc0804000u : 0x60402000u;
    hi0=(e>>1)*0x01010000u+((e?e-1:0)>>1)*256u;
    hi1=((e+1)>>1)*0x0101u+((e+2)>>1)*0x01010000u;
  }

  // The same tables for an exponent from 2 to 253, given in all four bytes.
  // The byte average builds both high tables, so a lane can hold one per row.
  struct Normal { uint32_t e; };
  NEMO_FORMAT explicit BfTable(Normal n) {
    const uint32_t odd=(n.e<<7)&0x80808080u;
    lo0=0x40008000u^(odd&0xffffff00u);
    lo1=0x4000c080u^odd;
    hi1=Average(n.e,0x01010101u,0x01010000u);
    hi0=(hi1&0xffffff00u)-0x01010100u;
  }

  // Add one to a byte of the sum where the low bit of round is set.
  NEMO_FORMAT static uint32_t Average(uint32_t a,uint32_t b,uint32_t round) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_lerp(a,b,round);
#else
    uint32_t result=0;
    for (int j=0;j<32;j+=8)
      result|=(((a>>j)&255)+((b>>j)&255)+((round>>j)&1))/2<<j;
    return result;
#endif
  }

  NEMO_FORMAT static uint32_t Bytes(uint32_t a,uint32_t b,uint32_t selectors) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_perm(b,a,selectors);
#else
    uint64_t data=a|(uint64_t(b)<<32);
    uint32_t result=0;
    for (int j=0;j<4;++j) {
      unsigned index=(selectors>>(j*8))&7;
      result|=uint32_t((data>>(index*8))&255)<<(j*8);
    }
    return result;
#endif
  }

  NEMO_FORMAT void Unpack(uint32_t word,uint32_t (&out)[4]) const {
    uint32_t even=word&0x07070707u,odd=(word>>4)&0x07070707u;
    uint32_t l=Bytes(lo0,lo1,even), r=Bytes(lo0,lo1,odd);
    uint32_t h=Bytes(hi0,hi1,even)|((word<<4)&0x80808080u);
    uint32_t s=Bytes(hi0,hi1,odd)|(word&0x80808080u);
    uint32_t a=Bytes(l,h,0x05010400u), b=Bytes(r,s,0x05010400u);
    uint32_t c=Bytes(l,h,0x07030602u), d=Bytes(r,s,0x07030602u);
    out[0]=Bytes(a,b,0x05040100u);
    out[1]=Bytes(a,b,0x07060302u);
    out[2]=Bytes(c,d,0x05040100u);
    out[3]=Bytes(c,d,0x07060302u);
  }
};

NEMO_FORMAT bool ValidQScale(float s) {
  uint32_t bits = __builtin_bit_cast(uint32_t, s);
  return !(bits & 0x807fffffu) && bits && bits < 0x7f800000u;
}

// Round finite FP32 to E4M3FN, nearest with ties to even. Preserve signed zero.
NEMO_FORMAT constexpr uint8_t EncodeE4(float x) {
  const uint32_t raw = __builtin_bit_cast(uint32_t, x);
  const unsigned sign = (raw >> 24) & 128u, mag = raw & 0x7fffffffu;
  if (mag >= 0x43e00000u) return uint8_t(sign | 126u);  // 448
  if (mag < 0x3c800000u) {  // Subnormal. One step is 2^-9.
    const float f = __builtin_bit_cast(float, mag) * 512.0f;
    const unsigned n = unsigned(f);
    const float remainder = f - float(n);
    return uint8_t(sign | (n + unsigned(remainder > 0.5f || (remainder == 0.5f && (n & 1)))));
  }
  const unsigned rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
  return uint8_t(sign | ((rounded - (120u << 23)) >> 20));
}

// Bytes 0 and 2 become two binary16 values with a common factor 2^-8.
// This also preserves E4M3 subnormals on gfx1151 with FP16 denormals enabled.
NEMO_FORMAT constexpr uint32_t HalfPair(uint32_t x) {
  return ((x & 0x007f007fu) << 7) | ((x & 0x00800080u) << 8);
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
