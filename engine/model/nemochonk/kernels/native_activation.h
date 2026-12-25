// SPDX-License-Identifier: Apache-2.0
// Activation, group rounding and store of one 16-row group of W1 (gfx1151).
//
// The values are those of linear::StoreGroup. The group rounding leaves three bits of mantissa and 16 exponents, so
// one byte and the scale of the group hold each value exactly. This halves the bytes that W1 writes and W2 reads:
// the sparse W2 waits for memory. The epilogue uses about half of the vector operations of linear::StoreGroup: the
// activation table is a structured buffer, so the BF16 value is the index and needs no address arithmetic, and the
// group scale of a row is one float that each value compares with its own exponent.
#pragma once

#include "panel.h"

namespace crucible::nemochonk::kernels::native_activation {

// The structured buffer load has no Clang builtin with a separate index. The label names the LLVM intrinsic:
// resource, index, offset, scalar offset, cache policy.
__device__ short LoadIndexed(__amdgpu_buffer_rsrc_t, int, int, int, int) __asm("llvm.amdgcn.struct.ptr.buffer.load.i16");

struct Table {
  __amdgpu_buffer_rsrc_t rsrc;
  __device__ __forceinline__ explicit Table(const uint16_t* activation)
      : rsrc(__builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(activation), short(sizeof(uint16_t)),
                                               linear::kActivationCount, 0x11004000)) {}
  // The activation of an accumulator after its rounding to BF16. The accumulator must not be a signaling NaN with a
  // positive sign: this rounding makes it an infinity. The loader accepts only finite weights, and a sum of finite
  // products can become an infinity or a quiet NaN, but not a signaling one.
  __device__ __forceinline__ uint32_t operator()(float x) const {
    const uint32_t bits = __float_as_uint(x);
    return uint16_t(LoadIndexed(rsrc, int((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16), 0, 0, 0));
  }
};

// The group floor of a row with peak p is 2^(e - 127), where e = ((p + 31) >> 7) - 14. It is a normal float
// from the peak 15 * 128 - 31. A smaller peak that is not zero takes the slow path.
constexpr uint32_t kFloorBias = 0x10001u * uint16_t(31 - 14 * 128);
constexpr uint32_t kNormalPeak = 15 * 128 - 31;

// The value of the lane that differs in the bits of Mask. The lanes of one half-wave exchange without LDS.
template <int Mask>
__device__ __forceinline__ uint32_t Peer(uint32_t v) {
  constexpr int kRowXmask = 0x160;
  return __builtin_amdgcn_mov_dpp(v, kRowXmask + Mask, 0xf, 0xf, true);
}

// Activations of a prompt pass. Values: blocks of 64 columns by the rows of all routes, one byte each. Scales: 128
// bytes for each row, one for each group of 32 columns. A value is float(code << 20) * 2^(scale - 8). The codes 1 to 7
// are FP32 subnormals, so the kernels need the IEEE mode for FP32 subnormals. It is the default for gfx1151.
struct Bytes {
  static constexpr int kStrip = 64, kGroup = 32, kGroups = 4096 / kGroup;
  uint8_t *values, *scales;
  __device__ __forceinline__ static Bytes At(uint16_t* panel, int slots) {
    auto* const p = reinterpret_cast<uint8_t*>(panel);
    return {p, p + size_t(slots) * 4096};
  }
};

// The exponent field of the factor of scale 0. An activation is at most 256 (format::ClampedSquare), so a scale is at
// most 129 and both this factor and its inverse are normal floats.
constexpr int kScaleExponent = 119;

__device__ __forceinline__ uint32_t Code(float value, float inverse) { return __float_as_uint(value * inverse) >> 20; }

// Two BF16 values from two codes of one row and its scale.
__device__ __forceinline__ uint32_t DecodePair(uint32_t codes, uint32_t scale) {
  const float factor = __uint_as_float((scale + kScaleExponent) << 23);
  const float low = __uint_as_float((codes << 20) & 0x0ff00000u) * factor;
  const float high = __uint_as_float((codes << 12) & 0x0ff00000u) * factor;
  return __builtin_amdgcn_perm(__float_as_uint(high), __float_as_uint(low), 0x07060302u);
}

// The high halves of the group floors of eight rows, two in each word. In: the peaks of this lane. The lanes first
// halve the rows that they reduce, then exchange the results. own: the floors of the rows 4 * (lane / 4) and the
// next one of the same half-wave. Returns true if a row of the wave needs the slow path.
__device__ __forceinline__ bool RowFloors(uint32_t (&p)[4], uint32_t& own, int lane) {
  const bool high = lane & 8, odd = lane & 4;
  uint32_t a = high ? p[2] : p[0], b = high ? p[3] : p[1];
  a = linear::PairMax(a, Peer<8>(high ? p[0] : p[2]));
  b = linear::PairMax(b, Peer<8>(high ? p[1] : p[3]));
  uint32_t v = linear::PairMax(odd ? b : a, Peer<4>(odd ? a : b));
  v = linear::PairMax(v, Peer<2>(v));
  v = linear::PairMax(v, Peer<1>(v));
  const bool slow = __ballot(((v & 0xffff) - 1 < kNormalPeak - 1) | ((v >> 16) - 1 < kNormalPeak - 1));
  typedef unsigned short Pair __attribute__((ext_vector_type(2)));
  v = __builtin_bit_cast(uint32_t, Pair(__builtin_bit_cast(Pair, v) + __builtin_bit_cast(Pair, kFloorBias))) & 0xff80ff80u;
  own = v;
  const uint32_t peer = Peer<4>(v);
  a = odd ? peer : v;
  b = odd ? v : peer;
  const uint32_t c = Peer<8>(a), d = Peer<8>(b);
  p[0] = high ? c : a;
  p[1] = high ? d : b;
  p[2] = high ? a : c;
  p[3] = high ? b : d;
  return slow;
}

// The activation, group rounding and store of the 16 rows by 32 columns of a wave.
// values and scales: those of row first and of the first column.
__device__ __forceinline__ void StoreGroup(Bytes y, const linear::Float8 (&acc)[2], int first, int span, int lane,
                                           const Table& table) {
  uint32_t value[2][8], floors[4], own;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    value[0][i] = table(acc[0][i]);
    value[1][i] = table(acc[1][i]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    floors[i] = linear::PairMax(value[0][2 * i] | value[0][2 * i + 1] << 16, value[1][2 * i] | value[1][2 * i + 1] << 16);
  if (RowFloors(floors, own, lane)) {
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      if (first + 2 * i >= span) break;
      uint32_t peak = max(value[0][i], value[1][i]);
#pragma unroll
      for (int d = 8; d; d /= 2) peak = max(peak, __shfl_xor(peak, d, 16));
      const int biased = max(0, int(peak >> 7) - 8 + ((peak & 127) > 96));
      const int scale = biased ? biased + 1 : 0;
      const float inverse = __uint_as_float(unsigned(254 - kScaleExponent - scale) << 23);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint32_t code = Code(format::Expand(linear::RoundActivated(uint16_t(value[c][i]), biased)), inverse);
        y.values[i * 128 + c * 16] = uint8_t(code);
      }
      if (!lane) y.scales[i * 2 * Bytes::kGroups] = uint8_t(scale);
    }
    return;
  }
  // Two lanes of four store the scales of two rows. A row of zeros has a negative floor: any small scale is right.
  const int row = lane / 4 * 4 + lane % 2 * 2, field = max(lane % 2 ? int(own) >> 23 : int(own << 16) >> 23, 0);
  if (lane % 4 < 2 && first + row < span) y.scales[row * Bytes::kGroups] = uint8_t(field + 7);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (first + 2 * i >= span) break;
    // A row of zeros has a negative floor and gives zeros.
    // The factor 2^(1 - e) of the codes, where e is the exponent field of the floor.
    const int floor = int(i % 2 ? floors[i / 2] & 0xffff0000u : floors[i / 2] << 16);
    const float inverse = __int_as_float((128 << 23) - floor);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float x = __uint_as_float(value[c][i] << 16);
      const float power = __int_as_float(max(int(__float_as_uint(x) & 0x7f800000u), floor));
      const float sum = fmaf(power, 0x1p20f, x);
      const uint32_t code = Code(fmaf(power, -0x1p20f, sum), inverse);
      y.values[i * 128 + c * 16] = uint8_t(code);
    }
  }
}

}  // namespace crucible::nemochonk::kernels::native_activation
