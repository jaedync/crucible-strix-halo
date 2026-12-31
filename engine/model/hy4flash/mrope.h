// The last two pairs stay on the time plane, after ten complete T/H/W triples.
#pragma once

#include "hy4flash_tu_api.h"
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#endif

namespace crucible::hy4flash {

#ifdef __HIPCC__
__host__ __device__
#endif
constexpr int Hy4RopePlane(int pair) { return pair < 30 ? pair % 3 : 0; }

// Workspace regions include bank padding. The two partial regions alias, and
// the larger region covers both a short prompt and a full vocabulary head.
template <class T = float>
inline T* Hy4Ptr(const Hy4Pass& p, Hy4Region r) {
  return reinterpret_cast<T*>(p.workspace.base + r.offset);
}
inline int Hy4Stride(Hy4Region r) { return int(r.stride_bytes / sizeof(float)); }
inline Hy4LinearScratch Hy4Scratch(const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  return {Hy4Ptr<uint16_t>(p, l.linear_in), Hy4Ptr(p, l.linear_partial), l.linear_in.bytes,
          std::max(l.linear_partial.bytes, l.head_partial.bytes)};
}

#ifdef __HIPCC__
__device__ inline Hy4Axes Hy4RowAxes(const Hy4DeviceSlot& slot, int local, const Hy4Axes* slot_axes) {
  if (slot_axes) return slot_axes[local];
  const int pos = (slot.rotary ? slot.rotary->next_time : *slot.pos_dev) + local;
  return {pos, pos, pos};
}

// Sine and cosine of one pair. All heads of a row share them. The FP64
// reduction is slow, so compute it once per row where possible.
__device__ inline float2 Hy4RopeTrig(int pair, Hy4Axes axes, const double* inv_freq) {
  constexpr double kTwoPi = 0x1.921fb54442d18p+2, kInvTwoPi = 0x1.45f306dc9c883p-3;
  const int dim = Hy4RopePlane(pair);
  const int pos = dim == 0 ? axes.time : dim == 1 ? axes.height : axes.width;
  const double raw = double(pos) * inv_freq[pair];
  const double red = raw - rint(raw * kInvTwoPi) * kTwoPi;
  double sd, cd;
  sincos(red, &sd, &cd);
  return {float(sd), float(cd)};
}

__device__ inline void Hy4RotatePair(float* tail64, int pair, float2 trig) {
  const float s = trig.x, c = trig.y;
  float* x = tail64 + 2 * pair;
  const float a = x[0], b = x[1];
  x[0] = a * c - b * s;
  x[1] = a * s + b * c;
}

__device__ inline void Hy4RotatePair(float* tail64, int pair, Hy4Axes axes, const double* inv_freq) {
  Hy4RotatePair(tail64, pair, Hy4RopeTrig(pair, axes, inv_freq));
}

template <bool HasAxes>
__global__ void __launch_bounds__(256) Hy4MRopeAdjacentKernel(
    float* data, int heads, int head_dim, int stride, const double* inv_freq,
    const int32_t* pos_dev, const Hy4Axes* axes) {
  const int row = blockIdx.x, head = blockIdx.y * 8 + threadIdx.x / 32;
  if (head >= heads) return;
  Hy4Axes a;
  if constexpr (HasAxes) a = axes[row];
  else {
    const int pos = *pos_dev + row;
    a = {pos, pos, pos};
  }
  Hy4RotatePair(data + size_t(row) * stride + (head + 1) * head_dim - kRope, threadIdx.x % 32, a, inv_freq);
}

// The index and latent planes use the same FP8 E4M3FN and UE8M0 encodings.
__device__ inline float Hy4Half(uint16_t u) { return Fp16ToFloat(u); }
__device__ inline float Hy4Bf16(uint16_t u) { return Bf16(u); }
__device__ inline uint16_t Hy4BfBits(float value) {
  const uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}
__device__ inline float Hy4Fp8(uint8_t code) {
  const unsigned m = code & 127u;
  const unsigned mag = m == 127 ? 0x7fc00000u : m < 8 ? __float_as_uint(float(m) * 0x1p-9f)
                                                              : (m << 20) + (120u << 23);
  return __uint_as_float(mag | (unsigned(code & 128u) << 24));
}
__device__ inline uint8_t Hy4EncodeFp8(float value) {
  if (isnan(value)) return 127;
  const uint8_t sign = signbit(value) ? 128 : 0;
  const float mag = fabsf(value);
  if (mag >= 448.f) return sign | 126;
  if (mag < 0x1p-6f) return sign | uint8_t(rintf(mag * 512.f));
  const uint32_t bits = __float_as_uint(mag);
  const uint32_t rounded = bits + 0x7ffffu + ((bits >> 20) & 1);
  return sign | uint8_t((rounded >> 20) - (120u << 3));
}
__device__ inline float Hy4Scale(uint8_t code) {
  return __uint_as_float(code ? unsigned(code) << 23 : 0x00400000u);
}
__device__ inline uint8_t Hy4ScaleCode(float max_abs, float max_code) {
  // Round upwards to prevent saturation. Keep the divisor normal for zero groups.
  const unsigned bits = __float_as_uint(max_abs / max_code);
  const unsigned exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  return uint8_t(min(254u, max(1u, exponent)));
}
#endif
}  // namespace crucible::hy4flash
