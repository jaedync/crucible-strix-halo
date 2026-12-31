// SPDX-License-Identifier: Apache-2.0
// All lanes must participate, including channels outside the logical output.
#pragma once

#include "../gfx1151/common.h"

namespace crucible::exl3 {

__device__ __forceinline__ void TransformIn(float (&x)[4], const uint16_t* scale, uint16_t* dst) {
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = RoundH(RoundH(x[i]) * Fp16ToFloat(scale[i]));
  Wht128Dpp(x);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Keep the normalization in FP32 until the final half conversion.
    float scaled = x[i] * kHadNorm;
    asm volatile("" : "+v"(scaled));
    dst[i] = __half_as_ushort(__float2half_rn(scaled));
  }
}

__device__ __forceinline__ void TransformOut(float (&x)[4], const uint16_t* scale, int valid, float* dst) {
  Wht128Dpp(x);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (i < valid) dst[i] = (x[i] * kHadNorm) * Fp16ToFloat(scale[i]);
}

// Vectorized 64-bit / 128-bit store variants keeping identical per-element arithmetic and rounding.
__device__ __forceinline__ void TransformInAligned64(float (&x)[4], const uint16_t* scale, uint16_t* dst) {
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = RoundH(RoundH(x[i]) * Fp16ToFloat(scale[i]));
  Wht128Dpp(x);
  uint16_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float scaled = x[i] * kHadNorm;
    asm volatile("" : "+v"(scaled));
    h[i] = __half_as_ushort(__float2half_rn(scaled));
  }
  if (!(uintptr_t(dst) & 7u)) {
    *reinterpret_cast<uint2*>(dst) = {uint32_t(h[0]) | (uint32_t(h[1]) << 16),
                                      uint32_t(h[2]) | (uint32_t(h[3]) << 16)};
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = h[i];
  }
}

__device__ __forceinline__ void TransformOutAligned128(float (&x)[4], const uint16_t* scale, int valid, float* dst) {
  Wht128Dpp(x);
  if (valid >= 4 && !(uintptr_t(dst) & 15u)) {
    *reinterpret_cast<float4*>(dst) = make_float4(
        (x[0] * kHadNorm) * Fp16ToFloat(scale[0]), (x[1] * kHadNorm) * Fp16ToFloat(scale[1]),
        (x[2] * kHadNorm) * Fp16ToFloat(scale[2]), (x[3] * kHadNorm) * Fp16ToFloat(scale[3]));
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < valid) dst[i] = (x[i] * kHadNorm) * Fp16ToFloat(scale[i]);
  }
}

}  // namespace crucible::exl3
