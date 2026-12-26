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

}  // namespace crucible::exl3
