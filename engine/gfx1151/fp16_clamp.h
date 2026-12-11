// IEEE-754 float32 -> float16 range clamp that preserves NaN and signed zero.
#pragma once

#include <math.h>

namespace crucible {

#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
float ClampFp16Range(float x) {
  return fabsf(x) > 65504.f ? copysignf(65504.f, x) : x;
}

}  // namespace crucible
