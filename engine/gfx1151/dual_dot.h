// Keep both FP32 dependency chains visible to LLVM's gfx11 dual-issue pass.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace crucible {

__device__ __forceinline__ float Dot2(__half2 a, __half2 b, float c) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}

// Each accumulator must consume a then b. Combining the products before the
// accumulation changes rounding. The two accumulators must be distinct.
__device__ __forceinline__ void DualDot2(const __half2 w[4], __half2 a, __half2 b, float& x, float& y) {
  x = Dot2(w[0], a, x);
  x = Dot2(w[1], b, x);
  y = Dot2(w[2], a, y);
  y = Dot2(w[3], b, y);
}

}  // namespace crucible
