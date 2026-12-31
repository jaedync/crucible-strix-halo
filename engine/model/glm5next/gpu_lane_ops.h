// SPDX-License-Identifier: Apache-2.0
// Cross-lane moves and full-wave reductions of GLM-5.3 by DPP: no ds_bpermute and no LDS wait.
#pragma once

#include <hip/hip_runtime.h>

namespace crucible::glm5next {

// __shfl_xor(v, M) for M in {1, 2, 4, 8, 16}. A lane that EXEC masks off reads as zero, as with ds_bpermute.
template <int M, class T>
__device__ __forceinline__ T LaneXor(T v) {
  static_assert(sizeof(T) == 4 && (M == 1 || M == 2 || M == 4 || M == 8 || M == 16));
  int x = __builtin_bit_cast(int, v);
  if constexpr (M == 16) x = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, true);
  else x = __builtin_amdgcn_mov_dpp(x, 0x160 + M, 0xf, 0xf, true);
  return __builtin_bit_cast(T, x);
}

// Value of lane L for all lanes. Lane L must be active.
template <int L>
__device__ __forceinline__ float LaneValue(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), L));
}

// Sum of 32 lanes, distance 16 first. The order of the pairs decides the bits of the result.
__device__ __forceinline__ float LaneSum(float v) {
  v += LaneXor<16>(v);
  v += LaneXor<8>(v);
  v += LaneXor<4>(v);
  v += LaneXor<2>(v);
  return v + LaneXor<1>(v);
}

}  // namespace crucible::glm5next
