// SPDX-License-Identifier: Apache-2.0
// Cross-lane moves and full-wave reductions of Muse-Glimmer by DPP: no ds_bpermute and no LDS wait.
#pragma once

#include <hip/hip_runtime.h>

namespace crucible::muse_glimmer {

// __shfl_xor(v, M) for M in {1, 2, 4, 8, 16}. A lane that EXEC masks off reads as zero, as with ds_bpermute.
template <int M, class T>
__device__ __forceinline__ T LaneXor(T v) {
  static_assert(sizeof(T) == 4 && (M == 1 || M == 2 || M == 4 || M == 8 || M == 16));
  int x = __builtin_bit_cast(int, v);
  if constexpr (M == 16) x = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, true);
  else x = __builtin_amdgcn_mov_dpp(x, 0x160 + M, 0xf, 0xf, true);
  return __builtin_bit_cast(T, x);
}

// crucible::WaveSum with the same pairs in the same order (bitwise equal).
__device__ __forceinline__ float MuseWaveSum(float v) {
  v += LaneXor<1>(v);
  v += LaneXor<2>(v);
  v += LaneXor<4>(v);
  v += LaneXor<8>(v);
  return v + LaneXor<16>(v);
}

__device__ __forceinline__ float MuseWaveMax32(float v) {
  v = fmaxf(v, LaneXor<16>(v));
  v = fmaxf(v, LaneXor<8>(v));
  v = fmaxf(v, LaneXor<4>(v));
  v = fmaxf(v, LaneXor<2>(v));
  return fmaxf(v, LaneXor<1>(v));
}

// Barrier that orders LDS only. Global loads stay in flight across it.
__device__ __forceinline__ void MuseLocalSync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

}  // namespace crucible::muse_glimmer
