// State strips of the split GDN verify kernels: the arithmetic of one wave (16 key rows x 32 value columns).
#pragma once

#include "gdn_state_bf16.h"
#include "ops.h"

namespace crucible {

// One wave holds 16 key rows x 32 value columns of the state. Decay the strip and return its part of m = S^T k.
__device__ __forceinline__ float GdnStripDecay(float (&S)[16], const float4 (&kv)[4], float decay) {
  float mw = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    S[4 * c + 0] *= decay; mw += S[4 * c + 0] * kv[c].x;
    S[4 * c + 1] *= decay; mw += S[4 * c + 1] * kv[c].y;
    S[4 * c + 2] *= decay; mw += S[4 * c + 2] * kv[c].z;
    S[4 * c + 3] *= decay; mw += S[4 * c + 3] * kv[c].w;
  }
  return mw;
}
// Pin the single rounding in both paths. Otherwise clang can share a rounded k * delta
// between replay and forward for one key and fuse the rest. With q4, also return the strip's part of y.
__device__ __forceinline__ float GdnStripUpdate(float (&S)[16], const float4 (&kv)[4], float delta, const float4* q4) {
  float yw = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 qv = q4[c];
    S[4 * c + 0] = fmaf(kv[c].x, delta, S[4 * c + 0]); yw += S[4 * c + 0] * qv.x;
    S[4 * c + 1] = fmaf(kv[c].y, delta, S[4 * c + 1]); yw += S[4 * c + 1] * qv.y;
    S[4 * c + 2] = fmaf(kv[c].z, delta, S[4 * c + 2]); yw += S[4 * c + 2] * qv.z;
    S[4 * c + 3] = fmaf(kv[c].w, delta, S[4 * c + 3]); yw += S[4 * c + 3] * qv.w;
  }
  return yw;
}
__device__ __forceinline__ void GdnStripUpdate(float (&S)[16], const float4 (&kv)[4], float delta) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    S[4 * c + 0] = fmaf(kv[c].x, delta, S[4 * c + 0]);
    S[4 * c + 1] = fmaf(kv[c].y, delta, S[4 * c + 1]);
    S[4 * c + 2] = fmaf(kv[c].z, delta, S[4 * c + 2]);
    S[4 * c + 3] = fmaf(kv[c].w, delta, S[4 * c + 3]);
  }
}
template <class StateT, int CACHE, class Rsrc>
__device__ __forceinline__ void GdnStripStore(const float (&S)[16], Rsrc state_rs, int jo, int w) {
  if constexpr (sizeof(StateT) == sizeof(uint16_t)) {
    __builtin_amdgcn_raw_buffer_store_b128(PackBf16x8Rne(S), state_rs, jo, w * 4096, CACHE);
    __builtin_amdgcn_raw_buffer_store_b128(PackBf16x8Rne(S + 8), state_rs, jo + 2048, w * 4096, CACHE);
  } else {
#pragma unroll
    for (int ii = 0; ii < 16; ++ii) {
      const int k_idx = w * 16 + ii;
      __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(S[ii]), state_rs, jo + (k_idx & 7) * 512,
                                            (k_idx >> 3) * 4096, CACHE);
    }
  }
}

}  // namespace crucible
