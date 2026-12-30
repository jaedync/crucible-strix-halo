// gfx11 raw-buffer loads. The compiler's non-temporal pointer hint is a separate interface.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace crucible {

typedef unsigned int U32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 LoadNT(const void* p) {
  const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
}

// 32-bit data and raw bounds checks. Keep the vector offset separate from the
// uniform byte offset: prefetch rings rely on zero for out-of-range vector loads.
constexpr int kBufferWord3 = 0x31004000;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t StreamRsrc(const uint32_t* base, uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<uint32_t*>(base), short(0), int(bytes), kBufferWord3);
}

constexpr int kCacheDefault = 0;
constexpr int kCacheDlc = 4;
constexpr int kCacheSlcDlc = 6;  // slc | dlc for decode weights
constexpr int kCacheStream = 7;  // glc | slc | dlc for one-pass dense prefill weights

// Maps logical non-temporal decode policy (kCacheDlc = 4) to hardware slc+dlc (kCacheSlcDlc = 6)
// while preserving kCacheDefault (0) for CRUCIBLE_STATIC_CACHE=0 rollback and multi-WG prefill GEMMs.
constexpr int DecodeStreamCacheHint(int cache) noexcept {
  return (cache == kCacheDlc) ? kCacheSlcDlc : cache;
}

template <int Hint>
__device__ __forceinline__ U32x4 LoadB128(__amdgpu_buffer_rsrc_t resource, uint32_t lane_bytes,
                                          uint32_t uniform_bytes) {
  static_assert(Hint >= 0 && Hint <= 7, "gfx11 load modifiers use three bits");
  return __builtin_amdgcn_raw_buffer_load_b128(resource, lane_bytes, uniform_bytes, Hint);
}

}  // namespace crucible
