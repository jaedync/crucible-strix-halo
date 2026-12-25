// Opt-in BF16 GDN recurrent state storage (CRUCIBLE_GDN_STATE_BF16=1, A2-F6).
// Arithmetic inside GdnKernel and GdnVerifyKernel stays 100% FP32 in registers;
// conversion happens only at DRAM state load (bf16 -> f32) and committed state
// store (f32 -> bf16, round-to-nearest-even). Cuts per-stream GDN R+W traffic
// across 36 GDN layers from 226.5 MB to 113.25 MB (-113.25 MB/stream).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../model/flashnext/geometry.h"
#include "../switches.h"
#include "numerics.h"

#ifdef __HIPCC__
#include "../gfx1151/common.h"
#define GDN_BF16_HD __host__ __device__ __forceinline__
#else
#define GDN_BF16_HD inline
#endif

namespace crucible {

// Packed 8-row BF16 state layout per GDN layer (A2-F6, vectorized b128):
//   [48 heads][16 octets g][128 value cols j] of uint4 (8 BF16s = 16 bytes per lane).
// Within octet g and column j, the 4 dwords hold rows 8*g + 0..7 (two BF16s per dword,
// low 16 bits = even row, high 16 bits = odd row). Across 32 lanes (j = 0..31), one
// b128 load/store moves 512 contiguous bytes (4 full 128-byte cachelines) in one VMEM op:
// 8 loads + 8 stores in GdnKernel (8x fewer VMEM ops than FP32) and 16 + 16 in GdnVerifyKernel.
inline constexpr int kGdnBf16PackRows = 8;
inline constexpr int kGdnBf16Octets = kGdnDim / kGdnBf16PackRows;  // 16
inline constexpr size_t kGdnStateBf16MatrixBytes = size_t(kGdnStateFloats) * sizeof(uint16_t);
inline constexpr size_t kGdnStateBf16Bytes = kGdnStateBf16MatrixBytes + size_t(kGdnScaleFloats) * sizeof(float);
// Slot 63 of the 64-float scale tail (slots 0..47 hold per-head lazy prefill scales)
// records whether a SequenceState::gstate buffer currently holds BF16 (1.0f) or FP32 (0.0f).
// Keeping the tag inside the buffer makes conversions idempotent across snapshots and resets.
inline constexpr size_t kGdnStateBf16TagOffset = size_t(kGdnStateFloats) + kGdnScaleFloats - 1;
inline constexpr float kGdnStateBf16TagValue = 1.0f;

// Element index (in uint16_t units) of (head h, key row i, value col j) inside the packed
// 8-row BF16 buffer [48][16 octets][128 cols][8 rows].
GDN_BF16_HD size_t GdnBf16PackedIndex(int h, int i, int j) {
  const int g = i >> 3;
  const int e = i & 7;
  return (((size_t(h) * kGdnBf16Octets + g) * kGdnDim + j) * kGdnBf16PackRows) + e;
}

GDN_BF16_HD float Bf16ToFloat(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

// IEEE-754 round-to-nearest-even from float32 to bfloat16; preserves +/-0, +/-Inf, and quiet NaNs.
GDN_BF16_HD uint16_t FloatToBf16Rne(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t u = __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
#endif
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  return uint16_t((u + 0x7fffu + lsb) >> 16);
}

GDN_BF16_HD float RoundBf16Rne(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t u = __float_as_uint(x);
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounded = (u + 0x7fffu + lsb) & 0xffff0000u;
  const uint32_t qnan = (u & 0xffff0000u) | 0x00400000u;
  return __uint_as_float((u & 0x7fffffffu) > 0x7f800000u ? qnan : rounded);
#else
  return Bf16ToFloat(FloatToBf16Rne(x));
#endif
}

GDN_BF16_HD uint32_t PackBf16x2Rne(float lo, float hi) {
  return uint32_t(FloatToBf16Rne(lo)) | (uint32_t(FloatToBf16Rne(hi)) << 16);
}

GDN_BF16_HD void UnpackBf16x2(uint32_t w, float& lo, float& hi) {
  const uint32_t u0 = w << 16;
  const uint32_t u1 = w & 0xffff0000u;
#ifdef __HIP_DEVICE_COMPILE__
  lo = __uint_as_float(u0);
  hi = __uint_as_float(u1);
#else
  std::memcpy(&lo, &u0, sizeof(float));
  std::memcpy(&hi, &u1, sizeof(float));
#endif
}

// Reads CRUCIBLE_GDN_STATE_BF16 through GdnStateBf16FromEnv (default on for Qwen4 in numerics B,
// off on Flash-Next and under CRUCIBLE_EXACT=1).
inline bool GdnStateBf16On(bool use_pgdn = false) { return GdnStateBf16FromEnv(use_pgdn); }

// State transition predicates for SequenceState::gstate (idempotent BF16 tag check in DRAM):
// an unknown-format restored snapshot may hold BF16 even when gdn_state_bf16_ is false.
constexpr bool NeedGdnUnpackToFp32(bool gdn_bf16, bool gdn_bf16_unknown) {
  return gdn_bf16 || gdn_bf16_unknown;
}
constexpr bool NeedGdnMaterializeFp32Unpack(bool gdn_state_bf16, bool gdn_bf16, bool gdn_bf16_unknown) {
  return !gdn_state_bf16 && NeedGdnUnpackToFp32(gdn_bf16, gdn_bf16_unknown);
}
constexpr bool NeedGdnPackToBf16(bool gdn_state_bf16, bool gdn_bf16, bool gdn_bf16_unknown) {
  return gdn_state_bf16 && (!gdn_bf16 || gdn_bf16_unknown);
}

#ifdef __HIPCC__

using GdnBf16x8 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ GdnBf16x8 PackBf16x8Rne(const float* s) {
  GdnBf16x8 v;
  v[0] = PackBf16x2Rne(s[0], s[1]);
  v[1] = PackBf16x2Rne(s[2], s[3]);
  v[2] = PackBf16x2Rne(s[4], s[5]);
  v[3] = PackBf16x2Rne(s[6], s[7]);
  return v;
}

__device__ __forceinline__ void UnpackBf16x8(GdnBf16x8 v, float* s) {
  UnpackBf16x2(v[0], s[0], s[1]);
  UnpackBf16x2(v[1], s[2], s[3]);
  UnpackBf16x2(v[2], s[4], s[5]);
  UnpackBf16x2(v[3], s[6], s[7]);
}

inline constexpr int kGdnStateConvertMaxLayers = 64;
struct GdnStateBatch {
  float* layer[kGdnStateConvertMaxLayers];
};

#ifndef MODULAR_SKIP_SHARED_GLOBALS
// In-place FP32 [48][128][128] -> packed BF16 [48][16 octets][128 cols] (uint4), one block per layer.
// Ascending head order guarantees dst[h] ([32KB*h, 32KB*(h+1))) never overlaps src[h'] for h' > h.
// Unconditional block fence + barrier between loads and stores prevents WAR hazards across waves.
__global__ void __launch_bounds__(256) GdnStateFp32ToBf16Kernel(GdnStateBatch batch) {
  float* const base = batch.layer[blockIdx.x];
  if (base[kGdnStateBf16TagOffset] == kGdnStateBf16TagValue) return;
  GdnBf16x8* const dst_base = reinterpret_cast<GdnBf16x8*>(base);
  const int t = threadIdx.x, j = t & 127, hf = t >> 7;
  constexpr int kElemsPerHead = kGdnDim * kGdnDim;  // 16384 floats
  constexpr int kOctetsPerHead = kGdnBf16Octets * kGdnDim;  // 2048 uint4s (32768 B)
  for (int h = 0; h < kGdnHeads; ++h) {
    const float* const src = base + (size_t)h * kElemsPerHead + (size_t)hf * 64 * kGdnDim;
    GdnBf16x8* const dst = dst_base + (size_t)h * kOctetsPerHead + (size_t)hf * 8 * kGdnDim;
    GdnBf16x8 packed[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      float f[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) f[e] = src[(g * 8 + e) * kGdnDim + j];
      packed[g] = PackBf16x8Rne(f);
    }
    __threadfence_block();
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 8; ++g) dst[g * kGdnDim + j] = packed[g];
    __threadfence_block();
    __syncthreads();
  }
  // Zero the unused upper half [1572864, 3145728) so full-buffer snapshots are deterministic across transitions.
  const GdnBf16x8 zero = {0u, 0u, 0u, 0u};
  constexpr size_t kHalfVecs = size_t(kGdnHeads) * kOctetsPerHead;  // 98304 uint4s = 1572864 B
  for (size_t idx = t; idx < kHalfVecs; idx += 256) dst_base[kHalfVecs + idx] = zero;
  if (t == 0) base[kGdnStateBf16TagOffset] = kGdnStateBf16TagValue;
}

// In-place packed BF16 [48][16 octets][128 cols] (uint4) -> FP32 [48][128][128], one block per layer.
// Descending head order guarantees dst[h] ([64KB*h, 64KB*(h+1))) never overlaps src[h'] for h' < h.
// Unconditional block fence + barrier between loads and stores prevents WAR hazards across waves.
__global__ void __launch_bounds__(256) GdnStateBf16ToFp32Kernel(GdnStateBatch batch) {
  float* const base = batch.layer[blockIdx.x];
  if (base[kGdnStateBf16TagOffset] != kGdnStateBf16TagValue) return;
  const GdnBf16x8* const src_base = reinterpret_cast<const GdnBf16x8*>(base);
  const int t = threadIdx.x, j = t & 127, hf = t >> 7;
  constexpr int kElemsPerHead = kGdnDim * kGdnDim;  // 16384 floats
  constexpr int kOctetsPerHead = kGdnBf16Octets * kGdnDim;  // 2048 uint4s (32768 B)
  for (int h = kGdnHeads - 1; h >= 0; --h) {
    const GdnBf16x8* const src = src_base + (size_t)h * kOctetsPerHead + (size_t)hf * 8 * kGdnDim;
    float* const dst = base + (size_t)h * kElemsPerHead + (size_t)hf * 64 * kGdnDim;
    GdnBf16x8 packed[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) packed[g] = src[g * kGdnDim + j];
    __threadfence_block();
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      float f[8];
      UnpackBf16x8(packed[g], f);
#pragma unroll
      for (int e = 0; e < 8; ++e) dst[(g * 8 + e) * kGdnDim + j] = f[e];
    }
    __threadfence_block();
    __syncthreads();
  }
  if (t == 0) base[kGdnStateBf16TagOffset] = 0.0f;
}

inline void LaunchGdnStateFp32ToBf16(const std::vector<float*>& states, hipStream_t stream = nullptr) {
  for (size_t i = 0; i < states.size(); i += kGdnStateConvertMaxLayers) {
    GdnStateBatch b{};
    const size_t n = states.size() - i < size_t(kGdnStateConvertMaxLayers) ? states.size() - i : size_t(kGdnStateConvertMaxLayers);
    for (size_t j = 0; j < n; ++j) b.layer[j] = states[i + j];
    GdnStateFp32ToBf16Kernel<<<(unsigned)n, 256, 0, stream>>>(b);
  }
}

inline void LaunchGdnStateBf16ToFp32(const std::vector<float*>& states, hipStream_t stream = nullptr) {
  for (size_t i = 0; i < states.size(); i += kGdnStateConvertMaxLayers) {
    GdnStateBatch b{};
    const size_t n = states.size() - i < size_t(kGdnStateConvertMaxLayers) ? states.size() - i : size_t(kGdnStateConvertMaxLayers);
    for (size_t j = 0; j < n; ++j) b.layer[j] = states[i + j];
    GdnStateBf16ToFp32Kernel<<<(unsigned)n, 256, 0, stream>>>(b);
  }
}
#endif  // !MODULAR_SKIP_SHARED_GLOBALS

#endif  // __HIPCC__

}  // namespace crucible

#undef GDN_BF16_HD
