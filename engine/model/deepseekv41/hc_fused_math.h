// Element and index helpers shared by the fused Hyper-Connection kernel (hc_fused.h) and its pure host test
// (tests/deepseekv41/test_deepseekv41_hc_fused_host.cc). Each helper repeats the exact FP32 operation order of the
// existing default-mode kernels, so the fused kernel and the host proof run one definition of the arithmetic.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define DSV41_HC_HD __host__ __device__ __forceinline__
#else
#define DSV41_HC_HD inline
#endif

namespace crucible::deepseekv41::hc_fused {

inline constexpr int kHcThreads = 256;
inline constexpr int kHc = 4;
inline constexpr int kMix = (2 + kHc) * kHc;  // 24 projection columns: pre, post, 4x4 comb
inline constexpr int kRows = 4;               // rows per block, as in Dsv41HcTileKernel (R)
inline constexpr int kCols = 6;               // columns per block, as in Dsv41HcTileKernel (C)
inline constexpr int kColBlocks = kMix / kCols;
// Each thread must own whole float4 columns of all four streams, so dim must be a multiple of 4 * 256.
inline constexpr int kDimQuantum = 4 * kHcThreads;
static_assert(kColBlocks == kRows, "block x writes row x of its group: the column split must equal the row group");

struct F4 {
  float x, y, z, w;
};

DSV41_HC_HD uint32_t F32Bits(float x) { return __builtin_bit_cast(uint32_t, x); }
DSV41_HC_HD float BitsF32(uint32_t u) { return __builtin_bit_cast(float, u); }

// Same bits as Dsv41RoundBf16 (gpu_kernels.h). The result always has 16 zero low bits, NaN included.
// A select, not an early return: a branch per element splits the fused kernel into hundreds of blocks.
DSV41_HC_HD float RoundBf16(float x) {
  const uint32_t bits = F32Bits(x);
  const uint32_t nan_bits = bits | 0x00400000u;
  const uint32_t rne_bits = bits + 0x00007FFFu + ((bits >> 16) & 1u);
  return BitsF32(((bits & 0x7FFFFFFFu) > 0x7F800000u ? nan_bits : rne_bits) & 0xFFFF0000u);
}

// Lossless for RoundBf16 outputs: it keeps the 16 high bits of each value, which hold every set bit.
DSV41_HC_HD uint32_t PackBf16Pair(float lo, float hi) { return (F32Bits(lo) >> 16) | (F32Bits(hi) & 0xFFFF0000u); }
DSV41_HC_HD float UnpackLo(uint32_t p) { return BitsF32(p << 16); }
DSV41_HC_HD float UnpackHi(uint32_t p) { return BitsF32(p & 0xFFFF0000u); }

// Dsv41HcPostResKernel (hc == 4, round_bf16 == 1): post[k] * sub + sum_j comb[j][k] * residual[j], j ascending.
DSV41_HC_HD float PostResElem(float pk, float c0, float c1, float c2, float c3, float s, float v0, float v1, float v2,
                              float v3) {
  return RoundBf16(fmaf(c3, v3, fmaf(c2, v2, fmaf(c1, v1, fmaf(c0, v0, pk * s)))));
}

// Dsv41HcPreMixRmsNormKernel first loop (hc == 4, round_bf16 == 1).
DSV41_HC_HD float PreMixElem(float p0, float p1, float p2, float p3, float s0, float s1, float s2, float s3) {
  return RoundBf16(fmaf(p3, s3, fmaf(p2, s2, fmaf(p1, s1, p0 * s0))));
}

// Dsv41HcTileKernel per-float4 step: w lane first, x lane last.
DSV41_HC_HD float Dot4(F4 a, F4 b, float acc) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
}

// Slot j of a thread holds stream SlotStream(j) at float4 SlotChunk(j) * 256 + tid of that stream. Visiting
// j = 0, 1, ... walks the row exactly as Dsv41HcTileKernel's i = tid + 256 * j loop (stream-major).
DSV41_HC_HD int SlotStream(int j, int m_count) { return j / m_count; }
DSV41_HC_HD int SlotChunk(int j, int m_count) { return j % m_count; }
DSV41_HC_HD int Float4Index(int tid, int j, int m_count) {
  return SlotStream(j, m_count) * (kHcThreads * m_count) + kHcThreads * SlotChunk(j, m_count) + tid;
}

}  // namespace crucible::deepseekv41::hc_fused
