// Host-and-device arithmetic helpers for Qwen4-35B-A3B-FP8 (OCP FP8 E4M3FN 128x128 block-scaled
// MoE, FP8/BF16 PLE n-gram table, and BF16 dense linears).
// Pure C++20 on host (zero HIP dependency) and __device__ under hipcc, so CPU unit tests and GPU
// kernels share one exact mathematical definition.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define Q4_HD __host__ __device__ __forceinline__
#else
#define Q4_HD inline
#endif

namespace crucible::qwen4 {

constexpr int kFp8Block = 128;

// Per-expert device pointers for FP8 128x128 block-scaled routed experts (gate=0, up=1, down=2).
struct Fp8ExpertPtrs {
  const uint8_t* w[3];    // [O][I] F8_E4M3 codes
  const float* scale[3];  // [ceil(O/128)][ceil(I/128)] F32 weight_scale_inv
};

Q4_HD constexpr int Fp8Grid(int n) {
  return static_cast<int>((static_cast<int64_t>(n) + kFp8Block - 1) / kFp8Block);
}

Q4_HD float BitsToF32(uint32_t u) { return __builtin_bit_cast(float, u); }
Q4_HD uint32_t F32ToBits(float f) { return __builtin_bit_cast(uint32_t, f); }

Q4_HD float Bf16ToF32(uint16_t b) { return BitsToF32(uint32_t(b) << 16); }

// Round to nearest BF16, ties to even (matches PyTorch torch.bfloat16). NaN stays quiet NaN.
Q4_HD uint16_t F32ToBf16(float f) {
  const uint32_t u = F32ToBits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// OCP FP8 E4M3FN -> exact IEEE FP32 (no infinities; 0x7F and 0xFF are NaN).
// Normal (e in 1..15, not 0x7F): (-1)^s * 2^(e-7) * (1 + m/8).
// Subnormal (e == 0, m in 1..7): (-1)^s * m * 2^-9. Zero (e == 0, m == 0): +/-0.0.
Q4_HD float E4m3FnToF32(uint8_t c) {
  const uint32_t s = uint32_t(c & 0x80u) << 24;
  const uint32_t em = c & 0x7fu;
  if (em == 0x7fu) return BitsToF32(s | 0x7fc00000u);
  if (em < 8u) return BitsToF32(s | F32ToBits(float(em) * 0.001953125f));  // em * 2^-9
  return BitsToF32(s | ((em + (120u << 3)) << 20));
}

// Fast branchless E4M3FN -> FP32 for finite weights (every code except 0x7F/0xFF is exact).
// On gfx1151, (em < 8u) lowers to a single v_cndmask_b32 with zero branch divergence.
Q4_HD float E4m3FnFiniteToF32(uint8_t c) {
  const uint32_t s = uint32_t(c & 0x80u) << 24;
  const uint32_t em = c & 0x7fu;
  const uint32_t norm = s | ((em + 0x3c0u) << 20);
  const float sub = BitsToF32(s | F32ToBits(float(em) * 0.001953125f));
  return em < 8u ? sub : BitsToF32(norm);
}

// Every finite E4M3FN value (+/-2^-9 .. +/-448.0, 3 mantissa bits) is bit-exact in IEEE FP16.
Q4_HD _Float16 E4m3FnFiniteToF16(uint8_t c) { return static_cast<_Float16>(E4m3FnFiniteToF32(c)); }

// Exact dequantization of one element in a 128x128 block-scaled FP8 matrix [O, I].
// weight_scale_inv has shape [Fp8Grid(O), Fp8Grid(I)] stored row-major as F32.
Q4_HD float Fp8BlockWeight(const uint8_t* codes, const float* scale_inv, int I, int o, int i) {
  const int sb = o / kFp8Block;
  const int kb = i / kFp8Block;
  const int k_blocks = Fp8Grid(I);
  return E4m3FnToF32(codes[size_t(o) * size_t(I) + size_t(i)]) * scale_inv[size_t(sb) * size_t(k_blocks) + size_t(kb)];
}

// Exact dequantization of one element in the scalar-scaled FP8 PLE n-gram table.
// Matches Crucible's PleBf16GatherKernel rounding (round to FP16 for consistent decode/prefill).
Q4_HD float PleFp8Value(uint8_t code, float weight_scale) {
  return static_cast<float>(static_cast<_Float16>(E4m3FnToF32(code) * weight_scale));
}

// Reference CPU dense BF16 matmul: y[r, o] = sum_i Bf16ToF32(W[o, i]) * x[r, i].
inline void RefBf16Matmul(const uint16_t* w, int O, int I, const float* x, int R, float* y) {
  for (int r = 0; r < R; ++r) {
    for (int o = 0; o < O; ++o) {
      float acc = 0.f;
      const uint16_t* row = w + size_t(o) * size_t(I);
      const float* xr = x + size_t(r) * size_t(I);
      for (int i = 0; i < I; ++i) acc += Bf16ToF32(row[i]) * xr[i];
      y[size_t(r) * size_t(O) + size_t(o)] = acc;
    }
  }
}

// Reference CPU FP8 128x128 block-scaled matmul: y[r, o] = sum_i Fp8BlockWeight(w, s, I, o, i) * x[r, i].
inline void RefFp8BlockMatmul(const uint8_t* w, const float* scale_inv, int O, int I, const float* x, int R, float* y) {
  const int k_blocks = Fp8Grid(I);
  for (int r = 0; r < R; ++r) {
    const float* xr = x + size_t(r) * size_t(I);
    for (int o = 0; o < O; ++o) {
      const uint8_t* row = w + size_t(o) * size_t(I);
      const float* sr = scale_inv + size_t(o / kFp8Block) * size_t(k_blocks);
      float acc = 0.f;
      for (int kb = 0; kb < k_blocks; ++kb) {
        const int i0 = kb * kFp8Block;
        const int i1 = (i0 + kFp8Block < I) ? (i0 + kFp8Block) : I;
        float blk = 0.f;
        for (int i = i0; i < i1; ++i) blk += E4m3FnToF32(row[i]) * xr[i];
        acc += blk * sr[kb];
      }
      y[size_t(r) * size_t(O) + size_t(o)] = acc;
    }
  }
}

}  // namespace crucible::qwen4
