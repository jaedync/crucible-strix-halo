// Native DeepSeek block-scaled E4M3FN matrices. No expanded weight buffer.
#pragma once

#include "gpu_kernels.h"
#include "router_wmma.h"

namespace crucible::deepseekv41 {

// Preserve the float4 FMA order and wave reduction of Dsv41DenseLinearF32TiledKernel.
// A single launch over z also covers interleaved wo_a input and output groups.
template <int Tile, bool Stream>
__device__ __forceinline__ void Dsv41Fp8Dot(const Dsv41DeviceLinear& lin, int o, int r0,
                                            const float* x, int rows, bool round, float* y) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int group = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int in = lin.in_dim, out = lin.out_dim;
  const auto* w = Dsv41UniformPtr(lin.weight_fp8) + size_t(o) * in;
  const auto* scales = Dsv41UniformPtr(lin.block_scale) + size_t(o / 32) * (in / 32);
  const auto rs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(w), in);
  float acc[Tile] = {};
  for (int i = lane * 4; i < in; i += 128) {
    const uint32_t codes = __builtin_amdgcn_raw_buffer_load_b32(rs, i, 0, Stream ? kDsv41StreamOnceAux : 0);
    const float scale = Dsv41BlockScale(scales[i / 32]);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = Dsv41F8E4M3FnToF32(uint8_t(codes >> (8 * j))) * scale;
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
      if (r0 + r >= rows) break;
      const size_t row = size_t(r0 + r) * gridDim.z + group;
      const float4 a = *reinterpret_cast<const float4*>(x + row * in + i);
      acc[r] = fmaf(a.x, v[0], fmaf(a.y, v[1], fmaf(a.z, v[2], fmaf(a.w, v[3], acc[r]))));
    }
  }
#pragma unroll
  for (int r = 0; r < Tile; ++r) {
    if (r0 + r >= rows) break;
    const float value = Dsv41WaveSum(acc[r]);
    const size_t row = size_t(r0 + r) * gridDim.z + group;
    if (lane == 0) y[row * out + o] = round ? Dsv41RoundBf16(value) : value;
  }
#endif
}

template <int Tile, bool Stream>
__global__ void __launch_bounds__(128) Dsv41Fp8GemvKernel(
    Dsv41DeviceLinear single, const Dsv41DeviceLinear* groups, const float* x, int rows, bool round, float* y) {
  const auto& lin = groups ? groups[blockIdx.z] : single;
  Dsv41Fp8Dot<Tile, Stream>(lin, blockIdx.x * 4 + (threadIdx.x >> 5), blockIdx.y * Tile, x, rows, round, y);
}

// All finite E4M3FN codes fit in FP16 *before* the shared exponent is applied.
// Applying that exponent to each FP32 partial avoids FP16 range loss on the weights.
__global__ void __launch_bounds__(128) Dsv41Fp8WmmaKernel(
    Dsv41DeviceLinear single, const Dsv41DeviceLinear* groups, const float* x, int rows, bool round, float* y) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int group = blockIdx.z;
  const auto& lin = groups ? groups[group] : single;
  const int in = lin.in_dim, out = lin.out_dim;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int first = blockIdx.y * 32, col = blockIdx.x * 64 + wave * 16 + (lane & 15);
  const auto* w = Dsv41UniformPtr(lin.weight_fp8);
  const auto* sc = Dsv41UniformPtr(lin.block_scale);
  alignas(16) __shared__ _Float16 hi[32][32], lo[32][32];
  __shared__ float inv[32];
  __shared__ int precise;
  if (threadIdx.x == 0) precise = 0;
  GemmGroupSync();
  GemmF8 sum[2] = {};
  for (int k = 0; k < in; k += 32) {
    const uint8_t block_code = col < out ? sc[size_t(col / 32) * (in / 32) + k / 32] : 0;
    bool extreme = block_code > 127;
    // Eight lanes share an activation row. Split each scaled value into its
    // nearest half and the residual, preserving non-BF16 activations too.
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int r = m * 16 + threadIdx.x / 8, i = (lane & 7) * 4;
      const size_t row = size_t(first + r) * gridDim.z + group;
      const float4 a = first + r < rows ? *reinterpret_cast<const float4*>(x + row * in + k + i) : float4{};
      float peak = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
#pragma unroll
      for (int d = 4; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d));
      extreme |= peak > kRouterWmmaMaxPeak;
      const int e = RouterWmmaScaleExponent(peak);
      if (!i) inv[r] = RouterWmmaPow2(-e);
      const float v[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float z = v[j] * RouterWmmaPow2(e);
        const _Float16 high = static_cast<_Float16>(z);
        // Inexact subnormals and residuals below half an FP16 quantum
        // can accumulate across the entire projection, even at unit scale.
        const float residual = z - float(high);
        extreme |= residual != 0.f && (fabsf(z) < 0x1p-14f || fabsf(residual) <= 0x1p-25f);
        hi[r][i + j] = high;
        lo[r][i + j] = static_cast<_Float16>(residual);
      }
    }
    if (extreme) atomicExch(&precise, 1);
    GemmGroupSync();
    if (precise) break;
    if (col < out) {
      GemmF8 partial[2] = {};
#pragma unroll
      for (int half_k = 0; half_k < 2; ++half_k) {
        const auto packed = *reinterpret_cast<const U32x4*>(w + size_t(col) * in + k + half_k * 16);
        GemmH16 b;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint8_t code = packed[j / 4] >> ((j % 4) * 8);
          // The exponent bias difference is eight. Scale the exact FP16 subnormals too.
          const uint16_t bits = ((code & 128u) << 8) | ((code & 127u) << 7);
          b[j] = static_cast<_Float16>(float(__builtin_bit_cast(_Float16, bits)) * 256.f);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int r = m * 16 + (lane & 15);
          GemmH16 a, residual;
          __builtin_memcpy(&a, &hi[r][half_k * 16], sizeof(a));
          __builtin_memcpy(&residual, &lo[r][half_k * 16], sizeof(residual));
          auto v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(residual, b, GemmF8{});
          partial[m] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, v);
        }
      }
      const float scale = Dsv41BlockScale(block_code);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int r = m * 16 + 2 * z + (lane >> 4);
          sum[m][z] = fmaf(partial[m][z] * inv[r], scale, sum[m][z]);
        }
      }
    }
    GemmGroupSync();
  }
  // Keep the rare range fallback outside the tile loop. A single-row dot
  // avoids keeping eight row pointers live beside the WMMA descriptors.
  if (precise) {
#pragma clang loop unroll(disable)
    for (int o = blockIdx.x * 64 + wave; o < out && o < (blockIdx.x + 1) * 64; o += 4) {
#pragma clang loop unroll(disable)
      for (int r = first; r < first + 32 && r < rows; ++r)
        Dsv41Fp8Dot<1, false>(lin, o, r, x, rows, round, y);
    }
    return;
  }
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = first + m * 16 + 2 * z + (lane >> 4);
      if (r < rows && col < out) {
        const size_t row = size_t(r) * gridDim.z + group;
        y[row * out + col] = round ? Dsv41RoundBf16(sum[m][z]) : sum[m][z];
      }
    }
  }
#endif
}

}  // namespace crucible::deepseekv41
