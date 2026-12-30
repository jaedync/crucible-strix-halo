// Wave32 gfx1151 HIP kernels for DeepSeek-V4.1-Flash (deepseek_v41).
// Covers: Embed+HC expand, Dense linear, RMSNorm, shifted 4-stream Hyper-Connections (Sinkhorn + pre/post),
// adjacent-pair RoPE (fwd/inv), FP8/FP4 activation quantization, sliding-window KV ring + split-bank sparse attention
// with attn_sink, ratio-r Compressor pooling, two-level sparse Indexer, Engram gated injection,
// sqrtsoftplus + noaux_tc MoE gate, asymmetric clamped SwiGLU, EXL3 mul1 K in {1, 15, 2, 25, 3, 35, 4..8} GEMV/WMMA,
// channel-staggered K=1..3 MoE decode GEMV + grouped WMMA prefill, and DSpark MTP kernels.
// Compiled with SCRATCH=0, VSPILL=0, SSPILL=0 on ROCm 10.2 gfx1151.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../exl3/kernels/sub2_mul1.h"
#include "../../gfx1151/common.h"
#include "gpu_state.h"
#include "native_kv.h"
#include "gpu_weights.h"
#include "prefill_policy.h"

namespace crucible::deepseekv41 {

template <class T>
__device__ __forceinline__ const T* Dsv41UniformPtr(const T* p) {
  const uint64_t u = reinterpret_cast<uint64_t>(p);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<const T*>((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo));
}

template <int K>
__device__ __forceinline__ Dsv41ExpertColumn Dsv41ExpertLayout(const Dsv41DeviceLinear& lin, int b,
                                                             int tiles, int out_dim) {
  const bool striped = Dsv41ExpertColumn::Supports(K) && __builtin_amdgcn_readfirstlane(lin.striped);
  return Dsv41ExpertColumn(b, tiles, out_dim >> 4, striped);
}

__device__ __forceinline__ float Dsv41RoundBf16(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return __uint_as_float((bits | 0x00400000u) & 0xFFFF0000u);
  }
  const uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return __uint_as_float((bits + bias) & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t Dsv41F32ToBf16Bits(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>(((bits | 0x00400000u) >> 16) & 0xFFFFu);
  }
  const uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16);
}

__device__ __forceinline__ float Dsv41Bf16BitsToF32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256)
Dsv41F32ToBf16CopyKernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n,
                          const int* positions = nullptr, int ratio = 1, int width = 0) {
  if (positions) dst += static_cast<size_t>(positions[0] / ratio) * width;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x); i < n; i += stride) {
    dst[i] = Dsv41F32ToBf16Bits(src[i]);
  }
}

__device__ __forceinline__ float Dsv41WaveSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

__device__ __forceinline__ float Dsv41WaveMax(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

__device__ __forceinline__ float Dsv41BlockSum256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  v = Dsv41WaveSum(v);
  // Barrier before writing shared reduction scratch prevents WAR races with any prior reduction.
  __syncthreads();
  if (lane == 0) smem[wave] = v;
  __syncthreads();
  float total = 0.0f;
  if (wave == 0) {
    total = (lane < 8) ? smem[lane] : 0.0f;
    total = Dsv41WaveSum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

// Exact device IEEE-754 RNE FP8 E4M3FN and FP4 E2M1FN helpers matching engram_reader.h bit-for-bit.
__device__ __forceinline__ float Dsv41BlockScale(uint8_t code) {
  // UE8M0 code zero is 2^-127, not zero. The uploader rejects code 255.
  return __uint_as_float(code ? unsigned(code) << 23 : 0x00400000u);
}

__device__ __forceinline__ uint8_t Dsv41F32ToF8E4M3Fn(float x) {
  if (isnan(x)) return 0x7Fu;
  const uint8_t sign = signbit(x) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {  // < 2^-6: subnormal range
    const int q = static_cast<int>(rintf(ax * 512.0f));
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  const uint32_t bits = __float_as_uint(ax);
  uint32_t f_exp = (bits >> 23) & 0xFFu;
  const uint32_t f_man = bits & 0x007FFFFFu;
  uint32_t m = f_man >> 20;
  const uint32_t rem = f_man & 0x000FFFFFu;
  if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) != 0u)) {
    ++m;
    if (m == 8u) {
      m = 0u;
      ++f_exp;
    }
  }
  const uint32_t e4 = f_exp - 120u;
  if (e4 > 15u || (e4 == 15u && m >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (e4 << 3) | m);
}

__device__ __forceinline__ float Dsv41FastRoundPow2Scale(float val) {
  const uint32_t bits = __float_as_uint(val);
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  if ((bits & 0x007FFFFFu) != 0u) ++exp;
  exp = max(-126, min(127, exp));
  return __uint_as_float(static_cast<uint32_t>(exp + 127) << 23);
}

__device__ __forceinline__ float Dsv41QuantDequantFp4(float x) {
  const float s = signbit(x) ? -1.0f : 1.0f;
  const float ax = fabsf(x);
  const float q = (ax <= 0.25f) ? 0.0f
                  : (ax < 0.75f)  ? 0.5f
                  : (ax <= 1.25f) ? 1.0f
                  : (ax < 1.75f)  ? 1.5f
                  : (ax <= 2.5f)  ? 2.0f
                  : (ax < 3.5f)   ? 3.0f
                  : (ax <= 5.0f)  ? 4.0f
                                  : 6.0f;
  return s * q;
}

// ---------------------------------------------------------------------------
// 0. Embedding Expand, Dense Linear, Activation Quantization (FP8/FP4)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41EmbedExpandKernel(const uint16_t* __restrict__ embed_bf16, const int* __restrict__ token_ids, int rows, int hc,
                       int dim, float* __restrict__ out_streams, float* __restrict__ out_pre_mix) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tok = token_ids[row];
  const uint16_t* emb = embed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
  float* dst = out_streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float v = crucible::Bf16(emb[d]);
    for (int c = 0; c < hc; ++c) dst[c * dim + d] = v;
  }
  if (out_pre_mix != nullptr && static_cast<int>(threadIdx.x) < hc) {
    out_pre_mix[static_cast<size_t>(row) * static_cast<size_t>(hc) + threadIdx.x] =
        (threadIdx.x == 0) ? 1.0f : 0.0f;
  }
}

// Vectorized multi-row dense F32 linear y = x @ W^T (8 outputs per block, up to 8 rows/tile, float4 loads, SCRATCH=0).
template <int R_TILE>
__global__ void __launch_bounds__(256)
Dsv41DenseLinearF32TiledKernel(const float* __restrict__ x, const float* __restrict__ w, int rows, int in_dim,
                               int out_dim, int round_bf16, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int n_waves = static_cast<int>(blockDim.x) >> 5;
  const int r0 = static_cast<int>(blockIdx.y) * R_TILE;
  const int o = static_cast<int>(blockIdx.x) * n_waves + wave;
  if (r0 >= rows || o >= out_dim) return;
  const int nt = (r0 + R_TILE <= rows) ? R_TILE : (rows - r0);
  const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
  float acc[R_TILE];
#pragma unroll
  for (int r = 0; r < R_TILE; ++r) acc[r] = 0.0f;

  if ((in_dim & 3) == 0) {
    const int n4 = in_dim >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    for (int i = lane; i < n4; i += 32) {
      const float4 wv = w4[i];
#pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        if (r < nt) {
          const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0 + r) * static_cast<size_t>(in_dim))[i];
          acc[r] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc[r]))));
        }
      }
    }
  } else {
    for (int i = lane; i < in_dim; i += 32) {
      const float wv = wr[i];
#pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        if (r < nt) {
          acc[r] = fmaf(x[static_cast<size_t>(r0 + r) * static_cast<size_t>(in_dim) + i], wv, acc[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R_TILE; ++r) {
    if (r < nt) {
      const float s = Dsv41WaveSum(acc[r]);
      if (lane == 0) {
        out[static_cast<size_t>(r0 + r) * static_cast<size_t>(out_dim) + o] = round_bf16 ? Dsv41RoundBf16(s) : s;
      }
    }
  }
}

// Vectorized native-F16 dense linear y = x @ W^T (0-ULP lossless on F16 weights, uint4 8-half coalesced loads,
// row-invariant accumulation order across R_TILE=1..8 for exact AR == verify parity, SCRATCH=0).
template <int R_TILE, bool Selected = false>
__global__ void __launch_bounds__(256)
Dsv41DenseLinearF16TiledKernel(const float* __restrict__ x, const __half* __restrict__ w_f16, int rows, int in_dim,
                               int out_dim, int round_bf16, float* __restrict__ out,
                               const int* __restrict__ blocks = nullptr) {
  constexpr int kSxRows = (R_TILE > 1) ? R_TILE : 1;
  constexpr int kSxCols = (R_TILE > 1) ? 256 : 1;
  alignas(16) __shared__ float s_x[kSxRows][kSxCols];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int n_waves = static_cast<int>(blockDim.x) >> 5;
  const int r0 = static_cast<int>(blockIdx.y) * R_TILE;
  int o = static_cast<int>(blockIdx.x) * n_waves + wave;
  if constexpr (Selected) o = blocks[o / 128] * 128 + o % 128;
  if (r0 >= rows) return;
  const bool valid_o = (o < out_dim);
  const int nt = (r0 + R_TILE <= rows) ? R_TILE : (rows - r0);
  const __half* wr = valid_o ? (w_f16 + static_cast<size_t>(o) * static_cast<size_t>(in_dim)) : nullptr;
  float acc[R_TILE];
#pragma unroll
  for (int r = 0; r < R_TILE; ++r) acc[r] = 0.0f;

  if ((in_dim & 7) == 0) {
    const int n8 = in_dim >> 3;
    if constexpr (R_TILE > 1) {
      // Cache each 256-float K-tile of x[r0..r0+nt-1] in LDS (6 KB for R_TILE=6) so all 8 waves avoid L1 thrashing.
      // Exact ascending i = (k0 >> 3) + lane order preserves 0-ULP bit-identity with R_TILE == 1!
      const uint4* w8 = reinterpret_cast<const uint4*>(wr);
      for (int k0 = 0; k0 < in_dim; k0 += 256) {
        const int gk = k0 + tid;
        if (gk < in_dim) {
#pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            if (r < nt) s_x[r][tid] = x[static_cast<size_t>(r0 + r) * static_cast<size_t>(in_dim) + gk];
          }
        }
        __syncthreads();
        const int i = (k0 >> 3) + lane;
        if (valid_o && i < n8) {
          const uint4 raw = w8[i];
          const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
          const float2 f0 = __half22float2(h2[0]);
          const float2 f1 = __half22float2(h2[1]);
          const float2 f2 = __half22float2(h2[2]);
          const float2 f3 = __half22float2(h2[3]);
#pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            if (r < nt) {
              const float4 xa = *reinterpret_cast<const float4*>(&s_x[r][lane * 8]);
              const float4 xb = *reinterpret_cast<const float4*>(&s_x[r][lane * 8 + 4]);
              float a = acc[r];
              a = fmaf(xa.x, f0.x, a);
              a = fmaf(xa.y, f0.y, a);
              a = fmaf(xa.z, f1.x, a);
              a = fmaf(xa.w, f1.y, a);
              a = fmaf(xb.x, f2.x, a);
              a = fmaf(xb.y, f2.y, a);
              a = fmaf(xb.z, f3.x, a);
              a = fmaf(xb.w, f3.y, a);
              acc[r] = a;
            }
          }
        }
        __syncthreads();
      }
    } else {
      if (!valid_o) return;
      const uint4* w8 = reinterpret_cast<const uint4*>(wr);
      const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0) * static_cast<size_t>(in_dim));
      float a = 0.0f;
      for (int i = lane; i < n8; i += 32) {
        const uint4 raw = w8[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
        const float4 xa = xr4[i * 2];
        const float4 xb = xr4[i * 2 + 1];
        a = fmaf(xa.x, f0.x, a);
        a = fmaf(xa.y, f0.y, a);
        a = fmaf(xa.z, f1.x, a);
        a = fmaf(xa.w, f1.y, a);
        a = fmaf(xb.x, f2.x, a);
        a = fmaf(xb.y, f2.y, a);
        a = fmaf(xb.z, f3.x, a);
        a = fmaf(xb.w, f3.y, a);
      }
      acc[0] = a;
    }
  } else {
    if (!valid_o) return;
    for (int i = lane; i < in_dim; i += 32) {
      const float wv = __half2float(wr[i]);
#pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        if (r < nt) {
          acc[r] = fmaf(x[static_cast<size_t>(r0 + r) * static_cast<size_t>(in_dim) + i], wv, acc[r]);
        }
      }
    }
  }
  if (!valid_o) return;
#pragma unroll
  for (int r = 0; r < R_TILE; ++r) {
    if (r < nt) {
      const float s = Dsv41WaveSum(acc[r]);
      if (lane == 0) {
        out[static_cast<size_t>(r0 + r) * static_cast<size_t>(out_dim) + o] = round_bf16 ? Dsv41RoundBf16(s) : s;
      }
    }
  }
}

// Prefill Wave32 FP16 WMMA dense F16 linear (32 rows x 64 cols/block, 128 threads = 4 waves, 1 KiB LDS, SCRATCH=0).
// Eliminates 256x redundant weight reads on large dense F16 layers (e.g. engram.wkv [6144 -> 25600] during prefill).
__global__ void __launch_bounds__(128)
Dsv41DenseLinearF16WmmaKernel(const float* __restrict__ x, const __half* __restrict__ w_f16, int rows, int in_dim,
                              int out_dim, int round_bf16, float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= rows || n0 >= out_dim) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int col = n0 + wave * 16 + (lane & 15);
  const bool valid_col = (col < out_dim);

  // Stage 32 x 16 FP16 activation tile in LDS (1 KiB) so all 4 waves reuse F32->F16 conversion.
  alignas(16) __shared__ _Float16 s_a[32][16];
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  crucible::GemmF8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  crucible::GemmF8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
  const bool has_r1 = (m0 + 16 < rows);

  for (int k = 0; k < in_dim; k += 16) {
    // 128 threads load 32 * 16 = 512 elements -> 4 floats/thread (1 float4!).
    const int ar = tid >> 2;         // 0..31
    const int ac = (tid & 3) << 2;   // 0, 4, 8, 12
    const int gr = m0 + ar;
    if (gr < rows) {
      const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(gr) * static_cast<size_t>(in_dim) + k + ac);
      s_a[ar][ac + 0] = static_cast<_Float16>(xv.x);
      s_a[ar][ac + 1] = static_cast<_Float16>(xv.y);
      s_a[ar][ac + 2] = static_cast<_Float16>(xv.z);
      s_a[ar][ac + 3] = static_cast<_Float16>(xv.w);
    } else {
      s_a[ar][ac + 0] = static_cast<_Float16>(0.0f);
      s_a[ar][ac + 1] = static_cast<_Float16>(0.0f);
      s_a[ar][ac + 2] = static_cast<_Float16>(0.0f);
      s_a[ar][ac + 3] = static_cast<_Float16>(0.0f);
    }
    crucible::GemmGroupSync();

    crucible::GemmH16 bf;
    if (valid_col) {
      const U4* wp = reinterpret_cast<const U4*>(w_f16 + static_cast<size_t>(col) * static_cast<size_t>(in_dim) + k);
      U4* bp = reinterpret_cast<U4*>(&bf);
      bp[0] = wp[0];
      bp[1] = wp[1];
    } else {
      bf = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }

    crucible::GemmH16 af0;
    {
      const U4* sp0 = reinterpret_cast<const U4*>(&s_a[lane & 15][0]);
      U4* ap0 = reinterpret_cast<U4*>(&af0);
      ap0[0] = sp0[0];
      ap0[1] = sp0[1];
    }
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc0);

    if (has_r1) {
      crucible::GemmH16 af1;
      const U4* sp1 = reinterpret_cast<const U4*>(&s_a[16 + (lane & 15)][0]);
      U4* ap1 = reinterpret_cast<U4*>(&af1);
      ap1[0] = sp1[0];
      ap1[1] = sp1[1];
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc1);
    }
    crucible::GemmGroupSync();
  }

  if (valid_col) {
    const int r_base0 = m0 + (lane >> 4);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int gr0 = r_base0 + 2 * z;
      if (gr0 < rows) {
        out[static_cast<size_t>(gr0) * static_cast<size_t>(out_dim) + col] =
            round_bf16 ? Dsv41RoundBf16(acc0[z]) : acc0[z];
      }
      if (has_r1) {
        const int gr1 = r_base0 + 16 + 2 * z;
        if (gr1 < rows) {
          out[static_cast<size_t>(gr1) * static_cast<size_t>(out_dim) + col] =
              round_bf16 ? Dsv41RoundBf16(acc1[z]) : acc1[z];
        }
      }
    }
  }
#endif
}

// In-place block-32 FP8 E4M3FN + UE8M0 activation quant+dequant (matches ActQuantFp8Ue8m0Inplace).
__global__ void __launch_bounds__(256)
Dsv41ActQuantFp8Ue8m0Kernel(float* __restrict__ x, int total_blocks) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int blk = static_cast<int>(blockIdx.x) * 8 + wave;
  if (blk >= total_blocks) return;
  float* p = x + static_cast<size_t>(blk) * 32u;
  const float v = p[lane];
  const float amax = fmaxf(1e-4f, Dsv41WaveMax(fabsf(v)));
  const float scale = Dsv41FastRoundPow2Scale(amax * (1.0f / 448.0f));
  const float clamped = fminf(fmaxf(v / scale, -448.0f), 448.0f);
  const float q = Dsv41F8E4M3FnToF32(Dsv41F32ToF8E4M3Fn(clamped));
  p[lane] = Dsv41RoundBf16(q * scale);
}

// In-place block-16 (scale_e4m3=1) or block-32 (scale_e4m3=0) FP4 E2M1FN quant+dequant (matches Fp4ActQuantInplace).
__global__ void __launch_bounds__(256)
Dsv41Fp4ActQuantKernel(float* __restrict__ x, int total_elems, int block_size, int scale_e4m3) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int base = (static_cast<int>(blockIdx.x) * 8 + wave) * 32;
  if (base >= total_elems) return;
  const int idx = base + lane;
  const float v = (idx < total_elems) ? x[idx] : 0.0f;
  const float min_amax = scale_e4m3 ? (6.0f * 0.001953125f) : (6.0f * 1.17549435e-38f);
  float amax = fmaxf(min_amax, fabsf(v));
  if (block_size == 16) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
  } else {
    amax = fmaxf(min_amax, Dsv41WaveMax(fabsf(v)));
  }
  const float scale = scale_e4m3 ? Dsv41F8E4M3FnToF32(Dsv41F32ToF8E4M3Fn(amax * (1.0f / 6.0f)))
                                 : Dsv41FastRoundPow2Scale(amax * (1.0f / 6.0f));
  if (idx < total_elems) {
    const float clamped = fminf(fmaxf(v / scale, -6.0f), 6.0f);
    const float q = Dsv41QuantDequantFp4(clamped);
    x[idx] = Dsv41RoundBf16(q * scale);
  }
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (rms_norm_eps = 1e-20)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void Dsv41RmsNormRow(const float* x, const float* w, int row, int dim, float eps,
                                                int round_bf16, float* out, float* s_red) {
  const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float* yr = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float mean_sq = Dsv41BlockSum256(sq, s_red) / static_cast<float>(dim);
  const float rstd = rsqrtf(mean_sq + eps);
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    const float v = xr[i] * rstd * w[i];
    yr[i] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

__global__ void __launch_bounds__(256)
Dsv41RmsNormKernel(const float* x, const float* __restrict__ w, int rows, int dim, float eps,
                   int round_bf16, float* out) {
  __shared__ float s_red[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row < rows) Dsv41RmsNormRow(x, w, row, dim, eps, round_bf16, out, s_red);
}

// Two in-place BF16 norms in one launch. Grid: (rows, 2), Block: 256.
__global__ void __launch_bounds__(256)
Dsv41RmsNormPairKernel(float* a, const float* __restrict__ wa, int dim_a, float* b, const float* __restrict__ wb, int dim_b,
                       int rows, float eps) {
  __shared__ float s_red[8];
  const int row = static_cast<int>(blockIdx.x);
  const bool second = blockIdx.y != 0;
  float* x = second ? b : a;
  if (row < rows) Dsv41RmsNormRow(x, second ? wb : wa, row, second ? dim_b : dim_a, eps, 1, x, s_red);
}

// ---------------------------------------------------------------------------
// 2. Shifted 4-Stream Hyper-Connections (Mixes + Sinkhorn, Pre, Post)
// ---------------------------------------------------------------------------

// Multi-CU float4 Hyper-Connections K-split projection + inverse RMS kernel (S=4 => 100 blocks on 40 CUs!).
// Row-invariant across rows=1..8 for 0-ULP AR == DSpark verify parity. SCRATCH=0.
// Grid: (mix_hc + 1, ceil(rows / 4), S), Block: 256.
__global__ void __launch_bounds__(256)
Dsv41HcProjectDotF32Kernel(const float* __restrict__ streams, const float* __restrict__ hc_fn, int rows, int hc,
                           int dim, int S, float norm_eps, float* __restrict__ out_part,
                           float* __restrict__ out_inv_rms) {
  const int mix_hc = (2 + hc) * hc;
  const int o = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int s = static_cast<int>(blockIdx.z);
  if (t0 >= rows || o > mix_hc || s >= S || hc <= 0 || hc > 4) return;

  const int nt = (t0 + 4 <= rows) ? 4 : (rows - t0);
  const int flat = hc * dim;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  __shared__ float s_red[4][8];

  const float* x0 = streams + static_cast<size_t>(t0) * static_cast<size_t>(flat);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(flat)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(flat)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(flat)) : x0;

  if (o == mix_hc) {
    if (s != 0) return;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if ((flat & 3) == 0) {
      const int n4 = flat >> 2;
      const float4* p0 = reinterpret_cast<const float4*>(x0);
      const float4* p1 = reinterpret_cast<const float4*>(x1);
      const float4* p2 = reinterpret_cast<const float4*>(x2);
      const float4* p3 = reinterpret_cast<const float4*>(x3);
      for (int i = tid; i < n4; i += 256) {
        const float4 v0 = p0[i];
        q0 = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, q0))));
        if (nt > 1) {
          const float4 v1 = p1[i];
          q1 = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, q1))));
        }
        if (nt > 2) {
          const float4 v2 = p2[i];
          q2 = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, q2))));
        }
        if (nt > 3) {
          const float4 v3 = p3[i];
          q3 = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, q3))));
        }
      }
    } else {
      for (int i = tid; i < flat; i += 256) {
        q0 = fmaf(x0[i], x0[i], q0);
        if (nt > 1) q1 = fmaf(x1[i], x1[i], q1);
        if (nt > 2) q2 = fmaf(x2[i], x2[i], q2);
        if (nt > 3) q3 = fmaf(x3[i], x3[i], q3);
      }
    }
    q0 = Dsv41WaveSum(q0);
    if (nt > 1) q1 = Dsv41WaveSum(q1);
    if (nt > 2) q2 = Dsv41WaveSum(q2);
    if (nt > 3) q3 = Dsv41WaveSum(q3);
    if (lane == 0) {
      s_red[0][wave] = q0;
      s_red[1][wave] = q1;
      s_red[2][wave] = q2;
      s_red[3][wave] = q3;
    }
    __syncthreads();
    if (tid < nt) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
      out_inv_rms[t0 + tid] = rsqrtf(tot / static_cast<float>(flat) + norm_eps);
    }
    return;
  }

  const float* fn_row = hc_fn + static_cast<size_t>(o) * static_cast<size_t>(flat);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((flat & 3) == 0) {
    const int n4 = flat >> 2;
    const int b4 = (n4 * s) / S;
    const int e4 = (n4 * (s + 1)) / S;
    const float4* f4 = reinterpret_cast<const float4*>(fn_row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int i = b4 + tid; i < e4; i += 256) {
      const float4 fv = f4[i];
      const float4 v0 = p0[i];
      a0 = fmaf(v0.x, fv.x, fmaf(v0.y, fv.y, fmaf(v0.z, fv.z, fmaf(v0.w, fv.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[i];
        a1 = fmaf(v1.x, fv.x, fmaf(v1.y, fv.y, fmaf(v1.z, fv.z, fmaf(v1.w, fv.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[i];
        a2 = fmaf(v2.x, fv.x, fmaf(v2.y, fv.y, fmaf(v2.z, fv.z, fmaf(v2.w, fv.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[i];
        a3 = fmaf(v3.x, fv.x, fmaf(v3.y, fv.y, fmaf(v3.z, fv.z, fmaf(v3.w, fv.w, a3))));
      }
    }
  } else {
    const int b = (flat * s) / S;
    const int e = (flat * (s + 1)) / S;
    for (int i = b + tid; i < e; i += 256) {
      const float fv = fn_row[i];
      a0 = fmaf(x0[i], fv, a0);
      if (nt > 1) a1 = fmaf(x1[i], fv, a1);
      if (nt > 2) a2 = fmaf(x2[i], fv, a2);
      if (nt > 3) a3 = fmaf(x3[i], fv, a3);
    }
  }
  a0 = Dsv41WaveSum(a0);
  if (nt > 1) a1 = Dsv41WaveSum(a1);
  if (nt > 2) a2 = Dsv41WaveSum(a2);
  if (nt > 3) a3 = Dsv41WaveSum(a3);
  if (lane == 0) {
    s_red[0][wave] = a0;
    s_red[1][wave] = a1;
    s_red[2][wave] = a2;
    s_red[3][wave] = a3;
  }
  __syncthreads();
  if (tid < nt) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    out_part[(static_cast<size_t>(s) * static_cast<size_t>(rows) + static_cast<size_t>(t0 + tid)) *
                 static_cast<size_t>(mix_hc) +
             static_cast<size_t>(o)] = tot;
  }
}

// 1-wave-per-row HC finalize + in-register 16-lane Wave32 4x4 Sinkhorn-Knopp (zero barriers, SCRATCH=0).
__global__ void __launch_bounds__(32)
Dsv41HcSinkhornFinalizeKernel(const float* __restrict__ part, const float* __restrict__ inv_rms,
                              const float* __restrict__ hc_scale, const float* __restrict__ hc_base, int rows, int hc,
                              int S, int sinkhorn_iters, float hc_eps, float* __restrict__ out_pre,
                              float* __restrict__ out_post, float* __restrict__ out_comb) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || hc <= 0 || hc > 4) return;
  const int lane = static_cast<int>(threadIdx.x);
  const int mix_hc = (2 + hc) * hc;
  const float rstd = inv_rms[row];

  float raw_v = 0.0f;
  if (lane < mix_hc) {
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) {
      sum += part[(static_cast<size_t>(s) * static_cast<size_t>(rows) + static_cast<size_t>(row)) *
                      static_cast<size_t>(mix_hc) +
                  static_cast<size_t>(lane)];
    }
    raw_v = sum * rstd;
  }

  const float sc0 = hc_scale[0];
  const float sc1 = hc_scale[1];
  const float sc2 = hc_scale[2];
  if (lane < hc) {
    out_pre[static_cast<size_t>(row) * static_cast<size_t>(hc) + lane] =
        1.0f / (1.0f + __expf(-(raw_v * sc0 + hc_base[lane]))) + hc_eps;
  } else if (lane < 2 * hc) {
    const int j = lane - hc;
    out_post[static_cast<size_t>(row) * static_cast<size_t>(hc) + j] =
        2.0f / (1.0f + __expf(-(raw_v * sc1 + hc_base[lane])));
  }

  if (hc == 4) {
    // Lane 0..15 owns entry (r = lane >> 2, c = lane & 3) of the 4x4 matrix in registers.
    const float comb_raw = __shfl(raw_v, 8 + (lane & 15));
    float val = (lane < 16) ? (comb_raw * sc2 + hc_base[8 + lane]) : 0.0f;
    // Row max + softmax + hc_eps (butterfly within each 4-lane row).
    float rmax = fmaxf(val, __shfl_xor(val, 1));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
    float e = __expf(val - rmax);
    float rsum = e + __shfl_xor(e, 1);
    rsum += __shfl_xor(rsum, 2);
    val = e / rsum + hc_eps;
    // First column norm (4-lane stride across rows: xor 4, xor 8).
    float csum = val + __shfl_xor(val, 4);
    csum += __shfl_xor(csum, 8);
    val *= (1.0f / (csum + hc_eps));
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      float rs = val + __shfl_xor(val, 1);
      rs += __shfl_xor(rs, 2);
      val *= (1.0f / (rs + hc_eps));
      float cs = val + __shfl_xor(val, 4);
      cs += __shfl_xor(cs, 8);
      val *= (1.0f / (cs + hc_eps));
    }
    if (lane < 16) {
      out_comb[static_cast<size_t>(row) * 16u + lane] = val;
    }
    return;
  }

  // Generic fallback for synthetic hc < 4.
  __shared__ float s_comb[16];
  if (lane >= 2 * hc && lane < mix_hc) {
    s_comb[lane - 2 * hc] = raw_v * sc2 + hc_base[lane];
  }
  __syncwarp();
  if (lane == 0) {
    for (int j = 0; j < hc; ++j) {
      float rmax = -INFINITY;
      for (int k = 0; k < hc; ++k) rmax = fmaxf(rmax, s_comb[j * hc + k]);
      float rsum = 0.0f;
      for (int k = 0; k < hc; ++k) {
        const float e = __expf(s_comb[j * hc + k] - rmax);
        s_comb[j * hc + k] = e;
        rsum += e;
      }
      const float inv_r = 1.0f / rsum;
      for (int k = 0; k < hc; ++k) s_comb[j * hc + k] = s_comb[j * hc + k] * inv_r + hc_eps;
    }
    for (int k = 0; k < hc; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
      const float inv_c = 1.0f / (csum + hc_eps);
      for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int j = 0; j < hc; ++j) {
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) rsum += s_comb[j * hc + k];
        const float inv_r = 1.0f / (rsum + hc_eps);
        for (int k = 0; k < hc; ++k) s_comb[j * hc + k] *= inv_r;
      }
      for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
        const float inv_c = 1.0f / (csum + hc_eps);
        for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
      }
    }
    float* comb = out_comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
    for (int i = 0; i < hc * hc; ++i) comb[i] = s_comb[i];
  }
}

// Fused HC PreMix (with BF16 rounding) + RMSNorm (0-ULP identical to separate HcPreMix + RmsNorm, SCRATCH=0).
__global__ void __launch_bounds__(256)
Dsv41HcPreMixRmsNormKernel(const float* __restrict__ streams, const float* __restrict__ pre_mix,
                           const float* __restrict__ norm_w, int rows, int hc, int dim, float eps, int round_bf16,
                           float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float s_red[8];
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float* pm = pre_mix + static_cast<size_t>(row) * static_cast<size_t>(hc);
  float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float p0 = pm[0];
  float p1 = (hc > 1) ? pm[1] : 0.0f;
  float p2 = (hc > 2) ? pm[2] : 0.0f;
  float p3 = (hc > 3) ? pm[3] : 0.0f;

  float sq = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = p0 * sr[d];
    if (hc > 1) acc = fmaf(p1, sr[dim + d], acc);
    if (hc > 2) acc = fmaf(p2, sr[2 * dim + d], acc);
    if (hc > 3) acc = fmaf(p3, sr[3 * dim + d], acc);
    const float v = round_bf16 ? Dsv41RoundBf16(acc) : acc;
    dst[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(dim) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float v = dst[d] * rstd * norm_w[d];
    dst[d] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

__global__ void __launch_bounds__(256)
Dsv41HcMixesSinkhornKernel(const float* __restrict__ streams, const float* __restrict__ hc_fn,
                           const float* __restrict__ hc_scale, const float* __restrict__ hc_base, int rows, int hc,
                           int dim, int sinkhorn_iters, float hc_eps, float norm_eps, float* __restrict__ out_pre,
                           float* __restrict__ out_post, float* __restrict__ out_comb) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || hc <= 0 || hc > 4) return;
  const int flat = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const float* xr = streams + static_cast<size_t>(row) * static_cast<size_t>(flat);

  __shared__ float s_red[8];
  __shared__ float s_mix[32];  // hc <= 4 => mix_hc <= 24
  __shared__ float s_comb[16];

  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(flat) + norm_eps);

  for (int m = 0; m < mix_hc; ++m) {
    const float* fn_row = hc_fn + static_cast<size_t>(m) * static_cast<size_t>(flat);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
      acc = fmaf(xr[i], fn_row[i], acc);
    }
    const float dot = Dsv41BlockSum256(acc, s_red) * rstd;
    if (threadIdx.x == 0) s_mix[m] = dot;
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    float* pre = out_pre + static_cast<size_t>(row) * static_cast<size_t>(hc);
    float* post = out_post + static_cast<size_t>(row) * static_cast<size_t>(hc);
    for (int j = 0; j < hc; ++j) {
      pre[j] = 1.0f / (1.0f + __expf(-(s_mix[j] * sc0 + hc_base[j]))) + hc_eps;
      post[j] = 2.0f / (1.0f + __expf(-(s_mix[j + hc] * sc1 + hc_base[j + hc])));
    }
    for (int j = 0; j < hc; ++j) {
      float rmax = -INFINITY;
      for (int k = 0; k < hc; ++k) {
        const int idx = j * hc + k;
        const float v = s_mix[2 * hc + idx] * sc2 + hc_base[2 * hc + idx];
        s_comb[idx] = v;
        rmax = fmaxf(rmax, v);
      }
      float rsum = 0.0f;
      for (int k = 0; k < hc; ++k) {
        const float e = __expf(s_comb[j * hc + k] - rmax);
        s_comb[j * hc + k] = e;
        rsum += e;
      }
      const float inv_r = 1.0f / rsum;
      for (int k = 0; k < hc; ++k) s_comb[j * hc + k] = s_comb[j * hc + k] * inv_r + hc_eps;
    }
    for (int k = 0; k < hc; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
      const float inv_c = 1.0f / (csum + hc_eps);
      for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int j = 0; j < hc; ++j) {
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) rsum += s_comb[j * hc + k];
        const float inv_r = 1.0f / (rsum + hc_eps);
        for (int k = 0; k < hc; ++k) s_comb[j * hc + k] *= inv_r;
      }
      for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
        const float inv_c = 1.0f / (csum + hc_eps);
        for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
      }
    }
    float* comb = out_comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
    for (int i = 0; i < hc * hc; ++i) comb[i] = s_comb[i];
  }
}

__global__ void __launch_bounds__(256)
Dsv41HcPreMixKernel(const float* __restrict__ streams, const float* __restrict__ pre_mix, int rows, int hc, int dim,
                    int round_bf16, float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float* pm = pre_mix + static_cast<size_t>(row) * static_cast<size_t>(hc);
  float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc = fmaf(pm[c], sr[c * dim + d], acc);
    dst[d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// Matches model.py line 967: y[k, d] = post[k] * sub[d] + sum_j comb[j, k] * residual[j, d].
__global__ void __launch_bounds__(256)
Dsv41HcPostResKernel(const float* __restrict__ sublayer, const float* __restrict__ residual,
                     const float* __restrict__ post, const float* __restrict__ comb, int rows, int hc, int dim,
                     int round_bf16, float* __restrict__ out_streams) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int k = idx - row * hc;
  if (row >= rows) return;
  const float* sub = sublayer + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* res = residual + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float pk = post[static_cast<size_t>(row) * static_cast<size_t>(hc) + k];
  const float* cm = comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
  float* dst = out_streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + k) * static_cast<size_t>(dim);
  if (hc == 4 && (dim & 3) == 0) {
    const float c0 = cm[0 * 4 + k];
    const float c1 = cm[1 * 4 + k];
    const float c2 = cm[2 * 4 + k];
    const float c3 = cm[3 * 4 + k];
    const int n4 = dim >> 2;
    const float4* sub4 = reinterpret_cast<const float4*>(sub);
    const float4* r0 = reinterpret_cast<const float4*>(res);
    const float4* r1 = reinterpret_cast<const float4*>(res + dim);
    const float4* r2 = reinterpret_cast<const float4*>(res + 2 * dim);
    const float4* r3 = reinterpret_cast<const float4*>(res + 3 * dim);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
      const float4 sv = sub4[i];
      const float4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
      float4 o;
      o.x = fmaf(c3, v3.x, fmaf(c2, v2.x, fmaf(c1, v1.x, fmaf(c0, v0.x, pk * sv.x))));
      o.y = fmaf(c3, v3.y, fmaf(c2, v2.y, fmaf(c1, v1.y, fmaf(c0, v0.y, pk * sv.y))));
      o.z = fmaf(c3, v3.z, fmaf(c2, v2.z, fmaf(c1, v1.z, fmaf(c0, v0.z, pk * sv.z))));
      o.w = fmaf(c3, v3.w, fmaf(c2, v2.w, fmaf(c1, v1.w, fmaf(c0, v0.w, pk * sv.w))));
      if (round_bf16) {
        o.x = Dsv41RoundBf16(o.x);
        o.y = Dsv41RoundBf16(o.y);
        o.z = Dsv41RoundBf16(o.z);
        o.w = Dsv41RoundBf16(o.w);
      }
      d4[i] = o;
    }
    return;
  }
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = pk * sub[d];
    for (int j = 0; j < hc; ++j) acc = fmaf(cm[j * hc + k], res[j * dim + d], acc);
    dst[d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 3. Adjacent-Pair Complex RoPE (Forward and Inverse) on Trailing rope_dim
// ---------------------------------------------------------------------------

// On-the-fly FP64-phase-reduced adjacent-pair RoPE (uses 256 B inv_freq instead of 512 MiB cos/sin tables).
__global__ void __launch_bounds__(128)
Dsv41RopeAdjacentKernel(float* __restrict__ x, const double* __restrict__ freqs, const int* __restrict__ positions,
                        int rows, int n_heads, int head_dim, int rope_dim, int inverse, int round_bf16) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = b / n_heads;
  const int h = b - row * n_heads;
  if (row >= rows) return;
  const int half = rope_dim >> 1;
  const double pos = static_cast<double>(positions[row]);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  float* vec = x + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim) +
               (head_dim - rope_dim);
  for (int i = static_cast<int>(threadIdx.x); i < half; i += 128) {
    const double raw = pos * freqs[i];
    const double red = raw - rint(raw * kInvTwoPi) * kTwoPi;
    float sv = 0.0f;
    float cv = 1.0f;
    sincosf(static_cast<float>(red), &sv, &cv);
    if (inverse) sv = -sv;
    const float xr = vec[2 * i];
    const float xi = vec[2 * i + 1];
    const float yr = xr * cv - xi * sv;
    const float yi = xr * sv + xi * cv;
    vec[2 * i] = round_bf16 ? Dsv41RoundBf16(yr) : yr;
    vec[2 * i + 1] = round_bf16 ? Dsv41RoundBf16(yi) : yi;
  }
}

// ---------------------------------------------------------------------------
// 4. Ratio-r Compressor Softmax Pooling + RMSNorm & Window Ring Helpers
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41CompressorPoolKernel(const float* __restrict__ kv_in, const float* __restrict__ score_in,
                          const float* __restrict__ norm_w, int n_groups, int ratio, int head_dim, float eps,
                          int round_bf16, float* __restrict__ out) {
  const int grp = static_cast<int>(blockIdx.x);
  if (grp >= n_groups) return;
  __shared__ float s_red[8];
  const float* kv_g = kv_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  const float* sc_g = score_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  float* dst = out + static_cast<size_t>(grp) * static_cast<size_t>(head_dim);

  float sq = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    float smax = sc_g[d];
    for (int r = 1; r < ratio; ++r) smax = fmaxf(smax, sc_g[r * head_dim + d]);
    float ssum = 0.0f;
    float pooled = 0.0f;
    for (int r = 0; r < ratio; ++r) {
      const float ew = __expf(sc_g[r * head_dim + d] - smax);
      ssum += ew;
      pooled = fmaf(ew, kv_g[r * head_dim + d], pooled);
    }
    const float v = round_bf16 ? Dsv41RoundBf16(pooled / ssum) : (pooled / ssum);
    dst[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(head_dim) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    const float v = dst[d] * rstd * norm_w[d];
    dst[d] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

// Each 512-wide key has 64 aligned octets. Expand once when the prefill
// reuses the same key across many queries and head blocks.
__global__ void __launch_bounds__(256)
Dsv41ExpandPrefillKeysKernel(Dsv41KvBank bank, int rows, uint4* __restrict__ out) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  const int key = int(i / 64);
  if (key < rows) out[i] = bank.Load8(key, (i % 64) * 8);
}

__global__ void __launch_bounds__(256)
Dsv41StoreFp4Kernel(const float* __restrict__ src, uint8_t* __restrict__ dst, int rows, int width, bool index,
                    int first, const int* positions, int ratio, Dsv41KvPaging pg = {}) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  if (positions) first = positions[0] / ratio;
  const int group = index ? 32 : 16;
  auto* out = Dsv41RowPtr(dst, pg, first + row, size_t(width / 2 + width / group));
  for (int d = threadIdx.x; d < width; d += 256) {
    const float v = src[size_t(row) * width + d];
    float peak = fabsf(v);
#pragma unroll
    for (int step = 8; step; step >>= 1) peak = fmaxf(peak, __shfl_xor(peak, step));
    if (index) peak = fmaxf(peak, __shfl_xor(peak, 16));
    const uint8_t code = index ? static_cast<uint8_t>(__float_as_uint(Dsv41FastRoundPow2Scale(
        fmaxf(peak, 6.0f * 0x1p-126f) * (1.0f / 6.0f))) >> 23) : Dsv41KvScaleCode(peak);
    const float scale = index ? __uint_as_float(unsigned(code) << 23) : Dsv41F8E4M3FnToF32(code);
    const unsigned x = Dsv41Fp4Code(v / scale);
    const unsigned other = __shfl_xor(x, 1);
    if (!(d & 1)) out[d / 2] = static_cast<uint8_t>(x | (other << 4));
    if (!(d % group)) out[width / 2 + d / group] = code;
  }
}

// Paged BF16 key rows (unquantized reference tier): one block per row, through the slot page table.
__global__ void __launch_bounds__(256)
Dsv41StoreBf16PagedKernel(const float* __restrict__ src, uint8_t* __restrict__ dst, int rows, int width, int first,
                          const int* positions, int ratio, Dsv41KvPaging pg) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  if (positions) first = positions[0] / ratio;
  auto* out = reinterpret_cast<uint16_t*>(Dsv41RowPtr(dst, pg, first + row, size_t(width) * 2u));
  for (int d = threadIdx.x; d < width; d += 256) out[d] = Dsv41F32ToBf16Bits(src[size_t(row) * width + d]);
}

// Zeroes rows [first, first + n) of a paged bank (verify rollback of rejected compressed rows).
__global__ void __launch_bounds__(256)
Dsv41ClearPagedRowsKernel(uint8_t* __restrict__ flat, Dsv41KvPaging pg, int first, int stride) {
  uint8_t* row = Dsv41RowPtr(flat, pg, first + int(blockIdx.x), size_t(stride));
  for (int b = threadIdx.x; b < stride; b += 256) row[b] = 0;
}

__global__ void __launch_bounds__(256)
Dsv41WindowRingCopyKernel(const uint8_t* __restrict__ ring, int start_pos, int prev_len, int window_size,
                          int width, float* __restrict__ bank, bool native, const int* positions) {
  if (positions) start_pos = positions[0];
  const int i = blockIdx.x;
  const int pos = start_pos - prev_len + i;
  if (pos < 0) return;  // Replays right-align short histories in a fixed window.
  const int stride = native ? width + width / 32 : 2 * width;
  const auto* p = ring + size_t(pos % window_size) * stride;
  for (int d = threadIdx.x; d < width; d += 256) {
    bank[size_t(i) * width + d] = native
        ? Dsv41F8E4M3FnToF32(p[d]) * __uint_as_float(unsigned(p[width + d / 32]) << 23)
        : Dsv41Bf16BitsToF32(reinterpret_cast<const uint16_t*>(p)[d]);
  }
}

// Quantize each row once. Even rows too old for the ring contribute to
// attention in this chunk. Only the final W blocks may write a ring slot.
__global__ void __launch_bounds__(256)
Dsv41WindowRingWriteKernel(float* __restrict__ cur, int start_pos, int rows, int window_size, int width,
                           uint8_t* __restrict__ ring, bool native, const int* positions,
                           uint8_t* __restrict__ steps) {
  if (positions) start_pos = positions[0];
  const int t = blockIdx.x;
  const int stride = native ? width + width / 32 : 2 * width;
  auto* out = ring + size_t((start_pos + t) % window_size) * stride;
  float* x = cur + size_t(t) * width;
  const bool keep = t >= rows - window_size;
  if (steps) steps += size_t(t) * stride;
  for (int d = threadIdx.x; d < width; d += 256) {
    if (!native) {
      const uint16_t bits = Dsv41F32ToBf16Bits(x[d]);
      if (keep) reinterpret_cast<uint16_t*>(out)[d] = bits;
      if (steps) reinterpret_cast<uint16_t*>(steps)[d] = bits;
      continue;
    }
    const float amax = fmaxf(1e-4f, Dsv41WaveMax(fabsf(x[d])));
    const float scale = Dsv41FastRoundPow2Scale(amax * (1.0f / 448.0f));
    const uint8_t v = Dsv41F32ToF8E4M3Fn(fminf(fmaxf(x[d] / scale, -448.f), 448.f));
    x[d] = Dsv41F8E4M3FnToF32(v) * scale;
    if (keep) out[d] = v;
    if (steps) steps[d] = v;
    if (!(d & 31)) {
      const uint8_t e = static_cast<uint8_t>(__float_as_uint(scale) >> 23);
      if (keep) out[width + d / 32] = e;
      if (steps) steps[width + d / 32] = e;
    }
  }
}

// Save and restore bytes, not decoded floats. For a multi-wrap replay the
// caller selects the final W accepted rows of the saved step log.
template <bool Save>
__global__ void __launch_bounds__(256)
Dsv41RingDeltaKernel(uint8_t* win, size_t win_stride, uint8_t* backup, size_t backup_stride, int start,
                     int first, int window, int row_bytes, const int* positions = nullptr) {
  if (positions) start = positions[0];
  const int t = first + blockIdx.x;
  win += blockIdx.y * win_stride + size_t((start + t) % window) * row_bytes;
  backup += blockIdx.y * backup_stride + size_t(t) * row_bytes;
  for (int i = threadIdx.x; i < row_bytes; i += 256) {
    if constexpr (Save) backup[i] = win[i];
    else win[i] = backup[i];
  }
}

// ---------------------------------------------------------------------------
// 5. Sparse Multi-Head Attention with attn_sink (Single-Bank & Split-Bank)
// ---------------------------------------------------------------------------

// One block (256 threads = 8 waves) per (token, head) pair; head_dim <= 512.
__global__ void __launch_bounds__(256)
Dsv41SparseAttnKernel(const float* __restrict__ q, const float* __restrict__ kv_bank,
                      const float* __restrict__ attn_sink, const int* __restrict__ topk_idxs, int rows, int n_heads,
                      int head_dim, int n_topk, float scale, float* __restrict__ out) {
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  __shared__ float s_red[8];
  __shared__ float s_q[512];
  __shared__ float s_acc[512];

  const float* qh = q + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(n_topk);

  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    s_q[d] = qh[d];
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float max_s = attn_sink[h];
  float sum_exp = 1.0f;

  for (int t = 0; t < n_topk; ++t) {
    const int kv_idx = idxs[t];
    if (kv_idx < 0) continue;
    const float* kv = kv_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(head_dim);
    float part = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      part = fmaf(s_q[d], kv[d], part);
    }
    const float score = Dsv41BlockSum256(part, s_red) * scale;
    const float new_max = fmaxf(max_s, score);
    const float corr = __expf(max_s - new_max);
    const float w = __expf(score - new_max);
    sum_exp = sum_exp * corr + w;
    max_s = new_max;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      s_acc[d] = fmaf(w, kv[d], s_acc[d] * corr);
    }
    __syncthreads();
  }

  const float inv_sum = 1.0f / sum_exp;
  float* oh = out + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    oh[d] = s_acc[d] * inv_sum;
  }
}

// Broadcast the same lane-zero sum in every wave. Only the eight wave totals cross wave
// boundaries, so we need one barrier before reusing the scratch and one before reading it.
__device__ __forceinline__ float Dsv41AttentionSum256(float v, float* scratch) {
  const int lane = threadIdx.x & 31;
  const float partial = Dsv41WaveSum(v);
  __syncthreads();
  if (lane == 0) scratch[threadIdx.x >> 5] = partial;
  __syncthreads();
  const float total = Dsv41WaveSum(lane < 8 ? scratch[lane] : 0.0f);
  return __shfl(total, 0);
}

// At most two dimensions belong to a thread. Keep both values through the score reduction
// so the weighted sum uses the same unpacked keys without another page lookup or FP4 decode.
__device__ __forceinline__ void Dsv41ExactAttentionHead(
    const float* qh, const float* win_bank, int win_bank_len, Dsv41KvBank comp_bank, float sink,
    const int* idxs, int head_dim, int n_topk, float scale, int round_bf16, float* oh) {
  __shared__ float scratch[8];
  const int d = static_cast<int>(threadIdx.x);
  const bool lo = d < head_dim, hi = d + 256 < head_dim;
  const float q0 = lo ? qh[d] : 0.0f;
  const float q1 = hi ? qh[d + 256] : 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;
  float max_s = sink, sum_exp = 1.0f;
  for (int t = 0; t < n_topk; ++t) {
    const int idx = idxs[t];
    if (idx < 0) continue;
    const bool window = idx < win_bank_len;
    const auto* win = window ? win_bank + static_cast<size_t>(idx) * head_dim : nullptr;
    const auto* row = window ? nullptr : comp_bank.Row<false>(idx - win_bank_len, head_dim);
    auto load = [&](int i) { return window ? win[i] : comp_bank.Load<false>(row, head_dim, i); };
    const float k0 = lo ? load(d) : 0.0f;
    const float k1 = hi ? load(d + 256) : 0.0f;
    float part = lo ? fmaf(q0, k0, 0.0f) : 0.0f;
    if (hi) part = fmaf(q1, k1, part);
    const float score = Dsv41AttentionSum256(part, scratch) * scale;
    const float new_max = fmaxf(max_s, score);
    const float corr = __expf(max_s - new_max);
    const float w = __expf(score - new_max);
    sum_exp = sum_exp * corr + w;
    max_s = new_max;
    acc0 = fmaf(w, k0, acc0 * corr);
    acc1 = fmaf(w, k1, acc1 * corr);
  }
  const float inv = 1.0f / sum_exp;
  if (lo) oh[d] = round_bf16 ? Dsv41RoundBf16(acc0 * inv) : acc0 * inv;
  if (hi) oh[d + 256] = round_bf16 ? Dsv41RoundBf16(acc1 * inv) : acc1 * inv;
}

// Zero-copy split-bank sparse attention: kv_idx < win_bank_len reads FP32 win_bank,
// else reads packed FP4 comp_bank[kv_idx - win_bank_len].
__global__ void __launch_bounds__(256)
Dsv41SparseAttnSplitKernel(const float* __restrict__ q, const float* __restrict__ win_bank, int win_bank_len,
                           Dsv41KvBank comp_bank, const float* __restrict__ attn_sink,
                           const int* __restrict__ topk_idxs, int rows, int n_heads, int head_dim, int n_topk,
                           float scale, int round_bf16, float* __restrict__ out, const int* live_count = nullptr) {
  if (live_count) n_topk = *live_count;
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  const size_t base = static_cast<size_t>(bh) * head_dim;
  Dsv41ExactAttentionHead(q + base, win_bank, win_bank_len, comp_bank, attn_sink[h],
                          topk_idxs + static_cast<size_t>(row) * n_topk, head_dim, n_topk, scale, round_bf16, out + base);
}

__host__ __device__ constexpr size_t Dsv41SparseHeadOffset(int row, int n_heads, int head, int head_dim) {
  return (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + static_cast<size_t>(head)) *
         static_cast<size_t>(head_dim);
}

// For long prefill batches, two sets of eight waves share each 32-token KV tile.
// Move Q from LDS to registers for that tile so the block stays below 64 KiB.
template <int BH = 16, bool Prefill = false, bool Expanded = false>
__global__ void __launch_bounds__(BH * 16)
Dsv41SparseAttnSplitWmmaKernel(const float* __restrict__ q, const float* __restrict__ win_bank, int win_bank_len,
                               Dsv41KvBank comp_bank, const float* __restrict__ attn_sink,
                               const int* __restrict__ topk_idxs, int rows, int n_heads, int head_dim, int n_topk,
                               float scale, int round_bf16, float* __restrict__ out, const int* live_count = nullptr) {
  if (live_count) n_topk = *live_count;
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int kStride = R + 8;  // 520: 16-byte aligned & bank-conflict-free LDS stride
  static_assert(BH == 16 || BH == 32);
  static_assert(!Prefill || BH == 32);
  constexpr int BC = 32;
  constexpr float kLog2E = 1.4426950408889634f;

  const int h0 = static_cast<int>(blockIdx.x) * BH;
  const int row = static_cast<int>(blockIdx.y);
  if (h0 >= n_heads || row >= rows || head_dim != R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = (tid >> 5) & 7;
  const int group = (tid >> 8) * 16;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(n_topk);

  alignas(16) __shared__ uint16_t s_q[BH == 16 ? BH * kStride : 1];
  alignas(16) __shared__ uint16_t s_kv[BC * kStride];  // 33.28 KiB
  alignas(16) __shared__ float s_S_part[4 * BH * BC];
  alignas(16) __shared__ uint16_t s_P[BH * BC];
  constexpr int kKeys = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;
  __shared__ int all_idx[BH == 32 ? kKeys : BC];
  __shared__ int active;
  __shared__ float s_l[BH];
  __shared__ float s_alpha[BH];

  auto sync = [] {
    if constexpr (Prefill) GemmGroupSync();
    else __syncthreads();
  };
  Bf16x16 query[8];
  if constexpr (Prefill) {
    // Stage the query before the first KV tile. Each wave reads consecutive columns.
    for (int i = tid; i < BH * (R / 4); i += BH * 16) {
      const int h = i >> 7, d = (i & 127) * 4;
      const auto* src = q + Dsv41SparseHeadOffset(row, n_heads, h0 + h, R) + d;
      const float4 v = *reinterpret_cast<const float4*>(src);
      const unsigned x = Dsv41F32ToBf16Bits(v.x) | (unsigned(Dsv41F32ToBf16Bits(v.y)) << 16);
      const unsigned y = Dsv41F32ToBf16Bits(v.z) | (unsigned(Dsv41F32ToBf16Bits(v.w)) << 16);
      *reinterpret_cast<uint2*>(s_kv + h * kStride + d) = make_uint2(x, y);
    }
    sync();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      auto* p = reinterpret_cast<uint4*>(&query[i]);
      auto* src = reinterpret_cast<const uint4*>(s_kv + (group + col16) * kStride + (warp >> 1) * 128 + i * 16);
      p[0] = src[0];
      p[1] = src[1];
    }
  } else if constexpr (BH == 32) {
    const size_t qoff = Dsv41SparseHeadOffset(row, n_heads, h0 + group + col16, R);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float* src = q + qoff + (warp >> 1) * 128 + i * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) query[i][j] = static_cast<short>(Dsv41F32ToBf16Bits(src[j]));
    }
  } else {
    for (int i = tid; i < BH * (R / 4); i += 256) {
      const int lh = i >> 7;
      const int r = (i & 127) << 2;
      const size_t qoff = Dsv41SparseHeadOffset(row, n_heads, h0 + lh, R) + static_cast<size_t>(r);
      const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
      const uint32_t b01 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.x)) |
                           (static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.y)) << 16);
      const uint32_t b23 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.z)) |
                           (static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.w)) << 16);
      *reinterpret_cast<uint2*>(&s_q[lh * kStride + r]) = make_uint2(b01, b23);
    }
  }
  const int lh = tid >> 4;
  float run_max = attn_sink[h0 + lh], denom = 1.0f;
  if constexpr (BH == 32) {
    // Cache the list once. Rows near the start of a prefill can have many
    // fully masked trailing tiles. Such tiles leave the online state unchanged.
    if (!tid) active = 0;
    sync();
    int end = 0;
    for (int j = tid; j < n_topk; j += BH * 16) {
      const int id = idxs[j];
      all_idx[j] = id;
      if (id >= 0) end = j + 1;
    }
    for (int s = 16; s; s >>= 1) end = max(end, __shfl_xor(end, s));
    if (!lane) atomicMax(&active, end);
    sync();
    n_topk = active;
  } else {
    sync();
  }
  F32x8 acc_o[4] = {};
  const int wn = warp & 1;
  const int wk = warp >> 1;

  for (int s0 = 0; s0 < n_topk; s0 += BC) {
    const int nk = ((s0 + BC) <= n_topk) ? BC : (n_topk - s0);
    const int* s_tok = all_idx;
    if constexpr (BH == 32) {
      s_tok += s0;
    } else {
      if (tid < BC) all_idx[tid] = tid < nk ? idxs[s0 + tid] : -1;
      sync();
    }
    // Load 32 KV vectors (8 BF16s per uint4) from split-bank (win_bank FP32 or comp_bank FP4).
#pragma clang loop unroll_count(Prefill ? 4 : 1)
    for (int i = tid; i < BC * (R / 8); i += BH * 16) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[c * kStride + r]);
      const int kv_idx = (c < nk) ? s_tok[c] : -1;
      if (kv_idx >= 0) {
        if (kv_idx < win_bank_len) {
          const float4* wp = reinterpret_cast<const float4*>(
              win_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(R) + static_cast<size_t>(r));
          const float4 v0 = wp[0];
          const float4 v1 = wp[1];
          const uint32_t p0 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.x)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.y)) << 16);
          const uint32_t p1 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.z)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.w)) << 16);
          const uint32_t p2 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.x)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.y)) << 16);
          const uint32_t p3 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.z)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.w)) << 16);
          *dst4 = make_uint4(p0, p1, p2, p3);
        } else {
          if constexpr (Expanded) {
            const size_t offset = size_t(kv_idx - win_bank_len) * (R / 8) + r / 8;
            *dst4 = reinterpret_cast<const uint4*>(comp_bank.data)[offset];
          } else {
            *dst4 = comp_bank.Load8(kv_idx - win_bank_len, r);
          }
        }
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    sync();

    // 1. S[16, 32] = Q[16, 512] @ K[32, 512]^T via BF16 WMMA.
    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
#pragma unroll
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b;
      if constexpr (BH == 32) {
        a = query[(kb - k_begin) >> 4];
      } else {
        auto* ap = reinterpret_cast<uint4*>(&a);
        const auto* sq4 = reinterpret_cast<const uint4*>(&s_q[col16 * kStride + kb]);
        ap[0] = sq4[0];
        ap[1] = sq4[1];
      }
      auto* bp = reinterpret_cast<uint4*>(&b);
      const auto* sk4 = reinterpret_cast<const uint4*>(&s_kv[c_off * kStride + kb]);
      bp[0] = sk4[0];
      bp[1] = sk4[1];
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = group + row0 + 2 * z;
      s_S_part[(wk * BH + rr) * BC + c_off] = s_acc[z];
    }
    sync();

    // 2. Parallel online softmax with exact attn_sink (masking kv_idx < 0 slots).
    {
      const int lh = tid >> 4;
      const int c0 = tid & 15;
      const int c1 = c0 + 16;
      const bool ok0 = (c0 < nk && s_tok[c0] >= 0);
      const bool ok1 = (c1 < nk && s_tok[c1] >= 0);
      const float v0 = ok0 ? ((s_S_part[(0 * BH + lh) * BC + c0] + s_S_part[(1 * BH + lh) * BC + c0] +
                               s_S_part[(2 * BH + lh) * BC + c0] + s_S_part[(3 * BH + lh) * BC + c0]) *
                              scale)
                           : -INFINITY;
      const float v1 = ok1 ? ((s_S_part[(0 * BH + lh) * BC + c1] + s_S_part[(1 * BH + lh) * BC + c1] +
                               s_S_part[(2 * BH + lh) * BC + c1] + s_S_part[(3 * BH + lh) * BC + c1]) *
                              scale)
                           : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor(mx, 8, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 16));

      const float m_prev = run_max;
      const float m_new = fmaxf(m_prev, mx);
      const float alpha = exp2f((m_prev - m_new) * kLog2E);
      const float p0 = ok0 ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
      const float p1 = ok1 ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
      s_P[lh * BC + c0] = Dsv41F32ToBf16Bits(p0);
      s_P[lh * BC + c1] = Dsv41F32ToBf16Bits(p1);
      float ps = p0 + p1;
      ps += __shfl_xor(ps, 8, 16);
      ps += __shfl_xor(ps, 4, 16);
      ps += __shfl_xor(ps, 2, 16);
      ps += __shfl_xor(ps, 1, 16);
      if (c0 == 0) s_alpha[lh] = alpha;
      run_max = m_new;
      denom = fmaf(denom, alpha, ps);
    }
    sync();

    // 3. Rescale O by alpha and accumulate O[16, 512] += P[16, 32] @ V[32, 512].
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[group + row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[(group + col16) * BC + kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
      if constexpr (Prefill) {
        // Four adjacent value columns share a pair of 64-bit reads per key pair.
        const int col_r = warp * 64 + 4 * col16;
        Bf16x16 b[4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const auto* ptr = reinterpret_cast<const uint2*>(&s_kv[(kb + 2 * k) * kStride + col_r]);
          const uint2 ev = ptr[0], od = ptr[kStride / 4];
          reinterpret_cast<unsigned*>(&b[0])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x05040100u);
          reinterpret_cast<unsigned*>(&b[1])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x07060302u);
          reinterpret_cast<unsigned*>(&b[2])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x05040100u);
          reinterpret_cast<unsigned*>(&b[3])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x07060302u);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          acc_o[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[i], acc_o[i]);
      } else {
#pragma unroll
        // Transpose two adjacent V columns with a single set of dword loads.
        for (int ni = 0; ni < 4; ni += 2) {
          const int col_r = (warp * 4 + ni) * 16 + 2 * col16;
          Bf16x16 b, c;
          auto* bu = reinterpret_cast<uint32_t*>(&b);
          auto* cu = reinterpret_cast<uint32_t*>(&c);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const auto* ptr = reinterpret_cast<const uint32_t*>(&s_kv[(kb + 2 * k) * kStride + col_r]);
            const unsigned ev = ptr[0], od = ptr[kStride / 2];
            bu[k] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
            cu[k] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
          }
          acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
          acc_o[ni + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, c, acc_o[ni + 1]);
        }
      }
    }
    sync();
  }
  if ((tid & 15) == 0) s_l[lh] = denom;
  sync();
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = Prefill ? warp * 64 + 4 * col16 + ni
                              : (warp * 4 + (ni & ~1)) * 16 + 2 * col16 + (ni & 1);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lh = group + row0 + 2 * z;
      const float inv_l = 1.0f / s_l[lh];
      const float v = acc_o[ni][z] * inv_l;
      const size_t dst = Dsv41SparseHeadOffset(row, n_heads, h0 + lh, R) + static_cast<size_t>(col_r);
      out[dst] = round_bf16 ? Dsv41RoundBf16(v) : v;
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. Two-Level Sparse Indexer: Multi-Head ReLU Scoring + Zero-Sync On-GPU Radix Top-K
// ---------------------------------------------------------------------------

// Generates linear or divided integer index vectors directly on device (zero H2D hipMemcpyWithStream!).
// mode 0: out[i] = base + i * step; mode 1: out[i] = (base + i + 1) / step.
__global__ void __launch_bounds__(256)
Dsv41SetSeqIntsKernel(int* __restrict__ out, int n, int base, int step, int mode,
                      const int* positions = nullptr) {
  if (positions) base = mode == 0 ? (positions[0] / step) * step : positions[0];
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  out[i] = (mode == 0) ? (base + i * step) : ((base + i + 1) / step);
}

// Builds per-row attention gather indices directly on device (eliminates 40x H2D copies per pass!).
// win_mode: 0 = start_pos==0, 1 = decode (seqlen==1, start_pos>0), 2 = chunked prefill, 3 = non-causal [0..win_k-1].
__global__ void __launch_bounds__(256)
Dsv41BuildAttnIdxsKernel(const int* __restrict__ shared_topk_raw, int index_topk_stride, int rows, int start_pos,
                         int W, int win_mode, int win_k, int win_bank_len, int comp_k, int* __restrict__ attn_idxs,
                         const int* positions = nullptr, int ratio = 0, int* live_count = nullptr) {
  int pad = 0;
  if (positions) {
    start_pos = positions[0];
    const int end = start_pos + rows;
    // Keep the original gather order, including the WMMA tile boundaries.
    // Only the address of the first valid history row changes.
    if (win_mode == 2 || win_mode == 3) pad = W - min(start_pos, W);
    if (win_mode == 3) win_k -= pad;
    if (win_mode == 2) win_k = min(end, W);
    if (win_mode == 1 && start_pos == 0) {
      win_mode = 0;
      win_k = 1;
    }
    comp_k = ratio > 0 ? min(comp_k, end / ratio) : 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) *live_count = win_k + comp_k;
  }
  const int t = static_cast<int>(blockIdx.x);
  if (t >= rows) return;
  const int n_topk_total = win_k + comp_k;
  int* dst = attn_idxs + static_cast<size_t>(t) * static_cast<size_t>(n_topk_total);

  for (int j = static_cast<int>(threadIdx.x); j < win_k; j += 256) {
    int idx = -1;
    if (win_mode == 3) {
      idx = j;
    } else if (win_mode == 0) {
      const int base = (t - W + 1 > 0) ? (t - W + 1) : 0;
      const int p = base + j;
      idx = (p <= t) ? p : -1;
    } else if (win_mode == 1) {
      const int oldest = (start_pos % W) + 1;
      const int tail_len = W - oldest;
      const int p = (j < tail_len) ? (oldest + j) : (j - tail_len);
      idx = (p <= start_pos) ? p : -1;
    } else {
      const int prev_len = (start_pos < W) ? start_pos : W;
      const int cur_bank_pos = prev_len + t;
      const int base = (cur_bank_pos - W + 1 > 0) ? (cur_bank_pos - W + 1) : 0;
      const int bp = base + j;
      idx = (bp <= cur_bank_pos) ? bp : -1;
    }
    dst[j] = idx < 0 ? -1 : idx + pad;
  }

  if (comp_k > 0 && shared_topk_raw != nullptr) {
    const int* src = shared_topk_raw + static_cast<size_t>(t) * static_cast<size_t>(index_topk_stride);
    for (int j = static_cast<int>(threadIdx.x); j < comp_k; j += 256) {
      const int raw = src[j];
      dst[win_k + j] = (raw >= 0) ? (raw + win_bank_len) : -1;
    }
  }
}

// Expands persistent device candidate block IDs into per-chunk uint8 cand_mask[rc, mask_stride] on GPU.
__global__ void __launch_bounds__(256)
Dsv41ExpandCandMaskKernel(const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
                          int cand_stride, int r0, int rc, int end_comp, int block_size,
                          uint8_t* __restrict__ out_mask, int mask_stride = 0) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= rc) return;
  const size_t stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : end_comp);
  uint8_t* row_m = out_mask + static_cast<size_t>(i) * stride;
  for (int p = static_cast<int>(threadIdx.x); p < end_comp; p += 256) row_m[p] = 0u;
  __syncthreads();
  const int cnt = cand_counts[r0 + i];
  const int* blks = cand_blocks + static_cast<size_t>(r0 + i) * static_cast<size_t>(cand_stride);
  for (int j = static_cast<int>(threadIdx.x); j < cnt; j += 256) {
    const int b = blks[j];
    const int p0 = b * block_size;
    const int p1 = (p0 + block_size < end_comp) ? (p0 + block_size) : end_comp;
    for (int p = p0; p < p1; ++p) row_m[p] = 1u;
  }
}

__device__ __forceinline__ uint32_t Dsv41FloatOrderKey(float x) {
  if (isnan(x)) return 0u;
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;  // canonicalize -0.0f == +0.0f
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int Dsv41BlockPrefixSum256(int v, int* s_warp, int& total_out) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up(x, off);
    if (lane >= off) x += n;
  }
  if (lane == 31) s_warp[wave] = x;
  __syncthreads();
  if (wave == 0) {
    int wv = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up(wv, off);
      if (lane >= off) wv += n;
    }
    if (lane < 8) s_warp[lane] = wv;
  }
  __syncthreads();
  const int base = (wave > 0) ? s_warp[wave - 1] : 0;
  total_out = s_warp[7];
  __syncthreads();
  return base + x;
}

// Zero-sync 4-pass 8-bit LDS radix top-K + single-pass ascending compaction (100% bit-exact to CPU std::partial_sort!).
// is_cand_blocks == 0: writes K ascending raw indices (or -1 if >= clen or <= -inf) to out_ids[(r0+i)*out_stride].
// is_cand_blocks == 1: writes valid (> -inf) top-K block IDs to out_ids[(r0+i)*out_stride] and count to out_counts[r0+i].
// Grid: rc blocks, Block: 256 threads. 1 KiB LDS, SCRATCH=0.
__global__ void __launch_bounds__(256)
Dsv41RadixTopKSelectKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens, int r0, int rc,
                           int N, int K, int out_stride, int is_cand_blocks, int* __restrict__ out_ids,
                           int* __restrict__ out_counts, int score_stride = 0) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= rc || N <= 0 || K <= 0) {
    if (i < rc && is_cand_blocks && threadIdx.x == 0 && out_counts != nullptr) out_counts[r0 + i] = 0;
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : N);
  const float* sc = scores + static_cast<size_t>(i) * s_stride;
  const int clen = (comp_lens != nullptr) ? comp_lens[i] : N;
  int* dst = out_ids + static_cast<size_t>(r0 + i) * static_cast<size_t>(out_stride);
  constexpr uint32_t kNegInfKey = 0x007FFFFFu;

  __shared__ unsigned s_hist[256];
  __shared__ int s_warp[8];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;

  // Fast path: N <= K (all indices fit without radix search!).
  if (N <= K) {
    if (!is_cand_blocks) {
      for (int idx = tid; idx < N; idx += 256) {
        const uint32_t key = Dsv41FloatOrderKey(sc[idx]);
        dst[idx] = (idx < clen && key > kNegInfKey) ? idx : -1;
      }
      return;
    }
    int written = 0;
    for (int base = 0; base < N; base += 256) {
      const int idx = base + tid;
      const int ok = (idx < N && Dsv41FloatOrderKey(sc[idx]) > kNegInfKey) ? 1 : 0;
      int chunk_tot = 0;
      const int inc = Dsv41BlockPrefixSum256(ok, s_warp, chunk_tot);
      if (ok) dst[written + inc - 1] = idx;
      written += chunk_tot;
    }
    if (tid == 0 && out_counts != nullptr) out_counts[r0 + i] = written;
    return;
  }

  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = K;
  }
  __syncthreads();

  const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
  const int shifts[4] = {24, 16, 8, 0};
  for (int pass = 0; pass < 4; ++pass) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t pfx = s_prefix;
    const uint32_t mask = masks[pass];
    const int shift = shifts[pass];
    for (int idx = tid; idx < N; idx += 256) {
      const uint32_t key = Dsv41FloatOrderKey(sc[idx]);
      if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    // Scan the histogram in descending order. Exactly one lane owns rank rem.
    const int rem = s_rem_k;
    const int bin = 255 - tid, count = s_hist[bin];
    int sum = 0;
    const int end = Dsv41BlockPrefixSum256(count, s_warp, sum);
    if (end - count < rem && rem <= end) {
      s_prefix = pfx | (static_cast<unsigned>(bin) << shift);
      s_rem_k = rem - (end - count);
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  const int rem_eq = s_rem_k;
  int eq_seen = 0;
  int written = 0;
  for (int base = 0; base < N; base += 256) {
    const int idx = base + tid;
    const uint32_t key = (idx < N) ? Dsv41FloatOrderKey(sc[idx]) : 0u;
    const bool valid = idx < N && (!is_cand_blocks || key > kNegInfKey);
    const int is_gt = valid && key > thresh;
    const int is_eq = valid && key == thresh;
    // At most 256 terms enter either half. One scan gives both independent
    // prefixes, preserving ascending index order across a tie at the cutoff.
    int both_tot = 0;
    const int prefix = Dsv41BlockPrefixSum256(is_gt + (is_eq << 16), s_warp, both_tot);
    const int eq_inc = prefix >> 16, eq_tot = both_tot >> 16;
    const int left = max(0, rem_eq - eq_seen);
    const bool emit = is_gt || (is_eq && eq_inc <= left);
    const int emit_inc = (prefix & 65535) + min(eq_inc, left);
    const int emit_tot = (both_tot & 65535) + min(eq_tot, left);
    if (emit) {
      if (is_cand_blocks) {
        dst[written + emit_inc - 1] = idx;
      } else {
        dst[written + emit_inc - 1] = (idx < clen && key > kNegInfKey) ? idx : -1;
      }
    }
    eq_seen += eq_tot;
    written += emit_tot;
  }
  if (tid == 0 && is_cand_blocks && out_counts != nullptr) {
    out_counts[r0 + i] = written;
  }
}

// Exact radix top-K over Level-1 candidate blocks (either compact candidate-only scores for
// consumer layers 24/28/32/36, or gather_from_full=1 over full scores for candidate-source layer 20).
// Candidate block IDs are strictly ascending, so compact rank order equals full context index order (0-ULP exact).
// Grid: rc blocks, Block: 256 threads. 1 KiB LDS, SCRATCH=0.
__global__ void __launch_bounds__(256)
Dsv41RadixTopKSelectCandKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens,
                               const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
                               int cand_stride, int block_size, int r0, int rc, int end_comp, int K, int out_stride,
                               int* __restrict__ out_ids, int score_stride, int gather_from_full) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= rc || end_comp <= 0 || K <= 0 || block_size <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* sc = scores + static_cast<size_t>(i) * static_cast<size_t>(score_stride);
  const int clen = (comp_lens != nullptr) ? comp_lens[i] : end_comp;
  int* dst = out_ids + static_cast<size_t>(r0 + i) * static_cast<size_t>(out_stride);
  const int cnt = cand_counts[r0 + i];
  const int* cblks = cand_blocks + static_cast<size_t>(r0 + i) * static_cast<size_t>(cand_stride);
  const int N_cand = cnt * block_size;
  constexpr uint32_t kNegInfKey = 0x007FFFFFu;

  __shared__ unsigned s_hist[256];
  __shared__ int s_warp[8];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;

  auto load_key_pos = [&](int u, int& pos_out) -> uint32_t {
    const int bi = u / block_size;
    const int off = u - bi * block_size;
    const int pos = cblks[bi] * block_size + off;
    pos_out = pos;
    if (pos >= end_comp) return kNegInfKey;
    return Dsv41FloatOrderKey(gather_from_full ? sc[pos] : sc[u]);
  };

  // In gather_from_full mode, fall back to full end_comp scan if fewer than K+1 candidate blocks exist.
  bool fallback_full = (gather_from_full && (cnt <= K || N_cand < K));
  if (!fallback_full && N_cand >= K) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_k = K;
    }
    __syncthreads();
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int u = tid; u < N_cand; u += 256) {
        int pos = 0;
        const uint32_t key = load_key_pos(u, pos);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      const int rem = s_rem_k;
      const int bin = 255 - tid, count = s_hist[bin];
      int sum = 0;
      const int end = Dsv41BlockPrefixSum256(count, s_warp, sum);
      if (end - count < rem && rem <= end) {
        s_prefix = pfx | (static_cast<unsigned>(bin) << shift);
        s_rem_k = rem - (end - count);
      }
      __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k;
    if (thresh > kNegInfKey) {
      int eq_seen = 0;
      int written = 0;
      for (int base = 0; base < N_cand; base += 256) {
        const int u = base + tid;
        int pos = 0;
        const uint32_t key = (u < N_cand) ? load_key_pos(u, pos) : 0u;
        const bool valid = (u < N_cand);
        const int is_gt = valid && key > thresh;
        const int is_eq = valid && key == thresh;
        int both_tot = 0;
        const int prefix = Dsv41BlockPrefixSum256(is_gt + (is_eq << 16), s_warp, both_tot);
        const int eq_inc = prefix >> 16, eq_tot = both_tot >> 16;
        const int left = max(0, rem_eq - eq_seen);
        const bool emit = is_gt || (is_eq && eq_inc <= left);
        const int emit_inc = (prefix & 65535) + min(eq_inc, left);
        const int emit_tot = (both_tot & 65535) + min(eq_tot, left);
        if (emit) dst[written + emit_inc - 1] = (pos < clen && key > kNegInfKey) ? pos : -1;
        eq_seen += eq_tot;
        written += emit_tot;
      }
      return;
    }
    if (gather_from_full) {
      fallback_full = true;
    }
  }

  if (fallback_full) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_k = K;
    }
    __syncthreads();
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int idx = tid; idx < end_comp; idx += 256) {
        const uint32_t key = Dsv41FloatOrderKey(sc[idx]);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      const int rem = s_rem_k;
      const int bin = 255 - tid, count = s_hist[bin];
      int sum = 0;
      const int end = Dsv41BlockPrefixSum256(count, s_warp, sum);
      if (end - count < rem && rem <= end) {
        s_prefix = pfx | (static_cast<unsigned>(bin) << shift);
        s_rem_k = rem - (end - count);
      }
      __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < end_comp; base += 256) {
      const int idx = base + tid;
      const uint32_t key = (idx < end_comp) ? Dsv41FloatOrderKey(sc[idx]) : 0u;
      const bool valid = idx < end_comp;
      const int is_gt = valid && key > thresh;
      const int is_eq = valid && key == thresh;
      int both_tot = 0;
      const int prefix = Dsv41BlockPrefixSum256(is_gt + (is_eq << 16), s_warp, both_tot);
      const int eq_inc = prefix >> 16, eq_tot = both_tot >> 16;
      const int left = max(0, rem_eq - eq_seen);
      const bool emit = is_gt || (is_eq && eq_inc <= left);
      const int emit_inc = (prefix & 65535) + min(eq_inc, left);
      const int emit_tot = (both_tot & 65535) + min(eq_tot, left);
      if (emit) dst[written + emit_inc - 1] = (idx < clen && key > kNegInfKey) ? idx : -1;
      eq_seen += eq_tot;
      written += emit_tot;
    }
    return;
  }

  // Edge case (compact candidate mode with < K finite keys > -inf):
  // Exact ascending merge of valid candidate positions (> -inf) and the first (K - gt_cnt) -inf/-1 positions.
  if (tid == 0) {
    int gt_cnt = 0;
    for (int u = 0; u < N_cand; ++u) {
      int pos = 0;
      const uint32_t key = load_key_pos(u, pos);
      if (key > kNegInfKey) ++gt_cnt;
    }
    int rem_eq = K - gt_cnt;
    if (rem_eq < 0) rem_eq = 0;
    int written = 0;
    int bi = 0;
    int eq_used = 0;
    for (int pos = 0; pos < end_comp && written < K; ++pos) {
      while (bi < cnt && (cblks[bi] + 1) * block_size <= pos) ++bi;
      uint32_t key = kNegInfKey;
      if (bi < cnt) {
        const int p0 = cblks[bi] * block_size;
        if (pos >= p0 && pos < p0 + block_size) {
          const int u = bi * block_size + (pos - p0);
          key = Dsv41FloatOrderKey(sc[u]);
        }
      }
      if (key > kNegInfKey) {
        dst[written++] = (pos < clen) ? pos : -1;
      } else if (key == kNegInfKey && eq_used < rem_eq) {
        ++eq_used;
        dst[written++] = -1;
      }
    }
    while (written < K) dst[written++] = -1;
  }
}

__global__ void __launch_bounds__(256)
Dsv41IndexerScoreKernel(const float* __restrict__ q_idx, const float* __restrict__ head_w,
                        Dsv41KvBank k_cache, const int* __restrict__ comp_lens,
                        const uint8_t* __restrict__ cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                        float w_scale, float* __restrict__ out_scores, int score_stride = 0, int mask_stride = 0) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x);
  if (row >= rows || c >= end_comp) return;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : end_comp);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : end_comp);
  const int clen = comp_lens[row];
  const uint8_t allowed =
      (cand_mask == nullptr) ? 1u : cand_mask[static_cast<size_t>(row) * m_stride + c];
  if (c >= clen || allowed == 0u) {
    if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * s_stride + c] = -INFINITY;
    return;
  }
  __shared__ float s_red[8];
  const float* qr = q_idx + static_cast<size_t>(row) * static_cast<size_t>(n_heads * head_dim);
  const float* wr = head_w + static_cast<size_t>(row) * static_cast<size_t>(n_heads);
  const auto* key = k_cache.Row<true>(c, head_dim);

  float acc = 0.0f;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  for (int h = wave; h < n_heads; h += 8) {
    const float* qh = qr + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], k_cache.Load<true>(key, head_dim, d), dot);
    dot = Dsv41WaveSum(dot);
    if (lane == 0 && dot > 0.0f) acc = fmaf(dot, wr[h] * w_scale, acc);
  }
  const float total = Dsv41BlockSum256(acc, s_red);
  if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * s_stride + c] = total;
}

// Level-1 block amax + newest-block +inf pinning.
__global__ void __launch_bounds__(256)
Dsv41CandidateBlockMaxKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens, int rows,
                             int end_comp, int block_size, float* __restrict__ out_bscores,
                             int score_stride = 0, int bscore_stride = 0) {
  const int num_blocks = (end_comp + block_size - 1) / block_size;
  const int row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= rows || b >= num_blocks) return;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : end_comp);
  const size_t b_stride = static_cast<size_t>(bscore_stride > 0 ? bscore_stride : num_blocks);
  const int clen = comp_lens[row];
  const int last = (clen > 0) ? ((clen - 1) / block_size) : -1;
  if (b == last) {
    out_bscores[static_cast<size_t>(row) * b_stride + b] = INFINITY;
    return;
  }
  const float* sr = scores + static_cast<size_t>(row) * s_stride;
  const int p0 = b * block_size;
  const int p1 = (p0 + block_size < end_comp) ? (p0 + block_size) : end_comp;
  float best = -INFINITY;
  for (int p = p0; p < p1; ++p) best = fmaxf(best, sr[p]);
  out_bscores[static_cast<size_t>(row) * b_stride + b] = best;
}

// ---------------------------------------------------------------------------
// 7. Engram Per-HC-Copy Gated Injection
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41EngramGateKernel(float* __restrict__ streams, const float* __restrict__ key, const float* __restrict__ value,
                      const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                      const uint8_t* __restrict__ token_mask, int rows, int hc, int dim, float eps, int round_bf16) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int c = idx - row * hc;
  if (row >= rows) return;
  if (token_mask != nullptr && token_mask[row] == 0u) return;

  __shared__ float s_red[8];
  // key/value packed inside engram_kv [row, (hc+1)*dim] when key/value point into strided buffer:
  // callers pass key = engram_kv (stride (hc+1)*dim) or compact key [rows, hc*dim] and value [rows, dim].
  // Here key has stride (hc * dim) and value has stride dim.
  float* hc_ptr = streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* kc_ptr = key + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* val_ptr = value + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* qw = q_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* kw = k_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);

  float h_sq = 0.0f;
  float k_sq = 0.0f;
  float dot = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float hv = hc_ptr[d];
    const float kv = kc_ptr[d];
    h_sq = fmaf(hv, hv, h_sq);
    k_sq = fmaf(kv, kv, k_sq);
    dot = fmaf(hv * (qw[d] * kw[d]), kv, dot);
  }
  const float sum_h = Dsv41BlockSum256(h_sq, s_red);
  const float sum_k = Dsv41BlockSum256(k_sq, s_red);
  const float sum_d = Dsv41BlockSum256(dot, s_red);
  const float rstd = rsqrtf(sum_h / static_cast<float>(dim) + eps) * rsqrtf(sum_k / static_cast<float>(dim) + eps);
  const float ndot = sum_d * rstd * rsqrtf(static_cast<float>(dim));
  const float mag = sqrtf(fmaxf(fabsf(ndot), 1e-6f));
  const float signed_sq = copysignf(mag, ndot);
  const float gate = 1.0f / (1.0f + __expf(-signed_sq));

  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float out_v = fmaf(gate, val_ptr[d], hc_ptr[d]);
    hc_ptr[d] = round_bf16 ? Dsv41RoundBf16(out_v) : out_v;
  }
}

__device__ __forceinline__ void Dsv41ApplyEngramGate(
    float* streams, const float* engram_kv, const float* q_weight, const float* k_weight,
    const uint8_t* token_mask, int row, int c, int hc, int dim, float eps, int round_bf16) {
  if (token_mask != nullptr && token_mask[row] == 0u) return;

  __shared__ float s_red[8];
  float* hc_ptr = streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* row_kv = engram_kv + static_cast<size_t>(row) * static_cast<size_t>((hc + 1) * dim);
  const float* kc_ptr = row_kv + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* val_ptr = row_kv + static_cast<size_t>(hc) * static_cast<size_t>(dim);
  const float* qw = q_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* kw = k_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);

  float h_sq = 0.0f;
  float k_sq = 0.0f;
  float dot = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float hv = hc_ptr[d];
    const float kv = kc_ptr[d];
    h_sq = fmaf(hv, hv, h_sq);
    k_sq = fmaf(kv, kv, k_sq);
    dot = fmaf(hv * (qw[d] * kw[d]), kv, dot);
  }
  const float sum_h = Dsv41BlockSum256(h_sq, s_red);
  const float sum_k = Dsv41BlockSum256(k_sq, s_red);
  const float sum_d = Dsv41BlockSum256(dot, s_red);
  const float rstd = rsqrtf(sum_h / static_cast<float>(dim) + eps) * rsqrtf(sum_k / static_cast<float>(dim) + eps);
  const float ndot = sum_d * rstd * rsqrtf(static_cast<float>(dim));
  const float mag = sqrtf(fmaxf(fabsf(ndot), 1e-6f));
  const float signed_sq = copysignf(mag, ndot);
  const float gate = 1.0f / (1.0f + __expf(-signed_sq));

  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float out_v = fmaf(gate, val_ptr[d], hc_ptr[d]);
    hc_ptr[d] = round_bf16 ? Dsv41RoundBf16(out_v) : out_v;
  }
}

__global__ void __launch_bounds__(256)
Dsv41EngramGatePackedKernel(float* __restrict__ streams, const float* __restrict__ engram_kv,
                            const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                            const uint8_t* __restrict__ token_mask, int rows, int hc, int dim, float eps,
                            int round_bf16) {
  const int idx = static_cast<int>(blockIdx.x);
  if (idx < rows * hc) {
    Dsv41ApplyEngramGate(streams, engram_kv, q_weight, k_weight, token_mask, idx / hc, idx % hc,
                         hc, dim, eps, round_bf16);
  }
}

// Six verify rows share the unpacked weights. Keep the same eight adjacent
// products per lane as the one-row kernel, including the BF16 rounding point.
__global__ void __launch_bounds__(256)
Dsv41EngramVerifyKernel(const float* x, const __half* w, int in_dim, int hc, int dim, float* kv,
                        float* streams, const float* qw, const float* kw, const uint8_t* mask,
                        float eps, int* counter) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int rows = 6;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 8 + threadIdx.x / 32;
  const int cols = (hc + 1) * dim;
  const __half* wr = w + static_cast<size_t>(col) * in_dim;
  float acc[rows] = {};
  for (int i = lane * 8; i < in_dim; i += 256) {
    const uint4 raw = *reinterpret_cast<const uint4*>(wr + i);
    const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
    const float2 w0 = __half22float2(pairs[0]);
    const float2 w1 = __half22float2(pairs[1]);
    const float2 w2 = __half22float2(pairs[2]);
    const float2 w3 = __half22float2(pairs[3]);
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      const float* xr = x + static_cast<size_t>(r) * in_dim + i;
      const float4 a = *reinterpret_cast<const float4*>(xr);
      const float4 b = *reinterpret_cast<const float4*>(xr + 4);
      float sum = acc[r];
      sum = fmaf(a.x, w0.x, sum);
      sum = fmaf(a.y, w0.y, sum);
      sum = fmaf(a.z, w1.x, sum);
      sum = fmaf(a.w, w1.y, sum);
      sum = fmaf(b.x, w2.x, sum);
      sum = fmaf(b.y, w2.y, sum);
      sum = fmaf(b.z, w3.x, sum);
      acc[r] = fmaf(b.w, w3.y, sum);
    }
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    const float sum = Dsv41WaveSum(acc[r]);
    if (!lane) kv[r * cols + col] = Dsv41RoundBf16(sum);
  }
  // The leader must not signal completion before all eight waves publish their columns.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  __shared__ bool last;
  if (!threadIdx.x) {
    const int n = __hip_atomic_fetch_add(counter, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    last = n + 1 == gridDim.x;
  }
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (!threadIdx.x) *counter = 0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < hc; ++c) Dsv41ApplyEngramGate(streams, kv, qw, kw, mask, r, c, hc, dim, eps, 1);
  }
#endif
}

// ---------------------------------------------------------------------------
// 8. MoE Routing (sqrtsoftplus + noaux_tc), Clamped SwiGLU, Reduce-Add
// ---------------------------------------------------------------------------

// Scoring + top-k selection for up to 512 experts per row (384 for V4.1 backbone, 128 for DSpark).
// scoring_mode: 0 = sqrtsoftplus, 1 = sigmoid, 2 = softmax.
// denom_k > 0 sets the Eq. 4 per-token alpha_norm denominator rank count Z_k (0 defaults to topk).
__global__ void __launch_bounds__(256)
Dsv41MoeGateKernel(const float* __restrict__ logits, const float* __restrict__ bias,
                   const float* __restrict__ bias_vl, const uint8_t* __restrict__ image_mask, int rows, int n_experts,
                   int topk, int denom_k, float gate_temp, float route_scale, int norm_topk_prob, int scoring_mode,
                   int* __restrict__ out_indices, float* __restrict__ out_weights) {
  const int row = static_cast<int>(blockIdx.x);
  const int eff_denom = (denom_k > 0) ? denom_k : topk;
  if (row >= rows || n_experts <= 0 || n_experts > 512 || topk <= 0 || topk > n_experts || eff_denom <= 0 ||
      eff_denom > n_experts || !(gate_temp > 0.0f)) {
    return;
  }
  __shared__ float s_scores[512];
  __shared__ float s_sel[512];
  __shared__ uint8_t s_used[512];
  __shared__ int s_best_idx[8];
  __shared__ float s_best_val[8];

  const float* lr = logits + static_cast<size_t>(row) * static_cast<size_t>(n_experts);
  const bool use_vl = (image_mask != nullptr && image_mask[row] != 0u && bias_vl != nullptr);
  const float* br = use_vl ? bias_vl : bias;
  const float inv_temp = 1.0f / gate_temp;

  if (scoring_mode == 2) {
    float lmax = -INFINITY;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      if (!isnan(z)) lmax = fmaxf(lmax, z);
    }
    const int lane0 = threadIdx.x & 31;
    const int wave0 = threadIdx.x >> 5;
    lmax = Dsv41WaveMax(lmax);
    if (lane0 == 0) s_best_val[wave0] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
      float gm = -INFINITY;
      for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_best_val[w]);
      s_best_val[0] = gm;
    }
    __syncthreads();
    const float gmax = s_best_val[0];
    float lsum = 0.0f;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      const float ex = isnan(z) ? 0.0f : __expf(z - gmax);
      s_scores[e] = ex;
      lsum += ex;
    }
    const float inv_s = 1.0f / (Dsv41BlockSum256(lsum, s_best_val) + 1e-20f);
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float sc = s_scores[e] * inv_s;
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  } else {
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      float sc = 0.0f;
      if (scoring_mode == 1) {
        sc = 1.0f / (1.0f + __expf(-z));
      } else {
        const float sp = (z > 20.0f) ? z : log1pf(__expf(z));
        sc = sqrtf(fmaxf(sp, 0.0f));
      }
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  int* dst_idx = out_indices + static_cast<size_t>(row) * static_cast<size_t>(topk);
  float* dst_w = out_weights + static_cast<size_t>(row) * static_cast<size_t>(topk);

  const int select_k = (topk > eff_denom) ? topk : eff_denom;
  float wsum = 0.0f;
  for (int k = 0; k < select_k; ++k) {
    float best_v = -INFINITY;
    int best_e = n_experts;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      if (s_used[e] != 0u) continue;
      const float v = s_sel[e];
      if (isnan(v)) continue;
      if (best_e >= n_experts || v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int oe = __shfl_xor(best_e, off);
      if (oe < n_experts && (best_e >= n_experts || ov > best_v || (ov == best_v && oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_best_val[wave] = best_v;
      s_best_idx[wave] = best_e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = -INFINITY;
      int ge = n_experts;
      for (int w = 0; w < 8; ++w) {
        if (s_best_idx[w] < n_experts &&
            (ge >= n_experts || s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < ge))) {
          gv = s_best_val[w];
          ge = s_best_idx[w];
        }
      }
      if (ge < n_experts) {
        const float raw_w = s_scores[ge];
        if (k < topk) {
          dst_idx[k] = ge;
          dst_w[k] = raw_w;
        }
        if (k < eff_denom) wsum += raw_w;
        s_used[ge] = 1u;
      } else if (k < topk) {
        dst_idx[k] = -1;
        dst_w[k] = 0.0f;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float inv = norm_topk_prob ? (route_scale / (wsum + 1e-20f)) : route_scale;
    for (int k = 0; k < topk; ++k) dst_w[k] *= inv;
  }
}

__global__ void __launch_bounds__(256)
Dsv41SwigluClampedKernel(const float* __restrict__ gate, const float* __restrict__ up,
                         const float* __restrict__ route_w, int rows, int inter_dim, float limit, int round_bf16,
                         float* __restrict__ out) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= inter_dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(inter_dim) + i;
    float gv = gate[idx];
    float uv = up[idx];
    if (limit > 0.0f) {
      uv = fminf(fmaxf(uv, -limit), limit);
      gv = fminf(gv, limit);
    }
    const float silu = gv / (1.0f + __expf(-gv));
    const float rw = (route_w != nullptr) ? route_w[row] : 1.0f;
    const float v = rw * silu * uv;
    out[idx] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
}

__global__ void __launch_bounds__(256)
Dsv41MoeReduceAddKernel(const float* __restrict__ exp_out, const float* __restrict__ shared_out, int rows, int topk,
                        int dim, int round_bf16, float* __restrict__ out) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
      acc += exp_out[(static_cast<size_t>(row) * static_cast<size_t>(topk) + k) * static_cast<size_t>(dim) + d];
    }
    if (shared_out != nullptr) acc += shared_out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d];
    out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 9. EXL3 mul1 Input/Output Transforms, Decode GEMV (K=1..8), Prefill WMMA,
//    Channel-Staggered Fused K=1..3 MoE GEMV, and Grouped MoE WMMA
//    (reuses engine/exl3/ with ZERO format-seam violations!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41Exl3InTransformKernel(const float* __restrict__ src, const __half* __restrict__ in_scale, int rows, int in_dim,
                           __half* __restrict__ xh) {
  const int blk_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};
  __half sc[4];
  crucible::LinScaleLane(in_scale, c0, sc);
  float v[4];
  crucible::LinInLane<false, true>(s, sc, v);
  __half* dst = xh + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
}

__global__ void __launch_bounds__(256)
Dsv41Exl3OutTransformKernel(const float* __restrict__ partial, const __half* __restrict__ out_scale, int rows,
                            int out_dim, int splits, int round_bf16, float* __restrict__ dst) {
  const int blk_per_row = out_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int sp = 0; sp < splits; ++sp) {
    const float* p =
        partial + (static_cast<size_t>(sp) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * out_dim + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += p[i];
  }
  __half sc[4];
  crucible::LinScaleLane(out_scale, c0, sc);
  float v[4];
  crucible::LinOutLane<true>(acc, sc, v);
  float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
}

// Per-slot MoE EXL3 input transform reading in_scale from experts[ids[slot]] directly on device.
// is_down == 0: transforms src[slot / topk] with w1.in_scale -> xh_a[slot] and w3.in_scale -> xh_b[slot].
// is_down == 1: transforms src[slot] with w2.in_scale -> xh_a[slot].
__global__ void __launch_bounds__(256)
Dsv41MoeExl3InTransformKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                              const float* __restrict__ src, int total_slots, int topk, int in_dim, int is_down,
                              __half* __restrict__ xh_a, __half* __restrict__ xh_b) {
  const size_t blk_per_row = static_cast<size_t>(in_dim >> 7);
  const size_t w = static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(threadIdx.x >> 5);
  if (w >= static_cast<size_t>(total_slots) * blk_per_row) return;
  const int slot = static_cast<int>(w / blk_per_row);
  const int blk = static_cast<int>(w - static_cast<size_t>(slot) * blk_per_row);
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) return;
  const int src_row = is_down ? slot : (slot / topk);
  const float* sr = src + static_cast<size_t>(src_row) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};

  if (is_down) {
    const Dsv41DeviceLinear lin = experts[e].w2;
    if (!lin.IsExl3()) return;
    __half sc[4];
    crucible::LinScaleLane(Dsv41UniformPtr(lin.in_scale), c0, sc);
    float v[4];
    crucible::LinInLane<false, true>(s, sc, v);
    __half* dst = xh_a + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
  } else {
    const Dsv41DeviceLinear l1 = experts[e].w1;
    const Dsv41DeviceLinear l3 = experts[e].w3;
    if (l1.IsExl3()) {
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l1.in_scale), c0, sc);
      float v[4];
      crucible::LinInLane<false, true>(s, sc, v);
      __half* dst = xh_a + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
    }
    if (l3.IsExl3()) {
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l3.in_scale), c0, sc);
      float v[4];
      crucible::LinInLane<false, true>(s, sc, v);
      __half* dst = xh_b + static_cast<size_t>(slot) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
    }
  }
}

// Per-slot MoE EXL3 output transform (optional K-split S reduction + WHT128 + out_scale + optional BF16 rounding).
__global__ void __launch_bounds__(256)
Dsv41MoeExl3OutTransformKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                               const float* __restrict__ part_a, const float* __restrict__ part_b, int total_slots,
                               int out_dim, int S, int is_down, int round_bf16, float* __restrict__ dst_a,
                               float* __restrict__ dst_b) {
  const size_t blk_per_row = static_cast<size_t>(out_dim >> 7);
  const size_t w = static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(threadIdx.x >> 5);
  if (w >= static_cast<size_t>(total_slots) * blk_per_row) return;
  const int slot = static_cast<int>(w / blk_per_row);
  const int blk = static_cast<int>(w - static_cast<size_t>(slot) * blk_per_row);
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) {
    float* out_a = dst_a + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) out_a[i] = 0.0f;
    if (!is_down && dst_b != nullptr) {
      float* out_b = dst_b + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out_b[i] = 0.0f;
    }
    return;
  }

  const size_t split_stride = static_cast<size_t>(total_slots) * static_cast<size_t>(out_dim);
  const size_t base_off = static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
  if (is_down) {
    const Dsv41DeviceLinear lin = experts[e].w2;
    if (!lin.IsExl3()) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < S; ++s) {
      const float* p = part_a + static_cast<size_t>(s) * split_stride + base_off;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += p[i];
    }
    __half sc[4];
    crucible::LinScaleLane(Dsv41UniformPtr(lin.out_scale), c0, sc);
    float v[4];
    crucible::LinOutLane<true>(acc, sc, v);
    float* out = dst_a + base_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
  } else {
    const Dsv41DeviceLinear l1 = experts[e].w1;
    const Dsv41DeviceLinear l3 = experts[e].w3;
    if (l1.IsExl3()) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < S; ++s) {
        const float* p = part_a + static_cast<size_t>(s) * split_stride + base_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += p[i];
      }
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l1.out_scale), c0, sc);
      float v[4];
      crucible::LinOutLane<true>(acc, sc, v);
      float* out = dst_a + base_off;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
    }
    if (l3.IsExl3()) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < S; ++s) {
        const float* p = part_b + static_cast<size_t>(s) * split_stride + base_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += p[i];
      }
      __half sc[4];
      crucible::LinScaleLane(Dsv41UniformPtr(l3.out_scale), c0, sc);
      float v[4];
      crucible::LinOutLane<true>(acc, sc, v);
      float* out = dst_b + base_off;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
    }
  }
}

// Coalesced double-buffered channel-staggered EXL3 mul1 GEMV body for K in {4, 5, 6}, R_MAX in {1, 6}.
// Uses 2x b128 (K=4), 2x b128 + b64 (K=5), or 3x b128 (K=6) per 8-tile (128-elem) chunk into per-wave LDS
// with optional shared input rows for verify, overlapped next-chunk prefetch, optional K-split S, and optional
// fused WHT128+svh+BF16 output (when S == 1). When stagger==0 && S==1, row-invariant 0-ULP across rows=1..6!
template <int K, int R_MAX, bool FUSED_OUT, bool SharedX = false, int WeightAux = kDsv41StreamOnceAux>
__device__ __forceinline__ void Dsv41Exl3FastGemvBody(const uint32_t* tiles, const __half* out_scale,
                                                      const __half* xh, int in_dim, int out_dim, int n_valid, int g,
                                                      int s, int S, int stagger, int round_bf16, int out_stride,
                                                      int out_col_off, float* partial_or_dst, uint32_t* s_wt,
                                                      uint32_t* s_xs) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K == 4 || K == 5 || K == 6);
  static_assert(R_MAX == 1 || R_MAX == 6);
  constexpr int kT = crucible::TileDwords(K);  // 32 (K=4), 40 (K=5), 48 (K=6)
  constexpr int kChunk = 8;
  constexpr int kChunkDwords = kChunk * kT;    // 256, 320, 384 dwords/wave
  constexpr int kChunkBytes = kChunkDwords * 4;
  constexpr int kXChunkDwords = kChunk * 8;    // 64 dwords = 32 * uint2
  constexpr bool kNeedW2 = (K >= 5);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int b = g * 8 + wave;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int n_chunks = span >> 3;
  if (b * 16 >= out_dim || n_chunks <= 0 || (span & 7) != 0) return;

  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;
  const int d2 = (win.d0 + 2) % kT;

  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  static_assert(!SharedX || R_MAX == 6);
  // Double buffering lets all eight waves share six rows with one barrier per short chunk.
  const bool double_buffer = SharedX && n_chunks <= 12;
  int bank = 0;
  uint32_t* xs_wave = s_xs + (SharedX ? 0 : wave * R_MAX * kXChunkDwords);
  const uint32_t* ut = Dsv41UniformPtr(tiles);
  const auto rs = crucible::StreamRsrc(
      ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a0)) * static_cast<size_t>(kT),
      static_cast<uint32_t>(static_cast<size_t>(span) * static_cast<size_t>(kT) * 4u));
  const uint32_t* xg = Dsv41UniformPtr(reinterpret_cast<const uint32_t*>(xh));
  const size_t x_row_u32 = static_cast<size_t>(A) * 8u;

  const int phase = (SharedX ? 0 : wave * 3) + g * 5 + s * 7;
  const int off_c = stagger ? __builtin_amdgcn_readfirstlane(phase % n_chunks) : 0;
  auto c_at = [&](int ci) -> int {
    int v = ci + off_c;
    if (v >= n_chunks) v -= n_chunks;
    return v;
  };

  B128u4 pf0, pf1;
  B128u4 pf2_128;
  B64u2 pf2_64;
  auto load_chunk = [&](int cc) {
    const int so = cc * kChunkBytes;
    pf0 = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, so, WeightAux);
    pf1 = __builtin_amdgcn_raw_buffer_load_b128(rs, (32 + lane) * 16, so, WeightAux);
    if constexpr (K == 5) {
      pf2_64 = __builtin_amdgcn_raw_buffer_load_b64(rs, 256 * 4 + lane * 8, so, WeightAux);
    } else if constexpr (K == 6) {
      pf2_128 = __builtin_amdgcn_raw_buffer_load_b128(rs, (64 + lane) * 16, so, WeightAux);
    }
  };
  auto store_chunk_and_xs = [&](int cc) {
    reinterpret_cast<B128u4*>(wt_wave)[lane] = pf0;
    reinterpret_cast<B128u4*>(wt_wave)[32 + lane] = pf1;
    if constexpr (K == 5) {
      reinterpret_cast<B64u2*>(wt_wave + 256)[lane] = pf2_64;
    } else if constexpr (K == 6) {
      reinterpret_cast<B128u4*>(wt_wave)[64 + lane] = pf2_128;
    }
    // Stage chunk cc's x into LDS BEFORE issuing load_chunk(c+1) so inner DecodeLane+Dot2 has ZERO VMEM loads
    // and never serializes next-chunk DRAM prefetch behind L1 global loads in the shared RDNA3 vmcnt FIFO!
    const size_t xbase = static_cast<size_t>(a0 + (cc << 3)) * 8u;
    if constexpr (SharedX) {
      xs_wave = s_xs + bank * R_MAX * kXChunkDwords;
      if (wave < n_valid) {
        const auto* row = xg + static_cast<size_t>(wave) * x_row_u32 + xbase;
        reinterpret_cast<B64u2*>(xs_wave + wave * kXChunkDwords)[lane] = reinterpret_cast<const B64u2*>(row)[lane];
      }
      crucible::GemmGroupSync();
    } else {
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if (R_MAX == 1 || r < n_valid) {
          const B64u2 xv = reinterpret_cast<const B64u2*>(xg + static_cast<size_t>(r) * x_row_u32 + xbase)[lane];
          reinterpret_cast<B64u2*>(xs_wave + r * kXChunkDwords)[lane] = xv;
        }
      }
      crucible::GemmWaveSync();
    }
  };

  float acc[R_MAX][2];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r][0] = acc[r][1] = 0.0f;

  load_chunk(c_at(0));
  for (int c = 0; c < n_chunks; ++c) {
    const int cc = c_at(c);
    store_chunk_and_xs(cc);
    if (c + 1 < n_chunks) load_chunk(c_at(c + 1));
    constexpr int kUnroll = SharedX ? 4 : 8;
#pragma unroll kUnroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* tp = wt_wave + f * kT;
      const uint32_t w0 = tp[d0];
      const uint32_t w1 = tp[d1];
      const uint32_t w2 = kNeedW2 ? tp[d2] : 0u;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if (R_MAX == 1 || r < n_valid) {
          const uint32_t* xr = xs_wave + r * kXChunkDwords + f * 8;
          const uint32_t xa = xr[q];
          const uint32_t xb = xr[4 + q];
          const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
          const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
          acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
          acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
          acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
          acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
        }
      }
    }
    if (SharedX && !double_buffer) crucible::GemmGroupSync();
    else crucible::GemmWaveSync();
    if (double_buffer) bank ^= 1;
  }

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    acc[r][0] += __shfl_xor(acc[r][0], 1);
    acc[r][0] += __shfl_xor(acc[r][0], 2);
    acc[r][1] += __shfl_xor(acc[r][1], 1);
    acc[r][1] += __shfl_xor(acc[r][1], 2);
  }

  if constexpr (FUSED_OUT) {
    __syncthreads();
    float* s_out = reinterpret_cast<float*>(s_wt);
    if (q == 0) {
      const int c0 = lane >> 2;
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if (r < n_valid) {
          s_out[r * 128 + wave * 16 + c0] = acc[r][0];
          s_out[r * 128 + wave * 16 + c0 + 8] = acc[r][1];
        }
      }
    }
    __syncthreads();
    const __half* svh = Dsv41UniformPtr(out_scale);
    const int c0 = g * 128 + lane * 4;
    __half sc[4];
    crucible::LinScaleLane(svh, c0, sc);
    for (int r = wave; r < n_valid; r += 8) {
      const float* sr = s_out + r * 128 + lane * 4;
      float v_in[4] = {sr[0], sr[1], sr[2], sr[3]};
      float v_out[4];
      crucible::LinOutLane<true>(v_in, sc, v_out);
      float* d = partial_or_dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + out_col_off + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = round_bf16 ? Dsv41RoundBf16(v_out[i]) : v_out[i];
    }
  } else {
    if (q == 0) {
      const int col = 16 * b + (lane >> 2);
      float* out_p = partial_or_dst + static_cast<size_t>(s) * static_cast<size_t>(n_valid) * static_cast<size_t>(out_dim);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if (r < n_valid) {
          out_p[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + col] = acc[r][0];
          out_p[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + col + 8] = acc[r][1];
        }
      }
    }
  }
#endif
}

template <int K, int R_MAX, bool FUSED_OUT, bool SharedX = false>
__global__ void __launch_bounds__(256)
Dsv41Exl3FastGemvKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ out_scale,
                        const __half* __restrict__ xh, int in_dim, int out_dim, int n_valid, int S, int stagger,
                        int round_bf16, float* __restrict__ out_or_part) {
  constexpr int kChunkDwords = 8 * crucible::TileDwords(K);
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];
  alignas(16) __shared__ uint32_t s_xs[(SharedX ? 2 : 8) * R_MAX * 64];
  const int g = static_cast<int>(blockIdx.x);
  const int s = FUSED_OUT ? 0 : static_cast<int>(blockIdx.y);
  Dsv41Exl3FastGemvBody<K, R_MAX, FUSED_OUT, SharedX>(tiles, out_scale, xh, in_dim, out_dim, n_valid, g, s, FUSED_OUT ? 1 : S,
                                             stagger, round_bf16, out_dim, 0, out_or_part, s_wt, s_xs);
}

// Keep the ascending dot products and fused output transform of verify. Each group owns
// contiguous input rows, but the output interleaves groups within each row.
template <int K>
__global__ void __launch_bounds__(256)
Dsv41ExactRowsKernel(Dsv41DeviceLinear linear, const Dsv41DeviceLinear* groups, const __half* xh,
                     int rows, int round_bf16, float* dst) {
  constexpr int R = kDsv41ExactRows;
  alignas(16) __shared__ uint32_t weights[8 * 8 * crucible::TileDwords(K)];
  alignas(16) __shared__ uint32_t inputs[2 * R * 64];
  const int group = static_cast<int>(blockIdx.z);
  const int first = static_cast<int>(blockIdx.y) * R;
  const auto lin = groups ? groups[group] : linear;
  const int stride = static_cast<int>(gridDim.z) * lin.out_dim;
  const auto* src = xh + (static_cast<size_t>(group) * rows + first) * lin.in_dim;
  Dsv41Exl3FastGemvBody<K, R, true, true, 0>(lin.tiles, lin.out_scale, src, lin.in_dim, lin.out_dim,
                                             min(rows - first, R), blockIdx.x, 0, 1, 0, round_bf16, stride,
                                             group * lin.out_dim, dst + static_cast<size_t>(first) * stride,
                                             weights, inputs);
}

// Batched 8-group wo_a EXL3 input transform: attn_o[row, grp * grp_in..] -> xh_a[(grp * rows + row) * grp_in].
__global__ void __launch_bounds__(256)
Dsv41WoABatchedInTransformKernel(const Dsv41DeviceLinear* __restrict__ wo_a, const float* __restrict__ attn_o,
                                 int rows, int o_groups, int grp_in, __half* __restrict__ xh_out) {
  const int blk_per_row = grp_in >> 7;
  const int total_blks = o_groups * rows * blk_per_row;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= total_blks) return;
  const int rows_blks = rows * blk_per_row;
  const int grp = w / rows_blks;
  const int rem = w - grp * rows_blks;
  const int r = rem / blk_per_row;
  const int blk = rem - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* sr = attn_o + (static_cast<size_t>(r) * static_cast<size_t>(o_groups) + static_cast<size_t>(grp)) *
                                 static_cast<size_t>(grp_in) +
                    c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};
  __half sc[4];
  crucible::LinScaleLane(Dsv41UniformPtr(wo_a[grp].in_scale), c0, sc);
  float v[4];
  crucible::LinInLane<false, true>(s, sc, v);
  __half* dst = xh_out + (static_cast<size_t>(grp) * static_cast<size_t>(rows) + static_cast<size_t>(r)) *
                             static_cast<size_t>(grp_in) +
                c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
}

// Batched 8-group wo_a EXL3 fast decode/verify GEMV (K=5 or 6, R_MAX=1 or 6, optional K-split S): 1 launch for all 8 groups!
// Grid: (o_lora_rank / 128, o_groups, FUSED_OUT ? 1 : S), Block: 256.
template <int K, int R_MAX, bool FUSED_OUT>
__global__ void __launch_bounds__(256)
Dsv41WoABatchedFastGemvKernel(const Dsv41DeviceLinear* __restrict__ wo_a, const __half* __restrict__ xh_packed,
                              int rows, int o_groups, int grp_in, int o_lora_rank, int S, int stagger, int round_bf16,
                              float* __restrict__ out_or_part) {
  constexpr int kChunkDwords = 8 * crucible::TileDwords(K);
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];
  alignas(16) __shared__ uint32_t s_xs[8 * R_MAX * 64];
  const int g = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int s = FUSED_OUT ? 0 : static_cast<int>(blockIdx.z);
  if (grp >= o_groups) return;
  const Dsv41DeviceLinear lin = wo_a[grp];
  const __half* xh_grp = xh_packed + static_cast<size_t>(grp) * static_cast<size_t>(rows) * static_cast<size_t>(grp_in);
  float* dst_ptr = FUSED_OUT
                       ? out_or_part
                       : (out_or_part + static_cast<size_t>(grp) * static_cast<size_t>(S) * static_cast<size_t>(rows) *
                                            static_cast<size_t>(o_lora_rank));
  Dsv41Exl3FastGemvBody<K, R_MAX, FUSED_OUT>(lin.tiles, lin.out_scale, xh_grp, grp_in, o_lora_rank, rows, g, s,
                                             FUSED_OUT ? 1 : S, stagger, round_bf16,
                                             FUSED_OUT ? (o_groups * o_lora_rank) : o_lora_rank,
                                             FUSED_OUT ? (grp * o_lora_rank) : 0, dst_ptr, s_wt, s_xs);
}

// Batched 8-group wo_a EXL3 prefill WMMA GEMM: 1 launch instead of 2,048 serial launches per layer!
// Grid: ((o_lora_rank + 63)/64, (rows + 31)/32, o_groups), Block: 128.
template <int K>
__global__ void __launch_bounds__(128)
Dsv41WoABatchedPrefillGemmKernel(const Dsv41DeviceLinear* __restrict__ wo_a, const __half* __restrict__ xh_packed,
                                 int rows, int o_groups, int grp_in, int o_lora_rank, float* __restrict__ part_packed) {
  const int grp = static_cast<int>(blockIdx.z);
  if (grp >= o_groups) return;
  const Dsv41DeviceLinear lin = wo_a[grp];
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  crucible::Exl3GemmJob j{};
  j.tiles = Dsv41UniformPtr(lin.tiles);
  j.x = xh_packed + static_cast<size_t>(grp) * static_cast<size_t>(rows) * static_cast<size_t>(grp_in);
  j.partial = part_packed + static_cast<size_t>(grp) * static_cast<size_t>(rows) * static_cast<size_t>(o_lora_rank);
  j.row_ids = nullptr;
  j.I = grp_in;
  j.O = o_lora_rank;
  j.M = rows;
  j.S = 1;
  j.K = K;
  j.Xrows = rows;
  j.front_s = 0;

  crucible::Exl3GemmItem it{};
  it.job = 0;
  it.s = 0;
  it.m0 = static_cast<int>(blockIdx.y) * 32;
  it.b0 = static_cast<int>(blockIdx.x) * 4;
  crucible::Exl3GemmBody<K, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

// Batched 8-group wo_a EXL3 output transform (optional K-split S): part_packed[grp, s, row, o_rank] -> o_mid[row, grp * o_rank].
__global__ void __launch_bounds__(256)
Dsv41WoABatchedOutTransformKernel(const Dsv41DeviceLinear* __restrict__ wo_a, const float* __restrict__ part_packed,
                                  int rows, int o_groups, int o_lora_rank, int S, int round_bf16,
                                  float* __restrict__ o_mid) {
  const int blk_per_row = o_lora_rank >> 7;
  const int total_blks = o_groups * rows * blk_per_row;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= total_blks) return;
  const int rows_blks = rows * blk_per_row;
  const int grp = w / rows_blks;
  const int rem = w - grp * rows_blks;
  const int r = rem / blk_per_row;
  const int blk = rem - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const size_t split_stride = static_cast<size_t>(rows) * static_cast<size_t>(o_lora_rank);
  const float* p_base =
      part_packed + (static_cast<size_t>(grp) * static_cast<size_t>(S) * static_cast<size_t>(rows) +
                     static_cast<size_t>(r)) *
                        static_cast<size_t>(o_lora_rank) +
      c0;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < S; ++s) {
    const float* p = p_base + static_cast<size_t>(s) * split_stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += p[i];
  }
  __half sc[4];
  crucible::LinScaleLane(Dsv41UniformPtr(wo_a[grp].out_scale), c0, sc);
  float v[4];
  crucible::LinOutLane<true>(acc, sc, v);
  float* out = o_mid + (static_cast<size_t>(r) * static_cast<size_t>(o_groups) + static_cast<size_t>(grp)) *
                           static_cast<size_t>(o_lora_rank) +
               c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
}

// Fused pair EXL3 input transform (e.g. shared_expert w1 + w3) sharing one read of src.
__global__ void __launch_bounds__(256)
Dsv41Exl3PairInTransformKernel(const float* __restrict__ src, const __half* __restrict__ in_scale_a,
                               const __half* __restrict__ in_scale_b, int rows, int in_dim, __half* __restrict__ xh_a,
                               __half* __restrict__ xh_b) {
  const int blk_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};
  __half sca[4], scb[4];
  crucible::LinScaleLane(in_scale_a, c0, sca);
  crucible::LinScaleLane(in_scale_b, c0, scb);
  float va[4], vb[4];
  crucible::LinInLane<false, true>(s, sca, va);
  crucible::LinInLane<false, true>(s, scb, vb);
  __half* da = xh_a + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  __half* db = xh_b + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    da[i] = __float2half(va[i] * crucible::kHadNorm);
    db[i] = __float2half(vb[i] * crucible::kHadNorm);
  }
}

// Fused pair EXL3 fast GEMV (e.g. shared_expert w1 + w3 with K-split S saturating all 40 CUs, K=5 or 6, R_MAX=1 or 6).
// Grid: (out_dim / 128, 2, FUSED_OUT ? 1 : S), Block: 256.
template <int K, int R_MAX, bool FUSED_OUT>
__global__ void __launch_bounds__(256)
Dsv41Exl3PairFastGemvKernel(const uint32_t* __restrict__ tiles_a, const __half* __restrict__ out_scale_a,
                            const __half* __restrict__ xh_a, const uint32_t* __restrict__ tiles_b,
                            const __half* __restrict__ out_scale_b, const __half* __restrict__ xh_b, int in_dim,
                            int out_dim, int n_valid, int S, int stagger, int round_bf16, float* __restrict__ dst_a,
                            float* __restrict__ dst_b) {
  constexpr int kChunkDwords = 8 * crucible::TileDwords(K);
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];
  alignas(16) __shared__ uint32_t s_xs[8 * R_MAX * 64];
  const int g = static_cast<int>(blockIdx.x);
  const bool is_b = (blockIdx.y != 0);
  const int s = FUSED_OUT ? 0 : static_cast<int>(blockIdx.z);
  Dsv41Exl3FastGemvBody<K, R_MAX, FUSED_OUT>(is_b ? tiles_b : tiles_a, is_b ? out_scale_b : out_scale_a,
                                             is_b ? xh_b : xh_a, in_dim, out_dim, n_valid, g, s, FUSED_OUT ? 1 : S,
                                             stagger, round_bf16, out_dim, 0, is_b ? dst_b : dst_a, s_wt, s_xs);
}

// Multi-row exact EXL3 mul1 GEMV supporting K=1, 15 (1.5 bpw), 2, 25, 3, 35, 4, 5, 6, 7, 8.
// Processes a = 0..A-1 in strict ascending order for 0-ULP parity across rows == 1 and verify batches (exact mode).
// Grid: (out_dim / 128, rows), Block: 256 (8 waves, 16 output cols per wave).
template <int K>
__global__ void __launch_bounds__(256)
Dsv41Exl3GemvKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                    float* __restrict__ partial) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x) * 8 + wave;
  if (b * 16 >= out_dim) return;
  const int A = in_dim >> 4;
  constexpr int T = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K >= 5 && K != 15 && K != 25);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(tiles + static_cast<size_t>(b) * static_cast<size_t>(A) * T,
                           static_cast<uint32_t>(static_cast<size_t>(A) * T * 4));
  const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row) * static_cast<size_t>(in_dim));

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int a = 0; a < A; ++a) {
    const int so = a * T * 4;
    const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
    const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
    __half2 P[4];
    crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
    const uint32_t xa = xg[a * 8 + q];
    const uint32_t xb = xg[a * 8 + 4 + q];
    const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
    const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
    crucible::DualDot2(P, ha, hb, acc0, acc1);
  }

  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);
  if (q == 0) {
    const int c0 = lane >> 2;
    float* dst = partial + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
    dst[b * 16 + c0] = acc0;
    dst[b * 16 + c0 + 8] = acc1;
  }
}

// Multi-row EXL3 mul1 WMMA prefill GEMM (RM=2, 32 rows x 64 cols per block, K=1, 15, 2, 25, 3, 35, 4..8).
template <int K>
__global__ void __launch_bounds__(128)
Dsv41Exl3PrefillGemmKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                           int rows, float* __restrict__ partial) {
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  crucible::Exl3GemmJob j{};
  j.tiles = tiles;
  j.x = xh;
  j.partial = partial;
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = rows;
  j.S = 1;
  j.K = K;
  j.Xrows = rows;
  j.front_s = 0;

  crucible::Exl3GemmItem it{};
  it.job = 0;
  it.s = 0;
  it.m0 = static_cast<int>(blockIdx.y) * 32;
  it.b0 = static_cast<int>(blockIdx.x) * 4;

  crucible::Exl3GemmBody<K, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

// Exact MoE EXL3 GEMV over device-resident experts[ids[slot]] for K in {1, 15, 2, 25, 3, 35, 4..8}.
// Strict ascending a = 0..A-1 accumulation order: 0-ULP contract under exact mode!
// Grid: (out_dim / 128, min(total_slots * (is_down ? 1 : 2), 65535)), Block: 256 (grid-strided over y).
template <int K>
__global__ void __launch_bounds__(256)
Dsv41MoeExactGemvKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids, int total_slots,
                        const __half* __restrict__ xh_a, const __half* __restrict__ xh_b, int in_dim, int out_dim,
                        int is_down, float* __restrict__ part_a, float* __restrict__ part_b) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = static_cast<int>(blockIdx.x) * 8 + wave;
  if (b * 16 >= out_dim) return;

  const int A = in_dim >> 4;
  constexpr int T = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K >= 5 && K != 15 && K != 25);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const size_t total_y = static_cast<size_t>(total_slots) * (is_down ? 1u : 2u);
  for (size_t y_idx = static_cast<size_t>(blockIdx.y); y_idx < total_y; y_idx += static_cast<size_t>(gridDim.y)) {
    const int slot = static_cast<int>(is_down ? y_idx : (y_idx >> 1));
    const int z = is_down ? 0 : static_cast<int>(y_idx & 1u);
    if (slot >= total_slots) continue;

    const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
    if (e < 0) continue;
    const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
    if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) continue;

    const auto column = Dsv41ExpertLayout<K>(lin, b, A, out_dim);
    const auto rs = crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + column.base * T,
                                         static_cast<uint32_t>(column.Extent(A) * T * 4u));
    const __half* xh_ptr = Dsv41UniformPtr((z == 0) ? xh_a : xh_b);
    const uint32_t* xg =
        reinterpret_cast<const uint32_t*>(xh_ptr + static_cast<size_t>(slot) * static_cast<size_t>(in_dim));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int a = 0; a < A; ++a) {
      const int so = column.Offset(a) * T * 4;
      const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
      const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
      const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
      const uint32_t xa = xg[a * 8 + q];
      const uint32_t xb = xg[a * 8 + 4 + q];
      const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
      const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
      crucible::DualDot2(P, ha, hb, acc0, acc1);
    }
    acc0 += __shfl_xor(acc0, 1);
    acc0 += __shfl_xor(acc0, 2);
    acc1 += __shfl_xor(acc1, 1);
    acc1 += __shfl_xor(acc1, 2);
    if (q == 0) {
      const int c0 = lane >> 2;
      float* dst = ((z == 0) ? part_a : part_b) + static_cast<size_t>(slot) * static_cast<size_t>(out_dim);
      dst[b * 16 + c0] = acc0;
      dst[b * 16 + c0 + 8] = acc1;
    }
  }
}

// Groups the route slots of one decode pass by expert, with no host sync. A bucket holds up to max_rows slots of
// one expert. The newest bucket of an expert is in `last`, so the work is linear in the slots: a pass of 48 rows
// has 288 slots and more than 100 experts. Grid: 1, Block: 32.
__global__ void __launch_bounds__(32)
Dsv41MoeGroupSmallRowsKernel(const int* __restrict__ ids, int total_slots, Dsv41MoeSmallBucket* __restrict__ buckets,
                             int* __restrict__ d_n_unique, int max_rows = 8) {
  __shared__ short route[kDsv41GroupSlots], last[kDsv41GroupExperts];
  __shared__ Dsv41MoeSmallBucket local[kDsv41GroupSlots];
  __shared__ int n_unique;
  const int lane = threadIdx.x, cap = min(max_rows, 8);
  if (total_slots > kDsv41GroupSlots) {  // The caller selects this kernel only up to this count.
    if (lane == 0) *d_n_unique = 0;
    return;
  }
  for (int s = lane; s < total_slots; s += 32) {
    const int e = ids[s];
    route[s] = static_cast<short>(e >= 0 && e < kDsv41GroupExperts ? e : -1);
  }
  for (int e = lane; e < kDsv41GroupExperts; e += 32) last[e] = -1;
  __syncthreads();
  if (lane == 0) {
    int n = 0;
    for (int s = 0; s < total_slots; ++s) {
      const int e = route[s];
      if (e < 0) continue;
      const int b = last[e];
      if (b >= 0 && local[b].count < cap) {
        local[b].slots[local[b].count++] = s;
        continue;
      }
      local[n].expert_id = e;
      local[n].count = 1;
      local[n].slots[0] = s;
      last[e] = static_cast<short>(n++);
    }
    n_unique = n;
    *d_n_unique = n;
  }
  __syncthreads();
  for (int b = lane; b < n_unique; b += 32) buckets[b] = local[b];
}

#if defined(__HIP_DEVICE_COMPILE__)
// Eight consecutive tiles span 2..8 cache lines. Load whole lines without
// crossing the end of a split, including the odd line of a half-bit width.
template <int K>
struct Dsv41MoeChunk {
  static_assert(Dsv41MoeWidths::FastWidth(K));
  static constexpr int lines = 8 * crucible::TileDwords(K) / 32;
  using Pair = uint32_t __attribute__((ext_vector_type(2)));
  using Quad = uint32_t __attribute__((ext_vector_type(4)));
  Quad first, second;
  Pair pair;
  uint32_t tail;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, int lane, int chunk) {
    const int offset = chunk * lines * 128;
    if constexpr (lines >= 4) first = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, offset, kDsv41StreamOnceAux);
    if constexpr (lines == 8)
      second = __builtin_amdgcn_raw_buffer_load_b128(rs, 512 + lane * 16, offset, kDsv41StreamOnceAux);
    if constexpr (lines < 4 || lines == 6 || lines == 7)
      pair = __builtin_amdgcn_raw_buffer_load_b64(rs, (lines >= 6 ? 512 : 0) + lane * 8, offset, kDsv41StreamOnceAux);
    if constexpr (lines % 2) tail = __builtin_amdgcn_raw_buffer_load_b32(rs, (lines - 1) * 128 + lane * 4, offset, kDsv41StreamOnceAux);
  }

  __device__ __forceinline__ void Store(uint32_t* dst, int lane) const {
    if constexpr (lines >= 4) reinterpret_cast<Quad*>(dst)[lane] = first;
    if constexpr (lines == 8) reinterpret_cast<Quad*>(dst)[32 + lane] = second;
    if constexpr (lines < 4 || lines == 6 || lines == 7)
      reinterpret_cast<Pair*>(dst)[(lines >= 6 ? 64 : 0) + lane] = pair;
    if constexpr (lines % 2) dst[(lines - 1) * 32 + lane] = tail;
  }
};
#endif

// Low-VGPR high-occupancy K-split coalesced MoE GEMV for decode (rows == 1, K=1..3).
// Direct 3D grid (out_dim/128, n_mat * S, total_slots), Block: 256, ~30 VGPRs -> 4 WGs/CU = 32 waves/CU, SCRATCH=0!
template <int K, bool Ascending = false>
__global__ void __launch_bounds__(256)
Dsv41MoeFastGemvR1Kernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids, int total_slots,
                         const __half* __restrict__ xh_a, const __half* __restrict__ xh_b, int in_dim, int out_dim,
                         int S, int is_down, float* __restrict__ part_a, float* __restrict__ part_b) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = crucible::TileDwords(K);  // 12 for K=1.5, 16 for K=2.0
  constexpr int kChunk = 8;
  constexpr int kChunkDwords = kChunk * kT;    // 96 (K=1.5) or 128 (K=2.0)
  constexpr int kXChunkDwords = kChunk * 8;    // 64 dwords = 32 * uint2
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];
  alignas(16) __shared__ uint32_t s_xs[8 * kXChunkDwords];

  const int grp = static_cast<int>(blockIdx.x);
  const int y = static_cast<int>(blockIdx.y);
  const int z = is_down ? 0 : (y / S);
  const int s = is_down ? y : (y - z * S);
  const int slot = static_cast<int>(blockIdx.z);
  if (slot >= total_slots) return;

  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) return;
  const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
  if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int b = grp * 8 + wave;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int n_chunks = span >> 3;
  if (b * 16 >= out_dim || n_chunks <= 0 || (span & 7) != 0) return;

  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;

  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  uint32_t* xs_wave = s_xs + wave * kXChunkDwords;
  const auto column = Dsv41ExpertLayout<K>(lin, b, A, out_dim);
  const auto rs = crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + (column.base + column.Offset(a0)) * kT,
                                       static_cast<uint32_t>(column.Extent(span) * kT * 4u));
  const uint32_t* xg = Dsv41UniformPtr(reinterpret_cast<const uint32_t*>((z == 0) ? xh_a : xh_b)) +
                       static_cast<size_t>(slot) * static_cast<size_t>(A) * 8u;

  // Exact projections use one unsplit dot product, starting at the first packet on every wave.
  const int off_c = Ascending ? 0 : __builtin_amdgcn_readfirstlane((wave * 3 + grp * 5 + z * 7 + e * 3 + s) % n_chunks);
  auto c_at = [&](int ci) -> int {
    int v = ci + off_c;
    if (v >= n_chunks) v -= n_chunks;
    return v;
  };

  Dsv41MoeChunk<K> chunk;
  auto load_chunk = [&](int cc) { chunk.Load(rs, lane, cc * column.stride); };
  auto store_chunk_and_xs = [&](int cc) {
    chunk.Store(wt_wave, lane);
    const size_t xbase = static_cast<size_t>(a0 + (cc << 3)) * 8u;
    reinterpret_cast<B64u2*>(xs_wave)[lane] = reinterpret_cast<const B64u2*>(xg + xbase)[lane];
    crucible::GemmWaveSync();
  };

  float a0_acc = 0.0f;
  float a1_acc = 0.0f;
  load_chunk(c_at(0));
  for (int c = 0; c < n_chunks; ++c) {
    const int cc = c_at(c);
    store_chunk_and_xs(cc);
    if (c + 1 < n_chunks) load_chunk(c_at(c + 1));
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* tp = wt_wave + f * kT;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tp[d0], tp[d1], K == 35 ? tp[(d0 + 2) % kT] : 0u, win.shift, P);
      const uint32_t* xr = xs_wave + f * 8;
      const uint32_t xa = xr[q];
      const uint32_t xb = xr[4 + q];
      a0_acc = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0_acc);
      a0_acc = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), a0_acc);
      a1_acc = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1_acc);
      a1_acc = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), a1_acc);
    }
    crucible::GemmWaveSync();
  }

  a0_acc += __shfl_xor(a0_acc, 1);
  a0_acc += __shfl_xor(a0_acc, 2);
  a1_acc += __shfl_xor(a1_acc, 1);
  a1_acc += __shfl_xor(a1_acc, 2);
  if (q == 0) {
    const int col = b * 16 + (lane >> 2);
    float* dst = ((z == 0) ? part_a : part_b) +
                 (static_cast<size_t>(s) * static_cast<size_t>(total_slots) + static_cast<size_t>(slot)) *
                     static_cast<size_t>(out_dim);
    dst[col] = a0_acc;
    dst[col + 8] = a1_acc;
  }
#endif
}

// On-GPU expert-deduplicated multi-row (rows = 2..63) K-split coalesced MoE GEMV (K=1..3, ZERO host sync!).
// Loads each unique active expert's weight tiles ONCE from DRAM and reuses decoded P[0..3] across all 1..8 slots in bucket.
// Grid: (out_dim/128, n_mat * S, max_buckets), Block: 256. SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(256)
Dsv41MoeFastGemvMultiKernel(const Dsv41DeviceExpert* __restrict__ experts,
                            const Dsv41MoeSmallBucket* __restrict__ buckets, const int* __restrict__ d_n_unique,
                            int total_slots, const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
                            int in_dim, int out_dim, int S, int is_down, float* __restrict__ part_a,
                            float* __restrict__ part_b) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int bi = static_cast<int>(blockIdx.z);
  const int n_unique = __builtin_amdgcn_readfirstlane(*d_n_unique);
  if (bi >= n_unique) return;

  const Dsv41MoeSmallBucket bk = buckets[bi];
  const int e = __builtin_amdgcn_readfirstlane(bk.expert_id);
  const int cnt = __builtin_amdgcn_readfirstlane(bk.count);
  if (e < 0 || cnt <= 0) return;

  const int grp = static_cast<int>(blockIdx.x);
  const int y = static_cast<int>(blockIdx.y);
  const int z = is_down ? 0 : (y / S);
  const int s = is_down ? y : (y - z * S);

  const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
  if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) return;

  constexpr int kT = crucible::TileDwords(K);
  constexpr int kChunk = 8;
  constexpr int kChunkDwords = kChunk * kT;
  constexpr int kXChunkDwords = kChunk * 8;
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];
  alignas(16) __shared__ uint32_t s_xs[8 * 8 * kXChunkDwords];  // 16 KiB (8 waves x up to 8 slots)

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int b = grp * 8 + wave;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int n_chunks = span >> 3;
  if (b * 16 >= out_dim || n_chunks <= 0 || (span & 7) != 0) return;

  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;

  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  uint32_t* xs_wave = s_xs + wave * (8 * kXChunkDwords);
  const auto column = Dsv41ExpertLayout<K>(lin, b, A, out_dim);
  const auto rs = crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + (column.base + column.Offset(a0)) * kT,
                                       static_cast<uint32_t>(column.Extent(span) * kT * 4u));
  const uint32_t* xh_base = Dsv41UniformPtr(reinterpret_cast<const uint32_t*>((z == 0) ? xh_a : xh_b));
  const size_t x_row_u32 = static_cast<size_t>(A) * 8u;

  const int off_c = __builtin_amdgcn_readfirstlane((wave * 3 + grp * 5 + z * 7 + e * 3 + s) % n_chunks);
  auto c_at = [&](int ci) -> int {
    int v = ci + off_c;
    if (v >= n_chunks) v -= n_chunks;
    return v;
  };

  Dsv41MoeChunk<K> chunk;
  auto load_chunk = [&](int cc) { chunk.Load(rs, lane, cc * column.stride); };
  auto store_wt = [&]() {
    chunk.Store(wt_wave, lane);
  };

  float* part_s = ((z == 0) ? part_a : part_b) +
                  static_cast<size_t>(s) * static_cast<size_t>(total_slots) * static_cast<size_t>(out_dim);
  const int col = b * 16 + (lane >> 2);

  if (cnt == 1) {
    const int sl0 = __builtin_amdgcn_readfirstlane(bk.slots[0]);
    const uint32_t* xg = xh_base + static_cast<size_t>(sl0) * x_row_u32;
    float a0_acc = 0.0f;
    float a1_acc = 0.0f;
    load_chunk(c_at(0));
    for (int c = 0; c < n_chunks; ++c) {
      const int cc = c_at(c);
      store_wt();
      const size_t xbase = static_cast<size_t>(a0 + (cc << 3)) * 8u;
      reinterpret_cast<B64u2*>(xs_wave)[lane] = reinterpret_cast<const B64u2*>(xg + xbase)[lane];
      crucible::GemmWaveSync();
      if (c + 1 < n_chunks) load_chunk(c_at(c + 1));
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tp[d0], tp[d1], K == 35 ? tp[(d0 + 2) % kT] : 0u, win.shift, P);
        const uint32_t* xr = xs_wave + f * 8;
        const uint32_t xa = xr[q];
        const uint32_t xb = xr[4 + q];
        a0_acc = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0_acc);
        a0_acc = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), a0_acc);
        a1_acc = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1_acc);
        a1_acc = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), a1_acc);
      }
      crucible::GemmWaveSync();
    }
    a0_acc += __shfl_xor(a0_acc, 1);
    a0_acc += __shfl_xor(a0_acc, 2);
    a1_acc += __shfl_xor(a1_acc, 1);
    a1_acc += __shfl_xor(a1_acc, 2);
    if (q == 0) {
      float* dst = part_s + static_cast<size_t>(sl0) * static_cast<size_t>(out_dim);
      dst[col] = a0_acc;
      dst[col + 8] = a1_acc;
    }
    return;
  }

  int sl[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) sl[k] = (k < cnt) ? __builtin_amdgcn_readfirstlane(bk.slots[k]) : 0;

  float acc[8][2];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k][0] = acc[k][1] = 0.0f;

  load_chunk(c_at(0));
  for (int c = 0; c < n_chunks; ++c) {
    const int cc = c_at(c);
    store_wt();
    const size_t xbase = static_cast<size_t>(a0 + (cc << 3)) * 8u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < cnt) {
        const uint32_t* xg = xh_base + static_cast<size_t>(sl[k]) * x_row_u32 + xbase;
        reinterpret_cast<B64u2*>(xs_wave + k * kXChunkDwords)[lane] = reinterpret_cast<const B64u2*>(xg)[lane];
      }
    }
    crucible::GemmWaveSync();
    if (c + 1 < n_chunks) load_chunk(c_at(c + 1));
    // Each tile expands to eight slot updates. Limit the code footprint of the striped specializations.
    constexpr int kTileUnroll = Dsv41ExpertColumn::Supports(K) ? 4 : kChunk;
#pragma unroll kTileUnroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* tp = wt_wave + f * kT;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tp[d0], tp[d1], K == 35 ? tp[(d0 + 2) % kT] : 0u, win.shift, P);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k < cnt) {
          const uint32_t* xr = xs_wave + k * kXChunkDwords + f * 8;
          const uint32_t xa = xr[q];
          const uint32_t xb = xr[4 + q];
          acc[k][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[k][0]);
          acc[k][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), acc[k][0]);
          acc[k][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[k][1]);
          acc[k][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), acc[k][1]);
        }
      }
    }
    crucible::GemmWaveSync();
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < cnt) {
      float v0 = acc[k][0];
      float v1 = acc[k][1];
      v0 += __shfl_xor(v0, 1);
      v0 += __shfl_xor(v0, 2);
      v1 += __shfl_xor(v1, 1);
      v1 += __shfl_xor(v1, 2);
      if (q == 0) {
        float* dst = part_s + static_cast<size_t>(sl[k]) * static_cast<size_t>(out_dim);
        dst[col] = v0;
        dst[col + 8] = v1;
      }
    }
  }
#endif
}

// Verify reads each expert once for up to six rows, then transforms the result
// before writing each slot. Decode uses distinct experts and the live split order.
template <int K, bool Split>
__global__ void __launch_bounds__(256) Dsv41VerifyExpertKernel(
    const Dsv41DeviceExpert* experts, const Dsv41MoeSmallBucket* buckets, const int* n_unique,
    const int* ids, int slots,
    const __half* xh_a, const __half* xh_b, int in_dim, int out_dim, int is_down, float* out_a, float* out_b) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int R_MAX = Split ? 1 : 6, kT = crucible::TileDwords(K), kChunk = 8;
  constexpr int kChunkDw = kChunk * kT;
  constexpr bool paired = Split && (K == 1 || K == 2);
  // Reuse the weight buffer for the output WHT. K=1 needs more space for six rows than for eight waves of weights.
  constexpr int lds_words = 8 * kChunkDw > R_MAX * 128 ? 8 * kChunkDw : R_MAX * 128;
  using Words2 = uint32_t __attribute__((ext_vector_type(2)));
  alignas(16) __shared__ uint32_t s_wt[lds_words];
  alignas(16) __shared__ uint32_t s_xs[8 * R_MAX * 64];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int splits = Split ? (is_down ? 2 : 4) : 1;
  const int span = A / splits;
  const int n_chunks = span >> 3;
  if (n_chunks <= 0 || (span & 7) != 0) return;
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int n_u = Split ? slots : __builtin_amdgcn_readfirstlane(*n_unique);
  const int total_tasks = n_u * n_mat * n_groups;
  if (total_tasks <= 0) return;

  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;
  uint32_t* wt_wave = s_wt + wave * kChunkDw;
  uint32_t* xs_wave = s_xs + wave * R_MAX * 64;
  const size_t xrow = static_cast<size_t>(A) * 8u;

  for (int unit = blockIdx.x; unit < total_tasks * splits; unit += gridDim.x) {
    const int task = unit / splits, split = unit % splits;
    const int mat_grp = n_mat * n_groups;
    const int u = task / mat_grp;
    const int rem_t = task - u * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;
    const int e = __builtin_amdgcn_readfirstlane(Split ? ids[u] : buckets[u].expert_id);
    const int cnt = Split ? 1 : __builtin_amdgcn_readfirstlane(buckets[u].count);
    if (e < 0 || cnt <= 0) continue;
    const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (z == 0 ? experts[e].w1 : experts[e].w3);
    if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) continue;

    int sl[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (Split) sl[r] = u;
      else sl[r] = (r < cnt) ? __builtin_amdgcn_readfirstlane(buckets[u].slots[r]) : 0;
    }
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Dsv41UniformPtr((z == 0) ? xh_a : xh_b));
    const int b = grp * 8 + wave;

    const int offset = split * span;
    const auto column = Dsv41ExpertLayout<K>(lin, b, A, out_dim);
    const auto rs = crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + (column.base + column.Offset(offset)) * kT,
                                         static_cast<uint32_t>(column.Extent(span) * kT * 4u));
    // Preserve the live 4/2 partition and channel phase, including the split index.
    const int phase = Split ? __builtin_amdgcn_readfirstlane(
                                  (wave * 3 + grp * 5 + z * 7 + e * 3 + split) % n_chunks) : 0;
    auto chunk_at = [&](int i) { return i + phase < n_chunks ? i + phase : i + phase - n_chunks; };

    Dsv41MoeChunk<K> weights;
    auto load_w = [&](int chunk) { weights.Load(rs, lane, chunk * column.stride); };
    auto store_chunk = [&](int cc) {
      weights.Store(wt_wave, lane);
      const size_t dbase = static_cast<size_t>(offset) * 8 + cc * 64 + lane * 2;
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if (r < cnt) {
          const auto x = *reinterpret_cast<const Words2*>(xh_u32 + static_cast<size_t>(sl[r]) * xrow + dbase);
          if constexpr (paired) {
            xs_wave[sub2::PairedWindow<K>::ActivationSlot(2 * lane)] = x[0];
            xs_wave[sub2::PairedWindow<K>::ActivationSlot(2 * lane + 1)] = x[1];
          } else {
            reinterpret_cast<Words2*>(xs_wave + r * 64)[lane] = x;
          }
        }
      }
      crucible::GemmWaveSync();
    };

    float acc[R_MAX][2];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      acc[r][0] = 0.0f;
      acc[r][1] = 0.0f;
    }
    load_w(chunk_at(0));
    for (int c = 0; c < n_chunks; ++c) {
      store_chunk(chunk_at(c));
      if (c + 1 < n_chunks) load_w(chunk_at(c + 1));
      if constexpr (Split && Dsv41ExpertColumn::Supports(K)) {
        // Full unrolling keeps the paired activation quartets at fixed VGPRs.
#pragma unroll
        for (int f = 0; f < kChunk; ++f) {
          const uint32_t* tp = wt_wave + f * kT;
          if constexpr (paired) {
            sub2::PairedStep<K>(tp, xs_wave, lane, f, acc[0][0], acc[0][1]);
          } else {
            __half2 p[4];
            sub2::ScheduledLane<K>(tp[d0], tp[d1], win.shift, p);
            const uint32_t* xr = xs_wave + f * 8 + q;
            crucible::DualDot2(p, __builtin_bit_cast(__half2, xr[0]), __builtin_bit_cast(__half2, xr[4]),
                                acc[0][0], acc[0][1]);
          }
        }
        crucible::GemmWaveSync();
        continue;
      }
#pragma unroll 4
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tp[d0], tp[d1], K == 35 ? tp[(d0 + 2) % kT] : 0u, win.shift, P);
        const int xoff = f * 8 + q;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          if (r < cnt) {
            const uint32_t* xr = xs_wave + r * 64 + xoff;
            const uint32_t xa = xr[0];
            const uint32_t xb = xr[4];
            acc[r][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[r][0]);
            acc[r][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), acc[r][0]);
            acc[r][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[r][1]);
            acc[r][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), acc[r][1]);
          }
        }
      }
      crucible::GemmWaveSync();
    }

    if constexpr (paired) {
      float* part = (z ? out_b : out_a) + (static_cast<size_t>(split) * slots + u) * out_dim;
      sub2::PairedFinish<K>(acc[0][0], acc[0][1], lane, part + b * 16);
      continue;
    }
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r < cnt) {
        acc[r][0] += __shfl_xor(acc[r][0], 1);
        acc[r][0] += __shfl_xor(acc[r][0], 2);
        acc[r][1] += __shfl_xor(acc[r][1], 1);
        acc[r][1] += __shfl_xor(acc[r][1], 2);
      }
    }

    if constexpr (Split) {
      if (!q) {
        const int col = b * 16 + (lane >> 2);
        float* part = (z ? out_b : out_a) + (static_cast<size_t>(split) * slots + u) * out_dim;
        part[col] = acc[0][0];
        part[col + 8] = acc[0][1];
      }
    } else {
      __syncthreads();
      float* s_out = reinterpret_cast<float*>(s_wt);
      if (q == 0) {
        const int c0 = lane >> 2;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          if (r < cnt) {
            s_out[r * 128 + wave * 16 + c0] = acc[r][0];
            s_out[r * 128 + wave * 16 + c0 + 8] = acc[r][1];
          }
        }
      }
      __syncthreads();
      const __half* svh = Dsv41UniformPtr(lin.out_scale);
      const int c0 = grp * 128 + lane * 4;
      __half sc[4];
      crucible::LinScaleLane(svh, c0, sc);
      float* out_base = (z == 0) ? out_a : out_b;
      for (int r = wave; r < cnt; r += 8) {
        const float* sr = s_out + r * 128 + lane * 4;
        float vin[4] = {sr[0], sr[1], sr[2], sr[3]};
        float vout[4];
        crucible::LinOutLane<true>(vin, sc, vout);
        const int slot = sl[r];
        float* d = out_base + static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = Dsv41RoundBf16(vout[i]);
      }
      __syncthreads();
    }
  }
#endif
}

// Fused clamped SwiGLU (with route weight + BF16 rounding) and down-projection input transform.
// Grid: ((total_slots * (inter_dim / 128) + 7) / 8), Block: 256. Exact parity with
// Dsv41SwigluClampedKernel(round_bf16=1) followed by Dsv41MoeExl3InTransformKernel(is_down=1).
__global__ void __launch_bounds__(256)
Dsv41VerifySwiGluKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                                const float* __restrict__ gate, const float* __restrict__ up,
                                const float* __restrict__ route_w, int total_slots, int inter_dim, float limit,
                                int round_bf16, __half* __restrict__ xh_down) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int blk_per_row = inter_dim >> 7;
  const size_t total_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(blk_per_row);
  const size_t w = static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(threadIdx.x >> 5);
  if (w >= total_blks) return;
  const int slot = static_cast<int>(w / static_cast<size_t>(blk_per_row));
  const int blk = static_cast<int>(w - static_cast<size_t>(slot) * static_cast<size_t>(blk_per_row));
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int c0 = blk * 128 + lane * 4;
  const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
  if (e < 0) return;
  const Dsv41DeviceLinear lin = experts[e].w2;
  if (!lin.IsExl3()) return;
  const size_t idx = static_cast<size_t>(slot) * static_cast<size_t>(inter_dim) + static_cast<size_t>(c0);
  const float rw = (route_w != nullptr) ? route_w[slot] : 1.0f;
  float s[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gv = gate[idx + i];
    float uv = up[idx + i];
    if (limit > 0.0f) {
      uv = fminf(fmaxf(uv, -limit), limit);
      gv = fminf(gv, limit);
    }
    const float silu = gv / (1.0f + __expf(-gv));
    const float v = rw * silu * uv;
    s[i] = round_bf16 ? Dsv41RoundBf16(v) : v;
  }
  __half sc[4];
  crucible::LinScaleLane(Dsv41UniformPtr(lin.in_scale), c0, sc);
  float vout[4];
  crucible::LinInLane<false, true>(s, sc, vout);
  __half* dst = xh_down + static_cast<size_t>(slot) * static_cast<size_t>(inter_dim) + static_cast<size_t>(c0);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(vout[i] * crucible::kHadNorm);
#endif
}

// Dense MoE expert fallback kernel (for synthetic dense checkpoints): processes all slots in 1 grid-strided launch.
__global__ void __launch_bounds__(256)
Dsv41MoeDenseLinearKernel(const Dsv41DeviceExpert* __restrict__ experts, const int* __restrict__ ids,
                          const float* __restrict__ src, int total_slots, int topk, int in_dim, int out_dim,
                          int mat_kind, int round_bf16, float* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int o = static_cast<int>(blockIdx.x) * 8 + wave;
  if (o >= out_dim) return;
  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots; slot += static_cast<int>(gridDim.y)) {
    const int e = __builtin_amdgcn_readfirstlane(ids[slot]);
    if (e < 0) {
      if (lane == 0) out[static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + o] = 0.0f;
      continue;
    }
    const Dsv41DeviceLinear lin =
        (mat_kind == 0) ? experts[e].w1 : ((mat_kind == 1) ? experts[e].w3 : experts[e].w2);
    if (lin.IsExl3()) continue;
    const int src_row = (mat_kind == 2) ? slot : (slot / topk);
    const float* xr = src + static_cast<size_t>(src_row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    if (lin.IsBlockFp8()) {
      const auto* wr = Dsv41UniformPtr(lin.weight_fp8) + size_t(o) * in_dim;
      const auto* sc = Dsv41UniformPtr(lin.block_scale) + size_t(o / 32) * (in_dim / 32);
      for (int i = lane; i < in_dim; i += 32) {
        const float w = Dsv41F8E4M3FnToF32(wr[i]) * Dsv41BlockScale(sc[i / 32]);
        acc = fmaf(xr[i], w, acc);
      }
    } else if (lin.IsDenseF16()) {
      const __half* wr = Dsv41UniformPtr(lin.weight_f16) + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
      for (int i = lane; i < in_dim; i += 32) acc = fmaf(xr[i], __half2float(wr[i]), acc);
    } else if (lin.weight_f32 != nullptr) {
      const float* wr = Dsv41UniformPtr(lin.weight_f32) + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
      for (int i = lane; i < in_dim; i += 32) acc = fmaf(xr[i], wr[i], acc);
    } else {
      continue;
    }
    acc = Dsv41WaveSum(acc);
    if (lane == 0) {
      out[static_cast<size_t>(slot) * static_cast<size_t>(out_dim) + o] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
    }
  }
}

// ---------------------------------------------------------------------------
// 10. DSpark 3-Layer Speculative Drafter Kernels
// ---------------------------------------------------------------------------

// Captures h.mean(dim=2) before target layer `tap_idx` into taps[row, tap_idx, dim].
__global__ void __launch_bounds__(256)
Dsv41CaptureStreamMeanKernel(const float* __restrict__ streams, int rows, int hc, int dim, int n_taps, int tap_idx,
                             float* __restrict__ out_taps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  float* dst = out_taps + (static_cast<size_t>(row) * static_cast<size_t>(n_taps) + tap_idx) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc += sr[c * dim + d];
    dst[d] = Dsv41RoundBf16(acc * inv_hc);
  }
}

// Adds markov bias to logits[vocab_size] and finds deterministic argmax (lowest index on exact tie).
__global__ void __launch_bounds__(256)
Dsv41AddBiasArgmaxKernel(float* __restrict__ logits, const float* __restrict__ bias, int vocab_size,
                         int* __restrict__ out_tok, const int* __restrict__ blocks = nullptr, int n_blocks = 0) {
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  float best_v = -INFINITY;
  int best_i = vocab_size;
  const int count = blocks ? n_blocks * 128 : vocab_size;
  for (int j = static_cast<int>(threadIdx.x); j < count; j += 256) {
    const int v = blocks ? blocks[j / 128] * 128 + j % 128 : j;
    const float val = (bias != nullptr) ? (logits[v] + bias[v]) : logits[v];
    logits[v] = val;
    if (val > best_v || (val == best_v && v < best_i)) {
      best_v = val;
      best_i = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[wave] = best_v;
    s_idx[wave] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = -INFINITY;
    int gi = vocab_size;
    for (int w = 0; w < 8; ++w) {
      if (s_idx[w] < vocab_size && (gi >= vocab_size || s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi))) {
        gv = s_val[w];
        gi = s_idx[w];
      }
    }
    *out_tok = (gi < vocab_size) ? gi : 0;
  }
}

__global__ void __launch_bounds__(256)
Dsv41GatherRowF32Kernel(const float* __restrict__ table_f32, const uint16_t* __restrict__ table_bf16,
                        const int* __restrict__ tok_ptr, int dim, float* __restrict__ out) {
  const int tok = *tok_ptr;
  if (table_bf16 != nullptr) {
    const uint16_t* row = table_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) out[i] = Dsv41Bf16BitsToF32(row[i]);
  } else if (table_f32 != nullptr) {
    const float* row = table_f32 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) out[i] = row[i];
  }
}

// Concatenates pre_norm[dim] + markov_w1[*tok_ptr, rank] into conf_in[dim + rank].
__global__ void __launch_bounds__(256)
Dsv41ConcatMarkovConfKernel(const float* __restrict__ pre_norm, const float* __restrict__ markov_w1_f32,
                            const uint16_t* __restrict__ markov_w1_bf16, const int* __restrict__ tok_ptr, int dim,
                            int rank, float* __restrict__ out_conf_in) {
  const int total = dim + rank;
  const int tok = (tok_ptr != nullptr) ? *tok_ptr : 0;
  const float* mrow_f32 =
      (markov_w1_f32 != nullptr && rank > 0) ? (markov_w1_f32 + static_cast<size_t>(tok) * static_cast<size_t>(rank)) : nullptr;
  const uint16_t* mrow_bf16 =
      (markov_w1_bf16 != nullptr && rank > 0) ? (markov_w1_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(rank)) : nullptr;
  for (int i = static_cast<int>(threadIdx.x); i < total; i += 256) {
    if (i < dim) out_conf_in[i] = pre_norm[i];
    else if (mrow_bf16 != nullptr) out_conf_in[i] = Dsv41Bf16BitsToF32(mrow_bf16[i - dim]);
    else out_conf_in[i] = (mrow_f32 != nullptr) ? mrow_f32[i - dim] : 0.0f;
  }
}

__global__ void __launch_bounds__(64)
Dsv41SigmoidInplaceKernel(float* __restrict__ x, int n) {
  const int i = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (i < n) x[i] = 1.0f / (1.0f + __expf(-x[i]));
}

// ---------------------------------------------------------------------------
// 11. Cross-Slot Batched Decode & Batched DSpark Kernels (C = 1..8, 0 Extra GPU Bytes)
// ---------------------------------------------------------------------------

inline constexpr int kDsv41MaxBatchSlots = 8;
inline constexpr int kDsv41MaxBatchRows = 64;

// The kernels take these structs by value and index their arrays with a slot or row number that the kernel
// computes. Keep every array element 4 or 8 bytes wide. With a byte array, the gfx1151 compiler (ROCm 10.2) can
// form a scalar load whose base is the kernel argument address plus a byte index, and the hardware clears the
// two low bits of that base. Slot b then reads the fields of slot b - 1 (win_bank_len, win_k, comp_k, ring).
struct Dsv41RowMoeRouteArgs {
  int32_t topk[kDsv41MaxBatchRows];
  int32_t denom_k[kDsv41MaxBatchRows];
  int32_t do_norm[kDsv41MaxBatchRows];
};

struct Dsv41BatchedWindowArgs {
  uint8_t* ring[kDsv41MaxBatchSlots];
  uint8_t* steps[kDsv41MaxBatchSlots];
  int start_pos[kDsv41MaxBatchSlots];
  int row_off[kDsv41MaxBatchSlots];
  int row_cnt[kDsv41MaxBatchSlots];
  int prev_len[kDsv41MaxBatchSlots];
  int win_bank_off[kDsv41MaxBatchSlots];
  int32_t win_mode[kDsv41MaxBatchSlots];
  int32_t row_slot[kDsv41MaxBatchRows];
};

struct Dsv41BatchedCompStepArgs {
  float* kv_st[kDsv41MaxBatchSlots];
  float* sc_st[kDsv41MaxBatchSlots];
  float* step_kv[kDsv41MaxBatchSlots];
  float* step_sc[kDsv41MaxBatchSlots];
  int start_pos[kDsv41MaxBatchSlots];
  int row_off[kDsv41MaxBatchSlots];
  int row_cnt[kDsv41MaxBatchSlots];
  int grp_off[kDsv41MaxBatchSlots];
};

struct Dsv41BatchedStoreKeyArgs {
  uint8_t* dst_base[kDsv41MaxBatchSlots];
  Dsv41KvPaging dst_pg[kDsv41MaxBatchSlots];
  int grp_idx[kDsv41MaxBatchRows];
  int32_t grp_slot[kDsv41MaxBatchRows];
};

struct Dsv41BatchedAttnArgs {
  const uint8_t* comp_data[kDsv41MaxBatchSlots];
  Dsv41KvPaging comp_pg[kDsv41MaxBatchSlots];
  int win_bank_off[kDsv41MaxBatchSlots];
  int win_bank_len[kDsv41MaxBatchSlots];
  int win_k[kDsv41MaxBatchSlots];
  int comp_k[kDsv41MaxBatchSlots];
  int start_pos[kDsv41MaxBatchSlots];
  int row_off[kDsv41MaxBatchSlots];
  int32_t win_mode[kDsv41MaxBatchSlots];
  int32_t row_slot[kDsv41MaxBatchRows];
};

struct Dsv41GatherRowsArgs {
  int32_t src_row[kDsv41MaxBatchRows];
};

// Per-row heterogeneous MoE gate supporting mixed (think_moe_top_k, alpha_norm) across slots in one batch.
// Writes -1 / 0.0f into unused trailing ranks [row_topk .. batch_topk-1] so downstream MoE kernels skip them.
__global__ void __launch_bounds__(256)
Dsv41MoeGateMixedKernel(const float* __restrict__ logits, const float* __restrict__ bias,
                        const float* __restrict__ bias_vl, const uint8_t* __restrict__ image_mask, int rows,
                        int n_experts, int batch_topk, Dsv41RowMoeRouteArgs routes, int row_offset, float gate_temp,
                        float route_scale, int scoring_mode, int* __restrict__ out_indices,
                        float* __restrict__ out_weights) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || row_offset + row >= kDsv41MaxBatchRows || n_experts <= 0 || n_experts > 512 || batch_topk <= 0 ||
      batch_topk > n_experts || !(gate_temp > 0.0f)) {
    return;
  }
  const int row_topk = static_cast<int>(routes.topk[row_offset + row]);
  const int eff_denom = static_cast<int>(routes.denom_k[row_offset + row]);
  const int norm_topk_prob = static_cast<int>(routes.do_norm[row_offset + row]);
  if (row_topk <= 0 || row_topk > batch_topk || eff_denom <= 0 || eff_denom > n_experts) return;

  __shared__ float s_scores[512];
  __shared__ float s_sel[512];
  __shared__ uint8_t s_used[512];
  __shared__ int s_best_idx[8];
  __shared__ float s_best_val[8];

  const float* lr = logits + static_cast<size_t>(row) * static_cast<size_t>(n_experts);
  const bool use_vl = (image_mask != nullptr && image_mask[row] != 0u && bias_vl != nullptr);
  const float* br = use_vl ? bias_vl : bias;
  const float inv_temp = 1.0f / gate_temp;

  if (scoring_mode == 2) {
    float lmax = -INFINITY;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      if (!isnan(z)) lmax = fmaxf(lmax, z);
    }
    const int lane0 = threadIdx.x & 31;
    const int wave0 = threadIdx.x >> 5;
    lmax = Dsv41WaveMax(lmax);
    if (lane0 == 0) s_best_val[wave0] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
      float gm = -INFINITY;
      for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_best_val[w]);
      s_best_val[0] = gm;
    }
    __syncthreads();
    const float gmax = s_best_val[0];
    float lsum = 0.0f;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      const float ex = isnan(z) ? 0.0f : __expf(z - gmax);
      s_scores[e] = ex;
      lsum += ex;
    }
    const float inv_s = 1.0f / (Dsv41BlockSum256(lsum, s_best_val) + 1e-20f);
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float sc = s_scores[e] * inv_s;
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  } else {
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float z = lr[e] * inv_temp;
      float sc = 0.0f;
      if (scoring_mode == 1) {
        sc = 1.0f / (1.0f + __expf(-z));
      } else {
        const float sp = (z > 20.0f) ? z : log1pf(__expf(z));
        sc = sqrtf(fmaxf(sp, 0.0f));
      }
      s_scores[e] = sc;
      s_sel[e] = sc + br[e];
      s_used[e] = 0u;
    }
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  int* dst_idx = out_indices + static_cast<size_t>(row) * static_cast<size_t>(batch_topk);
  float* dst_w = out_weights + static_cast<size_t>(row) * static_cast<size_t>(batch_topk);

  const int select_k = (row_topk > eff_denom) ? row_topk : eff_denom;
  float wsum = 0.0f;
  for (int k = 0; k < select_k; ++k) {
    float best_v = -INFINITY;
    int best_e = n_experts;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      if (s_used[e] != 0u) continue;
      const float v = s_sel[e];
      if (isnan(v)) continue;
      if (best_e >= n_experts || v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int oe = __shfl_xor(best_e, off);
      if (oe < n_experts && (best_e >= n_experts || ov > best_v || (ov == best_v && oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_best_val[wave] = best_v;
      s_best_idx[wave] = best_e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = -INFINITY;
      int ge = n_experts;
      for (int w = 0; w < 8; ++w) {
        if (s_best_idx[w] < n_experts &&
            (ge >= n_experts || s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < ge))) {
          gv = s_best_val[w];
          ge = s_best_idx[w];
        }
      }
      if (ge < n_experts) {
        const float raw_w = s_scores[ge];
        if (k < row_topk) {
          dst_idx[k] = ge;
          dst_w[k] = raw_w;
        }
        if (k < eff_denom) wsum += raw_w;
        s_used[ge] = 1u;
      } else if (k < row_topk) {
        dst_idx[k] = -1;
        dst_w[k] = 0.0f;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float inv = norm_topk_prob ? (route_scale / (wsum + 1e-20f)) : route_scale;
    for (int k = 0; k < row_topk; ++k) dst_w[k] *= inv;
    for (int k = row_topk; k < batch_topk; ++k) {
      dst_idx[k] = -1;
      dst_w[k] = 0.0f;
    }
  }
}

__global__ void __launch_bounds__(256)
Dsv41MoeReduceAddMixedKernel(const float* __restrict__ exp_out, const float* __restrict__ shared_out, int rows,
                             int batch_topk, Dsv41RowMoeRouteArgs routes, int row_offset, int dim, int round_bf16,
                             float* __restrict__ out) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= dim) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    if (row_offset + row >= kDsv41MaxBatchRows) continue;
    const int rk = static_cast<int>(routes.topk[row_offset + row]);
    float acc = 0.0f;
    for (int k = 0; k < rk; ++k) {
      acc += exp_out[(static_cast<size_t>(row) * static_cast<size_t>(batch_topk) + k) * static_cast<size_t>(dim) + d];
    }
    if (shared_out != nullptr) acc += shared_out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d];
    out[static_cast<size_t>(row) * static_cast<size_t>(dim) + d] = round_bf16 ? Dsv41RoundBf16(acc) : acc;
  }
}

// Coalesced multi-slot sliding-window ring unpack (phase 0: win_mode 2/3 before write; phase 1: win_mode 1 after write).
__global__ void __launch_bounds__(256)
Dsv41BatchedWindowRingCopyKernel(Dsv41BatchedWindowArgs args, int n_slots, int window_size, int width,
                                 float* __restrict__ bank, bool native, int phase) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= n_slots) return;
  const uint8_t wm = args.win_mode[b];
  int copy_len = 0;
  int sp = 0;
  if (phase == 0) {
    if (wm != 2u && wm != 3u) return;
    copy_len = args.prev_len[b];
    sp = args.start_pos[b];
  } else {
    if (wm != 1u) return;
    copy_len = window_size;
    sp = window_size;
  }
  const int i = static_cast<int>(blockIdx.x);
  if (i >= copy_len) return;
  const int pos = sp - copy_len + i;
  if (pos < 0) return;
  const int stride = native ? width + width / 32 : 2 * width;
  const uint8_t* p = args.ring[b] + static_cast<size_t>(pos % window_size) * static_cast<size_t>(stride);
  float* dst = bank + static_cast<size_t>(args.win_bank_off[b] + i) * static_cast<size_t>(width);
  for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) {
    dst[d] = native ? Dsv41F8E4M3FnToF32(p[d]) * __uint_as_float(unsigned(p[width + d / 32]) << 23)
                    : Dsv41Bf16BitsToF32(reinterpret_cast<const uint16_t*>(p)[d]);
  }
}

// Coalesced multi-slot sliding-window ring write + optional in-place bank copy for win_mode 0 and 2.
__global__ void __launch_bounds__(256)
Dsv41BatchedWindowRingWriteKernel(float* __restrict__ cur, Dsv41BatchedWindowArgs args, int total_rows,
                                  int window_size, int width, bool native, float* __restrict__ bank) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int b = static_cast<int>(args.row_slot[r]);
  const int t = r - args.row_off[b];
  const int sp = args.start_pos[b];
  const int rows = args.row_cnt[b];
  const int stride = native ? width + width / 32 : 2 * width;
  uint8_t* out = args.ring[b] + static_cast<size_t>((sp + t) % window_size) * static_cast<size_t>(stride);
  uint8_t* steps = args.steps[b] ? (args.steps[b] + static_cast<size_t>(t) * static_cast<size_t>(stride)) : nullptr;
  float* x = cur + static_cast<size_t>(r) * static_cast<size_t>(width);
  const bool keep = t >= rows - window_size;
  float* bank_dst = nullptr;
  if (bank != nullptr) {
    if (args.win_mode[b] == 0u) {
      bank_dst = bank + static_cast<size_t>(args.win_bank_off[b] + t) * static_cast<size_t>(width);
    } else if (args.win_mode[b] == 2u) {
      bank_dst = bank + static_cast<size_t>(args.win_bank_off[b] + args.prev_len[b] + t) * static_cast<size_t>(width);
    }
  }
  for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) {
    if (!native) {
      const float xv = x[d];
      const uint16_t bits = Dsv41F32ToBf16Bits(xv);
      if (keep) reinterpret_cast<uint16_t*>(out)[d] = bits;
      if (steps) reinterpret_cast<uint16_t*>(steps)[d] = bits;
      if (bank_dst) bank_dst[d] = xv;
      continue;
    }
    const float amax = fmaxf(1e-4f, Dsv41WaveMax(fabsf(x[d])));
    const float scale = Dsv41FastRoundPow2Scale(amax * (1.0f / 448.0f));
    const uint8_t v = Dsv41F32ToF8E4M3Fn(fminf(fmaxf(x[d] / scale, -448.f), 448.f));
    const float qv = Dsv41F8E4M3FnToF32(v) * scale;
    x[d] = qv;
    if (bank_dst) bank_dst[d] = qv;
    if (keep) out[d] = v;
    if (steps) steps[d] = v;
    if (!(d & 31)) {
      const uint8_t e = static_cast<uint8_t>(__float_as_uint(scale) >> 23);
      if (keep) out[width + d / 32] = e;
      if (steps) steps[width + d / 32] = e;
    }
  }
}

// Copies packed MTP draft KV rows into each slot's window bank suffix [win_bank_off[b] + prev_len[b] + t].
__global__ void __launch_bounds__(256)
Dsv41BatchedCopyRowsToBankKernel(const float* __restrict__ src, Dsv41BatchedWindowArgs args, int total_rows, int width,
                                 float* __restrict__ bank) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int b = static_cast<int>(args.row_slot[r]);
  const int t = r - args.row_off[b];
  const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(width);
  float* dst = bank + static_cast<size_t>(args.win_bank_off[b] + args.prev_len[b] + t) * static_cast<size_t>(width);
  for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) dst[d] = sr[d];
}

// Coalesced ratio > 1 compressor state update + rollback trace recording + softmax pooling + RMSNorm across C slots.
__global__ void __launch_bounds__(256)
Dsv41BatchedCompressorStepKernel(const float* __restrict__ comp_kv_tmp, const float* __restrict__ comp_sc_tmp,
                                 const float* __restrict__ norm_w, Dsv41BatchedCompStepArgs args, int n_slots,
                                 int ratio, int head_dim, float eps, int round_bf16, float* __restrict__ out_latents) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_slots || ratio <= 1 || head_dim <= 0) return;
  __shared__ float s_red[8];
  float* kv_st = args.kv_st[b];
  float* sc_st = args.sc_st[b];
  float* step_kv = args.step_kv[b];
  float* step_sc = args.step_sc[b];
  const int sp = args.start_pos[b];
  const int r0 = args.row_off[b];
  const int cnt = args.row_cnt[b];
  int out_g = args.grp_off[b];
  const int st_elems = ratio * head_dim;

  for (int t = 0; t < cnt; ++t) {
    const int pos = sp + t;
    const int slot = pos % ratio;
    const float* kv_in = comp_kv_tmp + static_cast<size_t>(r0 + t) * static_cast<size_t>(head_dim);
    const float* sc_in = comp_sc_tmp + static_cast<size_t>(r0 + t) * static_cast<size_t>(head_dim);
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      kv_st[static_cast<size_t>(slot) * static_cast<size_t>(head_dim) + d] = kv_in[d];
      sc_st[static_cast<size_t>(slot) * static_cast<size_t>(head_dim) + d] = sc_in[d];
    }
    __syncthreads();
    if (step_kv != nullptr && step_sc != nullptr) {
      float* sk = step_kv + static_cast<size_t>(t) * static_cast<size_t>(st_elems);
      float* ss = step_sc + static_cast<size_t>(t) * static_cast<size_t>(st_elems);
      for (int i = static_cast<int>(threadIdx.x); i < st_elems; i += 256) {
        sk[i] = kv_st[i];
        ss[i] = sc_st[i];
      }
      __syncthreads();
    }
    if (((pos + 1) % ratio) == 0) {
      float* dst = out_latents + static_cast<size_t>(out_g) * static_cast<size_t>(head_dim);
      float sq = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
        float smax = sc_st[d];
        for (int r = 1; r < ratio; ++r) smax = fmaxf(smax, sc_st[r * head_dim + d]);
        float ssum = 0.0f;
        float pooled = 0.0f;
        for (int r = 0; r < ratio; ++r) {
          const float ew = __expf(sc_st[r * head_dim + d] - smax);
          ssum += ew;
          pooled = fmaf(ew, kv_st[r * head_dim + d], pooled);
        }
        const float v = round_bf16 ? Dsv41RoundBf16(pooled / ssum) : (pooled / ssum);
        dst[d] = v;
        sq = fmaf(v, v, sq);
      }
      const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(head_dim) + eps);
      for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
        const float v = dst[d] * rstd * norm_w[d];
        dst[d] = round_bf16 ? Dsv41RoundBf16(v) : v;
      }
      ++out_g;
      __syncthreads();
    }
  }
}

// Coalesced per-slot key store (native FP4 or BF16) across all newly completed groups in a cross-slot batch.
__global__ void __launch_bounds__(256)
Dsv41BatchedStoreKeysKernel(const float* __restrict__ src, Dsv41BatchedStoreKeyArgs args, int n_groups, int width,
                            bool index, bool native) {
  const int g = static_cast<int>(blockIdx.x);
  if (g >= n_groups) return;
  const int b = static_cast<int>(args.grp_slot[g]);
  const int dst_row = args.grp_idx[g];
  if (!native) {
    auto* out = reinterpret_cast<uint16_t*>(
        Dsv41RowPtr(args.dst_base[b], args.dst_pg[b], dst_row, static_cast<size_t>(width) * 2u));
    const float* sr = src + static_cast<size_t>(g) * static_cast<size_t>(width);
    for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) out[d] = Dsv41F32ToBf16Bits(sr[d]);
    return;
  }
  const int group = index ? 32 : 16;
  auto* out = Dsv41RowPtr(args.dst_base[b], args.dst_pg[b], dst_row, static_cast<size_t>(width / 2 + width / group));
  const float* sr = src + static_cast<size_t>(g) * static_cast<size_t>(width);
  for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) {
    const float v = sr[d];
    float peak = fabsf(v);
#pragma unroll
    for (int step = 8; step; step >>= 1) peak = fmaxf(peak, __shfl_xor(peak, step));
    if (index) peak = fmaxf(peak, __shfl_xor(peak, 16));
    const uint8_t code = index ? static_cast<uint8_t>(__float_as_uint(Dsv41FastRoundPow2Scale(
        fmaxf(peak, 6.0f * 0x1p-126f) * (1.0f / 6.0f))) >> 23) : Dsv41KvScaleCode(peak);
    const float scale = index ? __uint_as_float(unsigned(code) << 23) : Dsv41F8E4M3FnToF32(code);
    const unsigned x = Dsv41Fp4Code(v / scale);
    const unsigned other = __shfl_xor(x, 1);
    if (!(d & 1)) out[d / 2] = static_cast<uint8_t>(x | (other << 4));
    if (!(d % group)) out[width / 2 + d / group] = code;
  }
}

// Coalesced per-row attention index builder across C slots (handles win_mode 0, 1, 2, 3 in one launch).
__global__ void __launch_bounds__(256)
Dsv41BatchedBuildAttnIdxsKernel(const int* __restrict__ shared_topk_raw, int index_topk_stride,
                                Dsv41BatchedAttnArgs args, int total_rows, int W, int idx_stride,
                                int* __restrict__ attn_idxs) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int b = static_cast<int>(args.row_slot[r]);
  const int t = r - args.row_off[b];
  const int start_pos = args.start_pos[b];
  const uint8_t win_mode = args.win_mode[b];
  const int win_k = args.win_k[b];
  const int comp_k = args.comp_k[b];
  const int win_bank_len = args.win_bank_len[b];
  int* dst = attn_idxs + static_cast<size_t>(r) * static_cast<size_t>(idx_stride);

  for (int j = static_cast<int>(threadIdx.x); j < win_k; j += 256) {
    int idx = -1;
    if (win_mode == 3u) {
      idx = j;
    } else if (win_mode == 0u) {
      const int base = (t - W + 1 > 0) ? (t - W + 1) : 0;
      const int p = base + j;
      idx = (p <= t) ? p : -1;
    } else if (win_mode == 1u) {
      const int oldest = (start_pos % W) + 1;
      const int tail_len = W - oldest;
      const int p = (j < tail_len) ? (oldest + j) : (j - tail_len);
      idx = (p <= start_pos) ? p : -1;
    } else {
      const int prev_len = (start_pos < W) ? start_pos : W;
      const int cur_bank_pos = prev_len + t;
      const int base = (cur_bank_pos - W + 1 > 0) ? (cur_bank_pos - W + 1) : 0;
      const int bp = base + j;
      idx = (bp <= cur_bank_pos) ? bp : -1;
    }
    dst[j] = idx;
  }

  if (comp_k > 0 && shared_topk_raw != nullptr) {
    const int* src = shared_topk_raw + static_cast<size_t>(r) * static_cast<size_t>(index_topk_stride);
    for (int j = static_cast<int>(threadIdx.x); j < comp_k; j += 256) {
      const int raw = src[j];
      dst[win_k + j] = (raw >= 0) ? (raw + win_bank_len) : -1;
    }
  }
  const int total_b = win_k + comp_k;
  for (int j = total_b + static_cast<int>(threadIdx.x); j < idx_stride; j += 256) {
    dst[j] = -1;
  }
}

// Coalesced multi-slot exact split-bank sparse attention (0-ULP bit-exact to Dsv41SparseAttnSplitKernel).
__global__ void __launch_bounds__(256)
Dsv41BatchedSparseAttnSplitKernel(const float* __restrict__ q, const float* __restrict__ win_bank_base,
                                  Dsv41BatchedAttnArgs args, bool native, const float* __restrict__ attn_sink,
                                  const int* __restrict__ topk_idxs, int idx_stride, int rows, int n_heads,
                                  int head_dim, float scale, int round_bf16, float* __restrict__ out) {
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  const int b = static_cast<int>(args.row_slot[row]);
  const float* win_bank = win_bank_base + static_cast<size_t>(args.win_bank_off[b]) * static_cast<size_t>(head_dim);
  const int win_bank_len = args.win_bank_len[b];
  const Dsv41KvBank comp_bank(args.comp_data[b], native, args.comp_pg[b]);
  const int n_topk = args.win_k[b] + args.comp_k[b];

  const size_t base = static_cast<size_t>(bh) * head_dim;
  Dsv41ExactAttentionHead(q + base, win_bank, win_bank_len, comp_bank, attn_sink[h],
                          topk_idxs + static_cast<size_t>(row) * idx_stride, head_dim, n_topk, scale, round_bf16, out + base);
}

// Coalesced multi-slot BF16 WMMA FlashAttention (HD = 512, BH = 16 or 32) across C slots in one launch.
template <int BH = 16>
__global__ void __launch_bounds__(BH * 16)
Dsv41BatchedSparseAttnSplitWmmaKernel(const float* __restrict__ q, const float* __restrict__ win_bank_base,
                                      Dsv41BatchedAttnArgs args, bool native, const float* __restrict__ attn_sink,
                                      const int* __restrict__ topk_idxs, int idx_stride, int rows, int n_heads,
                                      int head_dim, float scale, int round_bf16, float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int kStride = R + 8;
  static_assert(BH == 16 || BH == 32);
  constexpr int BC = 32;
  constexpr float kLog2E = 1.4426950408889634f;

  const int h0 = static_cast<int>(blockIdx.x) * BH;
  const int row = static_cast<int>(blockIdx.y);
  if (h0 >= n_heads || row >= rows || head_dim != R) return;

  const int b = static_cast<int>(args.row_slot[row]);
  const float* win_bank = win_bank_base + static_cast<size_t>(args.win_bank_off[b]) * static_cast<size_t>(R);
  const int win_bank_len = args.win_bank_len[b];
  const Dsv41KvBank comp_bank(args.comp_data[b], native, args.comp_pg[b]);
  int n_topk = args.win_k[b] + args.comp_k[b];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = (tid >> 5) & 7;
  const int group = (tid >> 8) * 16;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(idx_stride);

  alignas(16) __shared__ uint16_t s_q[BH == 16 ? BH * kStride : 1];
  alignas(16) __shared__ uint16_t s_kv[BC * kStride];
  alignas(16) __shared__ float s_S_part[4 * BH * BC];
  alignas(16) __shared__ uint16_t s_P[BH * BC];
  constexpr int kKeys = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;
  __shared__ int all_idx[BH == 32 ? kKeys : BC];
  __shared__ int active;
  __shared__ float s_l[BH];
  __shared__ float s_alpha[BH];

  Bf16x16 query[8];
  if constexpr (BH == 32) {
    const size_t qoff = Dsv41SparseHeadOffset(row, n_heads, h0 + group + col16, R);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float* src = q + qoff + (warp >> 1) * 128 + i * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) query[i][j] = static_cast<short>(Dsv41F32ToBf16Bits(src[j]));
    }
  } else {
    for (int i = tid; i < BH * (R / 4); i += 256) {
      const int lh = i >> 7;
      const int r = (i & 127) << 2;
      const size_t qoff = Dsv41SparseHeadOffset(row, n_heads, h0 + lh, R) + static_cast<size_t>(r);
      const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
      const uint32_t b01 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.x)) |
                           (static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.y)) << 16);
      const uint32_t b23 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.z)) |
                           (static_cast<uint32_t>(Dsv41F32ToBf16Bits(qv.w)) << 16);
      *reinterpret_cast<uint2*>(&s_q[lh * kStride + r]) = make_uint2(b01, b23);
    }
  }
  const int lh = tid >> 4;
  float run_max = attn_sink[h0 + lh], denom = 1.0f;
  if constexpr (BH == 32) {
    if (!tid) active = 0;
    __syncthreads();
    int end = 0;
    for (int j = tid; j < n_topk; j += BH * 16) {
      const int id = idxs[j];
      all_idx[j] = id;
      if (id >= 0) end = j + 1;
    }
    for (int s = 16; s; s >>= 1) end = max(end, __shfl_xor(end, s));
    if (!lane) atomicMax(&active, end);
    __syncthreads();
    n_topk = active;
  } else {
    __syncthreads();
  }
  F32x8 acc_o[4] = {};
  const int wn = warp & 1;
  const int wk = warp >> 1;

  for (int s0 = 0; s0 < n_topk; s0 += BC) {
    const int nk = ((s0 + BC) <= n_topk) ? BC : (n_topk - s0);
    const int* s_tok = all_idx;
    if constexpr (BH == 32) {
      s_tok += s0;
    } else {
      if (tid < BC) all_idx[tid] = tid < nk ? idxs[s0 + tid] : -1;
      __syncthreads();
    }
    for (int i = tid; i < BC * (R / 8); i += BH * 16) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[c * kStride + r]);
      const int kv_idx = (c < nk) ? s_tok[c] : -1;
      if (kv_idx >= 0) {
        if (kv_idx < win_bank_len) {
          const float4* wp = reinterpret_cast<const float4*>(
              win_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(R) + static_cast<size_t>(r));
          const float4 v0 = wp[0];
          const float4 v1 = wp[1];
          const uint32_t p0 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.x)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.y)) << 16);
          const uint32_t p1 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.z)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v0.w)) << 16);
          const uint32_t p2 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.x)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.y)) << 16);
          const uint32_t p3 = static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.z)) |
                              (static_cast<uint32_t>(Dsv41F32ToBf16Bits(v1.w)) << 16);
          *dst4 = make_uint4(p0, p1, p2, p3);
        } else {
          *dst4 = comp_bank.Load8(kv_idx - win_bank_len, r);
        }
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
#pragma unroll
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b_frag;
      if constexpr (BH == 32) {
        a = query[(kb - k_begin) >> 4];
      } else {
        auto* ap = reinterpret_cast<uint4*>(&a);
        const auto* sq4 = reinterpret_cast<const uint4*>(&s_q[col16 * kStride + kb]);
        ap[0] = sq4[0];
        ap[1] = sq4[1];
      }
      auto* bp = reinterpret_cast<uint4*>(&b_frag);
      const auto* sk4 = reinterpret_cast<const uint4*>(&s_kv[c_off * kStride + kb]);
      bp[0] = sk4[0];
      bp[1] = sk4[1];
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b_frag, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = group + row0 + 2 * z;
      s_S_part[(wk * BH + rr) * BC + c_off] = s_acc[z];
    }
    __syncthreads();

    {
      const int lh2 = tid >> 4;
      const int c0 = tid & 15;
      const int c1 = c0 + 16;
      const bool ok0 = (c0 < nk && s_tok[c0] >= 0);
      const bool ok1 = (c1 < nk && s_tok[c1] >= 0);
      const float v0 = ok0 ? ((s_S_part[(0 * BH + lh2) * BC + c0] + s_S_part[(1 * BH + lh2) * BC + c0] +
                               s_S_part[(2 * BH + lh2) * BC + c0] + s_S_part[(3 * BH + lh2) * BC + c0]) *
                              scale)
                           : -INFINITY;
      const float v1 = ok1 ? ((s_S_part[(0 * BH + lh2) * BC + c1] + s_S_part[(1 * BH + lh2) * BC + c1] +
                               s_S_part[(2 * BH + lh2) * BC + c1] + s_S_part[(3 * BH + lh2) * BC + c1]) *
                              scale)
                           : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor(mx, 8, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 16));

      const float m_prev = run_max;
      const float m_new = fmaxf(m_prev, mx);
      const float alpha = exp2f((m_prev - m_new) * kLog2E);
      const float p0 = ok0 ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
      const float p1 = ok1 ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
      s_P[lh2 * BC + c0] = Dsv41F32ToBf16Bits(p0);
      s_P[lh2 * BC + c1] = Dsv41F32ToBf16Bits(p1);
      float ps = p0 + p1;
      ps += __shfl_xor(ps, 8, 16);
      ps += __shfl_xor(ps, 4, 16);
      ps += __shfl_xor(ps, 2, 16);
      ps += __shfl_xor(ps, 1, 16);
      if (c0 == 0) s_alpha[lh2] = alpha;
      run_max = m_new;
      denom = fmaf(denom, alpha, ps);
    }
    __syncthreads();

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[group + row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[(group + col16) * BC + kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
#pragma unroll
      for (int ni = 0; ni < 4; ni += 2) {
        const int col_r = (warp * 4 + ni) * 16 + 2 * col16;
        Bf16x16 b_v, c_v;
        auto* bu = reinterpret_cast<uint32_t*>(&b_v);
        auto* cu = reinterpret_cast<uint32_t*>(&c_v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const auto* ptr = reinterpret_cast<const uint32_t*>(&s_kv[(kb + 2 * k) * kStride + col_r]);
          const unsigned ev = ptr[0], od = ptr[kStride / 2];
          bu[k] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
          cu[k] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
        }
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b_v, acc_o[ni]);
        acc_o[ni + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, c_v, acc_o[ni + 1]);
      }
    }
    __syncthreads();
  }
  if ((tid & 15) == 0) s_l[lh] = denom;
  __syncthreads();
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = (warp * 4 + (ni & ~1)) * 16 + 2 * col16 + (ni & 1);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lh2 = group + row0 + 2 * z;
      const float inv_l = 1.0f / s_l[lh2];
      const float v = acc_o[ni][z] * inv_l;
      const size_t dst = Dsv41SparseHeadOffset(row, n_heads, h0 + lh2, R) + static_cast<size_t>(col_r);
      out[dst] = round_bf16 ? Dsv41RoundBf16(v) : v;
    }
  }
#endif
}

// Compacts kept rows from src[src_row[i], width] into dst[i, width] (used by UpdateDsparkKvBatched & CollapseHead).
__global__ void __launch_bounds__(256)
Dsv41GatherRowsF32Kernel(const float* __restrict__ src, Dsv41GatherRowsArgs args, int n_rows, int width,
                         float* __restrict__ dst) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_rows) return;
  const int sr_idx = static_cast<int>(args.src_row[r]);
  const float* sr = src + static_cast<size_t>(sr_idx) * static_cast<size_t>(width);
  float* dr = dst + static_cast<size_t>(r) * static_cast<size_t>(width);
  for (int d = static_cast<int>(threadIdx.x); d < width; d += 256) dr[d] = sr[d];
}

// Batched Markov w1 row gather across C_d drafting slots at step t.
__global__ void __launch_bounds__(256)
Dsv41BatchedGatherRowsF32Kernel(const float* __restrict__ table_f32, const uint16_t* __restrict__ table_bf16,
                                const int* __restrict__ draft_ids, int n_slots, int id_stride, int step_t,
                                int vocab_size, int dim, float* __restrict__ out) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_slots) return;
  const int tok = draft_ids[b * id_stride + step_t];
  float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(dim);
  if (tok < 0 || tok >= vocab_size) {
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) dst[i] = 0.0f;
    return;
  }
  if (table_bf16 != nullptr) {
    const uint16_t* row = table_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) dst[i] = Dsv41Bf16BitsToF32(row[i]);
  } else if (table_f32 != nullptr) {
    const float* row = table_f32 + static_cast<size_t>(tok) * static_cast<size_t>(dim);
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) dst[i] = row[i];
  }
}

// Batched Markov bias add + deterministic argmax (lowest index on tie) across C_d drafting slots at step t.
__global__ void __launch_bounds__(256)
Dsv41BatchedAddBiasArgmaxKernel(float* __restrict__ logits, const float* __restrict__ bias, int n_slots,
                                int block_size, int step_t, int vocab_size, int id_stride, int* __restrict__ draft_ids) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_slots) return;
  float* row_logits = logits + static_cast<size_t>(b * block_size + step_t) * static_cast<size_t>(vocab_size);
  const float* row_bias = (bias != nullptr) ? (bias + static_cast<size_t>(b) * static_cast<size_t>(vocab_size)) : nullptr;

  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  float best_v = -INFINITY;
  int best_i = vocab_size;
  for (int v = static_cast<int>(threadIdx.x); v < vocab_size; v += 256) {
    const float val = (row_bias != nullptr) ? (row_logits[v] + row_bias[v]) : row_logits[v];
    row_logits[v] = val;
    if (val > best_v || (val == best_v && v < best_i)) {
      best_v = val;
      best_i = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[wave] = best_v;
    s_idx[wave] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = -INFINITY;
    int gi = vocab_size;
    for (int w = 0; w < 8; ++w) {
      if (s_idx[w] < vocab_size && (gi >= vocab_size || s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi))) {
        gv = s_val[w];
        gi = s_idx[w];
      }
    }
    draft_ids[b * id_stride + step_t + 1] = (gi < vocab_size) ? gi : 0;
  }
}

// Batched confidence input concat: pre_norm[b * block_size + t] ++ markov_w1[draft_ids[b * id_stride + t]].
__global__ void __launch_bounds__(256)
Dsv41BatchedConcatMarkovConfKernel(const float* __restrict__ collapsed, const float* __restrict__ markov_w1_f32,
                                   const uint16_t* __restrict__ markov_w1_bf16, const int* __restrict__ draft_ids,
                                   int n_slots, int block_size, int max_k_cap, int step_t, int id_stride,
                                   int vocab_size, int dim, int rank, float* __restrict__ out_conf_in) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_slots) return;
  const int total = dim + rank;
  const int tok = draft_ids[b * id_stride + step_t];
  const bool valid_tok = (tok >= 0 && tok < vocab_size);
  const float* pre_norm = collapsed + static_cast<size_t>(b * block_size + step_t) * static_cast<size_t>(dim);
  const float* mrow_f32 = (valid_tok && markov_w1_f32 != nullptr && rank > 0)
                              ? (markov_w1_f32 + static_cast<size_t>(tok) * static_cast<size_t>(rank))
                              : nullptr;
  const uint16_t* mrow_bf16 = (valid_tok && markov_w1_bf16 != nullptr && rank > 0)
                                  ? (markov_w1_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(rank))
                                  : nullptr;
  float* dst = out_conf_in + static_cast<size_t>(b * max_k_cap + step_t) * static_cast<size_t>(total);
  for (int i = static_cast<int>(threadIdx.x); i < total; i += 256) {
    if (i < dim) dst[i] = pre_norm[i];
    else if (mrow_bf16 != nullptr) dst[i] = Dsv41Bf16BitsToF32(mrow_bf16[i - dim]);
    else dst[i] = (mrow_f32 != nullptr) ? mrow_f32[i - dim] : 0.0f;
  }
}

}  // namespace crucible::deepseekv41
