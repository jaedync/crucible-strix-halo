// Multi-row fp16 matvec (router, PLE dense) for verify rows.
//
// DenseGemvKernel gives each wave one output and reads every activation row
// from L2 again per wave: 513 router waves x R rows x 10 KB. Here a workgroup
// stages one 256-column chunk of all R rows in LDS and eight waves (times
// Outputs) share it. Each lane keeps DenseGemvKernel's per-lane expression and
// chunk order, so every row is bitwise equal to the R=1 kernel.
#pragma once

#include "ops.h"

namespace crucible {

template <int R, int Outputs>
__global__ void __launch_bounds__(256) DenseRowsKernel(const __half* __restrict__ W, int O,
                                                       const float* __restrict__ x, int ldx,
                                                       float* __restrict__ y, int ldy) {
  PublishWeights(W);
  __shared__ float act[R][256];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int base = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 * Outputs + wave);
  constexpr int KSteps = kHidden / 256;
  static_assert(kHidden % 256 == 0);
  uint4 raw[Outputs][KSteps];
#pragma unroll
  for (int e = 0; e < Outputs; ++e) {
    const int o = base + e * 8;
    if (o < O) {
      const __half* w = W + (size_t)o * kHidden + lane * 8;
#pragma unroll
      for (int k = 0; k < KSteps; ++k) raw[e][k] = LoadNT(w + k * 256);
    }
  }
  float acc[Outputs][R] = {};
#pragma unroll
  for (int k = 0; k < KSteps; ++k) {
#pragma unroll
    for (int r = 0; r < R; ++r) act[r][threadIdx.x] = x[(size_t)r * ldx + k * 256 + threadIdx.x];
    __syncthreads();
#pragma unroll
    for (int e = 0; e < Outputs; ++e) {
      if (base + e * 8 < O) {
        const __half* h = reinterpret_cast<const __half*>(&raw[e][k]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          // Keeps the LDS reads inside this row's step so the compiler cannot
          // hoist all rows' loads at once (register pressure, not values).
          asm volatile("" ::: "memory");
          const float4* xr = reinterpret_cast<const float4*>(&act[r][lane * 8]);
          const float4 a = xr[0], b = xr[1];
          acc[e][r] += __half2float(h[0]) * a.x + __half2float(h[1]) * a.y + __half2float(h[2]) * a.z +
                       __half2float(h[3]) * a.w + __half2float(h[4]) * b.x + __half2float(h[5]) * b.y +
                       __half2float(h[6]) * b.z + __half2float(h[7]) * b.w;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int e = 0; e < Outputs; ++e) {
    const int o = base + e * 8;
    if (o < O) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float v = WaveSum(acc[e][r]);
        if (lane == 0) y[(size_t)r * ldy + o] = v;
      }
    }
  }
}

template <int R, int Outputs>
inline void LaunchDenseRows(const __half* W, int O, const float* x, int ldx, float* y, int ldy,
                            hipStream_t stream = 0) {
  DenseRowsKernel<R, Outputs><<<(O + 8 * Outputs - 1) / (8 * Outputs), 256, 0, stream>>>(W, O, x, ldx, y, ldy);
}

#ifdef QWEN4_MODEL_TARGET
// Single-pass 17..32-row fp16 matvec (PLE kv at R = 17..32): reads W once via LoadNT instead of
// twice across two 16-row slices (32 KiB LDS, bitwise equal to DenseRowsKernel<16, 1>).
__global__ void __launch_bounds__(256) DenseRowsDyn32Kernel(const __half* __restrict__ W, int O,
                                                            const float* __restrict__ x, int ldx,
                                                            float* __restrict__ y, int ldy, int R) {
  PublishWeights(W);
  __shared__ float act[32][256];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int o = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + wave);
  constexpr int KSteps = kHidden / 256;
  static_assert(kHidden % 256 == 0);
  uint4 raw[KSteps];
  if (o < O) {
    const __half* w = W + (size_t)o * kHidden + lane * 8;
#pragma unroll
    for (int k = 0; k < KSteps; ++k) raw[k] = LoadNT(w + k * 256);
  }
  float acc[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) acc[r] = 0.f;
#pragma unroll
  for (int k = 0; k < KSteps; ++k) {
    for (int r = 0; r < R; ++r) act[r][threadIdx.x] = x[(size_t)r * ldx + k * 256 + threadIdx.x];
    __syncthreads();
    if (o < O) {
      const __half* h = reinterpret_cast<const __half*>(&raw[k]);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = __half2float(h[i]);
#pragma unroll
      for (int r = 0; r < 32; ++r) {
        if (r < R) {
          asm volatile("" ::: "memory");
          const float4* xr = reinterpret_cast<const float4*>(&act[r][lane * 8]);
          const float4 a = xr[0], b = xr[1];
          acc[r] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w +
                    wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
        }
        asm volatile("" : "+v"(acc[r]));
      }
    }
    __syncthreads();
  }
  if (o < O) {
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) y[(size_t)r * ldy + o] = v;
    }
  }
}

inline void LaunchDenseRowsDyn32(const __half* W, int O, const float* x, int ldx, float* y, int ldy, int R,
                                 hipStream_t stream = 0) {
  DenseRowsDyn32Kernel<<<(O + 7) / 8, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
}
#endif

#ifndef QWEN4_MODEL_TARGET
// Split-4 FP16 MoE Router GEMV for Flash-Next (kHidden = 2560: 4 quarters of 640 elems = 2x uint4 + 1x uint2/lane,
// 257 blocks vs 65 in DenseRowsKernel, 1 staging barrier instead of 20). Input x from HcRead is RoundH-exact FP16.
__device__ __forceinline__ uint2 RouterLoadNT64(const void* p) {
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  const U32x2 v = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
  return make_uint2(v.x, v.y);
}
__device__ __forceinline__ uint4 RouterFloat8ToHalfU4(const float* p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  const __half2 h0 = __float22half2_rn(make_float2(a.x, a.y));
  const __half2 h1 = __float22half2_rn(make_float2(a.z, a.w));
  const __half2 h2 = __float22half2_rn(make_float2(b.x, b.y));
  const __half2 h3 = __float22half2_rn(make_float2(b.z, b.w));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}
template <int R_MAX>
__global__ void __launch_bounds__(256) F16RouterSplit4FlashKernel(const __half* __restrict__ W, int O,
                                                                  const float* __restrict__ x, int ldx,
                                                                  float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2560);
  constexpr bool kExact = (R_MAX <= 4);
  if constexpr (!kExact) {
    const int first = int(blockIdx.x) * R_MAX;
    x += size_t(first) * ldx;
    y += size_t(first) * ldy;
    R = min(R_MAX, R - first);
  }
  __shared__ union {
    uint4 xs[R_MAX][320];  // 5 KB/row (R=8 -> 40 KB <= 64 KB)
    float partial[2][4][R_MAX];
  } smem;

  if constexpr (kExact) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      smem.xs[r][threadIdx.x] = RouterFloat8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
      if (threadIdx.x < 64)
        smem.xs[r][256 + threadIdx.x] = RouterFloat8ToHalfU4(x + (size_t)r * ldx + (256 + threadIdx.x) * 8);
    }
  } else {
    for (int r = 0; r < R; ++r) {
      smem.xs[r][threadIdx.x] = RouterFloat8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
      if (threadIdx.x < 64)
        smem.xs[r][256 + threadIdx.x] = RouterFloat8ToHalfU4(x + (size_t)r * ldx + (256 + threadIdx.x) * 8);
    }
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;  // 0..1
  const int q_id = wave & 3;         // 0..3 (640 elems each = 256 + 256 + 128)
  const int o = (kExact ? blockIdx.x : blockIdx.y) * 2 + row_in_blk;
  const bool active = (o < O);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  if (active) {
    const int k_base = q_id * 640;
    const __half* w_row = W + (size_t)o * kHidden + k_base;
    const uint4 w0 = LoadNT(w_row + lane * 8);
    const uint4 w1 = LoadNT(w_row + 256 + lane * 8);
    const uint2 w2 = RouterLoadNT64(w_row + 512 + lane * 4);
    auto accum8 = [&](const uint4 w4, int local_k) {
      const __half* wh = reinterpret_cast<const __half*>(&w4);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = __half2float(wh[i]);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        const uint4 x4 = smem.xs[r][(local_k >> 3) + lane];
        const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], __half2float(xh[i]), acc[r]);
      }
    };
    accum8(w0, k_base);
    accum8(w1, k_base + 256);
    {
      const __half* wh = reinterpret_cast<const __half*>(&w2);
      float wf[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) wf[i] = __half2float(wh[i]);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        const uint2 x2 = reinterpret_cast<const uint2*>(smem.xs[r])[(k_base + 512) / 4 + lane];
        const __half* xh = reinterpret_cast<const __half*>(&x2);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r] = fmaf(wf[i], __half2float(xh[i]), acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      acc[r] = WaveSum(acc[r]);
    }
  }
  __syncthreads();
  if (active && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      smem.partial[row_in_blk][q_id][r] = acc[r];
    }
  }
  __syncthreads();
  if (active && q_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      const float v = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                      (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
      y[(size_t)r * ldy + o] = v;
    }
  }
}

inline void LaunchF16RouterSplit4Flash(const __half* W, int O, const float* x, int ldx, float* y, int ldy, int R,
                                       hipStream_t stream = nullptr) {
  const int blocks = (O + 1) / 2;
  if (R <= 0) return;
  if (R == 1) F16RouterSplit4FlashKernel<1><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 2) F16RouterSplit4FlashKernel<2><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 3) F16RouterSplit4FlashKernel<3><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 4) F16RouterSplit4FlashKernel<4><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else F16RouterSplit4FlashKernel<8><<<dim3((R + 7) / 8, blocks), 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
}
#endif

}  // namespace crucible
