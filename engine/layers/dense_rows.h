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
#else
// Flash-Next split-5 FP16 router GEMV (kHidden = 2560 = 5 * 512):
// 2 output rows per block x 5 K-waves (320 threads -> 257 blocks = 6.4 WGs/CU on 40 CUs vs 65 blocks
// for DenseRowsKernel), stages all 2560 RoundH-valued floats as 320 uint4 halves in LDS (5 KB/row),
// issues 2 coalesced 512 B LoadNT(uint4)s per wave, and runs 0 inner loop barriers.
__device__ __forceinline__ uint4 RouterFloat8ToHalfU4(const float* __restrict__ p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  return make_uint4(__builtin_bit_cast(uint32_t, __floats2half2_rn(a.x, a.y)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(a.z, a.w)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(b.x, b.y)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(b.z, b.w)));
}

template <int R_MAX>
__global__ void __launch_bounds__(320) F16RouterSplit5Kernel(const __half* __restrict__ W, int O,
                                                             const float* __restrict__ x, int ldx,
                                                             float* __restrict__ y, int ldy, int R) {
  constexpr int kRouterU4 = kHidden / 8;
  static_assert(kHidden == 5 * 512 && kRouterU4 == 320 &&
                (R_MAX == 1 || R_MAX == 2 || R_MAX == 3 || R_MAX == 4 || R_MAX == 5 || R_MAX == 6 || R_MAX == 8));
  constexpr bool kExact = (R_MAX <= 6);
  PublishWeights(W);
  // R = 1..6 use exact 1-pass LDS <= 30,720 B (<= 32 KiB -> 2+ blocks/CU, 0.696/0.702 ms at R=5/6);
  // R >= 7 reuse the same weights across chunks of up to eight rows (40,960 B of LDS).
  __shared__ union {
    uint4 xs[R_MAX][320];
    float partial[2][5][R_MAX];
  } smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >= 5 ? 1 : 0;
  const int q_id = wave - row_in_blk * 5;
  const int o = int(blockIdx.x) * 2 + row_in_blk;
  const bool active = (o < O);
  const int k_base = q_id * 512;

  uint4 w0{}, w1{};
  if (active) {
    const __half* w_row = W + (size_t)o * kHidden + k_base + lane * 8;
    w0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    w1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  }

  for (int first = 0; first < (kExact ? 1 : R); first += R_MAX) {
    if constexpr (!kExact) {
      // The next activation tile overwrites the previous chunk's partial sums.
      if (first > 0) __syncthreads();
    }
    const int n_rows = kExact ? R_MAX : min(R_MAX, R - first);
    const float* x_chunk = x + size_t(first) * ldx;
    float* y_chunk = y + size_t(first) * ldy;
    if constexpr (kExact) {
#pragma unroll
      for (int r = 0; r < R_MAX; ++r)
        smem.xs[r][threadIdx.x] = RouterFloat8ToHalfU4(x_chunk + (size_t)r * ldx + threadIdx.x * 8);
    } else {
      for (int r = 0; r < n_rows; ++r)
        smem.xs[r][threadIdx.x] = RouterFloat8ToHalfU4(x_chunk + (size_t)r * ldx + threadIdx.x * 8);
    }
    __syncthreads();

    float acc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

    auto accum = [&](const uint4 w4, int local_k) {
      const __half2* wh = reinterpret_cast<const __half2*>(&w4);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= n_rows) break;
        }
        asm volatile("" ::: "memory");
        const uint4 x4 = smem.xs[r][(local_k >> 3) + lane];
        const __half2* xh = reinterpret_cast<const __half2*>(&x4);
        float a = acc[r];
#pragma unroll
        for (int i = 0; i < 4; ++i) a = Dot2(wh[i], xh[i], a);
        acc[r] = a;
      }
    };

    if (active) {
      accum(w0, k_base);
      accum(w1, k_base + 256);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= n_rows) break;
        }
        acc[r] = WaveSum(acc[r]);
      }
    }
    __syncthreads();
    if (active && lane == 0) {
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= n_rows) break;
        }
        smem.partial[row_in_blk][q_id][r] = acc[r];
      }
    }
    __syncthreads();
    if (active && q_id == 0 && lane == 0) {
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= n_rows) break;
        }
        const float v = ((smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                         (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r])) +
                        smem.partial[row_in_blk][4][r];
        y_chunk[(size_t)r * ldy + o] = v;
      }
    }
  }
}

inline void LaunchF16RouterSplit5(const __half* W, int O, const float* x, int ldx, float* y, int ldy, int R,
                                  hipStream_t stream = nullptr) {
  if (R <= 0 || O <= 0) return;
  const int blocks = (O + 1) / 2;
  if (R == 1) F16RouterSplit5Kernel<1><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 2) F16RouterSplit5Kernel<2><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 3) F16RouterSplit5Kernel<3><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 4) F16RouterSplit5Kernel<4><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 5) F16RouterSplit5Kernel<5><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 6) F16RouterSplit5Kernel<6><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else F16RouterSplit5Kernel<8><<<blocks, 320, 0, stream>>>(W, O, x, ldx, y, ldy, R);
}
#endif
}  // namespace crucible
