// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.h"
#include "flash_schema.h"
#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/common.h"

namespace crucible::nemochonk::flash {
// The unquantized gates, indexer and decay projections in both packs are
// FP16, not BF16. Keep FP32 accumulators and the wave32 reduction order.
static __global__ void __launch_bounds__(128) HalfProjection(
    float* y, const float* x, const __half* w, int in, int out) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= out) return;
  x += size_t(blockIdx.y) * in;
  y += size_t(blockIdx.y) * out;
  float sum = 0;
  for (int i = lane; i < in; i += 32) sum = fmaf(RoundBf(x[i]), __half2float(w[size_t(row) * in + i]), sum);
  for (int d = 16; d; d /= 2) sum += __shfl_xor(sum, d, 32);
  if (!lane) y[row] = sum;
}

// Coalesced 128-bit streaming weight loads (kCacheSlcDlc) with wave-private LDS
// transpose and shared BF16-rounded input tiles. Preserves the exact lane-strided
// FP32 FMA and wave32 XOR reduction order of HalfProjection (0-ULP bit-identical).
template <int R, int kWaves, bool Pair>
__device__ __forceinline__ void HalfStreamBody(
    float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
    const float* x, int rows) {
  constexpr int kThreads = kWaves * 32;
  constexpr int kTile = 256;
  static_assert(kDim % kTile == 0);
  const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const int col = int(blockIdx.x) * kWaves + wave;
  const int total_out = Pair ? (out0 + out1) : out0;
  const bool active = col < total_out;
  const bool second = Pair && col >= out0;
  const int local_col = second ? (col - out0) : col;
  const __half* w_row = (second ? w1 : w0) + size_t(active ? local_col : 0) * kDim;
  const auto w_rs = StreamRsrc(reinterpret_cast<const uint32_t*>(w_row), uint32_t(kDim * 2));

  __shared__ float sx[R][kTile];
  __shared__ uint16_t sw[kWaves][kTile];

  auto load_x = [&](int base) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t xr = size_t(min(r, rows - 1)) * kDim + base;
#pragma unroll
      for (int i = t; i < kTile; i += kThreads) sx[r][i] = RoundBf(x[xr + i]);
    }
  };

  float acc[R] = {};
  U32x4 cur_w = active ? LoadB128<kCacheSlcDlc>(w_rs, uint32_t(lane * 16), 0u) : U32x4{};
  load_x(0);
  __syncthreads();

  for (int base = 0; base < kDim; base += kTile) {
    U32x4 next_w{};
    if (active && base + kTile < kDim)
      next_w = LoadB128<kCacheSlcDlc>(w_rs, uint32_t(lane * 16), uint32_t((base + kTile) * 2));
    if (active) {
      reinterpret_cast<U32x4*>(sw[wave])[lane] = cur_w;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float wv = __half2float(__ushort_as_half(sw[wave][s * 32 + lane]));
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = fmaf(sx[r][s * 32 + lane], wv, acc[r]);
      }
    }
    if (base + kTile < kDim) {
      __syncthreads();
      load_x(base + kTile);
      __syncthreads();
      cur_w = next_w;
    }
  }

  if (!active) return;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] += __shfl_xor(acc[r], d, 32);
  }
  if (!lane) {
    float* y_dst = second ? y1 : y0;
    const int y_out = second ? out1 : out0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) y_dst[size_t(r) * y_out + local_col] = acc[r];
    }
  }
}

template <int R, int kWaves>
static __global__ void __launch_bounds__(kWaves * 32) HalfStreamKernel(
    float* y, const float* x, const __half* w, int out, int rows) {
  const size_t row0 = size_t(blockIdx.y) * R;
  HalfStreamBody<R, kWaves, false>(
      y + row0 * out, w, out, nullptr, nullptr, 0, x + row0 * kDim, min(R, rows - int(row0)));
}

template <int R, int kWaves>
static __global__ void __launch_bounds__(kWaves * 32) HalfPairKernel(
    float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
    const float* x, int rows) {
  const size_t row0 = size_t(blockIdx.y) * R;
  HalfStreamBody<R, kWaves, true>(
      y0 + row0 * out0, w0, out0, y1 + row0 * out1, w1, out1, x + row0 * kDim, min(R, rows - int(row0)));
}

// W11-12 exact 16-row tile: 8 waves (256 threads), 2 outputs per wave (16 cols x 16 rows).
// Stages 16 BF16-rounded inputs in LDS (2 KiB) so weights are read once per 16 tokens
// and inputs once per 16 outputs while keeping the exact FP32 FMA and XOR reduction order (0 ULP).
static __global__ void __launch_bounds__(256) HalfTile16(float* y, const float* x, const __half* w,
                                                         int in, int out, int rows) {
  __shared__ float sx[16][32];
  const int t = int(threadIdx.x), wave = t >> 5, lane = t & 31;
  const int first = int(blockIdx.y) * 16;
  const int col = int(blockIdx.x) * 16 + wave * 2;
  const bool active = col < out;
  const bool has1 = col + 1 < out;
  float acc0[16] = {}, acc1[16] = {};
  for (int base = 0; base < in; base += 32) {
    const int c = base + lane;
#pragma unroll
    for (int r = wave; r < 16; r += 8) {
      sx[r][lane] = c < in ? RoundBf(x[size_t(min(first + r, rows - 1)) * size_t(in) + c]) : 0.f;
    }
    __syncthreads();
    if (active && c < in) {
      const float w0 = __half2float(w[size_t(col) * size_t(in) + c]);
      const float w1 = has1 ? __half2float(w[size_t(col + 1) * size_t(in) + c]) : 0.f;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const float xv = sx[r][lane];
        acc0[r] = fmaf(xv, w0, acc0[r]);
        if (has1) acc1[r] = fmaf(xv, w1, acc1[r]);
      }
    }
    __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      acc0[r] += __shfl_xor(acc0[r], d, 32);
      if (has1) acc1[r] += __shfl_xor(acc1[r], d, 32);
    }
  }
  if (!lane) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (first + r < rows) {
        y[size_t(first + r) * size_t(out) + col] = acc0[r];
        if (has1) y[size_t(first + r) * size_t(out) + col + 1] = acc1[r];
      }
    }
  }
}

using Half16Vec = _Float16 __attribute__((ext_vector_type(16)));
using Float8Vec = float __attribute__((ext_vector_type(8)));

// FP16 WMMA tile for prefill (non-exact fast path). Uses v_wmma_f32_16x16x16_f16_w32
// on BF16-rounded FP32 inputs converted to FP16 and native FP16 weights.
template <int M, int N, bool Pair>
static __global__ void __launch_bounds__(256) HalfWmmaKernel(
    float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
    const float* x, int in, int rows) {
  static_assert((M == 256 || M == 128) && N == 64);
  constexpr int kGroups = M / 64;
  constexpr int kALoads = (M * 4) / 256;
  constexpr int kBLoads = (N * 4) / 256;
  __shared__ U32x4 sa[4][M];
  __shared__ U32x4 sb[4][N];

  const int t = int(threadIdx.x), lane = t & 31, wave = t >> 5;
  const int rw = wave >> 1, cw = wave & 1;
  const int r0 = rw * (kGroups * 16), c0 = cw * 32 + (lane & 15);
  const int row_base = int(blockIdx.y) * M;
  const int col_base = int(blockIdx.x) * N;
  const int total_out = Pair ? (out0 + out1) : out0;
  const int span = min(M, rows - row_base);
  const int k_sub = (t & 3) * 8;

  const float* a_ptr[kALoads];
#pragma unroll
  for (int i = 0; i < kALoads; ++i) {
    const int r = min((t + i * 256) >> 2, span - 1);
    a_ptr[i] = x + size_t(row_base + r) * size_t(in) + k_sub;
  }
  const __half* b_ptr[kBLoads];
  bool b_ok[kBLoads];
#pragma unroll
  for (int i = 0; i < kBLoads; ++i) {
    const int c = col_base + ((t + i * 256) >> 2);
    b_ok[i] = c < total_out;
    const bool sec = Pair && c >= out0;
    const int lc = b_ok[i] ? (sec ? c - out0 : c) : 0;
    b_ptr[i] = (sec ? w1 : w0) + size_t(lc) * size_t(in) + k_sub;
  }

  Float8Vec acc[kGroups][2] = {};
#pragma unroll 1
  for (int j = 0; j < in; j += 32) {
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      uint16_t h8[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = fminf(fmaxf(RoundBf(a_ptr[i][j + u]), -65504.f), 65504.f);
        h8[u] = __half_as_ushort(__float2half_rn(v));
      }
      U32x4 pack;
      __builtin_memcpy(&pack, h8, sizeof(pack));
      sa[t & 3][(t + i * 256) >> 2] = pack;
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      U32x4 pack{};
      if (b_ok[i]) __builtin_memcpy(&pack, b_ptr[i] + j, sizeof(pack));
      sb[t & 3][(t + i * 256) >> 2] = pack;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      const U32x4 pb0[2] = {sb[p][c0], sb[p + 1][c0]};
      const U32x4 pb1[2] = {sb[p][c0 + 16], sb[p + 1][c0 + 16]};
      const Half16Vec b0 = __builtin_bit_cast(Half16Vec, pb0);
      const Half16Vec b1 = __builtin_bit_cast(Half16Vec, pb1);
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        const int ar = r0 + 16 * g + (lane & 15);
        const U32x4 pa[2] = {sa[p][ar], sa[p + 1][ar]};
        const Half16Vec a = __builtin_bit_cast(Half16Vec, pa);
        acc[g][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[g][0]);
        acc[g][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[g][1]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kGroups * 8; ++i) {
    const int r = r0 + 2 * i + (lane >> 4);
    if (r >= span) continue;
    const size_t row = size_t(row_base + r);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = col_base + c0 + h * 16;
      if (col >= total_out) continue;
      const bool sec = Pair && col >= out0;
      float* dst = sec ? y1 : y0;
      const int stride = sec ? out1 : out0;
      const int lc = sec ? (col - out0) : col;
      dst[row * size_t(stride) + lc] = acc[i >> 3][h][i & 7];
    }
  }
}

template <int R>
inline void LaunchHalfStream(float* y, const float* x, const __half* w, int out, int rows) {
  const int blocks_y = (rows + R - 1) / R;
  if (out >= 256) {
    HalfStreamKernel<R, 8><<<dim3((out + 7) / 8, blocks_y), 256, 0, g_flash_stream>>>(y, x, w, out, rows);
  } else {
    HalfStreamKernel<R, 4><<<dim3((out + 3) / 4, blocks_y), 128, 0, g_flash_stream>>>(y, x, w, out, rows);
  }
  HIP_OK(hipGetLastError());
}

inline void ProjectHalf(float* y, const float* x, const __half* w, int in, int out, int rows, bool fast = false) {
  if (fast && rows >= 32 && in % 32 == 0 && out >= 32) {
    if (rows > 128) {
      HalfWmmaKernel<256, 64, false><<<dim3((out + 63) / 64, (rows + 255) / 256), 256>>>(
          y, w, out, nullptr, nullptr, 0, x, in, rows);
    } else {
      HalfWmmaKernel<128, 64, false><<<dim3((out + 63) / 64, (rows + 127) / 128), 256>>>(
          y, w, out, nullptr, nullptr, 0, x, in, rows);
    }
    HIP_OK(hipGetLastError());
    return;
  }
  if (rows >= 16 && out % 2 == 0) {
    HalfTile16<<<dim3((out + 15) / 16, (rows + 15) / 16), 256>>>(y, x, w, in, out, rows);
    HIP_OK(hipGetLastError());
    return;
  }
  if (in == kDim) {
    if (rows == 1) LaunchHalfStream<1>(y, x, w, out, rows);
    else if (rows == 2) LaunchHalfStream<2>(y, x, w, out, rows);
    else if (rows <= 4) LaunchHalfStream<4>(y, x, w, out, rows);
    else LaunchHalfStream<8>(y, x, w, out, rows);
    return;
  }
  HalfProjection<<<dim3((out + 3) / 4, rows), 128>>>(y, x, w, in, out);
  HIP_OK(hipGetLastError());
}

inline void ProjectHalfPair(float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
                            const float* x, int rows, bool fast = false) {
  const int total = out0 + out1;
  if (fast && rows >= 32) {
    if (rows > 128) {
      HalfWmmaKernel<256, 64, true><<<dim3((total + 63) / 64, (rows + 255) / 256), 256>>>(
          y0, w0, out0, y1, w1, out1, x, kDim, rows);
    } else {
      HalfWmmaKernel<128, 64, true><<<dim3((total + 63) / 64, (rows + 127) / 128), 256>>>(
          y0, w0, out0, y1, w1, out1, x, kDim, rows);
    }
    HIP_OK(hipGetLastError());
    return;
  }
  auto launch = [&]<int R>() {
    const int blocks_y = (rows + R - 1) / R;
    HalfPairKernel<R, 4><<<dim3((total + 3) / 4, blocks_y), 128, 0, g_flash_stream>>>(y0, w0, out0, y1, w1, out1, x, rows);
    HIP_OK(hipGetLastError());
  };
  if (rows == 1) launch.template operator()<1>();
  else if (rows == 2) launch.template operator()<2>();
  else if (rows <= 4) launch.template operator()<4>();
  else launch.template operator()<8>();
}
}  // namespace crucible::nemochonk::flash
