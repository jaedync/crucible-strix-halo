// Vision-only GEMMs. The checkpoint stores BF16 weights as FP32 on the device.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "gpu_moe_kernels.h"

namespace crucible::glm5next {
namespace vision {
using F4 = float __attribute__((ext_vector_type(4)));

// Each of the 256 lanes owns an 8 x 8 register tile. The four-float pad
// keeps successive K slices in different banks for the transposed input.
__global__ void __launch_bounds__(256) DenseFp32(const float* __restrict__ w, const float* bias,
                                                const float* __restrict__ x, int rows, int cols, int width,
                                                float* __restrict__ y) {
  __shared__ F4 a[2][8][33], b[2][8][33];
  const int tid = threadIdx.x, row = blockIdx.y * 128, col = blockIdx.x * 128;
  const int r = tid >> 1, k = (tid & 1) * 4;
  const int i = tid >> 4, j = tid & 15;
  const float* xp = x + size_t(min(row + r, rows - 1)) * width + k;
  const float* wp = w + size_t(col + r) * width + k;
  auto stage = [&](int index, F4 u, F4 v) {
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      reinterpret_cast<float*>(a[index][k + z])[r] = u[z];
      reinterpret_cast<float*>(b[index][k + z])[r] = v[z];
    }
  };
  // Bound each partial sum. A long same-sign run followed by its opposite
  // can lose the entire residual in a single FP32 chain (4096-wide downsample).
  F4 acc[8][2] = {}, total[8][2] = {};
  stage(0, *reinterpret_cast<const F4*>(xp), *reinterpret_cast<const F4*>(wp));
  for (int base = 0; base < width; base += 8) {
    const int next = min(base + 8, width - 8), index = (base / 8) & 1;
    const F4 u = *reinterpret_cast<const F4*>(xp + next);
    const F4 v = *reinterpret_cast<const F4*>(wp + next);
    GemmGroupSync();
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const F4 lo = b[index][d][j], hi = b[index][d][j + 16];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const F4 q = a[index][d][i + half * 16];
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          acc[half * 4 + z][0] += q[z] * lo;
          acc[half * 4 + z][1] += q[z] * hi;
        }
      }
    }
    stage(index ^ 1, u, v);
    if ((base & 127) == 120 || base + 8 == width) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
          total[z][l] += acc[z][l];
          acc[z][l] = F4{};
        }
      }
    }
  }
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int c = col + j * 4 + l * 64;
    const F4 add = bias ? *reinterpret_cast<const F4*>(bias + c) : F4{};
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int t = row + i * 4 + (z / 4) * 64 + z % 4;
      if (t < rows) *reinterpret_cast<F4*>(y + size_t(t) * cols + c) = total[z][l] + add;
    }
  }
}

// One 16-value LDS row. Lanes of a wave read 16 consecutive rows. With the pad, the eight rows of one LDS clock use
// different banks.
struct alignas(16) PadRow {
  _Float16 v[24];
};
__device__ __forceinline__ GemmH16 LoadRow(const PadRow& row) {
  GemmH16 h;
  __builtin_memcpy(&h, row.v, sizeof(h));
  return h;
}
__device__ __forceinline__ void StoreRow(PadRow& row, GemmH16 h) { __builtin_memcpy(row.v, &h, sizeof(h)); }

// Transpose the K tiles, not their contents. Consecutive wave loads fetch
// consecutive rows instead of one cache line from each of 32 distant pages.
__global__ void __launch_bounds__(256) PackDense(const float* __restrict__ src, int rows, int width,
                                                 GemmH16* __restrict__ dst) {
  const unsigned id = blockIdx.x * 256 + threadIdx.x;
  if (id >= size_t(rows) * (width / 16)) return;
  using Float16 = float __attribute__((ext_vector_type(16)));
  const Float16 x = reinterpret_cast<const Float16*>(src)[id];
  const int tile = id % (width / 16), row = id / (width / 16);
  dst[size_t(tile) * rows + row] = __builtin_convertvector(x, GemmH16);
}

__global__ void __launch_bounds__(128) DensePacked(const GemmH16* __restrict__ w, const float* bias,
                                                  const GemmH16* __restrict__ x, int rows, int cols, int width,
                                                  float* __restrict__ y) {
  __shared__ PadRow a[2][128], b[2][128];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128;
  const int qi = (wave >> 1) * 64 + (lane & 15), wi = (wave & 1) * 64 + (lane & 15);
  const auto* xp = x + min(row + tid, rows - 1);
  const auto* wp = w + col + tid;
  GemmF8 acc[4][4] = {};
  StoreRow(a[0][tid], *xp);
  StoreRow(b[0][tid], *wp);
#pragma nounroll
  for (int k = 0; k < width / 16; ++k) {
    const int s = k & 1;
    const int next = min(k + 1, width / 16 - 1);
    const GemmH16 xf = xp[size_t(next) * rows], wf = wp[size_t(next) * cols];
    GemmGroupSync();
    GemmH16 q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = LoadRow(a[s][qi + i * 16]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const GemmH16 weight = LoadRow(b[s][wi + j * 16]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[j][i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q[i], weight, acc[j][i]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    StoreRow(a[s ^ 1][tid], xf);
    StoreRow(b[s ^ 1][tid], wf);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = col + wi + j * 16;
    const float add = bias ? bias[c] : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int t = row + (wave >> 1) * 64 + i * 16 + z * 2 + (lane >> 4);
        if (t < rows) y[size_t(t) * cols + c] = acc[j][i][z] + add;
      }
    }
  }
}
}  // namespace vision

// With x_packed, the scratch starts with the packed copy of x that the last call with the same x, rows, cols, width and
// scratch left there.
inline void LaunchGlm5NextVisionDense(const float* w, const float* bias, const float* x, int rows,
                                      int cols, int width, float* y, hipStream_t stream,
                                      float* scratch = nullptr, size_t capacity = 0, bool x_packed = false) {
  if (rows >= 16 && cols % 128 == 0 && width % 8 == 0) {
    const dim3 grid(cols / 128, (rows + 127) / 128);
    const size_t x_tiles = size_t(rows) * (width / 16), w_tiles = size_t(cols) * (width / 16);
    if (scratch && width % 16 == 0 && x_tiles + w_tiles <= capacity / sizeof(GemmH16) &&
        x_tiles <= UINT32_MAX && w_tiles <= UINT32_MAX && !NumericsExact()) {
      auto* xp = reinterpret_cast<GemmH16*>(scratch);
      auto* wp = xp + x_tiles;
      if (!x_packed) vision::PackDense<<<(x_tiles + 255) / 256, 256, 0, stream>>>(x, rows, width, xp);
      HIP_OK(hipGetLastError());
      vision::PackDense<<<(w_tiles + 255) / 256, 256, 0, stream>>>(w, cols, width, wp);
      HIP_OK(hipGetLastError());
      vision::DensePacked<<<grid, 128, 0, stream>>>(wp, bias, xp, rows, cols, width, y);
    } else {
      vision::DenseFp32<<<grid, 256, 0, stream>>>(w, bias, x, rows, cols, width, y);
    }
  } else {
    Glm5NextLinearBiasKernel<<<dim3((cols + 7) / 8, rows), 256, 0, stream>>>(w, bias, x, rows, cols, width, y);
  }
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::glm5next
