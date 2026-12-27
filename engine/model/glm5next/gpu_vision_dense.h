// Vision-only GEMMs. The checkpoint stores BF16 weights as FP32 on the device.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "gpu_moe_kernels.h"

namespace crucible::glm5next {
namespace vision {
using F4 = float __attribute__((ext_vector_type(4)));
using H4 = _Float16 __attribute__((ext_vector_type(4)));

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

// As in HalfGemmOutBody, one wave covers 64 x 64 outputs. Load FP32 rows
// directly so neither weights nor activations need a persistent half copy.
__global__ void __launch_bounds__(128) DenseWmma(const float* __restrict__ w, const float* bias,
                                                const float* __restrict__ x, int rows, int cols, int width,
                                                float* __restrict__ y) {
  __shared__ GemmH16 a[2][128], b[2][128];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128;
  const int r = tid >> 2, d = (tid & 3) * 4;
  const int qi = (wave >> 1) * 64 + (lane & 15), wi = (wave & 1) * 64 + (lane & 15);
  auto load = [&](int offset, H4 (&xf)[4], H4 (&wf)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = min(row + r + i * 32, rows - 1);
      const int c = col + r + i * 32;
      xf[i] = __builtin_convertvector(*reinterpret_cast<const F4*>(x + size_t(t) * width + offset + d), H4);
      wf[i] = __builtin_convertvector(*reinterpret_cast<const F4*>(w + size_t(c) * width + offset + d), H4);
    }
  };
  auto put = [&](int s, const H4 (&xf)[4], const H4 (&wf)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reinterpret_cast<H4*>(a[s])[tid + i * 128] = xf[i];
      reinterpret_cast<H4*>(b[s])[tid + i * 128] = wf[i];
    }
  };
  GemmF8 acc[4][4] = {};
  H4 xf[4], wf[4];
  load(0, xf, wf);
  put(0, xf, wf);
#pragma nounroll
  for (int k = 0; k < width; k += 16) {
    const int s = (k >> 4) & 1;
    load(min(k + 16, width - 16), xf, wf);
    GemmGroupSync();
    GemmH16 q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = a[s][qi + i * 16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const GemmH16 weight = b[s][wi + j * 16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[j][i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q[i], weight, acc[j][i]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    put(s ^ 1, xf, wf);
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

inline void LaunchGlm5NextVisionDense(const float* w, const float* bias, const float* x, int rows,
                                      int cols, int width, float* y, hipStream_t stream, bool force_fp32 = false) {
  if (rows >= 16 && cols % 128 == 0 && width % 8 == 0) {
    const dim3 grid(cols / 128, (rows + 127) / 128);
    if (!force_fp32 && width % 16 == 0 && !NumericsExact()) {
      vision::DenseWmma<<<grid, 128, 0, stream>>>(w, bias, x, rows, cols, width, y);
    } else {
      vision::DenseFp32<<<grid, 256, 0, stream>>>(w, bias, x, rows, cols, width, y);
    }
  } else {
    Glm5NextLinearBiasKernel<<<dim3((cols + 7) / 8, rows), 256, 0, stream>>>(w, bias, x, rows, cols, width, y);
  }
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::glm5next
