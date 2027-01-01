// Query absorption for the split-K sparse MLA decode and verify pass (T = 1..16).
#pragma once

#include "gpu_mla_dsa_kernels.h"

namespace crucible::glm5next {

// Stage 1: 2 half-R blocks per head, F16 W_uk absorb -> BF16 q_abs[B, nh, 512].
// Reads W_uk ONCE across all B_act tokens. Up to 8 tokens, a thread owns two adjacent columns. With 16 tokens, the
// additions limit the speed, and one column per thread is faster. Grid: (nh, 2). SCRATCH=0.
template <int B_CAP>
inline constexpr int kGlm5AbsorbQThreads = B_CAP <= 8 ? 128 : 256;

template <int B_CAP>
__global__ void __launch_bounds__(kGlm5AbsorbQThreads<B_CAP>) Glm5NextMlaAbsorbQDecodeBf16Kernel(
    const float* __restrict__ q_bxnhxd, const __half* __restrict__ w_uk_hxDxR,
    int B_act, int n_heads, int qk_dim, uint16_t* __restrict__ out_qabs_bf16_bxnhx512) {
  static_assert(B_CAP == 1 || B_CAP == 4 || B_CAP == 8 || B_CAP == 16);
  constexpr int R = 512;
  const int h = static_cast<int>(blockIdx.x);
  const int half_r = static_cast<int>(blockIdx.y);  // 0 -> cols 0..255, 1 -> cols 256..511
  if (h >= n_heads || half_r >= 2 || B_act <= 0 || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = kGlm5AbsorbQThreads<B_CAP>, kCols = 256 / kThreads;
  const int col = half_r * 256 + tid * kCols;
  const size_t q_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(qk_dim);

  alignas(16) __shared__ float s_q[B_CAP * kMlaMaxHeadDim];  // <= 16 KiB at B_CAP=16 -> 3 WGs/CU!
  for (int b = 0; b < B_act; ++b) {
    const float* q = q_bxnhxd + static_cast<size_t>(b) * q_row_stride + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
    for (int d = tid; d < qk_dim; d += kThreads) s_q[b * kMlaMaxHeadDim + d] = q[d];
  }
  __syncthreads();

  struct Weights {
    __half v[kCols];
  };
  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(R) + col;
  float acc[B_CAP][kCols] = {};

  // The weight rows of the next step load while the lanes add the rows of this step.
  constexpr int kStep = 4;
  Weights next[kStep] = {};
  auto fetch = [&](int d) {
#pragma unroll
    for (int i = 0; i < kStep; ++i) {
      if (d + i < qk_dim) {
        __builtin_memcpy(&next[i], __builtin_assume_aligned(wuk + static_cast<size_t>(d + i) * R, 2 * kCols),
                         sizeof(Weights));
      }
    }
  };
  fetch(0);
  for (int d = 0; d < qk_dim; d += kStep) {
    float w[kStep][kCols];
#pragma unroll
    for (int i = 0; i < kStep * kCols; ++i) w[i / kCols][i % kCols] = __half2float(next[i / kCols].v[i % kCols]);
    fetch(d + kStep);
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) {
      if (b >= B_act) break;
#pragma unroll
      for (int i = 0; i < kStep; ++i) {
        if (d + i < qk_dim) {
          const float q = s_q[b * kMlaMaxHeadDim + d + i];
#pragma unroll
          for (int c = 0; c < kCols; ++c) acc[b][c] = fmaf(q, w[i][c], acc[b][c]);
        }
      }
    }
  }

#pragma unroll
  for (int b = 0; b < B_CAP; ++b) {
    if (b < B_act) {
      const size_t row = (static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * R;
      if constexpr (kCols == 2) {
        *reinterpret_cast<ushort2*>(out_qabs_bf16_bxnhx512 + row + col) =
            make_ushort2(DsaF32ToBf16(acc[b][0]), DsaF32ToBf16(acc[b][1]));
      } else {
        out_qabs_bf16_bxnhx512[row + col] = DsaF32ToBf16(acc[b][0]);
      }
    }
  }
}

}  // namespace crucible::glm5next
