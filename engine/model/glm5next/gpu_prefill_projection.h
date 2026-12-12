#pragma once
#include "gpu_mla_dsa_kernels.h"

// Full tiles preserve the increasing K order of the 16-wide WMMA reductions.
// Only the query weight has contiguous output columns. The other weights store K contiguously.
namespace crucible::glm5next {
// A complete row tile avoids padding and leaves short prompts and decode on the general path.
inline bool Glm5NextFullProjectionRows(int rows) {
  return rows >= 256 && rows <= 4096 && rows % 128 == 0;
}

enum class Glm5NextProjection { Absorb, Value, Router, Triple };
struct Glm5NextProjectionMatrices {
  const __half* w[3];
  float* out[3];
  int width[3];
};
template <Glm5NextProjection P, int M, int N, int K, int BK, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
    Glm5NextPrefillProjectionKernel(const void* __restrict__ x, Glm5NextProjectionMatrices b) {
#if defined(__HIP_DEVICE_COMPILE__)
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr bool Q = P == Glm5NextProjection::Absorb, Mat = Q || P == Glm5NextProjection::Value;
  constexpr int Threads = WM * WN * 32, RM = M / WM / 16, RN = N / WN / 16;
  constexpr int LA = M * BK / (8 * Threads), LB = N * BK / (8 * Threads);
  // A 16-byte pad shifts successive rows into different LDS banks.
  constexpr int SW = Q ? N + 8 : BK + 8, SX = BK + 8, D = Q ? 512 : 256;
  static_assert(M % (WM * 16) == 0 && N % (WN * 16) == 0 && LA * 8 * Threads == M * BK && LB * 8 * Threads == N * BK);
  static_assert(K % BK == 0 && BK % 16 == 0);
  alignas(16) __shared__ _Float16 sx[M * SX];
  alignas(16) __shared__ _Float16 sw[Q ? BK * SW : N * SW];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 15;
  const int t = blockIdx.y * M, n = blockIdx.x * N, h = blockIdx.z;
  const int i = (wave / WN) * RM * 16 + lane, j = (wave % WN) * RN * 16 + lane;
  using Pack = unsigned __attribute__((ext_vector_type(4)));
  Pack ax[LA], bw[LB];
  F8 acc[RM][RN] = {};
  // The three small projections share the input, but have separate weights and outputs.
  auto group = [&](int col) {
    return P == Glm5NextProjection::Triple ? int(col >= b.width[0]) + int(col >= b.width[0] + b.width[1]) : 0;
  };
  auto local = [&](int col, int g) { return col - (g ? b.width[0] : 0) - (g == 2 ? b.width[1] : 0); };
  auto fetch = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8, row = t + a / BK, k = kb + a % BK;
      if constexpr (Mat) {
        ax[r] = *reinterpret_cast<const Pack*>(static_cast<const __half*>(x) + (row * 64 + h) * K + k);
      } else {
        const float* f = static_cast<const float*>(x) + row * K + k;
        const float4 lo = *reinterpret_cast<const float4*>(f), hi = *reinterpret_cast<const float4*>(f + 4);
        __half2 v[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w), __floats2half2_rn(hi.x, hi.y),
                        __floats2half2_rn(hi.z, hi.w)};
        ax[r] = __builtin_bit_cast(Pack, v);
      }
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      const int a = (tid + r * Threads) * 8;
      if constexpr (Q)
        bw[r] = *reinterpret_cast<const Pack*>(b.w[0] + (h * K + kb + a / N) * D + n + a % N);
      else {
        const int col = n + a / BK, g = group(col), c = local(col, g);
        const __half* row = (g == 0 ? b.w[0] : g == 1 ? b.w[1] : b.w[2]);
        bw[r] = (Mat || c < (g == 0   ? b.width[0]
                             : g == 1 ? b.width[1]
                                      : b.width[2]))
                    ? *reinterpret_cast<const Pack*>(row + (h * D + c) * K + kb + a % BK)
                    : Pack{};
      }
    }
  };
  fetch(0);
#pragma nounroll
  for (int kb = 0; kb < K; kb += BK) {
    __syncthreads();
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sx + a / BK * SX + a % BK) = ax[r];
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      constexpr int s = Q ? N : BK;
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sw + a / s * SW + a % s) = bw[r];
    }
    __syncthreads();
    // Read the next tile while the current tile is in LDS.
    if (kb + BK < K) fetch(kb + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      H16 av[RM], bv[RN];
#pragma unroll
      for (int r = 0; r < RM; r++) __builtin_memcpy(&av[r], sx + (i + 16 * r) * SX + kk, 32);
#pragma unroll
      for (int c = 0; c < RN; c++) {
        if constexpr (Q) {
#pragma unroll
          for (int z = 0; z < 16; z++) bv[c][z] = sw[(kk + z) * SW + j + c * 16];
        } else
          __builtin_memcpy(&bv[c], sw + (j + c * 16) * SW + kk, 32);
      }
#pragma unroll
      for (int r = 0; r < RM; r++) {
#pragma unroll
        for (int c = 0; c < RN; c++) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[r], bv[c], acc[r][c]);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < RN; c++) {
    const int col = n + j + c * 16, g = group(col), oc = local(col, g);
    const int width = g == 0 ? b.width[0] : g == 1 ? b.width[1] : b.width[2];
    if (Mat || oc < width) {
#pragma unroll
      for (int r = 0; r < RM; r++) {
#pragma unroll
        for (int z = 0; z < 8; z++) {
          const int row = t + i - lane + r * 16 + ((tid >> 4) & 1) + 2 * z;
          if constexpr (Q)
            reinterpret_cast<uint16_t*>(b.out[0])[(row * 64 + h) * D + col] = DsaF32ToBf16(acc[r][c][z]);
          else if constexpr (Mat)
            b.out[0][(row * 64 + h) * D + col] = acc[r][c][z];
          else
            (g == 0 ? b.out[0] : g == 1 ? b.out[1] : b.out[2])[row * width + oc] = acc[r][c][z];
        }
      }
    }
  }
#endif
}

template <Glm5NextProjection P, int M, int N, int K, int BK, int WM, int WN>
inline void LaunchGlm5NextProjection(const void* x, Glm5NextProjectionMatrices b, int rows, hipStream_t stream) {
  constexpr bool heads = P == Glm5NextProjection::Absorb || P == Glm5NextProjection::Value;
  static_assert(128 % M == 0);
  static_assert(!heads || (P == Glm5NextProjection::Absorb ? 512 : 256) % N == 0);
  constexpr int head_width = P == Glm5NextProjection::Absorb ? 512 : 256;
  static_assert(K == (heads ? (P == Glm5NextProjection::Absorb ? 256 : 512) : 4096));
  const int width = heads ? head_width : b.width[0] + b.width[1] + b.width[2];
  const dim3 grid((width + N - 1) / N, rows / M, heads ? 64 : 1);
  hipLaunchKernelGGL((Glm5NextPrefillProjectionKernel<P, M, N, K, BK, WM, WN>), grid, dim3(WM * WN * 32), 0, stream, x,
                     b);
}

inline void LaunchMlaAbsorbFull(const __half* x, const __half* w, int rows, uint16_t* dst, hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w}, {reinterpret_cast<float*>(dst)}, {512}};
  LaunchGlm5NextProjection<Glm5NextProjection::Absorb, 128, 128, 256, 32, 2, 4>(x, b, rows, stream);
}

inline void LaunchMlaValueFull(const __half* x, const __half* w, int rows, float* dst, hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w}, {dst}, {256}};
  LaunchGlm5NextProjection<Glm5NextProjection::Value, 128, 128, 512, 64, 2, 4>(x, b, rows, stream);
}

inline void LaunchRouterFull(const float* x, const __half* w, int rows, float* dst, hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w}, {dst}, {288}};
  LaunchGlm5NextProjection<Glm5NextProjection::Router, 32, 160, 4096, 64, 2, 2>(x, b, rows, stream);
}

inline void LaunchTripleFull(const float* x, const __half* w0, const __half* w1, const __half* w2, int rows,
                             int first_width, float* out0, float* out1, float* out2, hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w0, w1, w2}, {out0, out1, out2}, {first_width, 128, 128}};
  LaunchGlm5NextProjection<Glm5NextProjection::Triple, 64, 160, 4096, 32, 2, 2>(x, b, rows, stream);
}

}  // namespace crucible::glm5next
