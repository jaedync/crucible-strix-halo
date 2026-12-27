#pragma once
#include "gpu_mla_dsa_kernels.h"
#include "../../gfx1151/fp16_clamp.h"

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

// Transpose MLA q [rows, nh, W] (row-major) -> [nh, rows, W] (head-major) with uint4 copies.
// Grid: (nh, ceil(rows / 16)), Block: 256 threads. Each block moves 16 rows of one head.
template <int W>
__global__ void __launch_bounds__(256)
Glm5NextTransposeHeadMajorKernel(const __half* __restrict__ src, __half* __restrict__ dst, int rows, int nh) {
  const int h = static_cast<int>(blockIdx.x);
  const int row0 = static_cast<int>(blockIdx.y) * 16;
  if (h >= nh || row0 >= rows) return;
  constexpr int kChunksPerRow = W / 8;
  constexpr int kTotalChunks = 16 * kChunksPerRow;
  const int tid = static_cast<int>(threadIdx.x);
  for (int c = tid; c < kTotalChunks; c += 256) {
    const int r = c / kChunksPerRow;
    const int cc = c - r * kChunksPerRow;
    const int row = row0 + r;
    if (row >= rows) continue;
    const size_t so = (static_cast<size_t>(row) * nh + h) * W + cc * 8;
    const size_t dof = (static_cast<size_t>(h) * rows + row) * W + cc * 8;
    *reinterpret_cast<uint4*>(dst + dof) = *reinterpret_cast<const uint4*>(src + so);
  }
}

inline void LaunchMlaTransposeHeadMajor256(const __half* x, __half* dst, int rows, int nh, hipStream_t stream) {
  hipLaunchKernelGGL((Glm5NextTransposeHeadMajorKernel<256>), dim3(static_cast<unsigned>(nh),
                                                                   static_cast<unsigned>((rows + 15) / 16)),
                     dim3(256), 0, stream, x, dst, rows, nh);
}

inline void LaunchMlaTransposeHeadMajor512(const __half* x, __half* dst, int rows, int nh, hipStream_t stream) {
  hipLaunchKernelGGL((Glm5NextTransposeHeadMajorKernel<512>), dim3(static_cast<unsigned>(nh),
                                                                   static_cast<unsigned>((rows + 15) / 16)),
                     dim3(256), 0, stream, x, dst, rows, nh);
}

// Head-major-input variant of the Absorb full projection. x is [nh, rows, Dq] with rows = gridDim.y * 128;
// bound checks make it valid for arbitrary sub-chunk row counts. Reads each row contiguously, avoiding the
// 32 KiB row-stride TLB thrash of the row-major layout. Bit-exact with Glm5NextPrefillProjectionKernel<Absorb,...>.
template <int M, int N, int K, int BK, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
Glm5NextPrefillAbsorbHeadMajorKernel(const __half* __restrict__ x, Glm5NextProjectionMatrices b, int rows) {
#if defined(__HIP_DEVICE_COMPILE__)
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr int Threads = WM * WN * 32, RM = M / WM / 16, RN = N / WN / 16;
  constexpr int LA = M * BK / (8 * Threads), LB = N * BK / (8 * Threads);
  constexpr int SW = N + 8, SX = BK + 8, D = 512;
  alignas(16) __shared__ _Float16 sx[M * SX];
  alignas(16) __shared__ _Float16 sw[BK * SW];
  const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 15;
  const int t = static_cast<int>(blockIdx.y) * M, n = static_cast<int>(blockIdx.x) * N;
  const int h = static_cast<int>(blockIdx.z);
  const int i = (wave / WN) * RM * 16 + lane, j = (wave % WN) * RN * 16 + lane;
  using Pack = unsigned __attribute__((ext_vector_type(4)));
  Pack ax[LA], bw[LB];
  F8 acc[RM][RN] = {};
  auto fetch = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8, row = t + a / BK, k = kb + a % BK;
      ax[r] = (row < rows) ? *reinterpret_cast<const Pack*>(x + (static_cast<size_t>(h) * rows + row) * K + k)
                           : Pack{};
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      const int a = (tid + r * Threads) * 8;
      bw[r] = *reinterpret_cast<const Pack*>(b.w[0] + (h * K + kb + a / N) * D + n + a % N);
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
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sw + a / N * SW + a % N) = bw[r];
    }
    __syncthreads();
    if (kb + BK < K) fetch(kb + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      H16 av[RM], bv[RN];
#pragma unroll
      for (int r = 0; r < RM; r++) __builtin_memcpy(&av[r], sx + (i + 16 * r) * SX + kk, 32);
#pragma unroll
      for (int c = 0; c < RN; c++) {
#pragma unroll
        for (int z = 0; z < 16; z++) bv[c][z] = sw[(kk + z) * SW + j + c * 16];
      }
#pragma unroll
      for (int r = 0; r < RM; r++)
#pragma unroll
        for (int c = 0; c < RN; c++) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[r], bv[c], acc[r][c]);
    }
  }
#pragma unroll
  for (int c = 0; c < RN; c++) {
    const int col = n + j + c * 16;
#pragma unroll
    for (int r = 0; r < RM; r++) {
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const int row = t + i - lane + r * 16 + ((tid >> 4) & 1) + 2 * z;
        if (row < rows)
          reinterpret_cast<uint16_t*>(b.out[0])[static_cast<size_t>(row) * 64 * D + static_cast<size_t>(h) * D + col] =
              DsaF32ToBf16(acc[r][c][z]);
      }
    }
  }
#endif
}

inline void LaunchMlaAbsorbHeadMajorFull(const __half* x_hm, const __half* w, int rows, uint16_t* dst,
                                         hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w}, {reinterpret_cast<float*>(dst)}, {512}};
  const dim3 grid(4u, static_cast<unsigned>((rows + 127) / 128), 64u);
  hipLaunchKernelGGL((Glm5NextPrefillAbsorbHeadMajorKernel<128, 128, 256, 32, 2, 4>), grid, dim3(256), 0, stream,
                     x_hm, b, rows);
}

// Head-major-input Value (unabsorb) full projection: x is [nh, rows, R=512] FP16, weight is
// [nh, Dv=256, R=512] FP16, output is row-major FP32 [rows, nh, Dv]. Bound checks make it valid
// for arbitrary sub-chunk row counts; bit-exact with the fallback and full kernels.
template <int M, int N, int K, int BK, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
Glm5NextPrefillValueHeadMajorKernel(const __half* __restrict__ x, Glm5NextProjectionMatrices b, int rows) {
#if defined(__HIP_DEVICE_COMPILE__)
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr int Threads = WM * WN * 32, RM = M / WM / 16, RN = N / WN / 16;
  constexpr int LA = M * BK / (8 * Threads), LB = N * BK / (8 * Threads);
  constexpr int SW = BK + 8, SX = BK + 8, D = 256;
  alignas(16) __shared__ _Float16 sx[M * SX];
  alignas(16) __shared__ _Float16 sw[N * SW];
  const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 15;
  const int t = static_cast<int>(blockIdx.y) * M, n = static_cast<int>(blockIdx.x) * N;
  const int h = static_cast<int>(blockIdx.z);
  const int i = (wave / WN) * RM * 16 + lane, j = (wave % WN) * RN * 16 + lane;
  using Pack = unsigned __attribute__((ext_vector_type(4)));
  Pack ax[LA], bw[LB];
  F8 acc[RM][RN] = {};
  auto fetch = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8, row = t + a / BK, k = kb + a % BK;
      ax[r] = (row < rows) ? *reinterpret_cast<const Pack*>(x + (static_cast<size_t>(h) * rows + row) * K + k)
                           : Pack{};
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      const int a = (tid + r * Threads) * 8;
      const int col = n + a / BK;
      bw[r] = *reinterpret_cast<const Pack*>(b.w[0] + (static_cast<size_t>(h) * D + col) * K + kb + a % BK);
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
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sw + a / BK * SW + a % BK) = bw[r];
    }
    __syncthreads();
    if (kb + BK < K) fetch(kb + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      H16 av[RM], bv[RN];
#pragma unroll
      for (int r = 0; r < RM; r++) __builtin_memcpy(&av[r], sx + (i + 16 * r) * SX + kk, 32);
#pragma unroll
      for (int c = 0; c < RN; c++) __builtin_memcpy(&bv[c], sw + (j + c * 16) * SW + kk, 32);
#pragma unroll
      for (int r = 0; r < RM; r++)
#pragma unroll
        for (int c = 0; c < RN; c++) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[r], bv[c], acc[r][c]);
    }
  }
#pragma unroll
  for (int c = 0; c < RN; c++) {
    const int col = n + j + c * 16;
#pragma unroll
    for (int r = 0; r < RM; r++) {
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const int row = t + i - lane + r * 16 + ((tid >> 4) & 1) + 2 * z;
        if (row < rows)
          b.out[0][static_cast<size_t>(row) * 64 * D + static_cast<size_t>(h) * D + col] = acc[r][c][z];
      }
    }
  }
#endif
}

inline void LaunchMlaValueHeadMajorFull(const __half* x_hm, const __half* w, int rows, float* dst,
                                        hipStream_t stream) {
  Glm5NextProjectionMatrices b{{w}, {dst}, {256}};
  const dim3 grid(2u, static_cast<unsigned>((rows + 127) / 128), 64u);
  hipLaunchKernelGGL((Glm5NextPrefillValueHeadMajorKernel<128, 128, 512, 64, 2, 4>), grid, dim3(256), 0, stream,
                     x_hm, b, rows);
}

// F16 prefill MLA absorb dispatch: head-major scratch reuses o_lat (capacity mla_prefill_chunk * nh * R * 2
// >= rows * nh * Dq * 2), then full tile, then the general WMMA fallback.
inline void LaunchMlaAbsorbF16Prefill(const __half* q, const __half* w, int rows, int nh, int Dq, uint16_t* dst,
                                      __half* head_major, int head_major_rows, hipStream_t stream) {
  if (Dq == 256 && rows >= 128 && head_major_rows >= rows && head_major != nullptr) {
    LaunchMlaTransposeHeadMajor256(q, head_major, rows, nh, stream);
    LaunchMlaAbsorbHeadMajorFull(head_major, w, rows, dst, stream);
  } else if (Dq == 256 && Glm5NextFullProjectionRows(rows)) {
    LaunchMlaAbsorbFull(q, w, rows, dst, stream);
  } else {
    const dim3 grid(4u, static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>(nh));
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<true>, grid, dim3(256), 0, stream, q, w, rows, nh, Dq, 512,
                       dst);
  }
}

// F16 prefill MLA value dispatch: transpose o_lat into the dead q_abs scratch for head-major full tiles.
inline void LaunchMlaValueF16Prefill(const __half* x, const __half* w, int rows, int nh, int Dv, float* dst,
                                     __half* head_major, int head_major_rows, hipStream_t stream) {
  if (Dv == 256 && rows >= 128 && head_major_rows >= rows && head_major != nullptr) {
    LaunchMlaTransposeHeadMajor512(x, head_major, rows, nh, stream);
    LaunchMlaValueHeadMajorFull(head_major, w, rows, dst, stream);
  } else if (Dv == 256 && Glm5NextFullProjectionRows(rows)) {
    LaunchMlaValueFull(x, w, rows, dst, stream);
  } else {
    const dim3 grid(static_cast<unsigned>(Dv / 128), static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>(nh));
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, grid, dim3(256), 0, stream, x, w, rows, nh, Dv, 512, dst);
  }
}

// Bounded-row wide Triple projection (64x320 tile) for arbitrary chunk lengths; bit-exact with the
// fallback triple kernel because both accumulate 16-K chunks in ascending K order.
__global__ void __launch_bounds__(512)
Glm5NextTripleRowsKernel(const float* __restrict__ x, Glm5NextProjectionMatrices b, int rows) {
#if defined(__HIP_DEVICE_COMPILE__)
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr int M = 64, N = 320, K = 4096, BK = 64, WM = 4, WN = 4;
  constexpr int Threads = WM * WN * 32, RM = M / WM / 16, RN = N / WN / 16;
  constexpr int LA = M * BK / (8 * Threads), LB = N * BK / (8 * Threads);
  constexpr int SW = BK + 8, SX = BK + 8;
  alignas(16) __shared__ _Float16 sx[M * SX];
  alignas(16) __shared__ _Float16 sw[N * SW];
  const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 15;
  const int t = static_cast<int>(blockIdx.y) * M, n = static_cast<int>(blockIdx.x) * N;
  const int i = (wave / WN) * RM * 16 + lane, j = (wave % WN) * RN * 16 + lane;
  using Pack = unsigned __attribute__((ext_vector_type(4)));
  Pack ax[LA], bw[LB];
  F8 acc[RM][RN] = {};
  auto group = [&](int col) { return int(col >= b.width[0]) + int(col >= b.width[0] + b.width[1]); };
  auto local = [&](int col, int g) { return col - (g ? b.width[0] : 0) - (g == 2 ? b.width[1] : 0); };
  auto fetch = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8, row = t + a / BK, k = kb + a % BK;
      if (row < rows) {
        const float* f = x + static_cast<size_t>(row) * K + k;
        const float4 lo = *reinterpret_cast<const float4*>(f), hi = *reinterpret_cast<const float4*>(f + 4);
        __half2 v[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w), __floats2half2_rn(hi.x, hi.y),
                        __floats2half2_rn(hi.z, hi.w)};
        ax[r] = __builtin_bit_cast(Pack, v);
      } else {
        ax[r] = Pack{};
      }
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      const int a = (tid + r * Threads) * 8;
      const int col = n + a / BK, g = group(col), c = local(col, g);
      const __half* row = (g == 0 ? b.w[0] : g == 1 ? b.w[1] : b.w[2]);
      const int width = (g == 0 ? b.width[0] : g == 1 ? b.width[1] : b.width[2]);
      bw[r] = (c < width) ? *reinterpret_cast<const Pack*>(row + (static_cast<size_t>(c)) * K + kb + a % BK) : Pack{};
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
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sw + a / BK * SW + a % BK) = bw[r];
    }
    __syncthreads();
    if (kb + BK < K) fetch(kb + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      H16 av[RM], bv[RN];
#pragma unroll
      for (int r = 0; r < RM; r++) __builtin_memcpy(&av[r], sx + (i + 16 * r) * SX + kk, 32);
#pragma unroll
      for (int c = 0; c < RN; c++) __builtin_memcpy(&bv[c], sw + (j + c * 16) * SW + kk, 32);
#pragma unroll
      for (int r = 0; r < RM; r++)
#pragma unroll
        for (int c = 0; c < RN; c++) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[r], bv[c], acc[r][c]);
    }
  }
#pragma unroll
  for (int c = 0; c < RN; c++) {
    const int col = n + j + c * 16, g = group(col), oc = local(col, g);
    const int width = (g == 0 ? b.width[0] : g == 1 ? b.width[1] : b.width[2]);
    if (oc < width) {
#pragma unroll
      for (int r = 0; r < RM; r++) {
#pragma unroll
        for (int z = 0; z < 8; z++) {
          const int row = t + i - lane + r * 16 + ((tid >> 4) & 1) + 2 * z;
          if (row < rows)
            (g == 0 ? b.out[0] : g == 1 ? b.out[1] : b.out[2])[static_cast<size_t>(row) * width + oc] = acc[r][c][z];
        }
      }
    }
  }
#endif
}

inline void LaunchTripleRows(const float* x, const __half* w0, const __half* w1, const __half* w2, int rows,
                             int first_width, float* out0, float* out1, float* out2, hipStream_t stream) {
  if (first_width < 0 || first_width > 64)
    throw std::invalid_argument("glm5_next: TripleRows first_width must be 0..64");
  Glm5NextProjectionMatrices b{{w0, w1, w2}, {out0, out1, out2}, {first_width, 128, 128}};
  const dim3 grid(1u, static_cast<unsigned>((rows + 63) / 64), 1u);
  hipLaunchKernelGGL(Glm5NextTripleRowsKernel, grid, dim3(512), 0, stream, x, b, rows);
}

// Bounded-row Router full projection (M=32, N=160, K=4096, BK=64, 2x2 waves): same FP16 WMMA
// accumulation order as Glm5NextLinearF16WmmaKernel so arbitrary chunk lengths avoid the slow
// router fallback with bit-identical logits.
__global__ void __launch_bounds__(128)
Glm5NextRouterRowsKernel(const float* __restrict__ x, const __half* __restrict__ w, int rows,
                         float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr int M = 32, N = 160, K = 4096, BK = 64, WM = 2, WN = 2;
  constexpr int Threads = WM * WN * 32, RM = M / WM / 16, RN = N / WN / 16;
  constexpr int LA = M * BK / (8 * Threads), LB = N * BK / (8 * Threads);
  constexpr int SW = BK + 8, SX = BK + 8, OutDim = 288;
  alignas(16) __shared__ _Float16 sx[M * SX];
  alignas(16) __shared__ _Float16 sw[N * SW];
  const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 15;
  const int t = static_cast<int>(blockIdx.y) * M, n = static_cast<int>(blockIdx.x) * N;
  const int i = (wave / WN) * RM * 16 + lane, j = (wave % WN) * RN * 16 + lane;
  using Pack = unsigned __attribute__((ext_vector_type(4)));
  Pack ax[LA], bw[LB];
  F8 acc[RM][RN] = {};
  auto fetch = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < LA; r++) {
      const int a = (tid + r * Threads) * 8, row = t + a / BK, k = kb + a % BK;
      if (row < rows) {
        const float* f = x + static_cast<size_t>(row) * K + k;
        const float4 lo = *reinterpret_cast<const float4*>(f), hi = *reinterpret_cast<const float4*>(f + 4);
        __half2 v[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w), __floats2half2_rn(hi.x, hi.y),
                        __floats2half2_rn(hi.z, hi.w)};
        ax[r] = __builtin_bit_cast(Pack, v);
      } else {
        ax[r] = Pack{};
      }
    }
#pragma unroll
    for (int r = 0; r < LB; r++) {
      const int a = (tid + r * Threads) * 8;
      const int col = n + a / BK;
      bw[r] = (col < OutDim) ? *reinterpret_cast<const Pack*>(w + static_cast<size_t>(col) * K + kb + a % BK) : Pack{};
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
      const int a = (tid + r * Threads) * 8;
      *reinterpret_cast<Pack*>(sw + a / BK * SW + a % BK) = bw[r];
    }
    __syncthreads();
    if (kb + BK < K) fetch(kb + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      H16 av[RM], bv[RN];
#pragma unroll
      for (int r = 0; r < RM; r++) __builtin_memcpy(&av[r], sx + (i + 16 * r) * SX + kk, 32);
#pragma unroll
      for (int c = 0; c < RN; c++) __builtin_memcpy(&bv[c], sw + (j + c * 16) * SW + kk, 32);
#pragma unroll
      for (int r = 0; r < RM; r++)
#pragma unroll
        for (int c = 0; c < RN; c++) acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[r], bv[c], acc[r][c]);
    }
  }
#pragma unroll
  for (int c = 0; c < RN; c++) {
    const int col = n + j + c * 16;
    if (col < OutDim) {
#pragma unroll
      for (int r = 0; r < RM; r++) {
#pragma unroll
        for (int z = 0; z < 8; z++) {
          const int row = t + i - lane + r * 16 + ((tid >> 4) & 1) + 2 * z;
          if (row < rows) out[static_cast<size_t>(row) * OutDim + col] = acc[r][c][z];
        }
      }
    }
  }
#endif
}

inline void LaunchRouterRows(const float* x, const __half* w, int rows, float* dst, hipStream_t stream) {
  const dim3 grid(2u, static_cast<unsigned>((rows + 31) / 32), 1u);
  hipLaunchKernelGGL(Glm5NextRouterRowsKernel, grid, dim3(128), 0, stream, x, w, rows, dst);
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

// Glm5NextLinearF16WmmaKernel is defined in gpu_moe_kernels.h so gpu_exl3_kernels.h can dispatch dense F16 WMMA directly.
// Clamped FP16-output variant of Glm5NextLinearF16WmmaKernel (halves KDA g_b DRAM write+read bandwidth!).
// Grid: (ceil(out_dim / 128), ceil(T / 64)), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextLinearF16WmmaOutF16Kernel(
    const __half* __restrict__ w_f16_oxi, const float* __restrict__ x_txi,
    int T, int out_dim, int in_dim, __half* __restrict__ out_f16_txo) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  if (o0 >= out_dim || t0 >= T || in_dim <= 0 || (in_dim & 15) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  alignas(16) __shared__ _Float16 s_x[64 * 16];
  alignas(16) __shared__ _Float16 s_w[128 * 16];

  F32x8 acc[4] = {};
#pragma nounroll
  for (int kb = 0; kb < in_dim; kb += 16) {
    {
      const int r = tid >> 2;
      const int k4 = (tid & 3) << 2;
      const int tg = t0 + r;
      if (tg < T) {
        const float4 xv = *reinterpret_cast<const float4*>(x_txi + static_cast<size_t>(tg) * static_cast<size_t>(in_dim) + kb + k4);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                  *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(0u, 0u);
      }
    }
    {
      const int c = tid >> 1;
      const int k8 = (tid & 1) << 3;
      const int og = o0 + c;
      if (og < out_dim) {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) =
            *reinterpret_cast<const uint4*>(w_f16_oxi + static_cast<size_t>(og) * static_cast<size_t>(in_dim) + kb + k8);
      } else {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    F16x16 b;
    const int wc = warp * 16 + col16;
    {
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wc * 16]);
      bp[0] = sw4[0];
      bp[1] = sw4[1];
    }
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[(rm * 16 + col16) * 16]);
      ap[0] = sx4[0];
      ap[1] = sx4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int col = o0 + warp * 16 + col16;
  if (col < out_dim) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = t0 + rm * 16 + row0 + 2 * z;
        if (r < T) {
          out_f16_txo[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(col)] =
              __float2half_rn(crucible::ClampFp16Range(acc[rm][z]));
        }
      }
    }
  }
#endif
}

// Fused KDA f_b 8-wave FP16 WMMA (64x128 tile) + log_decay epilogue for T >= 32 prefill: eliminates 34 KdaLogDecay
// launches AND 4.56 GB of ws.kda_f DRAM traffic! Grid: (ceil(kw/128), ceil(T/64)), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaFbLogDecayWmmaKernel(
    const __half* __restrict__ f_b_w_f16, const float* __restrict__ fa_txr,
    const float* __restrict__ a_log_nh, const float* __restrict__ dt_bias,
    int T, int f_rank, int n_heads, int head_dim, int dt_bias_per_head, float lower_bound,
    float* __restrict__ out_log_decay_txkw) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int kw = n_heads * head_dim;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  if (o0 >= kw || t0 >= T || f_rank <= 0 || (f_rank & 15) != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  alignas(16) __shared__ _Float16 s_x[64 * 16];
  alignas(16) __shared__ _Float16 s_w[128 * 16];

  F32x8 acc[4] = {};
#pragma nounroll
  for (int kb = 0; kb < f_rank; kb += 16) {
    {
      const int r = tid >> 2;
      const int k4 = (tid & 3) << 2;
      const int tg = t0 + r;
      if (tg < T) {
        const float4 xv = *reinterpret_cast<const float4*>(fa_txr + static_cast<size_t>(tg) * static_cast<size_t>(f_rank) + kb + k4);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                  *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_x[r * 16 + k4]) = make_uint2(0u, 0u);
      }
    }
    {
      const int c = tid >> 1;
      const int k8 = (tid & 1) << 3;
      const int og = o0 + c;
      if (og < kw) {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) =
            *reinterpret_cast<const uint4*>(f_b_w_f16 + static_cast<size_t>(og) * static_cast<size_t>(f_rank) + kb + k8);
      } else {
        *reinterpret_cast<uint4*>(&s_w[c * 16 + k8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    F16x16 b;
    const int wc = warp * 16 + col16;
    {
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wc * 16]);
      bp[0] = sw4[0];
      bp[1] = sw4[1];
    }
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sx4 = reinterpret_cast<const uint4*>(&s_x[(rm * 16 + col16) * 16]);
      ap[0] = sx4[0];
      ap[1] = sx4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int col = o0 + warp * 16 + col16;
  if (col < kw) {
    const int h = col / head_dim;
    const float a = expf(a_log_nh[h]);
    const float bias_v = dt_bias ? (dt_bias_per_head ? dt_bias[h] : dt_bias[col]) : 0.0f;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = t0 + rm * 16 + row0 + 2 * z;
        if (r < T) {
          const float g = acc[rm][z] + bias_v;
          float lg;
          if (lower_bound < 0.0f) {
            lg = lower_bound / (1.0f + expf(-(a * g)));
          } else {
            const float sp = (g > 20.0f) ? g : ((g < -20.0f) ? expf(g) : log1pf(expf(g)));
            lg = -a * sp;
          }
          out_log_decay_txkw[static_cast<size_t>(r) * static_cast<size_t>(kw) + static_cast<size_t>(col)] = lg;
        }
      }
    }
  }
#endif
}

}  // namespace crucible::glm5next
