// Native gfx1151 GPU kernels and dispatchers for Qwen4-27B dense (qwen4 / qwen4_text):
// - QSA indexer prep/pool/score for idx_heads=16 and idx_dim=128 or 256 (FP32 default + CRUCIBLE_QSA_POOL_BF16)
// - GDN output gate dispatch (sigmoid vs silu) reusing GdnKernel and GdnLanesGate/GdnPrefillGate/GdnScanGate
// - Dense SwiGLU decode (R=1..8) and bulk prefill for decoupled EXL3 (K2..K8), BF16, and FP8 E4M3FN 128x128
//
// Designed for zero register spills on gfx1151 and zero ISA change on Flash-Next / Qwen4-35B-A3B.
#pragma once

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>
#include <vector>

#include "../exl3/exl3.h"
#include "../exl3/prefill_half.h"
#include "../exl3/prefill_linear.h"
#include "../gfx1151/common.h"
#include "../gfx1151/prefill_wmma.h"
#include "../model/flashnext/geometry.h"
#include "cache_storage.h"
#include "kernels/prefill_gdn.h"
#include "ops.h"
#include "qsa_long.h"
#include "qwen4_dense_ops.h"
#include "hc_int8.h"
#include "hc_wmma.h"
#include "qwen4_kernels.h"

namespace crucible::qwen4 {

#if !defined(MODULAR_SKIP_SHARED_GLOBALS)

// ---- Section A: QSA indexer prep, pool, and score (idx_heads=16, idx_dim=128/256) --------------

// Normalize and RoPE indexer queries [R][IdxHeads][IdxDim] in place and copy raw keys to ik_raw.
template <int IdxHeads, int IdxDim>
__global__ void __launch_bounds__(256) QsaDenseIdxPrepKernel(QsaArgs a) {
  static_assert(IdxHeads > 0 && (IdxDim == 128 || IdxDim == 256));
  constexpr int kIdxWidth = (IdxHeads + 1) * IdxDim;
  __shared__ float x[256], red[8];
  const int u = blockIdx.x, r = blockIdx.y, j = threadIdx.x, p = a.pos0 + r;
  if (r >= a.R) return;
  if (u < IdxHeads) {
    float* iq = a.idx + (size_t)r * kIdxWidth + (size_t)u * IdxDim;
    if (j < IdxDim) x[j] = iq[j];
    __syncthreads();
    CNormLds(x, IdxDim, a.iq_norm1, red);
    RopeAt(x, a.rope, a.mrope, p);
    if (j < IdxDim) iq[j] = x[j];
  } else if (u == IdxHeads && j < IdxDim && !QsaRawUsesChunk(a.c.raw_slots, a.R)) {
    a.c.ik_raw[QsaRawOffsetDim<IdxDim>(a.c.raw_slots, p, j)] =
        a.idx[(size_t)r * kIdxWidth + (size_t)IdxHeads * IdxDim + j];
  }
}

template <int IdxHeads, int IdxDim>
__device__ __forceinline__ float QsaDenseRawValue(const QsaArgs& a, int position, int dimension) {
  constexpr int kIdxWidth = (IdxHeads + 1) * IdxDim;
  if (QsaRawFromChunk(a.c.raw_slots, a.R, a.pos0, position))
    return a.idx[(size_t)(position - a.pos0) * kIdxWidth + (size_t)IdxHeads * IdxDim + dimension];
  return a.c.ik_raw[QsaRawOffsetDim<IdxDim>(a.c.raw_slots, position, dimension)];
}

// Pool closed 4-token blocks into ik_pool (FP32 default or BF16 when CRUCIBLE_QSA_POOL_BF16=1).
template <int IdxHeads, int IdxDim>
__global__ void __launch_bounds__(256) QsaDensePoolKernel(QsaArgs a) {
  static_assert(IdxHeads > 0 && (IdxDim == 128 || IdxDim == 256));
  __shared__ float x[256], red[8];
  const int b = a.pos0 / 4 + blockIdx.x, j = threadIdx.x;
  if (b >= (a.pos0 + a.R) / 4) return;
  if (j < IdxDim) {
    float m = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) m += QsaDenseRawValue<IdxHeads, IdxDim>(a, b * 4 + t, j);
    x[j] = RoundH(m * 0.25f);
  }
  __syncthreads();
  CNormLds(x, IdxDim, a.ik_norm1, red);
  RopeAt(x, a.rope, a.mrope, b * 4);
  if (j < IdxDim) QsaCachePoolStoreOf<kQsaPoolBf16, IdxDim>(a.c, b, j, x[j]);
}

// Retain trailing raw keys into the bounded ik_raw ring after a bulk chunk (raw_slots > 0, R > 8).
template <int IdxHeads, int IdxDim>
__global__ void __launch_bounds__(256) QsaDenseRetainRawKernel(QsaArgs a) {
  static_assert(IdxHeads > 0 && (IdxDim == 128 || IdxDim == 256));
  constexpr int kIdxWidth = (IdxHeads + 1) * IdxDim;
  const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
  const size_t keep = (size_t)min(a.R, a.c.raw_slots);
  if (i >= keep * (size_t)IdxDim) return;
  const int row = a.R - (int)keep + (int)(i / (size_t)IdxDim), dim = (int)(i % (size_t)IdxDim);
  a.c.ik_raw[QsaRawOffsetDim<IdxDim>(a.c.raw_slots, a.pos0 + row, dim)] =
      a.idx[(size_t)row * kIdxWidth + (size_t)IdxHeads * IdxDim + dim];
}

// Exact serial dimension-order FMA QSA indexer score kernel for arbitrary IdxHeads (e.g. 16)
// and IdxDim (128 or 256), supporting both FP32 and CRUCIBLE_QSA_POOL_BF16 pools with <= 16 KB LDS.
// Matches crucible::qwen4::QsaIndexScoreExact bit-for-bit on FP32 pools (and on BF16-rounded pool keys).
template <int IdxHeads, int IdxDim, int MR>
__global__ void __launch_bounds__(256) QsaDenseScoreRowsKernel(QsaArgs a, bool force_score = false) {
  static_assert(MR >= 1 && MR <= 4 && IdxHeads > 0 && (IdxDim == 128 || IdxDim == 256));
  constexpr int kTileD = 64;
  constexpr int kPf = 8;
  constexpr int kDw = kQsaPoolDimsPerWord;
  constexpr int kIdxWidth = (IdxHeads + 1) * IdxDim;
  static_assert(IdxDim % kTileD == 0 && kTileD % kPf == 0 && kPf % kDw == 0);

  const int r0 = blockIdx.y * MR;
  const int b = blockIdx.x * 256 + threadIdx.x;
  const int rows_here = min(MR, a.R - r0);
  if (rows_here <= 0) return;
  const int nb_max = (a.pos0 + r0 + rows_here) / 4;
  if (!force_score && nb_max <= kSelBlocks) return;
  // Inactive lanes still populate the shared query tile, but must not read the page table.
  const auto* page = a.c.page_ids && b < nb_max ? QsaPoolPageBaseOf<kQsaPoolBf16, IdxDim>(a.c, b) : nullptr;

  __shared__ float iq[MR][IdxHeads][kTileD];
  float d[MR][IdxHeads];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
    for (int h = 0; h < IdxHeads; ++h) d[r][h] = 0.f;

  constexpr int kTileElems = MR * IdxHeads * kTileD;
  for (int d0 = 0; d0 < IdxDim; d0 += kTileD) {
    for (int i = threadIdx.x; i < kTileElems; i += 256) {
      const int dm = i % kTileD;
      const int hd = (i / kTileD) % IdxHeads;
      const int rr = i / (kTileD * IdxHeads);
      const int row = r0 + rr;
      iq[rr][hd][dm] = row < a.R ? a.idx[(size_t)row * kIdxWidth + (size_t)hd * IdxDim + d0 + dm] : 0.f;
    }
    __syncthreads();

    if (b < nb_max) {
#pragma unroll 1
      for (int p0 = 0; p0 < kTileD; p0 += kPf) {
        QsaPoolWord keys[kPf / kDw];
#pragma unroll
        for (int j = 0; j < kPf / kDw; ++j)
          keys[j] = page ? QsaPoolLoadPagedWordOf<kQsaPoolBf16, IdxDim>(page, b & 15, d0 + p0 + j * kDw)
                         : QsaPoolLoadWordDim<IdxDim>(a.c.ik_pool, b, d0 + p0 + j * kDw);
#pragma unroll
        for (int j = 0; j < kPf; ++j) {
          const float kv = QsaPoolWordDim(keys[j / kDw], j % kDw);
          const int dm = p0 + j;
#pragma unroll
          for (int r = 0; r < MR; ++r) {
#pragma unroll
            for (int h = 0; h < IdxHeads; ++h) d[r][h] = fmaf(iq[r][h][dm], kv, d[r][h]);
          }
          // Prevent clang from hoisting LDS reads of later j steps across the 16*MR accumulators (0 VGPR spills).
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    if (d0 + kTileD < IdxDim) __syncthreads();
  }

  if (b >= nb_max) return;
  constexpr float kInvSqrt = (IdxDim == 128) ? 0.08838834764831845f : 0.0625f;
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    const int row = r0 + r;
    if (row >= a.R) continue;
    const int nb = (a.pos0 + row + 1) / 4;
    if ((!force_score && nb <= kSelBlocks) || b >= nb) continue;
    float s = 0.f;
    bool has_nan = false;
#pragma unroll
    for (int h = 0; h < IdxHeads; ++h) {
      const float dh = d[r][h];
      if (isnan(dh)) has_nan = true;
      s += fmaxf(dh, 0.f);
    }
    a.scores[(size_t)row * a.sstride + b] = has_nan ? __int_as_float(0x7fc00000) : s * kInvSqrt;
  }
}

inline void LaunchQsaDenseIdxPrep(QsaArgs a, int idx_heads, int idx_dim, hipStream_t stream = nullptr) {
  if (a.R <= 0) return;
  if (a.pos0 < 0 || (int64_t)a.pos0 + a.R > INT_MAX || a.R > 65535) {
    std::fprintf(stderr, "QSA dense prep bounds error: pos0=%d R=%d\n", a.pos0, a.R);
    std::abort();
  }
  if (idx_heads == 16 && idx_dim == 128) {
    QsaDenseIdxPrepKernel<16, 128><<<dim3(17, a.R), 256, 0, stream>>>(a);
  } else if (idx_heads == 16 && idx_dim == 256) {
    QsaDenseIdxPrepKernel<16, 256><<<dim3(17, a.R), 256, 0, stream>>>(a);
  } else {
    std::fprintf(stderr, "unsupported QSA dense prep geometry: idx_heads=%d idx_dim=%d\n", idx_heads, idx_dim);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchQsaDensePool(QsaArgs a, int idx_heads, int idx_dim, hipStream_t stream = nullptr) {
  if (a.R <= 0) return;
  if (a.pos0 < 0 || (int64_t)a.pos0 + a.R > INT_MAX) {
    std::fprintf(stderr, "QSA dense pool position overflow: pos0=%d R=%d\n", a.pos0, a.R);
    std::abort();
  }
  const int b0 = a.pos0 / 4, b1 = (a.pos0 + a.R) / 4;
  if (b1 <= b0) return;
  if (idx_heads == 16 && idx_dim == 128) {
    QsaDensePoolKernel<16, 128><<<b1 - b0, 256, 0, stream>>>(a);
  } else if (idx_heads == 16 && idx_dim == 256) {
    QsaDensePoolKernel<16, 256><<<b1 - b0, 256, 0, stream>>>(a);
  } else {
    std::fprintf(stderr, "unsupported QSA dense pool geometry: idx_heads=%d idx_dim=%d\n", idx_heads, idx_dim);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchQsaDenseRetainRaw(QsaArgs a, int idx_heads, int idx_dim, hipStream_t stream = nullptr) {
  if (a.R <= 0 || !QsaRawUsesChunk(a.c.raw_slots, a.R)) return;
  if (a.pos0 < 0 || (int64_t)a.pos0 + a.R > INT_MAX || a.c.raw_slots < 0) {
    std::fprintf(stderr, "QSA dense retain-raw bounds error: pos0=%d R=%d raw_slots=%d\n", a.pos0, a.R, a.c.raw_slots);
    std::abort();
  }
  const int keep = a.R < a.c.raw_slots ? a.R : a.c.raw_slots;
  const unsigned blocks = (unsigned)(((size_t)keep * (size_t)idx_dim + 255u) / 256u);
  if (idx_heads == 16 && idx_dim == 128) {
    QsaDenseRetainRawKernel<16, 128><<<blocks, 256, 0, stream>>>(a);
  } else if (idx_heads == 16 && idx_dim == 256) {
    QsaDenseRetainRawKernel<16, 256><<<blocks, 256, 0, stream>>>(a);
  } else {
    std::fprintf(stderr, "unsupported QSA dense retain-raw geometry: idx_heads=%d idx_dim=%d\n", idx_heads, idx_dim);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchQsaDenseScore(QsaArgs a, int idx_heads, int idx_dim, hipStream_t stream = nullptr,
                                bool force_score = false) {
  if (a.R <= 0) return;
  if (a.pos0 < 0 || (int64_t)a.pos0 + a.R > INT_MAX) {
    std::fprintf(stderr, "QSA dense score position overflow: pos0=%d R=%d\n", a.pos0, a.R);
    std::abort();
  }
  const int nb = (a.pos0 + a.R) / 4;
  if (nb <= 0 || (!force_score && nb <= kSelBlocks)) return;
  if (idx_heads == 4 && idx_dim == 128 && !force_score) {
    LaunchQsaScore(a, stream);
    HIP_OK(hipGetLastError());
    return;
  }
  if (a.R > 65535 * 4) {
    std::fprintf(stderr, "QSA dense score gridDim.y exceeds 65535 (R=%d)\n", a.R);
    std::abort();
  }
  const int gy = (a.R + 3) / 4;
  const int gx = (nb + 255) / 256;
  auto dispatch_mr = [&](auto hc, auto dc) {
    constexpr int H = decltype(hc)::value;
    constexpr int D = decltype(dc)::value;
    switch (a.R) {
      case 1: QsaDenseScoreRowsKernel<H, D, 1><<<dim3(gx, 1), 256, 0, stream>>>(a, force_score); break;
      case 2: QsaDenseScoreRowsKernel<H, D, 2><<<dim3(gx, 1), 256, 0, stream>>>(a, force_score); break;
      case 3: QsaDenseScoreRowsKernel<H, D, 3><<<dim3(gx, 1), 256, 0, stream>>>(a, force_score); break;
      default:
        QsaDenseScoreRowsKernel<H, D, 4><<<dim3(gx, gy), 256, 0, stream>>>(a, force_score);
        break;
    }
  };
  if (idx_heads == 16 && idx_dim == 128) {
    dispatch_mr(std::integral_constant<int, 16>{}, std::integral_constant<int, 128>{});
  } else if (idx_heads == 16 && idx_dim == 256) {
    dispatch_mr(std::integral_constant<int, 16>{}, std::integral_constant<int, 256>{});
  } else {
    std::fprintf(stderr, "unsupported QSA dense score geometry: idx_heads=%d idx_dim=%d\n", idx_heads, idx_dim);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

// ---- Section B: GDN output gate dispatch (sigmoid vs silu, zero GDN duplication) ---------------

template <class StateT = float>
inline void LaunchGdnDenseDecode(GdnArgs a, OutputGateType gate, hipStream_t stream = nullptr) {
  if (a.R <= 0) return;
  if (gate == OutputGateType::kSilu) {
    GdnKernel<0, false, GdnSiluArgs, StateT><<<kGdnHeads, 256, 0, stream>>>(GdnSiluArgs{a});
  } else {
    GdnKernel<0, false, GdnArgs, StateT><<<kGdnHeads, 256, 0, stream>>>(a);
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchGdnDensePrefillGate(prefill::GdnPrefill a, OutputGateType gate, bool head_runs = true,
                                      hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  if ((int64_t)a.input.R * kGdnHeads + 7 > INT_MAX) {
    std::fprintf(stderr, "GDN prefill gate grid overflow: R=%d\n", a.input.R);
    std::abort();
  }
  prefill::LaunchGdnLanesGateMod(a, gate == OutputGateType::kSilu, head_runs, stream);
  HIP_OK(hipGetLastError());
}

inline void LaunchGdnDensePrefillChunkedGate(prefill::GdnPrefill a, OutputGateType gate,
                                             hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  if (a.input.R > 65535) {
    std::fprintf(stderr, "GDN chunked prefill gate gridDim.y exceeds 65535 (R=%d)\n", a.input.R);
    std::abort();
  }
  prefill::LaunchGdnPrefillGateMod(a, gate == OutputGateType::kSilu, stream);
  HIP_OK(hipGetLastError());
}

inline void LaunchGdnDenseScanSiluGate(prefill::GdnPrefill a, unsigned long long* prog, unsigned gen,
                                       hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  prefill::LaunchGdnScanSiluGateMod(a, prog, gen, stream);
  HIP_OK(hipGetLastError());
}

// ---- Section C1: EXL3 Dense SwiGLU (decoupled K2..K8, decode R=1..8 + bulk prefill) ------------

// Decoupled per-tensor EXL3 decode-copy for all integer K in 2..8 (reuses GemmDecodeCopyKernel).
inline void LaunchDenseHalfCopy(int K, int S, const uint32_t* tiles, __half* copy, int I, int O,
                                hipStream_t stream = nullptr) {
  const int A = I / 16, NB = O / 16;
  const unsigned blocks = (unsigned)(((size_t)A * NB + 7) / 8);
  auto go = [&](auto kc) {
    constexpr int KK = decltype(kc)::value;
    if (S > 0) GemmDecodeCopyKernel<KK, true><<<blocks, 256, 0, stream>>>(tiles, copy, A, NB, S);
    else GemmDecodeCopyKernel<KK, false><<<blocks, 256, 0, stream>>>(tiles, copy, A, NB, 0);
  };
  switch (K) {
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    case 8: go(std::integral_constant<int, 8>{}); break;
    default:
      std::fprintf(stderr, "unsupported EXL3 dense K=%d (expected 2..8)\n", K);
      std::abort();
  }
}

// Fused SwiGLU + EXL3 down-projection input transform via engine/exl3/ LinScaleLane + LinInLane.
template <bool PACKED>
__global__ void __launch_bounds__(256) DenseSwigluLinInKernel(const float* __restrict__ gate,
                                                              const float* __restrict__ up,
                                                              const __half* __restrict__ suh_down,
                                                              __half* __restrict__ xh_down,
                                                              int R, int inter, int ld_gu) {
  const int blocks_per_row = inter / 128;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (w >= R * blocks_per_row) return;
  const int lane = threadIdx.x & 31;
  const int r = w / blocks_per_row;
  const int blk = w - r * blocks_per_row;
  const int c0 = blk * 128 + lane * 4;
  const float* gp = gate + (size_t)r * ld_gu + c0;
  const float* up_p = up + (size_t)r * ld_gu + c0;
  float mid[4], v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) mid[i] = Silu(gp[i]) * up_p[i];
  __half sh[4];
  LinScaleLane(suh_down, c0, sh);
  LinInLane(mid, sh, v);
  __half* dst = PACKED ? (xh_down + PackedIndex(r, c0, R)) : (xh_down + (size_t)r * inter + c0);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * kHadNorm);
}

// Dispatch LinGemvKernel<R, 8> for R=1..8 and arbitrary decoupled K in 2..8.
inline void LaunchDenseExl3Gemv(int R, const LinJob* jobs, const GemvItem* items, int nitems,
                                size_t lds_bytes, hipStream_t stream = nullptr) {
  switch (R) {
    case 1: LinGemvKernel<1, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 2: LinGemvKernel<2, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 3: LinGemvKernel<3, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 4: LinGemvKernel<4, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 5: LinGemvKernel<5, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 6: LinGemvKernel<6, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 7: LinGemvKernel<7, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    case 8: LinGemvKernel<8, 8, false><<<nitems, 256, lds_bytes, stream>>>(jobs, items, nitems); break;
    default:
      std::fprintf(stderr, "unsupported EXL3 dense decode R=%d (expected 1..8)\n", R);
      std::abort();
  }
}

// Decoupled per-tensor EXL3 matrix handle (each projection carries its own integer K in 2..8).
struct DenseExl3Matrix {
  const uint32_t* tiles = nullptr;
  const __half* suh = nullptr;
  const __half* svh = nullptr;
  int K = 0;
  int front_s = 0;
};

// Choose the smallest power-of-2 split count S dividing I/16 so R_max * (I/S) * 2 <= 32 KB dynamic LDS.
// Using constant R_max=8 across decode R=1..8 keeps the split-K reduction tree invariant across batch sizes.
inline int DenseExl3Split(int I, int R_max = 8) {
  constexpr size_t kTargetLds = 32768;
  const int A = I / 16;
  int S = 1;
  while ((size_t)R_max * (size_t)(I / S) * sizeof(__half) > kTargetLds && (A % (S * 2) == 0)) {
    S *= 2;
  }
  if ((size_t)R_max * (size_t)(I / S) * sizeof(__half) > 65536) {
    std::fprintf(stderr, "EXL3 dense decode LDS exceeds 64 KB (I=%d R_max=%d S=%d)\n", I, R_max, S);
    std::abort();
  }
  return S;
}

struct DenseExl3DecodeWorkspace {
  LinJob* d_jobs = nullptr;         // >= 3 LinJobs
  GemvItem* d_gu_items = nullptr;   // >= 2 * S_gu * (inter / 128) items
  GemvItem* d_dn_items = nullptr;   // >= S_dn * (in_dim / 128) items
  XfItem* d_in_items = nullptr;     // >= 2 * R * (in_dim / 128) items
  XfItem* d_gu_out_items = nullptr; // >= 2 * R * (inter / 128) items
  XfItem* d_dn_out_items = nullptr; // >= R * (in_dim / 128) items
  __half* xh_gate = nullptr;        // [R][in_dim]
  __half* xh_up = nullptr;          // [R][in_dim]
  __half* xh_down = nullptr;        // [R][inter]
  float* partial_gu = nullptr;      // [2][S_gu][R][inter]
  float* partial_dn = nullptr;      // [S_dn][R][in_dim]
  float* gate_out = nullptr;        // [R][inter]
  float* up_out = nullptr;          // [R][inter]
};

struct DenseExl3PrefillWorkspace {
  LinJob* d_jobs = nullptr;             // >= 3 LinJobs
  HalfGemmJob* d_hjobs = nullptr;       // >= 3 HalfGemmJobs
  Exl3GemmItem* d_gu_items = nullptr;   // >= HalfItems(gate, up).size()
  Exl3GemmItem* d_dn_items = nullptr;   // >= HalfItems(down).size()
  __half* xh_gate = nullptr;            // packed [in_dim/16][R][16]
  __half* xh_up = nullptr;              // packed [in_dim/16][R][16]
  __half* xh_down = nullptr;            // packed [inter/16][R][16]
  __half* w_copy_gate = nullptr;        // [in_dim/16][inter][16]
  __half* w_copy_up = nullptr;          // [in_dim/16][inter][16]
  __half* w_copy_down = nullptr;        // [inter/16][in_dim][16]
  float* gate_out = nullptr;            // [R][inter]
  float* up_out = nullptr;              // [R][inter]
};

inline void CheckDenseAlign(int in_dim, int inter, int R, const char* who) {
  if (in_dim <= 0 || in_dim % 128 != 0 || inter <= 0 || inter % 128 != 0 || R <= 0 ||
      (int64_t)R * inter > INT_MAX || (int64_t)R * in_dim > INT_MAX) {
    std::fprintf(stderr, "%s requires 128-aligned positive dims within int32 element bounds (in=%d inter=%d R=%d)\n",
                 who, in_dim, inter, R);
    std::abort();
  }
}

inline void CheckDenseStrides(int in_dim, int inter, int ldx, int ldm, int ldo, const char* who) {
  if (ldx < in_dim || ldx % 4 != 0 || ldm < inter || ldm % 4 != 0 || ldo < in_dim || ldo % 4 != 0) {
    std::fprintf(stderr, "%s requires 4-float aligned strides >= dims (ldx=%d ldm=%d ldo=%d in=%d inter=%d)\n",
                 who, ldx, ldm, ldo, in_dim, inter);
    std::abort();
  }
}

// End-to-end EXL3 dense SwiGLU decode (R=1..8) with independent K_gate, K_up, K_down in 2..8.
// Uses fixed R_max=8 split counts so R=1..8 keeps bit-exact row invariance even when S > 1.
// Phase 3 HIP Graph capture will pre-upload static workspace descriptors outside the capture region.
inline void LaunchDenseSwigluExl3Decode(const DenseExl3Matrix& gate, const DenseExl3Matrix& up,
                                        const DenseExl3Matrix& down, int in_dim, int inter, int R,
                                        const float* x, int ldx, float* out, int ldo,
                                        const DenseExl3DecodeWorkspace& ws, hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluExl3Decode");
  CheckDenseStrides(in_dim, inter, ldx, inter, ldo, "LaunchDenseSwigluExl3Decode");
  if (R > 8 || !LoadableDecodeK(gate.K) || !LoadableDecodeK(up.K) || !LoadableDecodeK(down.K) ||
      gate.front_s != 0 || up.front_s != 0 || down.front_s != 0) {
    std::fprintf(stderr, "unsupported EXL3 dense decode R=%d K=(%d,%d,%d) front_s=(%d,%d,%d)\n",
                 R, gate.K, up.K, down.K, gate.front_s, up.front_s, down.front_s);
    std::abort();
  }
  const int s_gu = DenseExl3Split(in_dim, 8);
  const int s_dn = DenseExl3Split(inter, 8);
  LinJob h_jobs[3]{};
  h_jobs[0] = {gate.tiles, gate.suh, gate.svh, x, ws.xh_gate, ws.partial_gu, ws.gate_out,
               nullptr, nullptr, 0, in_dim, inter, gate.K, s_gu, R, ldx, inter, kEpiStore};
  h_jobs[1] = {up.tiles, up.suh, up.svh, x, ws.xh_up, ws.partial_gu + (size_t)s_gu * R * inter, ws.up_out,
               nullptr, nullptr, 0, in_dim, inter, up.K, s_gu, R, ldx, inter, kEpiStore};
  h_jobs[2] = {down.tiles, down.suh, down.svh, nullptr, ws.xh_down, ws.partial_dn, out,
               nullptr, nullptr, 0, inter, in_dim, down.K, s_dn, R, inter, ldo, kEpiStore};

  std::vector<XfItem> in_items, gu_out_items, dn_out_items;
  for (int j = 0; j < 2; ++j)
    for (int r = 0; r < R; ++r)
      for (int blk = 0; blk < in_dim / 128; ++blk) in_items.push_back({j, r, blk});
  for (int j = 0; j < 2; ++j)
    for (int r = 0; r < R; ++r)
      for (int blk = 0; blk < inter / 128; ++blk) gu_out_items.push_back({j, r, blk});
  for (int r = 0; r < R; ++r)
    for (int blk = 0; blk < in_dim / 128; ++blk) dn_out_items.push_back({2, r, blk});

  std::vector<GemvItem> gu_items, dn_items;
  for (int j = 0; j < 2; ++j)
    for (int s = 0; s < s_gu; ++s)
      for (int b0 = 0; b0 < inter / 16; b0 += 8) gu_items.push_back({j, s, b0, 8});
  for (int s = 0; s < s_dn; ++s)
    for (int b0 = 0; b0 < in_dim / 16; b0 += 8) dn_items.push_back({2, s, b0, 8});

  HIP_OK(hipMemcpyAsync(ws.d_jobs, h_jobs, sizeof(h_jobs), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_in_items, in_items.data(), in_items.size() * sizeof(XfItem), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_gu_out_items, gu_out_items.data(), gu_out_items.size() * sizeof(XfItem), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_dn_out_items, dn_out_items.data(), dn_out_items.size() * sizeof(XfItem), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_gu_items, gu_items.data(), gu_items.size() * sizeof(GemvItem), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_dn_items, dn_items.data(), dn_items.size() * sizeof(GemvItem), hipMemcpyHostToDevice, stream));
  // Ensure pageable host metadata buffers are consumed before returning on an async stream.
  HIP_OK(hipStreamSynchronize(stream));

  const int n_in = (int)in_items.size(), n_gu_out = (int)gu_out_items.size(), n_dn_out = (int)dn_out_items.size();
  LinInKernel<<<(n_in + 7) / 8, 256, 0, stream>>>(ws.d_jobs, ws.d_in_items, n_in);
  LaunchDenseExl3Gemv(R, ws.d_jobs, ws.d_gu_items, (int)gu_items.size(),
                      (size_t)R * (in_dim / s_gu) * sizeof(__half), stream);
  LinOutKernel<<<(n_gu_out + 7) / 8, 256, 0, stream>>>(ws.d_jobs, ws.d_gu_out_items, n_gu_out);

  const int n_sw = R * (inter / 128);
  DenseSwigluLinInKernel<false><<<(n_sw + 7) / 8, 256, 0, stream>>>(
      ws.gate_out, ws.up_out, down.suh, ws.xh_down, R, inter, inter);
  LaunchDenseExl3Gemv(R, ws.d_jobs, ws.d_dn_items, (int)dn_items.size(),
                      (size_t)R * (inter / s_dn) * sizeof(__half), stream);
  LinOutKernel<<<(n_dn_out + 7) / 8, 256, 0, stream>>>(ws.d_jobs, ws.d_dn_out_items, n_dn_out);
  HIP_OK(hipGetLastError());
}

// End-to-end EXL3 dense SwiGLU bulk prefill via HalfGemmOutKernel<1> with independent K_gate, K_up, K_down in 2..8.
// Phase 3 HIP Graph integration will pre-upload static workspace descriptors outside capture.
inline void LaunchDenseSwigluExl3Prefill(const DenseExl3Matrix& gate, const DenseExl3Matrix& up,
                                         const DenseExl3Matrix& down, int in_dim, int inter, int R,
                                         const float* x, int ldx, float* out, int ldo,
                                         const DenseExl3PrefillWorkspace& ws, hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluExl3Prefill");
  CheckDenseStrides(in_dim, inter, ldx, inter, ldo, "LaunchDenseSwigluExl3Prefill");
  auto valid_front = [](int I, int O, int s) { return s == 0 || (s > 0 && FrontFitsShape(I / 16, O / 16, s)); };
  if (!LoadableDecodeK(gate.K) || !LoadableDecodeK(up.K) || !LoadableDecodeK(down.K) ||
      !valid_front(in_dim, inter, gate.front_s) || !valid_front(in_dim, inter, up.front_s) ||
      !valid_front(inter, in_dim, down.front_s) ||
      (int64_t)in_dim * inter * 2 > UINT32_MAX || (int64_t)R * inter * 2 > UINT32_MAX) {
    std::fprintf(stderr, "unsupported EXL3 dense prefill dims/K/front_s (in=%d inter=%d R=%d K=(%d,%d,%d) s=(%d,%d,%d))\n",
                 in_dim, inter, R, gate.K, up.K, down.K, gate.front_s, up.front_s, down.front_s);
    std::abort();
  }
  LinJob h_jobs[3]{};
  h_jobs[0] = {gate.tiles, gate.suh, gate.svh, x, ws.xh_gate, nullptr, ws.gate_out,
               nullptr, nullptr, 0, in_dim, inter, gate.K, 1, R, ldx, inter, kEpiStore};
  h_jobs[1] = {up.tiles, up.suh, up.svh, x, ws.xh_up, nullptr, ws.up_out,
               nullptr, nullptr, 0, in_dim, inter, up.K, 1, R, ldx, inter, kEpiStore};
  h_jobs[2] = {down.tiles, down.suh, down.svh, nullptr, ws.xh_down, nullptr, out,
               nullptr, nullptr, 0, inter, in_dim, down.K, 1, R, inter, ldo, kEpiStore};

  const std::vector<HalfGemmJob> gu_hjobs = {
      {ws.xh_gate, ws.w_copy_gate, in_dim, inter, R, R},
      {ws.xh_up, ws.w_copy_up, in_dim, inter, R, R},
  };
  const std::vector<HalfGemmJob> dn_hjobs = {
      {ws.xh_down, ws.w_copy_down, inter, in_dim, R, R},
  };
  const auto gu_items = HalfItems(gu_hjobs, HalfGroupFor(inter));
  auto dn_items = HalfItems(dn_hjobs, HalfGroupFor(in_dim));
  for (auto& it : dn_items) it.job = 2;

  HalfGemmJob all_hjobs[3] = {gu_hjobs[0], gu_hjobs[1], dn_hjobs[0]};
  HIP_OK(hipMemcpyAsync(ws.d_jobs, h_jobs, sizeof(h_jobs), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_hjobs, all_hjobs, sizeof(all_hjobs), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_gu_items, gu_items.data(), gu_items.size() * sizeof(Exl3GemmItem), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.d_dn_items, dn_items.data(), dn_items.size() * sizeof(Exl3GemmItem), hipMemcpyHostToDevice, stream));
  // Ensure pageable host metadata buffers are consumed before returning on an async stream.
  HIP_OK(hipStreamSynchronize(stream));

  const int n_in = 2 * R * (in_dim / 128);
#ifdef MODULAR_BUILD
  LaunchPrefillLinInPackedModular(ws.d_jobs, nullptr, n_in, stream);
#else
  PrefillLinInPackedKernel<<<(n_in + 7) / 8, 256, 0, stream>>>(ws.d_jobs, nullptr, n_in);
#endif
  LaunchDenseHalfCopy(gate.K, gate.front_s, gate.tiles, ws.w_copy_gate, in_dim, inter, stream);
  LaunchDenseHalfCopy(up.K, up.front_s, up.tiles, ws.w_copy_up, in_dim, inter, stream);
  HalfGemmOutKernel<kHalfKC><<<(int)gu_items.size(), 128, 0, stream>>>(
      ws.d_jobs, ws.d_hjobs, ws.d_gu_items, (int)gu_items.size());

  const int n_sw = R * (inter / 128);
  DenseSwigluLinInKernel<true><<<(n_sw + 7) / 8, 256, 0, stream>>>(
      ws.gate_out, ws.up_out, down.suh, ws.xh_down, R, inter, inter);
  LaunchDenseHalfCopy(down.K, down.front_s, down.tiles, ws.w_copy_down, inter, in_dim, stream);
  HalfGemmOutKernel<kHalfKC><<<(int)dn_items.size(), 128, 0, stream>>>(
      ws.d_jobs, ws.d_hjobs, ws.d_dn_items, (int)dn_items.size());
  HIP_OK(hipGetLastError());
}

// ---- Section C2: BF16 Dense SwiGLU (arbitrary 128-aligned I/O, decode R=1..8 + bulk prefill) ---

template <int R_MAX, int CHUNK_F32>
__device__ __forceinline__ void DenseBf16Accum8(const uint4 w4, const float xs[R_MAX][CHUNK_F32],
                                                int k_off, int R, float (&acc)[R_MAX]) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float wf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    wf[2 * i] = BitsToF32(wu[i] << 16);
    wf[2 * i + 1] = BitsToF32(wu[i] & 0xffff0000u);
  }
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float4 xa = *reinterpret_cast<const float4*>(xs[r] + k_off);
    const float4 xb = *reinterpret_cast<const float4*>(xs[r] + k_off + 4);
    acc[r] = fmaf(wf[0], xa.x, acc[r]);
    acc[r] = fmaf(wf[1], xa.y, acc[r]);
    acc[r] = fmaf(wf[2], xa.z, acc[r]);
    acc[r] = fmaf(wf[3], xa.w, acc[r]);
    acc[r] = fmaf(wf[4], xb.x, acc[r]);
    acc[r] = fmaf(wf[5], xb.y, acc[r]);
    acc[r] = fmaf(wf[6], xb.z, acc[r]);
    acc[r] = fmaf(wf[7], xb.w, acc[r]);
  }
}

template <int R_MAX, int CHUNK_F32>
__device__ __forceinline__ void DenseBf16Accum4(const uint2 w2, const float xs[R_MAX][CHUNK_F32],
                                                int k_off, int R, float (&acc)[R_MAX]) {
  const float w0 = BitsToF32(w2.x << 16), w1 = BitsToF32(w2.x & 0xffff0000u);
  const float w2f = BitsToF32(w2.y << 16), w3 = BitsToF32(w2.y & 0xffff0000u);
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float4 xa = *reinterpret_cast<const float4*>(xs[r] + k_off);
    acc[r] = fmaf(w0, xa.x, acc[r]);
    acc[r] = fmaf(w1, xa.y, acc[r]);
    acc[r] = fmaf(w2f, xa.z, acc[r]);
    acc[r] = fmaf(w3, xa.w, acc[r]);
  }
}

// Arbitrary 128-aligned BF16 Gate + Up + SwiGLU decode kernel (R=1..8, <= 16 KB LDS, 0 spills).
template <int R_MAX>
__global__ void __launch_bounds__(256) DenseBf16GateUpSwigluKernel(const uint16_t* __restrict__ Wg,
                                                                   const uint16_t* __restrict__ Wu,
                                                                   int O, int I,
                                                                   const float* __restrict__ x, int ldx,
                                                                   float* __restrict__ mid, int ldm, int R) {
  constexpr int kChunk = (R_MAX <= 4) ? 1024 : 512;
  __shared__ float xs[R_MAX][kChunk];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const uint16_t* wg_base = active ? (Wg + (size_t)o * I) : nullptr;
  const uint16_t* wu_base = active ? (Wu + (size_t)o * I) : nullptr;

  float acc_g[R_MAX], acc_u[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc_g[r] = 0.f, acc_u[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile = min(kChunk, I - k0);
    for (int r = 0; r < R; ++r) {
      const float* xr = x + (size_t)r * ldx + k0;
      for (int i = threadIdx.x; i < tile; i += 256) xs[r][i] = xr[i];
    }
    __syncthreads();
    if (active) {
      int k = 0;
      for (; k + 256 <= tile; k += 256) {
        const uint4 g4 = LoadNT(reinterpret_cast<const uint4*>(wg_base + k0 + k + lane * 8));
        const uint4 u4 = LoadNT(reinterpret_cast<const uint4*>(wu_base + k0 + k + lane * 8));
        DenseBf16Accum8<R_MAX, kChunk>(g4, xs, k + lane * 8, R, acc_g);
        DenseBf16Accum8<R_MAX, kChunk>(u4, xs, k + lane * 8, R, acc_u);
      }
      if (k + 128 <= tile) {
        const uint2 g2 = *reinterpret_cast<const uint2*>(wg_base + k0 + k + lane * 4);
        const uint2 u2 = *reinterpret_cast<const uint2*>(wu_base + k0 + k + lane * 4);
        DenseBf16Accum4<R_MAX, kChunk>(g2, xs, k + lane * 4, R, acc_g);
        DenseBf16Accum4<R_MAX, kChunk>(u2, xs, k + lane * 4, R, acc_u);
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float gv = WaveSum(acc_g[r]);
    const float uv = WaveSum(acc_u[r]);
    if (lane == 0) mid[(size_t)r * ldm + o] = Silu(gv) * uv;
  }
}

// Arbitrary 128-aligned BF16 dense decode GEMV for down_proj (R=1..8, <= 16 KB LDS, 0 spills).
template <int R_MAX>
__global__ void __launch_bounds__(256) DenseBf16GemvKernel(const uint16_t* __restrict__ W, int O, int I,
                                                           const float* __restrict__ x, int ldx,
                                                           float* __restrict__ y, int ldy, int R) {
  constexpr int kChunk = (R_MAX <= 4) ? 1024 : 512;
  __shared__ float xs[R_MAX][kChunk];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const uint16_t* w_base = active ? (W + (size_t)o * I) : nullptr;

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile = min(kChunk, I - k0);
    for (int r = 0; r < R; ++r) {
      const float* xr = x + (size_t)r * ldx + k0;
      for (int i = threadIdx.x; i < tile; i += 256) xs[r][i] = xr[i];
    }
    __syncthreads();
    if (active) {
      int k = 0;
      for (; k + 256 <= tile; k += 256) {
        const uint4 w4 = LoadNT(reinterpret_cast<const uint4*>(w_base + k0 + k + lane * 8));
        DenseBf16Accum8<R_MAX, kChunk>(w4, xs, k + lane * 8, R, acc);
      }
      if (k + 128 <= tile) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(w_base + k0 + k + lane * 4);
        DenseBf16Accum4<R_MAX, kChunk>(w2, xs, k + lane * 4, R, acc);
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) y[(size_t)r * ldy + o] = v;
  }
}

inline void LaunchDenseSwigluBf16Decode(const uint16_t* Wg, const uint16_t* Wu, const uint16_t* Wd,
                                        int in_dim, int inter, const float* x, int ldx,
                                        float* mid, int ldm, float* out, int ldo, int R,
                                        hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluBf16Decode");
  CheckDenseStrides(in_dim, inter, ldx, ldm, ldo, "LaunchDenseSwigluBf16Decode");
  const int g_gu = (inter + 7) / 8, g_dn = (in_dim + 7) / 8;
  if (R <= 1) {
    DenseBf16GateUpSwigluKernel<1><<<g_gu, 256, 0, stream>>>(Wg, Wu, inter, in_dim, x, ldx, mid, ldm, R);
    DenseBf16GemvKernel<1><<<g_dn, 256, 0, stream>>>(Wd, in_dim, inter, mid, ldm, out, ldo, R);
  } else if (R <= 4) {
    DenseBf16GateUpSwigluKernel<4><<<g_gu, 256, 0, stream>>>(Wg, Wu, inter, in_dim, x, ldx, mid, ldm, R);
    DenseBf16GemvKernel<4><<<g_dn, 256, 0, stream>>>(Wd, in_dim, inter, mid, ldm, out, ldo, R);
  } else if (R <= 8) {
    DenseBf16GateUpSwigluKernel<8><<<g_gu, 256, 0, stream>>>(Wg, Wu, inter, in_dim, x, ldx, mid, ldm, R);
    DenseBf16GemvKernel<8><<<g_dn, 256, 0, stream>>>(Wd, in_dim, inter, mid, ldm, out, ldo, R);
  } else {
    std::fprintf(stderr, "unsupported BF16 dense decode R=%d (expected 1..8)\n", R);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

// Bulk BF16 dense SwiGLU prefill: reuses Bf16PrefillGemm128Kernel + SwigluKernel from qwen4_kernels.h.
inline void LaunchDenseSwigluBf16Prefill(const uint16_t* Wg, const uint16_t* Wu, const uint16_t* Wd,
                                         int in_dim, int inter, const float* x, int ldx,
                                         float* gate_buf, float* up_buf, float* out, int ldo, int R,
                                         hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluBf16Prefill");
  CheckDenseStrides(in_dim, inter, ldx, inter, ldo, "LaunchDenseSwigluBf16Prefill");
  const dim3 g_gu((R + 63) / 64, (inter + 127) / 128);
  Bf16PrefillGemm128Kernel<false, false><<<g_gu, 256, 0, stream>>>(
      Wg, inter, in_dim, x, ldx, gate_buf, inter, nullptr, R);
  Bf16PrefillGemm128Kernel<false, false><<<g_gu, 256, 0, stream>>>(
      Wu, inter, in_dim, x, ldx, up_buf, inter, nullptr, R);
  const size_t elems = static_cast<size_t>(R) * static_cast<size_t>(inter);
  SwigluKernel<<<static_cast<unsigned>((elems + 255u) / 256u), 256, 0, stream>>>(
      gate_buf, up_buf, gate_buf, elems);
  const dim3 g_dn((R + 63) / 64, (in_dim + 127) / 128);
  Bf16PrefillGemm128Kernel<false, false><<<g_dn, 256, 0, stream>>>(
      Wd, in_dim, inter, gate_buf, inter, out, ldo, nullptr, R);
  HIP_OK(hipGetLastError());
}

// ---- Section C3: FP8 E4M3FN 128x128 Block-Scaled Dense SwiGLU (decode R=1..8 + bulk prefill) ---

template <int R_MAX, int CHUNK_F32>
__device__ __forceinline__ void DenseFp8Accum4(uint32_t u, float scale, const float xs[R_MAX][CHUNK_F32],
                                               int k_off, const float* __restrict__ lut, int R,
                                               float (&acc)[R_MAX]) {
  const float w0 = lut[u & 0xffu];
  const float w1 = lut[(u >> 8) & 0xffu];
  const float w2 = lut[(u >> 16) & 0xffu];
  const float w3 = lut[u >> 24];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float4 xv = *reinterpret_cast<const float4*>(xs[r] + k_off);
    float sub = fmaf(w0, xv.x, 0.f);
    sub = fmaf(w1, xv.y, sub);
    sub = fmaf(w2, xv.z, sub);
    sub = fmaf(w3, xv.w, sub);
    acc[r] = fmaf(sub, scale, acc[r]);
  }
}

// Arbitrary 128-aligned FP8 E4M3FN 128x128 Gate + Up + SwiGLU decode (R=1..8, <= 17 KB LDS, 0 spills).
template <int R_MAX>
__global__ void __launch_bounds__(256) DenseFp8GateUpSwigluKernel(const uint8_t* __restrict__ Wg,
                                                                  const float* __restrict__ Sg,
                                                                  const uint8_t* __restrict__ Wu,
                                                                  const float* __restrict__ Su,
                                                                  int O, int I,
                                                                  const float* __restrict__ x, int ldx,
                                                                  float* __restrict__ mid, int ldm, int R) {
  constexpr int kChunk = 512;  // 4 FP8 scale blocks per LDS refill (<= 16 KB + 1 KB LUT at R=8)
  __shared__ float e4m3_lut[256];
  __shared__ float xs[R_MAX][kChunk];
  e4m3_lut[threadIdx.x] = E4m3FnFiniteToF32(static_cast<uint8_t>(threadIdx.x));

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const int k_blocks = Fp8Grid(I);
  const int sb = active ? (o / kFp8Block) : 0;
  const uint8_t* wg_base = active ? (Wg + (size_t)o * I) : nullptr;
  const uint8_t* wu_base = active ? (Wu + (size_t)o * I) : nullptr;
  const float* sg_row = Sg + (size_t)sb * k_blocks;
  const float* su_row = Su + (size_t)sb * k_blocks;

  float acc_g[R_MAX], acc_u[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc_g[r] = 0.f, acc_u[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile = min(kChunk, I - k0);
    for (int r = 0; r < R; ++r) {
      const float* xr = x + (size_t)r * ldx + k0;
      for (int i = threadIdx.x; i < tile; i += 256) xs[r][i] = xr[i];
    }
    __syncthreads();
    if (active) {
      for (int k = 0; k < tile; k += kFp8Block) {
        const int kb = (k0 + k) / kFp8Block;
        const uint32_t g4 = *reinterpret_cast<const uint32_t*>(wg_base + k0 + k + lane * 4);
        const uint32_t u4 = *reinterpret_cast<const uint32_t*>(wu_base + k0 + k + lane * 4);
        DenseFp8Accum4<R_MAX, kChunk>(g4, sg_row[kb], xs, k + lane * 4, e4m3_lut, R, acc_g);
        DenseFp8Accum4<R_MAX, kChunk>(u4, su_row[kb], xs, k + lane * 4, e4m3_lut, R, acc_u);
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float gv = WaveSum(acc_g[r]);
    const float uv = WaveSum(acc_u[r]);
    if (lane == 0) mid[(size_t)r * ldm + o] = Silu(gv) * uv;
  }
}

// Arbitrary 128-aligned FP8 E4M3FN 128x128 dense decode GEMV for down_proj (R=1..8, <= 17 KB LDS, 0 spills).
template <int R_MAX>
__global__ void __launch_bounds__(256) DenseFp8GemvKernel(const uint8_t* __restrict__ W,
                                                          const float* __restrict__ S, int O, int I,
                                                          const float* __restrict__ x, int ldx,
                                                          float* __restrict__ y, int ldy, int R) {
  constexpr int kChunk = 512;
  __shared__ float e4m3_lut[256];
  __shared__ float xs[R_MAX][kChunk];
  e4m3_lut[threadIdx.x] = E4m3FnFiniteToF32(static_cast<uint8_t>(threadIdx.x));

  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const int k_blocks = Fp8Grid(I);
  const int sb = active ? (o / kFp8Block) : 0;
  const uint8_t* w_base = active ? (W + (size_t)o * I) : nullptr;
  const float* s_row = S + (size_t)sb * k_blocks;

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile = min(kChunk, I - k0);
    for (int r = 0; r < R; ++r) {
      const float* xr = x + (size_t)r * ldx + k0;
      for (int i = threadIdx.x; i < tile; i += 256) xs[r][i] = xr[i];
    }
    __syncthreads();
    if (active) {
      for (int k = 0; k < tile; k += kFp8Block) {
        const int kb = (k0 + k) / kFp8Block;
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_base + k0 + k + lane * 4);
        DenseFp8Accum4<R_MAX, kChunk>(w4, s_row[kb], xs, k + lane * 4, e4m3_lut, R, acc);
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }
  if (!active) return;
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) y[(size_t)r * ldy + o] = v;
  }
}

// Bulk FP8 E4M3FN 128x128 Gate + Up + SwiGLU prefill via native gfx1151 BF16 WMMA (15.36 KB LDS, 0 spills).
__global__ void __launch_bounds__(256) DenseFp8PrefillGateUpSwigluKernel(const uint8_t* __restrict__ Wg,
                                                                         const float* __restrict__ Sg,
                                                                         const uint8_t* __restrict__ Wu,
                                                                         const float* __restrict__ Su,
                                                                         int O, int I,
                                                                         const float* __restrict__ x, int ldx,
                                                                         float* __restrict__ mid, int ldm, int R) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bg[BN][BK + PAD];
  __shared__ uint16_t Bu[BN][BK + PAD];

  const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const int wm = wave >> 1, wn = wave & 1, row_l = lane & 15;
  const int lr = t >> 2, lc = (t & 3) * 8;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int sb = n0 / kFp8Block, k_blocks = Fp8Grid(I);
  const int col0 = n0 + (wn * 2 + 0) * 16 + row_l;
  const int col1 = n0 + (wn * 2 + 1) * 16 + row_l;
  const bool valid_b = (n0 + lr < O);
  const uint8_t* wg_row = valid_b ? (Wg + (size_t)(n0 + lr) * I) : nullptr;
  const uint8_t* wu_row = valid_b ? (Wu + (size_t)(n0 + lr) * I) : nullptr;
  const float* sg_row = Sg + (size_t)sb * k_blocks;
  const float* su_row = Su + (size_t)sb * k_blocks;

  F8 ag0 = {}, ag1 = {}, au0 = {}, au1 = {};
  for (int kb = 0; kb < k_blocks; ++kb) {
    F8 bg0 = {}, bg1 = {}, bu0 = {}, bu1 = {};
    const int k_base = kb * kFp8Block;
#pragma unroll 1
    for (int k_sub = 0; k_sub < kFp8Block; k_sub += BK) {
      const int k_off = k_base + k_sub + lc;
      if (m0 + lr < R) {
        const float* xr = x + (size_t)(m0 + lr) * ldx + k_off;
        const float4 xa = *reinterpret_cast<const float4*>(xr);
        const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
        uint16_t tmp[8] = {F32ToBf16(xa.x), F32ToBf16(xa.y), F32ToBf16(xa.z), F32ToBf16(xa.w),
                           F32ToBf16(xb.x), F32ToBf16(xb.y), F32ToBf16(xb.z), F32ToBf16(xb.w)};
        uint4 a4;
        __builtin_memcpy(&a4, tmp, sizeof(a4));
        *reinterpret_cast<uint4*>(&As[lr][lc]) = a4;
      } else {
        *reinterpret_cast<uint4*>(&As[lr][lc]) = uint4{0, 0, 0, 0};
      }
      if (valid_b) {
        *reinterpret_cast<uint4*>(&Bg[lr][lc]) = LoadFp8x8AsBf16U4(wg_row + k_off);
        *reinterpret_cast<uint4*>(&Bu[lr][lc]) = LoadFp8x8AsBf16U4(wu_row + k_off);
      } else {
        *reinterpret_cast<uint4*>(&Bg[lr][lc]) = uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(&Bu[lr][lc]) = uint4{0, 0, 0, 0};
      }
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        const BF16x16 af = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
        const BF16x16 g0 = *reinterpret_cast<const BF16x16*>(&Bg[(wn * 2 + 0) * 16 + row_l][ks]);
        const BF16x16 g1 = *reinterpret_cast<const BF16x16*>(&Bg[(wn * 2 + 1) * 16 + row_l][ks]);
        bg0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, g0, bg0);
        bg1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, g1, bg1);
        const BF16x16 u0 = *reinterpret_cast<const BF16x16*>(&Bu[(wn * 2 + 0) * 16 + row_l][ks]);
        const BF16x16 u1 = *reinterpret_cast<const BF16x16*>(&Bu[(wn * 2 + 1) * 16 + row_l][ks]);
        bu0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, u0, bu0);
        bu1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, u1, bu1);
      }
      __syncthreads();
    }
    const float sg = sg_row[kb], su = su_row[kb];
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      ag0[z] = fmaf(bg0[z], sg, ag0[z]);
      ag1[z] = fmaf(bg1[z], sg, ag1[z]);
      au0[z] = fmaf(bu0[z], su, au0[z]);
      au1[z] = fmaf(bu1[z], su, au1[z]);
    }
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + prefill::FragmentRow(z);
    if (r < R) {
      if (col0 < O) mid[(size_t)r * ldm + col0] = Silu(ag0[z]) * au0[z];
      if (col1 < O) mid[(size_t)r * ldm + col1] = Silu(ag1[z]) * au1[z];
    }
  }
}

// Bulk FP8 E4M3FN 128x128 dense prefill GEMM for down_proj via native gfx1151 BF16 WMMA (10.24 KB LDS, 0 spills).
__global__ void __launch_bounds__(256) DenseFp8PrefillGemmKernel(const uint8_t* __restrict__ W,
                                                                 const float* __restrict__ S, int O, int I,
                                                                 const float* __restrict__ x, int ldx,
                                                                 float* __restrict__ y, int ldy, int R) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const int wm = wave >> 1, wn = wave & 1, row_l = lane & 15;
  const int lr = t >> 2, lc = (t & 3) * 8;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int sb = n0 / kFp8Block, k_blocks = Fp8Grid(I);
  const int col0 = n0 + (wn * 2 + 0) * 16 + row_l;
  const int col1 = n0 + (wn * 2 + 1) * 16 + row_l;
  const bool valid_b = (n0 + lr < O);
  const uint8_t* w_row = valid_b ? (W + (size_t)(n0 + lr) * I) : nullptr;
  const float* s_row = S + (size_t)sb * k_blocks;

  F8 a0 = {}, a1 = {};
  for (int kb = 0; kb < k_blocks; ++kb) {
    F8 b0 = {}, b1 = {};
    const int k_base = kb * kFp8Block;
#pragma unroll 1
    for (int k_sub = 0; k_sub < kFp8Block; k_sub += BK) {
      const int k_off = k_base + k_sub + lc;
      if (m0 + lr < R) {
        const float* xr = x + (size_t)(m0 + lr) * ldx + k_off;
        const float4 xa = *reinterpret_cast<const float4*>(xr);
        const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
        uint16_t tmp[8] = {F32ToBf16(xa.x), F32ToBf16(xa.y), F32ToBf16(xa.z), F32ToBf16(xa.w),
                           F32ToBf16(xb.x), F32ToBf16(xb.y), F32ToBf16(xb.z), F32ToBf16(xb.w)};
        uint4 a4;
        __builtin_memcpy(&a4, tmp, sizeof(a4));
        *reinterpret_cast<uint4*>(&As[lr][lc]) = a4;
      } else {
        *reinterpret_cast<uint4*>(&As[lr][lc]) = uint4{0, 0, 0, 0};
      }
      if (valid_b) {
        *reinterpret_cast<uint4*>(&Bs[lr][lc]) = LoadFp8x8AsBf16U4(w_row + k_off);
      } else {
        *reinterpret_cast<uint4*>(&Bs[lr][lc]) = uint4{0, 0, 0, 0};
      }
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        const BF16x16 af = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
        const BF16x16 bf0 = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
        const BF16x16 bf1 = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
        b0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, b0);
        b1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, b1);
      }
      __syncthreads();
    }
    const float sc = s_row[kb];
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      a0[z] = fmaf(b0[z], sc, a0[z]);
      a1[z] = fmaf(b1[z], sc, a1[z]);
    }
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + prefill::FragmentRow(z);
    if (r < R) {
      if (col0 < O) y[(size_t)r * ldy + col0] = a0[z];
      if (col1 < O) y[(size_t)r * ldy + col1] = a1[z];
    }
  }
}

inline void LaunchDenseSwigluFp8Decode(const uint8_t* Wg, const float* Sg, const uint8_t* Wu, const float* Su,
                                       const uint8_t* Wd, const float* Sd, int in_dim, int inter,
                                       const float* x, int ldx, float* mid, int ldm, float* out, int ldo,
                                       int R, hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluFp8Decode");
  CheckDenseStrides(in_dim, inter, ldx, ldm, ldo, "LaunchDenseSwigluFp8Decode");
  const int g_gu = (inter + 7) / 8, g_dn = (in_dim + 7) / 8;
  if (R <= 1) {
    DenseFp8GateUpSwigluKernel<1><<<g_gu, 256, 0, stream>>>(Wg, Sg, Wu, Su, inter, in_dim, x, ldx, mid, ldm, R);
    DenseFp8GemvKernel<1><<<g_dn, 256, 0, stream>>>(Wd, Sd, in_dim, inter, mid, ldm, out, ldo, R);
  } else if (R <= 4) {
    DenseFp8GateUpSwigluKernel<4><<<g_gu, 256, 0, stream>>>(Wg, Sg, Wu, Su, inter, in_dim, x, ldx, mid, ldm, R);
    DenseFp8GemvKernel<4><<<g_dn, 256, 0, stream>>>(Wd, Sd, in_dim, inter, mid, ldm, out, ldo, R);
  } else if (R <= 8) {
    DenseFp8GateUpSwigluKernel<8><<<g_gu, 256, 0, stream>>>(Wg, Sg, Wu, Su, inter, in_dim, x, ldx, mid, ldm, R);
    DenseFp8GemvKernel<8><<<g_dn, 256, 0, stream>>>(Wd, Sd, in_dim, inter, mid, ldm, out, ldo, R);
  } else {
    std::fprintf(stderr, "unsupported FP8 dense decode R=%d (expected 1..8)\n", R);
    std::abort();
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchDenseSwigluFp8Prefill(const uint8_t* Wg, const float* Sg, const uint8_t* Wu, const float* Su,
                                        const uint8_t* Wd, const float* Sd, int in_dim, int inter,
                                        const float* x, int ldx, float* mid, int ldm, float* out, int ldo,
                                        int R, hipStream_t stream = nullptr) {
  CheckDenseAlign(in_dim, inter, R, "LaunchDenseSwigluFp8Prefill");
  CheckDenseStrides(in_dim, inter, ldx, ldm, ldo, "LaunchDenseSwigluFp8Prefill");
  const dim3 g_gu((R + 63) / 64, (inter + 63) / 64);
  DenseFp8PrefillGateUpSwigluKernel<<<g_gu, 256, 0, stream>>>(
      Wg, Sg, Wu, Su, inter, in_dim, x, ldx, mid, ldm, R);
  const dim3 g_dn((R + 63) / 64, (in_dim + 63) / 64);
  DenseFp8PrefillGemmKernel<<<g_dn, 256, 0, stream>>>(
      Wd, Sd, in_dim, inter, mid, ldm, out, ldo, R);
  HIP_OK(hipGetLastError());
}

#endif  // !MODULAR_SKIP_SHARED_GLOBALS

}  // namespace crucible::qwen4
