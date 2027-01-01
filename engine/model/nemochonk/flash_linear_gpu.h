// SPDX-License-Identifier: Apache-2.0
// EXL3 mul1 projection for the NemoChonk Flash backend. HIP only.
//
// Each workgroup owns one block of 128 outputs and up to eight rows. It holds the
// transformed input and the partial sums in LDS, and reads its weights as one stream.
// The dot order does not depend on the row count, so a row has the same bits in every batch.
//
// Two or more HIP units in one binary: define MODULAR_SKIP_SHARED_GLOBALS before this
// include, because exl3.h otherwise defines shared kernels.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../../exl3/exl3.h"
#include "flash_schema.h"
#include "flash_window.h"
#include "ops.h"
#include "../../exl3/prefill_linear.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../runtime/fatal.h"

namespace crucible::nemochonk::flash {
namespace linear_gpu {

// Width codes: 15, 25 and 35 are K1.5, K2.5 and K3.5 (lane_window.h).
inline constexpr std::array kWidths{1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8};
inline constexpr int kBlock = 128;
inline constexpr int kThreads = 256;  // one wave for each 16 output columns
inline constexpr int kMaxRows = 8;
inline constexpr size_t kLdsBytes = 65536;

// Transformed FP16 input, then FP32 partial sums. Three rows use the four-row interleave when it fits.
constexpr size_t RowBytes(int in) { return size_t(in) * sizeof(uint16_t) + kBlock * sizeof(float); }
constexpr bool PadsThreeRows(int in) { return 4 * RowBytes(in) <= kLdsBytes; }
constexpr size_t GroupBytes(int rows, int in) {
  // A bundle can hold a narrower view that uses the padded layout, so three rows reserve space for it.
  if (rows == 3) return std::max(3 * RowBytes(in), std::min(4 * RowBytes(in), kLdsBytes));
  return size_t(rows) * RowBytes(in);
}

inline constexpr int kMaxInputs = (kLdsBytes / sizeof(uint16_t) - 2 * kBlock) / kBlock * kBlock;
static_assert(GroupBytes(1, kMaxInputs) <= kLdsBytes && GroupBytes(1, kMaxInputs + kBlock) > kLdsBytes);

constexpr int RowsPerGroup(int in) {
  return int(std::min<size_t>(kMaxRows, kLdsBytes / GroupBytes(1, in)));
}

constexpr bool SupportedWidth(int k) {
  for (const int width : kWidths) if (width == k) return true;
  return false;
}

inline void CheckShape(int rows, int in, int out, int k) {
  if (rows < 0 || in <= 0 || out <= 0 || in % kBlock || out % kBlock || in > kMaxInputs || !SupportedWidth(k))
    throw std::invalid_argument("Invalid NemoChonk Flash projection dimensions or EXL3 width");
}

// Write R transformed rows to LDS, one input pair of each row in turn.
template <int R, int Stride, bool In>
__device__ __forceinline__ void FillInterleaved(uint32_t* lds, const float* x, const __half* xh, const __half* suh, int in) {
  const int blocks = in >> 7, lane = int(threadIdx.x) & 31;
  for (int w = int(threadIdx.x) >> 5; w < R * blocks; w += kThreads / 32) {
    const int row = w / blocks, c = (w % blocks) * 128 + lane * 4;
    uint32_t pair[2];
    if constexpr (In) {
      const float* src = x + size_t(row) * in + c;
      float v[4] = {src[0], src[1], src[2], src[3]};
      uint16_t encoded[4];
      exl3::TransformIn(v, reinterpret_cast<const uint16_t*>(suh) + c, encoded);
      __builtin_memcpy(pair, encoded, sizeof(pair));
    } else {
      __builtin_memcpy(pair, xh + size_t(row) * in + c, sizeof(pair));
    }
    lds[(c / 2) * Stride + row] = pair[0];
    lds[(c / 2 + 1) * Stride + row] = pair[1];
  }
}

template <int K, int R, bool In = true>
__device__ __forceinline__ void ProjectBlock(float* y, const float* x, const __half* xh, const uint32_t* tiles,
                                             const __half* suh, const __half* svh, int in, int out,
                                             uint32_t* lds, int col) {
  // Describe this block as its own matrix. Then the shared EXL3 code reduces into LDS.
  LinJob job{};
  job.tiles = tiles + size_t(col / 16) * (in / 16) * TileDwords(K);
  job.suh = suh;
  job.svh = svh + col;
  job.src = x;
  job.xh = const_cast<__half*>(xh);
  job.partial = reinterpret_cast<float*>(lds + size_t(R) * in / 2);
  job.dst = y + col;
  job.I = job.lds = in;
  job.O = kBlock;
  job.ldd = out;
  job.K = K;
  job.S = 1;
  job.R = R;
  job.epi = kEpiStore;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 5);
  bool interleave = false;
  if constexpr (K == 35 && (R == 1 || R == 3 || R == 4)) {
    interleave = R != 3 || PadsThreeRows(in);
    constexpr int kStride = window::StrideOf(R);
    if (interleave) {
      job.partial = reinterpret_cast<float*>(lds + size_t(kStride) * in / 2);
      FillInterleaved<R, kStride, In>(lds, x, xh, suh, in);
      window::LocalBarrier();
      window::LdsGemv<K, R, kStride, R == 1 ? 4 : 8>(
          job.tiles + size_t(wave) * (in / 16) * TileDwords(K), lds, in / 16, wave, int(threadIdx.x) & 31,
          reinterpret_cast<float(*)[128]>(job.partial));
      window::LocalBarrier();
    }
  }
  if constexpr (!(K == 35 && (R == 1 || R == 4))) {
    if (!interleave) LinGemvBody<K, R, kCacheSlcDlc, false, true, kCbMul1, kThreads / 32, kPrefetch, true>(
        job, GemvItem{0, 0, 0, kBlock / 16}, lds, In);
  }
  // Both paths end with a barrier, so all partial sums are visible here.
  if (wave < R) LinWriteBlock(job, wave, 0);
}

static __global__ void __launch_bounds__(256) TransformLinearInKernel(
    __half* __restrict__ xh, const float* __restrict__ x, const uint16_t* __restrict__ suh, int rows, int in) {
  const int w = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
  const int blocks = in >> 7;
  const int row = w / blocks;
  if (row >= rows) return;
  const int col = (w % blocks) * 128 + (int(threadIdx.x) & 31) * 4;
  const float* src = x + size_t(row) * in + col;
  float v[4] = {src[0], src[1], src[2], src[3]};
  exl3::TransformIn(v, suh + col, reinterpret_cast<uint16_t*>(xh + size_t(row) * in + col));
}

template <int K, int R, bool In = true>
static __global__ void __launch_bounds__(kThreads) Project(float* y, const float* x, const __half* xh,
                                                           const uint32_t* tiles, const __half* suh,
                                                           const __half* svh, int in, int out) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const size_t row = size_t(blockIdx.y) * R;
  ProjectBlock<K, R, In>(y + row * out, In ? (x + row * in) : nullptr, In ? nullptr : (xh + row * in),
                         tiles, suh, svh, in, out, lds, int(blockIdx.x) * kBlock);
}

struct FlashProjectionArgs {
  float* y;
  const float* x;
  const __half* xh;
  const uint32_t* tiles;
  const __half *suh, *svh;
  int in, out;
};

template <int K, bool In, int R = kMaxRows>
void Launch(const FlashProjectionArgs& a, int rows, int groups) {
  if (rows == R) {
    Project<K, R, In><<<dim3(a.out / kBlock, groups), kThreads, GroupBytes(R, a.in)>>>(
        a.y, a.x, a.xh, a.tiles, a.suh, a.svh, a.in, a.out);
  } else if constexpr (R > 1) {
    Launch<K, In, R - 1>(a, rows, groups);
  }
}

template <bool In, size_t... N>
void Dispatch(const FlashProjectionArgs& a, int k, int rows, int groups, std::index_sequence<N...>) {
  (void)((k == kWidths[N] && (Launch<kWidths[N], In>(a, rows, groups), true)) || ...);
  const auto error = hipGetLastError();
  if (error != hipSuccess) throw FatalError(FatalKind::kDevice, 1, hipGetErrorString(error));
}

}  // namespace linear_gpu

// The kernels keep all intermediate values in LDS, so this is 0 for every valid shape.
inline size_t GpuLinearScratchBytes(int rows, int in, int out, int k) {
  linear_gpu::CheckShape(rows, in, out, k);
  return 0;
}

// y[rows, out] = x[rows, in] * W, without a bias. All pointers are device addresses.
// tiles: exl3_host::RepackTrellisToCrucible order. suh[in] and svh[out]: FP16 bits.
// in and out are multiples of 128, and in is at most kMaxInputs. y must not overlap x.
// Launches on the default stream and does not wait. No rows is a no-op.
// scratch: optional; when non-null, must hold at least rows * in * sizeof(__half) bytes
// (used to pre-transform inputs once when out >= 16384 and k is 35, 5, or 6).
inline void GpuLinear(float* y, const float* x, const uint32_t* tiles, const uint16_t* suh, const uint16_t* svh,
                      int rows, int in, int out, int k, void* scratch) {
  using namespace linear_gpu;
  CheckShape(rows, in, out, k);
  if (rows == 0) return;
  if (!y || !x || !tiles || !suh || !svh)
    throw std::invalid_argument("NemoChonk Flash projection got a null pointer");
  constexpr auto widths = std::make_index_sequence<kWidths.size()>{};
  const int step = RowsPerGroup(in), groups = rows / step, tail = rows % step;
  if (scratch && out >= 16384 && (k == 35 || k == 5 || k == 6)) {
    auto* xh = reinterpret_cast<__half*>(scratch);
    TransformLinearInKernel<<<(rows * (in / 128) + 7) / 8, 256>>>(xh, x, suh, rows, in);
    HIP_OK(hipGetLastError());
    FlashProjectionArgs args{y, nullptr, xh, tiles, reinterpret_cast<const __half*>(suh), reinterpret_cast<const __half*>(svh), in, out};
    if (groups) Dispatch<false>(args, k, step, groups, widths);
    if (tail) {
      args.xh += size_t(rows - tail) * in;
      args.y += size_t(rows - tail) * out;
      Dispatch<false>(args, k, tail, 1, widths);
    }
    return;
  }
  FlashProjectionArgs args{y, x, nullptr, tiles, reinterpret_cast<const __half*>(suh), reinterpret_cast<const __half*>(svh), in, out};
  if (groups) Dispatch<true>(args, k, step, groups, widths);
  if (tail) {
    args.x += size_t(rows - tail) * in;
    args.y += size_t(rows - tail) * out;
    Dispatch<true>(args, k, tail, 1, widths);
  }
}

struct ExpertView {
  const uint32_t* tiles;
  const uint16_t *su, *sv;
  int in, out, k;
};

// Route IDs stay on device. Each group reads exactly one expert descriptor,
// so even mixed bit widths and compacted widths have uniform control flow.
static __global__ void __launch_bounds__(256) ExpertProduct(float* y, const float* x,
    const ExpertView* weights, const int* ids, int src_stride, int dst_stride) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int r = blockIdx.y;
  const auto a = weights[ids[r]];
  if (int(blockIdx.x)*128 >= a.out) return;
  auto run = [&]<int K>() {
    linear_gpu::ProjectBlock<K,1,true>(y+r*dst_stride,x+r*src_stride,nullptr,a.tiles,reinterpret_cast<const __half*>(a.su),
                                       reinterpret_cast<const __half*>(a.sv),a.in,a.out,lds,blockIdx.x*linear_gpu::kBlock);
  };
  switch (a.k) {
    case 1: run.template operator()<1>(); break;
    case 15: run.template operator()<15>(); break;
    case 2: run.template operator()<2>(); break;
    case 25: run.template operator()<25>(); break;
  }
}

inline void GpuExpertRows(float* y, const float* x, const ExpertView* weights, const int* ids,
                          int count, int in, int out, bool broadcast) {
  ExpertProduct<<<dim3(out/128,count),256,linear_gpu::GroupBytes(1,in)>>>(y,x,weights,ids,broadcast ? 0 : in,out);
  HIP_OK(hipGetLastError());
}

// Bucket of an expert bit rate: K in {1, 15, 2, 25}.
__host__ __device__ constexpr int ExpertKIdx(int k) {
  return k == 1 ? 0 : (k == 15 ? 1 : (k == 2 ? 2 : 3));
}

// Store four expert outputs as FP32, or rounded to BF16 as the mix step reads them.
template <class OutT>
__device__ __forceinline__ void StoreExpertOut4(OutT* dst, const float v[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (std::is_same_v<OutT, uint16_t>) {
      const uint32_t u = __float_as_uint(v[i]);
      dst[i] = (u & 0x7fffffffu) > 0x7f800000u ? uint16_t((u >> 16) | 0x0040u)
                                                : uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    } else {
      dst[i] = v[i];
    }
  }
}

struct ExpertR1Plan {
  int n_tasks;
  int order[kMaxRouteK];
  uint32_t tasks[kMaxRouteK * (kExpert / 128)];
};

// Pre-transform a.down once per active expert, sort experts widest-first to eliminate W2 tail stalls,
// and build a compact 1D W1 task list with zero empty col >= w1.out blocks (0 ULP).
static __global__ void __launch_bounds__(256) PrepareExpertR1Kernel(
    ExpertR1Plan* __restrict__ plan, uint16_t* __restrict__ xh_w1,
    const float* __restrict__ x, const ExpertView* __restrict__ w1_table,
    const int* __restrict__ ids, int count) {
  const int w = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
  const int blocks = kRank >> 7;
  const int r = w / blocks;
  if (r < count) {
    const int col = (w % blocks) * 128 + (int(threadIdx.x) & 31) * 4;
    float v[4] = {x[col], x[col + 1], x[col + 2], x[col + 3]};
    exl3::TransformIn(v, w1_table[ids[r]].su + col, xh_w1 + size_t(r) * kRank + col);
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int ord[kMaxRouteK], widths[kMaxRouteK];
    for (int i = 0; i < count; ++i) {
      ord[i] = i;
      widths[i] = w1_table[ids[i]].out;
    }
    for (int i = 1; i < count; ++i) {
      const int oi = ord[i], wi = widths[i];
      int j = i - 1;
      while (j >= 0 && widths[j] < wi) {
        ord[j + 1] = ord[j];
        widths[j + 1] = widths[j];
        --j;
      }
      ord[j + 1] = oi;
      widths[j + 1] = wi;
    }
    int n = 0;
    for (int i = 0; i < count; ++i) {
      plan->order[i] = ord[i];
      const int cblocks = widths[i] >> 7;
      for (int cb = 0; cb < cblocks; ++cb) plan->tasks[n++] = (uint32_t(ord[i]) << 8) | uint32_t(cb);
    }
    plan->n_tasks = n;
  }
}

static __global__ void __launch_bounds__(linear_gpu::kThreads) ExpertW1FusedKernel(
    const ExpertR1Plan* __restrict__ plan, const uint16_t* __restrict__ xh_w1,
    uint16_t* __restrict__ xh_w2, const ExpertView* __restrict__ w1_table,
    const ExpertView* __restrict__ w2_table, const int* __restrict__ ids) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n = plan->n_tasks;
  for (int idx = int(blockIdx.x); idx < n; idx += int(gridDim.x)) {
    const uint32_t task = plan->tasks[idx];
    const int r = int(task >> 8), col = int(task & 255u) * linear_gpu::kBlock;
    const int id = ids[r];
    const auto w1 = w1_table[id], w2 = w2_table[id];
    auto run = [&]<int K>() {
      LinJob job{};
      job.tiles = w1.tiles + size_t(col / 16) * (w1.in / 16) * TileDwords(K);
      job.xh = const_cast<__half*>(reinterpret_cast<const __half*>(xh_w1 + size_t(r) * kRank));
      job.partial = reinterpret_cast<float*>(lds + size_t(w1.in) / 2);
      job.I = w1.in; job.O = linear_gpu::kBlock; job.S = 1; job.R = 1;
      LinGemvBody<K, 1, kCacheSlcDlc, false, true, kCbMul1, 8, kPrefetch, true>(job, {0, 0, 0, 8}, lds, false);
      if (int(threadIdx.x) < 32) {
        const int lane = int(threadIdx.x) & 31;
        float v[4];
        LinOutLane<true>(job.partial + lane * 4, reinterpret_cast<const __half*>(w1.sv + col + lane * 4), v);
#pragma unroll
        for (int i = 0; i < 4; ++i) vector_ops::Activate{v, true}(i);
        exl3::TransformIn(v, w2.su + col + lane * 4, xh_w2 + size_t(r) * kExpert + col + lane * 4);
      }
      __syncthreads();
    };
    switch (w1.k) {
      case 1: run.template operator()<1>(); break;
      case 15: run.template operator()<15>(); break;
      case 2: run.template operator()<2>(); break;
      case 25: run.template operator()<25>(); break;
    }
  }
}

template <class OutT>
static __global__ void __launch_bounds__(linear_gpu::kThreads) ExpertW2FastKernel(
    const ExpertR1Plan* __restrict__ plan, OutT* __restrict__ y, const uint16_t* __restrict__ xh_w2,
    const ExpertView* __restrict__ w2_table, const int* __restrict__ ids) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int r = plan->order[int(blockIdx.y)], id = ids[r];
  const auto w2 = w2_table[id];
  const int col = int(blockIdx.x) * linear_gpu::kBlock;
  if (col >= w2.out) return;
  auto run = [&]<int K>() {
    LinJob job{};
    job.tiles = w2.tiles + size_t(col / 16) * (w2.in / 16) * TileDwords(K);
    job.xh = const_cast<__half*>(reinterpret_cast<const __half*>(xh_w2 + size_t(r) * kExpert));
    job.partial = reinterpret_cast<float*>(lds + size_t(w2.in) / 2);
    job.I = w2.in; job.O = linear_gpu::kBlock; job.S = 1; job.R = 1;
    LinGemvBody<K, 1, kCacheSlcDlc, false, true, kCbMul1, 8, kPrefetch, true>(job, {0, 0, 0, 8}, lds, false);
    if (int(threadIdx.x) < 32) {
      const int lane = int(threadIdx.x) & 31;
      float v[4];
      LinOutLane<true>(job.partial + lane * 4, reinterpret_cast<const __half*>(w2.sv + col + lane * 4), v);
      StoreExpertOut4(y + size_t(r) * kRank + col + lane * 4, v);
    }
  };
  switch (w2.k) {
    case 1: run.template operator()<1>(); break;
    case 15: run.template operator()<15>(); break;
    case 2: run.template operator()<2>(); break;
    case 25: run.template operator()<25>(); break;
  }
}

template <class OutT>
inline void GpuExpertPair(OutT* y, const float* x, const ExpertView* w1_table,
                          const ExpertView* w2_table, const int* ids, int count,
                          uint16_t* xh_w2, uint8_t* xh_scratch) {
  if (!count) return;
  auto* plan = reinterpret_cast<ExpertR1Plan*>(xh_scratch);
  auto* xh_w1 = reinterpret_cast<uint16_t*>(xh_scratch + ((sizeof(ExpertR1Plan) + 255u) & ~255u));
  const int prep_blocks = (count * (kRank / 128) + 7) / 8;
  PrepareExpertR1Kernel<<<prep_blocks, 256>>>(plan, xh_w1, x, w1_table, ids, count);
  HIP_OK(hipGetLastError());
  ExpertW1FusedKernel<<<std::min(count * 44, 480), linear_gpu::kThreads, linear_gpu::GroupBytes(1, kRank)>>>(
      plan, xh_w1, xh_w2, w1_table, w2_table, ids);
  HIP_OK(hipGetLastError());
  ExpertW2FastKernel<<<dim3(kRank / 128, count), linear_gpu::kThreads, linear_gpu::GroupBytes(1, kExpert)>>>(
      plan, y, xh_w2, w2_table, ids);
  HIP_OK(hipGetLastError());
}


// The same scaled Hadamard transforms enclose the tiled WMMA product.
// One wave completes an entire 128-channel transform before any store.
template<bool Input> static __global__ void Transform(float* y, const float* x, __half* xh,
                                                      const __half* scale, int dim) {
  const int c = blockIdx.x*128 + (threadIdx.x&31)*4;
  const size_t off = size_t(blockIdx.y)*dim+c;
  if constexpr (Input) {
    float v[4] = {x[off],x[off+1],x[off+2],x[off+3]};
    exl3::TransformIn(v,reinterpret_cast<const uint16_t*>(scale+c),reinterpret_cast<uint16_t*>(xh+off));
  } else {
    float v[4];
    LinOutLane<true>(y+off,scale+c,v);
#pragma unroll
    for (int j=0;j<4;++j) y[off+j] = v[j];
  }
}

// Coalesced 8-row LDS transpose pack into [I/16][rows][16] (256-byte contiguous writes per a-group, 0 ULP).
static __global__ void __launch_bounds__(256) PackPanelInKernel(
    const float* __restrict__ x, __half* __restrict__ xh, const uint16_t* __restrict__ suh,
    int rows, int in) {
  __shared__ uint32_t tile[8][64];
  const int t = int(threadIdx.x), wave = t >> 5, lane = t & 31;
  const int blk = int(blockIdx.x), r0 = int(blockIdx.y) * 8;
  const int row = r0 + wave;
  const int col = blk * 128 + lane * 4;
  if (row < rows) {
    const float* src = x + size_t(row) * in + col;
    float v[4] = {src[0], src[1], src[2], src[3]};
    uint16_t encoded[4];
    exl3::TransformIn(v, suh + col, encoded);
    uint32_t w0, w1;
    __builtin_memcpy(&w0, encoded, 4);
    __builtin_memcpy(&w1, encoded + 2, 4);
    tile[wave][lane * 2] = w0;
    tile[wave][lane * 2 + 1] = w1;
  }
  __syncthreads();
  auto* dst32 = reinterpret_cast<uint32_t*>(xh);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = pass * 256 + t;
    const int g = idx >> 6, rl = (idx >> 3) & 7, d = idx & 7;
    const int gr = r0 + rl;
    if (gr < rows) {
      dst32[(size_t(blk * 8 + g) * size_t(rows) + size_t(gr)) * 8u + size_t(d)] = tile[rl][g * 8 + d];
    }
  }
}

template <int N>
struct PanelMultiSu {
  const uint16_t* su[N];
};

template <int N>
static __global__ void __launch_bounds__(256) PackPanelInMultiKernel(
    const float* __restrict__ x, __half* __restrict__ xh, PanelMultiSu<N> scales,
    int rows, int in) {
  __shared__ uint32_t tile[8][64];
  const int t = int(threadIdx.x), wave = t >> 5, lane = t & 31;
  const int blk = int(blockIdx.x), r0 = int(blockIdx.y) * 8;
  const int row = r0 + wave;
  const int col = blk * 128 + lane * 4;
  float s[4] = {};
  if (row < rows) {
    const float* src = x + size_t(row) * in + col;
    s[0] = src[0]; s[1] = src[1]; s[2] = src[2]; s[3] = src[3];
  }
  const size_t plane32 = size_t(rows) * size_t(in) / 2u;
  auto* base32 = reinterpret_cast<uint32_t*>(xh);
#pragma unroll
  for (int n = 0; n < N; ++n) {
    if (row < rows) {
      float v[4] = {s[0], s[1], s[2], s[3]};
      uint16_t encoded[4];
      exl3::TransformIn(v, scales.su[n] + col, encoded);
      uint32_t w0, w1;
      __builtin_memcpy(&w0, encoded, 4);
      __builtin_memcpy(&w1, encoded + 2, 4);
      tile[wave][lane * 2] = w0;
      tile[wave][lane * 2 + 1] = w1;
    }
    __syncthreads();
    uint32_t* dst32 = base32 + size_t(n) * plane32;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + t;
      const int g = idx >> 6, rl = (idx >> 3) & 7, d = idx & 7;
      const int gr = r0 + rl;
      if (gr < rows) {
        dst32[(size_t(blk * 8 + g) * size_t(rows) + size_t(gr)) * 8u + size_t(d)] = tile[rl][g * 8 + d];
      }
    }
    if (n + 1 < N) __syncthreads();
  }
}

// Fused packed EXL3 prefill GEMM: NB=2 column tiles per wave (128 output cols/WG),
// early A loads with ORDER=true, 2D MALL-grouped swizzle, and in-LDS LinOutLane epilogue.
template <int K, int RM>
static __global__ void __launch_bounds__(128) PanelFusedKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh,
    const uint16_t* __restrict__ svh, float* __restrict__ y, int rows, int in, int out) {
  const int gx = int(gridDim.x), gy = int(gridDim.y);
  const int linear = int(blockIdx.y) * gx + int(blockIdx.x);
  constexpr int kColGroup = 8;
  const int group_blocks = kColGroup * gy;
  const int grp = linear / group_blocks;
  const int rem = linear - grp * group_blocks;
  const int gcols = min(kColGroup, gx - grp * kColGroup);
  const int bx = grp * kColGroup + (rem % gcols);
  const int by = rem / gcols;
  const int b0 = bx * 8, first = by * (RM * 16);
  alignas(16) __shared__ float stage[16 * kFusedPad];
  const Exl3GemmJob job{tiles, xh, nullptr, nullptr, in, out, rows, 1, K, rows, 0};
  const Exl3GemmItem item{0, 0, first, b0};
  GemmF8 acc[2 * RM];
  PrefillWideBody<K, RM, 2, true, false, true>(job, item, reinterpret_cast<uint32_t*>(stage), acc);
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int col = b0 * 16 + lane * 4;
  __half sc[4];
  LinScaleLane(reinterpret_cast<const __half*>(svh), col, sc);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = first + r * 16;
    if (r0 >= rows) break;
    GemmGroupSync();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * 2 + n) * 16 + (lane & 15)] = acc[n * RM + r][z];
    }
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lr = wave * 4 + j;
      if (r0 + lr >= rows) break;
      float v[4];
      LinOutLane<true>(stage + lr * kFusedPad + lane * 4, sc, v);
      *reinterpret_cast<float4*>(y + size_t(r0 + lr) * out + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
  }
}

// Fused W1 GEMM + ReLU^2 activation + W2 packed EXL3 input transform (eliminates intermediate a.inner buffer traffic; 0 ULP).
template <int K, int RM>
static __global__ void __launch_bounds__(128) PanelFusedActPackKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh,
    const uint16_t* __restrict__ svh, const uint16_t* __restrict__ w2_su,
    __half* __restrict__ xh_out, int rows, int in, int out) {
  const int b0 = int(blockIdx.x) * 8, first = int(blockIdx.y) * (RM * 16);
  alignas(16) __shared__ float stage[16 * kFusedPad];
  const Exl3GemmJob job{tiles, xh, nullptr, nullptr, in, out, rows, 1, K, rows, 0};
  const Exl3GemmItem item{0, 0, first, b0};
  GemmF8 acc[2 * RM];
  PrefillWideBody<K, RM, 2, true, false, true>(job, item, reinterpret_cast<uint32_t*>(stage), acc);
  const int wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int col = b0 * 16 + lane * 4;
  __half sc[4];
  LinScaleLane(reinterpret_cast<const __half*>(svh), col, sc);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = first + r * 16;
    if (r0 >= rows) break;
    GemmGroupSync();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * 2 + n) * 16 + (lane & 15)] = acc[n * RM + r][z];
    }
    GemmGroupSync();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lr = wave * 4 + j;
      if (r0 + lr >= rows) break;
      float v[4];
      LinOutLane<true>(stage + lr * kFusedPad + lane * 4, sc, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) vector_ops::Activate{v, false}(i);
      uint16_t enc[4];
      exl3::TransformIn(v, w2_su + col, enc);
      uint16_t* dst = reinterpret_cast<uint16_t*>(xh_out) + PackedIndex(r0 + lr, col, rows);
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = enc[i];
    }
  }
}

inline void LaunchPanelFused(float* y, const __half* xh, const uint32_t* tiles, const uint16_t* svh,
                             int rows, int in, int out, int k) {
  const bool wide_rows = rows > 64 && (k == 35 || k == 5 || k == 6);
  const int row_tile = wide_rows ? 128 : 64;
  const dim3 grid(out / 128, (rows + row_tile - 1) / row_tile);
  auto run4 = [&]<int K>() { PanelFusedKernel<K, 4><<<grid, 128>>>(tiles, xh, svh, y, rows, in, out); };
  auto run8 = [&]<int K>() { PanelFusedKernel<K, 8><<<grid, 128>>>(tiles, xh, svh, y, rows, in, out); };
  if (wide_rows) {
    if (k == 35) run8.template operator()<35>();
    else if (k == 5) run8.template operator()<5>();
    else run8.template operator()<6>();
  } else {
    switch (k) {
      case 1: run4.template operator()<1>(); break;
      case 15: run4.template operator()<15>(); break;
      case 2: run4.template operator()<2>(); break;
      case 25: run4.template operator()<25>(); break;
      case 35: run4.template operator()<35>(); break;
      case 5: run4.template operator()<5>(); break;
      case 6: run4.template operator()<6>(); break;
      default: throw std::invalid_argument("unsupported Flash panel width");
    }
  }
  HIP_OK(hipGetLastError());
}

// PanelFusedKernel stores four floats at a time.
inline void CheckPanelOutput(const float* y) {
  if (!y || reinterpret_cast<uintptr_t>(y) % 16) throw std::invalid_argument("invalid Flash panel output");
}

inline void GpuPanel(float* y, const float* x, const uint32_t* tiles, const uint16_t* suh, const uint16_t* svh,
                     int rows, int in, int out, int k, uint16_t* scratch, int capacity=256) {
  linear_gpu::CheckShape(rows,in,out,k);
  if (!rows) return;
  CheckPanelOutput(y);
  if (rows>capacity || !scratch || !x || !tiles || !suh || !svh || out>262144)
    throw std::invalid_argument("invalid Flash prefill panel");
  auto* xh = reinterpret_cast<__half*>(scratch);
  PackPanelInKernel<<<dim3(in / 128, (rows + 7) / 8), 256>>>(x, xh, suh, rows, in);
  HIP_OK(hipGetLastError());
  LaunchPanelFused(y, xh, tiles, svh, rows, in, out, k);
}

// Fuse W1 GEMM + ReLU^2 + W2 input pack into xh_w2, then run W2 directly on xh_w2 (0 ULP).
inline void GpuPanelFfnPair(float* y, const float* x, const ExpertView& w1, const ExpertView& w2,
                            int rows, uint16_t* xh_w1, uint16_t* xh_w2) {
  linear_gpu::CheckShape(rows, w1.in, w1.out, w1.k);
  linear_gpu::CheckShape(rows, w2.in, w2.out, w2.k);
  if (!rows) return;
  CheckPanelOutput(y);
  if (!x || !w1.tiles || !w1.su || !w1.sv || !w2.tiles || !w2.su || !w2.sv || !xh_w1 || !xh_w2 ||
      w1.out != w2.in || (w1.k != 35 && w1.k != 5 && w1.k != 6))
    throw std::invalid_argument("invalid Flash FFN panel pair");
  auto* p1 = reinterpret_cast<__half*>(xh_w1);
  auto* p2 = reinterpret_cast<__half*>(xh_w2);
  PackPanelInKernel<<<dim3(w1.in / 128, (rows + 7) / 8), 256>>>(x, p1, w1.su, rows, w1.in);
  HIP_OK(hipGetLastError());
  const bool wide_rows = rows > 64 && (w1.k == 35 || w1.k == 5 || w1.k == 6);
  const int row_tile = wide_rows ? 128 : 64;
  const dim3 grid(w1.out / 128, (rows + row_tile - 1) / row_tile);
  if (wide_rows) {
    if (w1.k == 35) PanelFusedActPackKernel<35, 8><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
    else if (w1.k == 5) PanelFusedActPackKernel<5, 8><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
    else PanelFusedActPackKernel<6, 8><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
  } else {
    if (w1.k == 35) PanelFusedActPackKernel<35, 4><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
    else if (w1.k == 5) PanelFusedActPackKernel<5, 4><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
    else PanelFusedActPackKernel<6, 4><<<grid, 128>>>(w1.tiles, p1, w1.sv, w2.su, p2, rows, w1.in, w1.out);
  }
  HIP_OK(hipGetLastError());
  LaunchPanelFused(y, p2, w2.tiles, w2.sv, rows, w2.in, w2.out, w2.k);
}

template <int N>
inline void GpuPanelMulti(const ExpertView (&views)[N], float* const (&ys)[N], const float* x,
                          int rows, uint16_t* scratch) {
  const int in = views[0].in;
  PanelMultiSu<N> scales{};
  for (int i = 0; i < N; ++i) {
    linear_gpu::CheckShape(rows, views[i].in, views[i].out, views[i].k);
    if (views[i].in != in) throw std::invalid_argument("mismatched Flash panel multi input width");
    scales.su[i] = views[i].su;
  }
  if (!rows) return;
  if (!x || !scratch) throw std::invalid_argument("invalid Flash panel multi input");
  for (int i = 0; i < N; ++i) {
    CheckPanelOutput(ys[i]);
    if (!views[i].tiles || !views[i].su || !views[i].sv) throw std::invalid_argument("invalid Flash panel multi weights");
  }
  auto* xh = reinterpret_cast<__half*>(scratch);
  PackPanelInMultiKernel<N><<<dim3(in / 128, (rows + 7) / 8), 256>>>(x, xh, scales, rows, in);
  HIP_OK(hipGetLastError());
  const size_t plane = size_t(rows) * in;
  for (int i = 0; i < N; ++i) {
    LaunchPanelFused(ys[i], xh + size_t(i) * plane, views[i].tiles, views[i].sv,
                     rows, in, views[i].out, views[i].k);
  }
}
}  // namespace crucible::nemochonk::flash
