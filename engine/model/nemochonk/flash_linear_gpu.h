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
#include <utility>

#include "../../exl3/exl3.h"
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

// Transformed FP16 input, then FP32 partial sums.
constexpr size_t GroupBytes(int rows, int in) {
  return size_t(rows) * (size_t(in) * sizeof(uint16_t) + kBlock * sizeof(float));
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

template <int K, int R>
__device__ __forceinline__ void ProjectBlock(float* y, const float* x, const uint32_t* tiles,
                                             const __half* suh, const __half* svh, int in, int out,
                                             uint32_t* lds, int col) {
  // Describe this block as its own matrix. Then the shared EXL3 code reduces into LDS.
  LinJob job{};
  job.tiles = tiles + size_t(col / 16) * (in / 16) * TileDwords(K);
  job.suh = suh;
  job.svh = svh + col;
  job.src = x;
  job.partial = reinterpret_cast<float*>(lds + size_t(R) * in / 2);
  job.dst = y + col;
  job.I = job.lds = in;
  job.O = kBlock;
  job.ldd = out;
  job.K = K;
  job.S = 1;
  job.R = R;
  job.epi = kEpiStore;
  LinGemvBody<K, R, kCacheSlcDlc, false, true, kCbMul1, kThreads / 32, kPrefetch, true>(
      job, GemvItem{0, 0, 0, kBlock / 16}, lds, true);
  // LinGemvBody ends with a barrier, so all partial sums are visible here.
  const int wave = threadIdx.x >> 5;
  if (wave < R) LinWriteBlock(job, wave, 0);
}

template <int K, int R>
static __global__ void __launch_bounds__(kThreads) Project(float* y, const float* x, const uint32_t* tiles,
                                                          const __half* suh, const __half* svh, int in, int out) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const size_t row = size_t(blockIdx.y) * R;
  ProjectBlock<K,R>(y+row*out,x+row*in,tiles,suh,svh,in,out,lds,blockIdx.x*kBlock);
}

struct FlashProjectionArgs {
  float* y;
  const float* x;
  const uint32_t* tiles;
  const __half *suh, *svh;
  int in, out;
};

template <int K, int R = kMaxRows>
void Launch(const FlashProjectionArgs& a, int rows, int groups) {
  if (rows == R) {
    Project<K, R><<<dim3(a.out / kBlock, groups), kThreads, GroupBytes(R, a.in)>>>(a.y, a.x, a.tiles, a.suh, a.svh,
                                                                                  a.in, a.out);
  } else if constexpr (R > 1) {
    Launch<K, R - 1>(a, rows, groups);
  }
}

template <size_t... N>
void Dispatch(const FlashProjectionArgs& a, int k, int rows, int groups, std::index_sequence<N...>) {
  (void)((k == kWidths[N] && (Launch<kWidths[N]>(a, rows, groups), true)) || ...);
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
// scratch: at least GpuLinearScratchBytes, or null when that is 0.
inline void GpuLinear(float* y, const float* x, const uint32_t* tiles, const uint16_t* suh, const uint16_t* svh,
                      int rows, int in, int out, int k, [[maybe_unused]] void* scratch) {
  using namespace linear_gpu;
  CheckShape(rows, in, out, k);
  if (rows == 0) return;
  if (!y || !x || !tiles || !suh || !svh)
    throw std::invalid_argument("NemoChonk Flash projection got a null pointer");
  FlashProjectionArgs args{y, x, tiles, reinterpret_cast<const __half*>(suh), reinterpret_cast<const __half*>(svh), in, out};
  constexpr auto widths = std::make_index_sequence<kWidths.size()>{};
  const int step = RowsPerGroup(in), groups = rows / step, tail = rows % step;
  if (groups) Dispatch(args, k, step, groups, widths);
  if (tail) {
    args.x += size_t(rows - tail) * in;
    args.y += size_t(rows - tail) * out;
    Dispatch(args, k, tail, 1, widths);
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
    linear_gpu::ProjectBlock<K,1>(y+r*dst_stride,x+r*src_stride,a.tiles,reinterpret_cast<const __half*>(a.su),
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

template<int K> static __global__ void __launch_bounds__(128) PanelProduct(Exl3GemmJob job) {
  __shared__ uint32_t ws[kGemmWeightWords];
  const Exl3GemmItem tile{0,0,int(blockIdx.y)*64,int(blockIdx.x)*4};
  Exl3GemmBody<K,4,true,false,2,false,false,true,false>(job,tile,ws);
}

inline void GpuPanel(float* y, const float* x, const uint32_t* tiles, const uint16_t* suh, const uint16_t* svh,
                     int rows, int in, int out, int k, uint16_t* scratch, int capacity=256) {
  linear_gpu::CheckShape(rows,in,out,k);
  if (!rows) return;
  if (rows>capacity || !scratch || !x || !y || !tiles || !suh || !svh || out>262144)
    throw std::invalid_argument("invalid Flash prefill panel");
  auto* xh = reinterpret_cast<__half*>(scratch);
  Transform<true><<<dim3(in/128,rows),32>>>(y,x,xh,reinterpret_cast<const __half*>(suh),in);
  HIP_OK(hipGetLastError());
  const Exl3GemmJob job{tiles,xh,y,nullptr,in,out,rows,1,k,rows,0};
  const dim3 grid(out/64,(rows+63)/64);
  switch (k) {
    case 1: PanelProduct<1><<<grid,128>>>(job); break;
    case 15: PanelProduct<15><<<grid,128>>>(job); break;
    case 2: PanelProduct<2><<<grid,128>>>(job); break;
    case 25: PanelProduct<25><<<grid,128>>>(job); break;
    case 35: PanelProduct<35><<<grid,128>>>(job); break;
    case 5: PanelProduct<5><<<grid,128>>>(job); break;
    case 6: PanelProduct<6><<<grid,128>>>(job); break;
    default: throw std::invalid_argument("unsupported Flash panel width");
  }
  HIP_OK(hipGetLastError());
  Transform<false><<<dim3(out/128,rows),32>>>(y,x,xh,reinterpret_cast<const __half*>(svh),out);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash
