// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "formats.h"
#include "../../../gfx1151/cache_hints.h"

namespace crucible::nemochonk::kernels {
// Device pointer planes in Weights::Experts order: W1, S1, W2, S2.
// Each plane has 512 entries. Weight and scale rows need not be adjacent.
using ExpertTable = const uint8_t* const*;

namespace linear {
constexpr int kThreads = 128;
constexpr int kWaves = kThreads / 32;
constexpr int kTop = 10;
constexpr int kExperts = 512;
constexpr int kCold = 6;
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Short16 = short __attribute__((ext_vector_type(16)));

// E2M1 uses only the upper byte of a half. Two register permutations
// select eight magnitudes, then four more interleave signs and zero bytes.
__device__ __forceinline__ Half8 Unpack(unsigned p) {
  unsigned lo = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, p & 0x07070707u);
  unsigned hi = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, (p >> 4) & 0x07070707u);
  lo |= (p << 4) & 0x80808080u;
  hi |= p & 0x80808080u;
  const U32x4 v{__builtin_amdgcn_perm(hi,lo,0x040c000cu), __builtin_amdgcn_perm(hi,lo,0x050c010cu),
                __builtin_amdgcn_perm(hi,lo,0x060c020cu), __builtin_amdgcn_perm(hi,lo,0x070c030cu)};
  return __builtin_bit_cast(Half8,v);
}

__device__ __forceinline__ float Sum(float v) {
#pragma unroll
  for (int d=16; d; d/=2) v += __shfl_down(v,d,32);
  return v;
}

static __global__ void InputKernel(const float* x, float* y, unsigned n, bool mx) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i>=n) return;
  uint16_t raw = format::Bfloat(x[i]);
  if (mx) {
    int peak = raw & 0x7fff;
#pragma unroll
    for (int d=16;d;d/=2) peak = max(peak,__shfl_xor(peak,d,32));
    // 448 = 1.75 * 2^8, so the power-of-two boundary is significand 96.
    const int biased = max(0,(peak>>7)-8+((peak & 127)>96));
    if (peak) raw = format::Prepare(raw,format::Scale(biased));
  }
  y[i] = format::Expand(raw);
}

static __global__ void PrepareKernel(uint16_t* w, const float* scales, unsigned n, int* bad) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float s = scales[i/32];
  if (format::ValidQScale(s)) w[i] = format::Prepare(w[i],s);
  else atomicExch(bad,1);
}

// Four adjacent lanes consume one 32-value block. Scale only once after
// the eight products. This keeps tiny scales out of half arithmetic.
template<int Cache, int K, int N>
__global__ void __launch_bounds__(kThreads) ExpertKernel(
    ExpertTable table, const int* ids, const float* x, float* y, bool activate) {
  const int slot = blockIdx.y, lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
  const int id = ids[slot];
  if (unsigned(id) >= kExperts) {
    if (!lane) y[slot*N+row] = 0;
    return;
  }
  const int index = (K==768 ? 0 : 2*kExperts) + id;
  const auto wr = StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]),N*K/2);
  const auto sr = StreamRsrc(reinterpret_cast<const uint32_t*>(table[index+kExperts]),N*K/32);
  const float* src = x + (K == 768 ? slot/kTop : slot)*K;
  float sum = 0;
#pragma unroll 3
  for (int j=0; j<K; j+=256) {
    const unsigned p = __builtin_amdgcn_raw_buffer_load_b32(wr,lane*4,row*(K/2)+j/2,Cache);
    const unsigned s = __builtin_amdgcn_raw_buffer_load_b32(sr,(lane>>4)*4,row*(K/32)+j/32,Cache);
    const float scale = format::Scale(s >> ((lane & 12)*2));
    const Half8 a = Unpack(p);
    float part = 0;
#pragma unroll
    for (int i=0;i<8;++i) part = fmaf(float(a[i]),src[j+lane*8+i],part);
    sum = fmaf(part,scale,sum);
  }
  sum = Sum(sum);
  if (!lane) y[slot*N+row] = activate ? format::ClampedSquare(format::Expand(format::Bfloat(sum))) : sum;
}

template<int Cache>
__global__ void __launch_bounds__(kThreads) DenseKernel(
    const uint16_t* w, const float* x, float* y, int n, int k, int stride) {
  const int row = blockIdx.x*kWaves + (threadIdx.x>>5), lane = threadIdx.x & 31;
  if (row >= n) return;
  const auto rs = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(row)*k),k*2);
  const float* src = x + size_t(blockIdx.y)*k;
  float sum = 0;
#pragma unroll 3
  for (int j=0;j<k;j+=256) {
    const auto v = LoadB128<Cache>(rs,lane*16,j*2);
#pragma unroll
    for (int i=0;i<4;++i) {
      sum = fmaf(format::Expand(v[i]),src[j+lane*8+2*i],sum);
      sum = fmaf(format::Expand(v[i]>>16),src[j+lane*8+2*i+1],sum);
    }
  }
  sum = Sum(sum);
  if (!lane) y[size_t(blockIdx.y)*stride+row] = sum;
}

inline bool DenseShape(int rows, int n, int k, int stride) {
  return rows>0 && rows<=4096 && n>0 && n<=262144 && k>0 && k<=12288 && !(k%256) && stride>=n;
}
}  // namespace linear

// Project the prepared input, not the original FP32 tensor. A row comprises
// whole 32-value blocks. MXFP8 linears and routed experts use mx=true.
// Identical input and output pointers are valid. Partial overlap is not.
inline hipError_t PrepareInput(const float* x, float* y, size_t count, bool mx, hipStream_t stream) {
  if (!x || !y || !count || count%32 || count>0x7fffffffu) return hipErrorInvalidValue;
  linear::InputKernel<<<(count+255)/256,256,0,stream>>>(x,y,count,mx);
  return hipGetLastError();
}

// Run once at load for MXFP8 targets only. Clear *bad first and reject
// the entire tensor if it becomes nonzero. Plain BF16 needs no preparation.
inline hipError_t PrepareDense(uint16_t* w, const float* scales, size_t count, int* bad, hipStream_t stream) {
  if (!w || !scales || !bad || !count || count%32 || count>0x7fffffffu) return hipErrorInvalidValue;
  linear::PrepareKernel<<<(count+255)/256,256,0,stream>>>(w,scales,count,bad);
  return hipGetLastError();
}

// x[rows,k] and y[rows,stride] use FP32. The head has n=262144, k=3072.
inline hipError_t DenseDecode(const uint16_t* w, const float* x, float* y, int rows,
                              int n, int k, int stride, hipStream_t stream) {
  if (!w || !x || !y || !linear::DenseShape(rows,n,k,stride) || rows>8) return hipErrorInvalidValue;
  linear::DenseKernel<linear::kCold><<<dim3((n+3)/4,rows),linear::kThreads,0,stream>>>(w,x,y,n,k,stride);
  return hipGetLastError();
}

// ids[rows,10] selects a W1 or W2 table. W1 reads x[rows,768], W2 reads
// x[rows,10,4096]. Both outputs keep the routing order y[rows,10,N].
inline hipError_t ExpertDecode(ExpertTable table, const int* ids, int rows, const float* x,
                               float* y, bool down, bool activate, hipStream_t stream) {
  using namespace linear;
  if (!table || !ids || !x || !y || rows<1 || rows>8 || (down && activate)) return hipErrorInvalidValue;
  const dim3 grid((down ? 768 : 4096)/kWaves,rows*linear::kTop);
  if (down) ExpertKernel<kCold,4096,768><<<grid,kThreads,0,stream>>>(table,ids,x,y,false);
  else ExpertKernel<kCold,768,4096><<<grid,kThreads,0,stream>>>(table,ids,x,y,activate);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
