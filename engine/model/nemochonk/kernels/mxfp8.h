// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "panel.h"

namespace crucible::nemochonk::kernels {
// Only for checkpoint matrices with an explicit qscale_weight tensor.
// The unscaled GDP and latent projections stay in their original BF16 format.
struct Mx8Matrix {
  const uint8_t* values;  // [n,k] E4M3FN
  const uint8_t* scales;  // [n,k/32] biased exponents
  int n,k;
  bool striped = false;
};

namespace mx8 {
inline bool Shape(int n,int k) {
  constexpr int kMaxDense = 4 * 3072;
  return n>=1 && n<=kMaxDense && (k==3072 || k==4096 || k==2*3072 || k==kMaxDense);
}

// For the 4096-column projections, a 4 KiB row pitch maps simultaneous
// waves to the same channels. Store each 128-column strip of 64 rows
// contiguously instead. Scale groups follow the same permutation.
__device__ __forceinline__ unsigned StripOffset(unsigned i) {
  constexpr unsigned width = 4096, strip = 128, rows = 64;
  return (i & ~(width*rows-1)) | ((i & (width-strip))*rows) |
         ((i/width & (rows-1))*strip) | (i & (strip-1));
}

static __global__ void Pack(const uint16_t* src, const float* qscale, uint8_t* values,
                            uint8_t* scales, int* bad, bool striped) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  const float s=qscale[i/32];
  const uint16_t w=src[i];
  if (!format::ValidQScale(s) || (w&0x7f80)==0x7f80) {
    atomicExch(bad,1);
    return;
  }
  const unsigned e=__float_as_uint(s)>>23;
  const uint8_t code=format::EncodeE4(format::Expand(w)/s);
  // Rounding can lift the largest finite BF16 value to exactly 2^128.
  if (e+((code&127)>>3)>=262) { atomicExch(bad,1); return; }
  const unsigned dst = striped ? StripOffset(i) : i;
  if (!(i&31)) scales[dst/32]=e;
  values[dst]=code;
}

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Four = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Four Expand4(uint32_t w, uint8_t e) {
  const auto even=__builtin_bit_cast(Half2,format::HalfPair(w));
  const auto odd=__builtin_bit_cast(Half2,format::HalfPair(w>>8));
  Four a{float(even[0]),float(odd[0]),float(even[1]),float(odd[1])};
  a = (a*256.f)*format::Scale(e);
  // Only subnormal BF16 products can need a second rounding step.
  if (e<10) {
#pragma unroll
    for (int i=0;i<4;++i) a[i]=format::Expand(format::Bfloat(a[i]));
  }
  return a;
}

struct Fragments {
  Mx8Matrix matrix;
  __device__ __forceinline__ linear::Short16 operator()(size_t offset) const {
    if (matrix.striped) offset=StripOffset(offset);
    U32x4 raw;
    __builtin_memcpy(&raw,matrix.values+offset,sizeof(raw));
    const uint8_t e=matrix.scales[offset/32];
    linear::Short16 b;
#pragma unroll
    for (int i=0;i<4;++i) {
      const auto v=Expand4(raw[i],e);
#pragma unroll
      for (int j=0;j<4;++j) b[i*4+j]=short(__float_as_uint(v[j])>>16);
    }
    return b;
  }
};

// Keep the reduction identical to DenseDecode. K=3072 uses four chains.
// Sharing one eight-value load across all verify rows avoids rereading W.
template<int K,int Rows,bool Round>
__global__ void __launch_bounds__(linear::kNemoThreads) Gemv(Mx8Matrix matrix, const float* x,
                                                       float* y, int stride) {
  constexpr int chains=K==3072 ? 4 : 1;
  const int row=blockIdx.x*linear::kWaves+(threadIdx.x>>5), lane=threadIdx.x&31;
  if (row>=matrix.n) return;
  const int first=blockIdx.y*Rows;
  const auto wr=StreamRsrc(reinterpret_cast<const uint32_t*>(matrix.values),matrix.n*K);
  const auto sr=StreamRsrc(reinterpret_cast<const uint32_t*>(matrix.scales),matrix.n*K/32);
  float sums[Rows][chains]={};
  // Stage independent loads ahead of the single-chain K=4096 and longer
  // reductions without reordering their FMAs. K=3072 already has four chains.
  constexpr int unroll = chains==4 ? 1 : 4;
#pragma clang loop unroll_count(unroll)
  for (int t=0;t<K/chains;t+=256) {
#pragma unroll
    for (int g=0;g<chains;++g) {
      const int base=g*(K/chains)+t, j=base+lane*8;
      unsigned offset = row*K+j;
      if constexpr (K==4096) {
        if (matrix.striped) offset=StripOffset(offset);
      }
      const auto raw=__builtin_amdgcn_raw_buffer_load_b64(wr,offset,0,linear::kCold);
      const unsigned s=__builtin_amdgcn_raw_buffer_load_b32(sr,(offset/32)&~3u,0,linear::kCold);
      const uint8_t e=s>>((lane&12)*2);
#pragma unroll
      for (int i=0;i<2;++i) {
        const auto v=Expand4(raw[i],e);
#pragma unroll
        for (int r=0;r<Rows;++r) {
          const float* src=x+(first+r)*K+j+i*4;
#pragma unroll
          for (int h=0;h<4;++h) sums[r][g]=fmaf(v[h],src[h],sums[r][g]);
        }
      }
    }
  }
#pragma unroll
  for (int r=0;r<Rows;++r) {
    float z=sums[r][0];
    if constexpr (chains==4) {
      z=(z+sums[r][1])+(sums[r][2]+sums[r][3]);
#pragma unroll
      for (int d=1;d<32;d*=2) z+=__shfl_xor(z,d,32);
    } else z=linear::Sum(z);
    if (!lane) y[size_t(first+r)*stride+row]=Round ? format::Expand(format::Bfloat(z)) : z;
  }
}

template<int K,bool Round>
inline void Launch(Mx8Matrix matrix, const float* x, float* y, int rows, int stride, hipStream_t stream) {
  const int blocks=(matrix.n+linear::kWaves-1)/linear::kWaves;
  if (rows%4==0) Gemv<K,4,Round><<<dim3(blocks,rows/4),linear::kNemoThreads,0,stream>>>(matrix,x,y,stride);
  else if (rows==3) Gemv<K,3,Round><<<blocks,linear::kNemoThreads,0,stream>>>(matrix,x,y,stride);
  else if (rows==2) Gemv<K,2,Round><<<blocks,linear::kNemoThreads,0,stream>>>(matrix,x,y,stride);
  else Gemv<K,1,Round><<<dim3(blocks,rows),linear::kNemoThreads,0,stream>>>(matrix,x,y,stride);
}
}  // namespace mx8

// Use separate destinations. Zero the device error flag before loading and
// reject the entire matrix if it becomes nonzero. The source remains immutable.
inline hipError_t PackMx8(const uint16_t* w, const float* qscale, uint8_t* values, uint8_t* scales,
                          int n, int k, int* bad, hipStream_t stream, bool striped=false) {
  if (!mx8::Shape(n,k) || !w || !qscale || !values || !scales || !bad) return hipErrorInvalidValue;
  const size_t count=size_t(n)*k;
  if (linear::Overlap(w,count,values,count) || linear::Overlap(w,count,scales,count/32) ||
      linear::Overlap(qscale,count/32,values,count) || linear::Overlap(qscale,count/32,scales,count/32) ||
      linear::Overlap(values,count,scales,count/32) || linear::Overlap(w,count,bad,1) ||
      linear::Overlap(qscale,count/32,bad,1) || linear::Overlap(values,count,bad,1) ||
      linear::Overlap(scales,count/32,bad,1)) return hipErrorInvalidValue;
  if (striped && (k!=4096 || n%64)) return hipErrorInvalidValue;
  mx8::Pack<<<count/256,256,0,stream>>>(w,qscale,values,scales,bad,striped);
  return hipGetLastError();
}

inline hipError_t Mx8Panel(Mx8Matrix matrix,const float* x,float* y,int rows,int stride,hipStream_t stream) {
  const dim3 grid((matrix.n+127)/128,(rows+127)/128);
  linear::DensePanelKernel<<<grid,256,0,stream>>>(mx8::Fragments{matrix},x,y,rows,matrix.n,matrix.k,stride);
  return hipGetLastError();
}

// x comes from PrepareInput(...,true,...). BF16 WMMA uses scaled fragments,
// never an expanded global matrix. Exact mode keeps the single-row GEMV order.
template<bool Round=false>
inline hipError_t Mx8Project(Mx8Matrix matrix, const float* x, float* y, int rows,
                            int stride, bool exact, hipStream_t stream) {
  const int n=matrix.n,k=matrix.k;
  if (!matrix.values || !matrix.scales || !mx8::Shape(n,k) || !x || !y ||
      rows<1 || rows>4096 || stride<n) return hipErrorInvalidValue;
  const size_t count=size_t(n)*k, output=size_t(rows-1)*stride+n;
  if (linear::Overlap(x,size_t(rows)*k,y,output) || linear::Overlap(matrix.values,count,y,output) ||
      linear::Overlap(matrix.scales,count/32,y,output)) return hipErrorInvalidValue;
  if (rows>8 && !exact) {
    linear::DenseLdsKernel<mx8::Fragments,Round><<<dim3((n+63)/64,(rows+63)/64),linear::kNemoThreads,0,stream>>>(
        mx8::Fragments{matrix},x,y,rows,n,k,stride);
  } else if (k==3072) mx8::Launch<3072,Round>(matrix,x,y,rows,stride,stream);
  else if (k==4096) mx8::Launch<4096,Round>(matrix,x,y,rows,stride,stream);
  else if (k==2*3072) mx8::Launch<2*3072,Round>(matrix,x,y,rows,stride,stream);
  else mx8::Launch<4 * 3072,Round>(matrix,x,y,rows,stride,stream);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
