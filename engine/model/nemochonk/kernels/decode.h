// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "formats.h"
#include "expert_scales.h"
#include "../../../gfx1151/cache_hints.h"
#include "../../../gfx1151/channel_stagger.h"

namespace crucible::nemochonk::kernels {
// Device pointer planes in Weights::Experts order: W1, S1, W2, S2.
// Each plane has 512 entries. Weight and scale rows need not be adjacent.
// Packed=true reads the two scale planes in the expert_scales.h format.
using ExpertTable = const uint8_t* const*;

namespace linear {
constexpr int kNemoThreads = 128;
constexpr int kMaxDenseK = 4 * 3072;
constexpr int kWaves = kNemoThreads / 32;
constexpr int kTop = 10;
constexpr int kExperts = 512;
constexpr int kCold = 6;
using NemoHalf8 = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Short16 = short __attribute__((ext_vector_type(16)));

// E2M1 uses only the upper byte of a half. Two register permutations
// select eight magnitudes, then four more interleave signs and zero bytes.
__device__ __forceinline__ NemoHalf8 Unpack(unsigned p) {
  unsigned lo = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, p & 0x07070707u);
  unsigned hi = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, (p >> 4) & 0x07070707u);
  lo |= (p << 4) & 0x80808080u;
  hi |= p & 0x80808080u;
  const U32x4 v{__builtin_amdgcn_perm(hi,lo,0x040c000cu), __builtin_amdgcn_perm(hi,lo,0x050c010cu),
                __builtin_amdgcn_perm(hi,lo,0x060c020cu), __builtin_amdgcn_perm(hi,lo,0x070c030cu)};
  return __builtin_bit_cast(NemoHalf8,v);
}

__device__ __forceinline__ float Sum(float v) {
#pragma unroll
  for (int d=16; d; d/=2) v += __shfl_down(v,d,32);
  return v;
}

__device__ __forceinline__ uint16_t PrepareAtPeak(uint16_t raw,int peak) {
  // 448 = 1.75 * 2^8, so the power-of-two boundary is significand 96.
  const int biased = max(0,(peak>>7)-8+((peak & 127)>96));
  return peak ? format::Prepare(raw,format::Scale(biased)) : raw;
}

template<bool Activate>
__device__ __forceinline__ uint16_t InputBits(uint16_t raw,bool mx) {
  if constexpr (Activate) {
    // Unlike routed W1, the shared and dense clamps round only after squaring.
    const float z = fmaxf(0.f,16.f*tanhf(format::Expand(raw)/16.f));
    raw = format::Bfloat(z*z);
  }
  if (mx) {
    int peak = raw & 0x7fff;
#pragma unroll
    for (int d=16;d;d/=2) peak = max(peak,__shfl_xor(peak,d,32));
    raw = PrepareAtPeak(raw,peak);
  }
  return raw;
}

template<bool Activate>
__device__ __forceinline__ uint16_t InputValue(const float* x,unsigned i,bool mx) {
  return InputBits<Activate>(format::Bfloat(x[i]),mx);
}

template<bool Activate=false>
static __global__ void InputKernel(const float* x, float* y, unsigned n, bool mx) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) y[i]=format::Expand(InputValue<Activate>(x,i,mx));
}

static __global__ void PrepareKernel(uint16_t* w, const float* scales, unsigned n, int* bad) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float s = scales[i/32];
  if (format::ValidQScale(s) && (w[i]&0x7f80)!=0x7f80) {
    const auto rounded = format::Prepare(w[i],s);
    if ((rounded&0x7f80)!=0x7f80) { w[i]=rounded; return; }
  }
  atomicExch(bad,1);
}

// A W2 row has 16 strips of 128 bytes. Transpose strips within 16 rows,
// not the BF16 products or the accumulation order. Scales stay row-major.
__host__ __device__ __forceinline__ unsigned W2Offset(unsigned i) {
  return (i & ~0x7f80u) | ((i & 0x780u)<<4) | ((i & 0x7800u)>>4);
}

template<class = void>
__global__ void StripeW2(uint8_t* const* planes) {
  const int group = blockIdx.z, id = blockIdx.y, strip = blockIdx.x;
  auto* w = reinterpret_cast<U32x4*>(planes[(group*4+2)*linear::kExperts+id])+strip*2048;
  // Only the lower index of each pair writes the two strips. The diagonal
  // already has its final layout.
  for (unsigned i=threadIdx.x; i<2048; i+=blockDim.x) {
    unsigned j=W2Offset(i*16)/16;
    if (i<j) {
      U32x4 a=w[i], b=w[j];
      w[i]=b;
      w[j]=a;
    }
  }
}

// Halve the lanes per dot at every step. The lower half keeps the even
// dot. The upper half keeps the odd dot. Both use Sum's 16,8,4,2,1 tree.
template<int D,int Size>
__device__ __forceinline__ float ExpertFold(const float (&src)[Size]) {
  if constexpr (D==0) return src[0];
  else {
    constexpr int count=Size==1 ? 1 : Size/2;
    float dst[count];
#pragma unroll
    for (int i=0;i<count;++i) {
      const float x=src[2*i], y=src[Size==1 ? 0 : 2*i+1];
      const int peer=__float_as_int((threadIdx.x&D) ? x : y);
      int other;
      if constexpr (D==16) other=__builtin_amdgcn_permlanex16(peer,peer,0x76543210u,0xfedcba98u,false,false);
      else other=__builtin_amdgcn_mov_dpp(peer,0x160|D,15,15,true);
      dst[i]=(threadIdx.x&D) ? __int_as_float(other)+y : x+__int_as_float(other);
    }
    return ExpertFold<D/2>(dst);
  }
}

// W1 streams adjacent groups. Keep W2 columns half a matrix apart:
// 384 rows change the group index by 96, a multiple of its 16 phases.
template<int K,int N,int Cols>
__device__ __forceinline__ int ExpertRow(int c) {
  static_assert(Cols==1 || Cols==2);
  if constexpr (K==768) return (blockIdx.x*kWaves+(threadIdx.x>>5))*Cols+c;
  return blockIdx.x*kWaves+(threadIdx.x>>5)+c*(N/Cols);
}

// Four adjacent lanes consume one 32-value block. Scale only once after
// the eight products. This keeps tiny scales out of half arithmetic.
// As for the BF16 projections, use finite model activations (|x| < 2^122).
template<int Cache, int K, int N, bool Stagger, int Count, bool Striped=false, int Cols=1, bool Packed=false>
__device__ __forceinline__ void ExpertRows(
    ExpertTable table, int id, const int* slots, const float* x, float* y, bool activate, int valid=Count) {
  const int lane = threadIdx.x & 31;
  const int index = (K==768 ? 0 : 2*kExperts) + id;
  const auto wr = StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]),N*K/2);
  const auto* scales=reinterpret_cast<const uint32_t*>(table[index+kExperts]);
  // Only wide grouped decode has a partial tile. Distribute those route
  // IDs across the wave instead of reserving 32 scalar register pairs.
  const int route=Count>4 ? slots[min(lane,valid-1)] : 0;
  const float* src[Count];
#pragma unroll
  for (int r=0;r<Count;++r) {
    if constexpr (Count>4) {
      const int slot=__shfl(route,r,32);
      src[r]=x+(K==768 ? slot/kTop : slot)*K;
    } else src[r]=x+(K==768 ? slots[r]/kTop : slots[r])*K;
  }
  // One coalesced read per scale row. Wave-local row numbers belong in
  // voffset: a divergent soffset emits a serialized waterfall loop.
  unsigned exps[Cols];
  if constexpr (Packed && K==768 && Cols==2) {
    // One aligned vector covers both adjacent rows. Lanes 0..2 read the
    // first twelve scales. Lanes 3..5 read the next twelve.
    U32x4 pair;
    __builtin_memcpy(&pair,scales+2*ExpertRow<K,N,Cols>(0),sizeof(pair));
    const unsigned a=lane<3 ? pair[0] : pair[1], b=lane<3 ? pair[2] : pair[3];
    const unsigned q=lane<3 ? lane : min(lane-3,2);
    exps[0]=expert_scales::ExpandQuad(a,q,a>>24);
    exps[1]=expert_scales::ExpandQuad(b,q,b>>24);
    if (a>=expert_scales::kEscape) exps[0]=scales[(a&65535u)+q];
    if (b>=expert_scales::kEscape) exps[1]=scales[(b&65535u)+q];
  } else {
#pragma unroll
    for (int c=0;c<Cols;++c) {
      const int row=ExpertRow<K,N,Cols>(c);
      const auto quad=row*(K/128)+min(lane,K/128-1);
      if constexpr (Packed) exps[c]=expert_scales::UnpackScaleQuad<K==4096>(scales,quad);
      else exps[c]=__builtin_amdgcn_raw_buffer_load_b32(StreamRsrc(scales,N*K/32),quad*4,0,Cache);
    }
  }
  // Use physical coordinates, never the route slot or token index. This
  // keeps the same tree when an expert moves between verify and AR calls.
  const ChannelStagger phase{K/256, DenseChannelOffset(K/256,threadIdx.x>>5,blockIdx.x)};
  float sum[Cols][Count]={};
  constexpr int unroll=Count==1 ? 4 : 1;
#pragma clang loop unroll_count(unroll)
  for (int step=0;step<K/256;++step) {
    const int j = (Stagger ? phase(step) : step)*256;
    float scale[Cols];
    NemoHalf8 a[Cols];
#pragma unroll
    for (int c=0;c<Cols;++c) {
      unsigned offset = ExpertRow<K,N,Cols>(c)*(K/2)+lane*4+j/2;
      if constexpr (Striped) offset=W2Offset(offset);
      const unsigned p = __builtin_amdgcn_raw_buffer_load_b32(wr,offset,0,Cache);
      const unsigned s = __shfl(exps[c],j/128+(lane>>4),32);
      scale[c] = format::Scale(s >> ((lane & 12)*2));
      a[c] = Unpack(p);
    }
    if constexpr (Count>4) {
      // Keep eight independent input loads in flight for each four routes.
#pragma unroll
      for (int base=0;base<Count;base+=4) {
        if (base>=valid) continue;
        float v[4][8];
#pragma unroll
        for (int r=0;r<4;++r) __builtin_memcpy(v[r],src[base+r]+j+lane*8,sizeof(v[r]));
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int r=0;r<4;++r) for (int c=0;c<Cols;++c) {
          float part=0;
#pragma unroll
          for (int i=0;i<8;++i) part=fmaf(float(a[c][i]),v[r][i],part);
          sum[c][base+r]=fmaf(part,scale[c],sum[c][base+r]);
        }
      }
    } else {
#pragma unroll
      for (int r=0;r<Count;++r) for (int c=0;c<Cols;++c) {
        float part=0;
#pragma unroll
        for (int i=0;i<8;++i) part=fmaf(float(a[c][i]),src[r][j+lane*8+i],part);
        sum[c][r]=fmaf(part,scale[c],sum[c][r]);
      }
    }
  }
  if constexpr (Cols==1) {
#pragma unroll
    for (int r=0;r<Count;++r) {
      const int row=ExpertRow<K,N,Cols>(0);
      const float value=Sum(sum[0][r]);
      if constexpr (Count>4) {
        const int dst=__shfl(route,r,32);
        if (!lane && r<valid) y[dst*N+row]=activate ? format::ClampedSquare(format::Expand(format::Bfloat(value))) : value;
      } else if (!lane) y[slots[r]*N+row]=activate ? format::ClampedSquare(format::Expand(format::Bfloat(value))) : value;
    }
  } else {
    static_assert(Cols==2 && Count<=16);
    float parts[Cols*(Count==3 ? 4 : Count)]={};
#pragma unroll
    for (int r=0;r<Count;++r) for (int c=0;c<Cols;++c) parts[2*r+c]=sum[c][r];
    const float value=ExpertFold<16>(parts);
    // Lane bit 4 selects the column. Bits 3 through 0 select the route
    // in reverse order. Suppress the unused lanes, including a padded 4th.
    const int r=__builtin_bitreverse32(unsigned(lane))>>28;
    const int row=ExpertRow<K,N,Cols>(lane>>4);
    int dst=0;
    if constexpr (Count>4) dst=__shfl(route,r,32);
    else {
#pragma unroll
      for (int i=0;i<Count;++i) if (r==i) dst=slots[i];
    }
    if (r<valid) y[dst*N+row]=activate ? format::ClampedSquare(format::Expand(format::Bfloat(value))) : value;
  }
}

// The first slot for each expert computes every matching route in the window.
// A wave ballot covers slots 0..31 and a second one covers slots 32..39.
// Use route IDs, not the top-k rank: ranks can change between draft rows.
template<int Cache, int K, int N, bool Stagger=true, bool Merge=false, bool Striped=false, int Cols=1, bool Packed=false>
__device__ __forceinline__ void ExpertBody(
    ExpertTable table, const int* ids, const float* x, float* y, bool activate, int count) {
  const int slot=blockIdx.y, lane=threadIdx.x&31;
  const int id=ids[slot];
  if (unsigned(id)>=kExperts) {
    if (lane<Cols) y[slot*N+ExpertRow<K,N,Cols>(lane)]=0;
    return;
  }
  if constexpr (Merge) {
    const uint64_t low=__ballot(lane<count && ids[lane]==id);
    const uint64_t high=__ballot(lane+32<count && ids[lane+32]==id);
    uint64_t mask=low|(high<<32);
    int n=__popcll(mask);
    // A legal top-10 list has unique IDs. Repeated IDs within a single
    // list can exceed four matches; keep the independent path in that case.
    if (n>1 && n<=4) {
      if (slot!=__builtin_ctzll(mask)) return;
      int selected[4]={};
#pragma unroll
      for (int r=0;r<4;++r) {
        if (r<n) selected[r]=__builtin_ctzll(mask);
        mask&=mask-1;
      }
      if (n==2) ExpertRows<Cache,K,N,Stagger,2,Striped,Cols,Packed>(table,id,selected,x,y,activate);
      else if (n==3) ExpertRows<Cache,K,N,Stagger,3,Striped,Cols,Packed>(table,id,selected,x,y,activate);
      else ExpertRows<Cache,K,N,Stagger,4,Striped,Cols,Packed>(table,id,selected,x,y,activate);
      return;
    }
  }
  ExpertRows<Cache,K,N,Stagger,1,Striped,Cols,Packed>(table,id,&slot,x,y,activate);
}

template<int Cache, int K, int N, bool Stagger=true, bool Merge=false, bool Striped=false, int Cols=1, bool Packed=false>
__global__ void __launch_bounds__(kNemoThreads) ExpertKernel(
    ExpertTable table, const int* ids, const float* x, float* y, bool activate) {
  ExpertBody<Cache,K,N,Stagger,Merge,Striped,Cols,Packed>(table,ids,x,y,activate,gridDim.y);
}

// Match the four streams of the lossless head decoder, including the
// ascending lane tree. R=4 shares each weight load across the verify rows.
template<int Rows>
__global__ void __launch_bounds__(kNemoThreads) HeadKernel(
    const uint16_t* w, const float* x, float* y, int n, int stride) {
  const int row=blockIdx.x*kWaves+(threadIdx.x>>5), lane=threadIdx.x&31;
  if (row>=n) return;
  constexpr int k=3072;
  const auto rs=StreamRsrc(reinterpret_cast<const uint32_t*>(w),unsigned(n)*k*2);
  const int first=blockIdx.y*Rows;
  float sum[Rows][4]={};
#pragma unroll 1
  for (int t=0;t<3;++t) {
#pragma unroll
    for (int g=0;g<4;++g) {
      int j=g*768+t*256+lane*8;
      const auto v=LoadB128<kCold>(rs,(row*k+j)*2,0);
#pragma unroll
      for (int r=0;r<Rows;++r) {
        const float* src=x+(first+r)*k+j;
#pragma unroll
        for (int i=0;i<4;++i) {
          sum[r][g]=fmaf(format::Expand(v[i]),src[2*i],sum[r][g]);
          sum[r][g]=fmaf(format::Expand(v[i]>>16),src[2*i+1],sum[r][g]);
        }
      }
    }
  }
#pragma unroll
  for (int r=0;r<Rows;++r) {
    float v=(sum[r][0]+sum[r][1])+(sum[r][2]+sum[r][3]);
#pragma unroll
    for (int d=1;d<32;d*=2) v+=__shfl_xor(v,d,32);
    if (!lane) y[size_t(first+r)*stride+row]=v;
  }
}

template<int Cache,int Rows=1>
__global__ void __launch_bounds__(kNemoThreads) DenseKernel(
    const uint16_t* w, const float* x, float* y, int n, int k, int stride) {
  const int row = blockIdx.x*kWaves + (threadIdx.x>>5), lane = threadIdx.x & 31;
  if (row >= n) return;
  const auto rs = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(blockIdx.x)*kWaves*k),kWaves*k*2);
  const size_t first = size_t(blockIdx.y)*Rows;
  float sum[Rows] = {};
  constexpr int unroll = Rows==1 ? 3 : 1;
#pragma clang loop unroll_count(unroll)
  for (int j=0;j<k;j+=256) {
    const auto v = LoadB128<Cache>(rs,(row%kWaves)*k*2+lane*16,j*2);
#pragma unroll
    for (int r=0;r<Rows;++r) {
      const float* src = x + (first+r)*k+j+lane*8;
#pragma unroll
      for (int i=0;i<4;++i) {
        sum[r] = fmaf(format::Expand(v[i]),src[2*i],sum[r]);
        sum[r] = fmaf(format::Expand(v[i]>>16),src[2*i+1],sum[r]);
      }
    }
  }
#pragma unroll
  for (int r=0;r<Rows;++r) {
    float result=Sum(sum[r]);
    if (!lane) y[(first+r)*stride+row] = result;
  }
}

inline bool DenseShape(int rows, int n, int k, int stride) {
  return rows>0 && rows<=4096 && n>0 && n<=262144 && k>0 && k<=kMaxDenseK && !(k%256) && stride>=n;
}
}  // namespace linear

// Project the prepared input, not the original FP32 tensor. A row comprises
// whole 32-value blocks. MXFP8 linears and routed experts use mx=true.
// Identical input and output pointers are valid. Partial overlap is not.
inline hipError_t PrepareInput(const float* x, float* y, size_t count, bool mx, hipStream_t stream) {
  if (!x || !y || !count || count%32 || count>0x7fffffffu) return hipErrorInvalidValue;
  linear::InputKernel<><<<(count+255)/256,256,0,stream>>>(x,y,count,mx);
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
  if (!w || !x || !y || !linear::DenseShape(rows,n,k,stride)) return hipErrorInvalidValue;
  const int blocks=(n+linear::kWaves-1)/linear::kWaves;
  if (k==3072 && rows%4==0)
    linear::HeadKernel<4><<<dim3(blocks,rows/4),linear::kNemoThreads,0,stream>>>(w,x,y,n,stride);
  else if (k==3072 && rows==3)
    linear::HeadKernel<3><<<blocks,linear::kNemoThreads,0,stream>>>(w,x,y,n,stride);
  else if (k==3072 && rows==2)
    linear::HeadKernel<2><<<blocks,linear::kNemoThreads,0,stream>>>(w,x,y,n,stride);
  else if (k==3072)
    linear::HeadKernel<1><<<dim3(blocks,rows),linear::kNemoThreads,0,stream>>>(w,x,y,n,stride);
  else if (rows%4==0)
    linear::DenseKernel<linear::kCold,4><<<dim3(blocks,rows/4),linear::kNemoThreads,0,stream>>>(w,x,y,n,k,stride);
  else if (rows==3)
    linear::DenseKernel<linear::kCold,3><<<blocks,linear::kNemoThreads,0,stream>>>(w,x,y,n,k,stride);
  else if (rows==2)
    linear::DenseKernel<linear::kCold,2><<<blocks,linear::kNemoThreads,0,stream>>>(w,x,y,n,k,stride);
  else linear::DenseKernel<linear::kCold><<<dim3(blocks,rows),linear::kNemoThreads,0,stream>>>(w,x,y,n,k,stride);
  return hipGetLastError();
}

// ids[rows,10] selects a W1 or W2 table. W1 reads x[rows,768], W2 reads
// x[rows,10,4096]. Both outputs keep the routing order y[rows,10,N].
// Packed W2 has the column-major layout of sparse_decode.h, not this one.
template<bool StripedW2=false,int Cols=1,bool Packed=false>
inline hipError_t ExpertDecode(ExpertTable table, const int* ids, int rows, const float* x,
                               float* y, bool down, bool activate, hipStream_t stream) {
  using namespace linear;
  if (!table || !ids || !x || !y || rows<1 || rows>4096 || (down && (activate || Packed))) return hipErrorInvalidValue;
  const dim3 grid((down ? 768 : 4096)/(kWaves*Cols),rows*linear::kTop);
  // Only the 2048-byte W2 rows benefit from channel rotation.
  const bool merge=rows>=2 && rows<=4;
  if (down) {
    if constexpr (!Packed) {
      if (merge) ExpertKernel<kCold,4096,768,true,true,StripedW2,Cols><<<grid,kNemoThreads,0,stream>>>(table,ids,x,y,false);
      else ExpertKernel<kCold,4096,768,true,false,StripedW2,Cols><<<grid,kNemoThreads,0,stream>>>(table,ids,x,y,false);
    }
  } else if (merge) ExpertKernel<kCold,768,4096,false,true,false,Cols,Packed><<<grid,kNemoThreads,0,stream>>>(table,ids,x,y,activate);
  else ExpertKernel<kCold,768,4096,false,false,false,Cols,Packed><<<grid,kNemoThreads,0,stream>>>(table,ids,x,y,activate);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
