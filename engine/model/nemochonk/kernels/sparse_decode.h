// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefill.h"
#include "w2_layout.h"

// Decode W2 from the column-major layout and skip each input that is exactly
// zero in every route of the group. The clamped squared ReLU gives most of them.
// A zero input adds +0 to the dense sum, so both kernels return equal bits.
namespace crucible::nemochonk::kernels::sparse {
using linear::NemoHalf8;
using linear::kExperts;
using Float4 = float __attribute__((ext_vector_type(4)));
using U32x8 = unsigned __attribute__((ext_vector_type(8)));
constexpr int kIndex=2*kExperts;

template<int Count> using Sums=float[Count][8];

// Lists the active columns of one chain in accumulation order. The first five
// phases occur twice: their late rows belong to the end of the rotated sum.
struct Columns {
  uint64_t now,next,last;
  int base=0;
  __device__ __forceinline__ Columns(uint64_t lo,uint64_t hi,int first) {
    const int shift=first*8;
    if (shift>=64) { const uint64_t t=lo; lo=hi; hi=t; }
    const int s=shift&63;
    now=s ? (lo>>s)|(hi<<(64-s)) : lo;
    next=s ? (hi>>s)|(lo<<(64-s)) : hi;
    last=now&((uint64_t(1)<<(8*w2::kExtraPhases))-1);
  }
  // Bits 3 and up give the step. Bits 0 to 2 give the input in its chain.
  __device__ __forceinline__ int Next() {
    if (!now) {
      now=next; next=last; last=0; base+=64;
      if (!now) { now=next; next=0; base+=64; }
    }
    if (!now) return -1;
    const int bit=__builtin_ctzll(now);
    now&=now-1;
    return base+bit;
  }
};

struct Source {
  // Buffer loads keep the wait counts exact. A flat load would drain the ring.
  __amdgpu_buffer_rsrc_t weights,scales;
  int line,first;
  int delay;  // Steps before the first term of the rows in this lane.
};

// Accumulate one of the 32 chains of the dense kernel for 256 rows. Each lane
// owns eight rows. Depth loads stay in flight across the zero inputs.
template<int Count,int Depth,int Cache>
__device__ __forceinline__ void Chain(const Source& s,const float* const (&src)[Count],int chain,Sums<Count>& sum) {
  const int lane=threadIdx.x&31;
  Float4 x[Count];
  bool live[4]={};
#pragma unroll
  for (int r=0;r<Count;++r)
#pragma unroll
    for (int j=0;j<4;++j) {
      x[r][j]=src[r][(j*4+lane/8)*256+chain*8+lane%8];
    }
#pragma unroll
  for (int r=0;r<Count;++r)
#pragma unroll
    for (int j=0;j<4;++j) live[j]|=x[r][j]!=0;
  // Sixteen steps of 256 inputs. One lane reads the codes of its rows for all.
  const unsigned row=((s.line*8+chain/4)*32+lane)*32;
  const U32x8 codes=__builtin_shufflevector(LoadB128<0>(s.scales,row,0),LoadB128<0>(s.scales,row,16),0,1,2,3,4,5,6,7);
  const uint64_t lo=__ballot(live[0])|(uint64_t(__ballot(live[1]))<<32);
  const uint64_t hi=__ballot(live[2])|(uint64_t(__ballot(live[3]))<<32);
  Columns columns(lo,hi,s.first);
  bool raw=false;
#pragma unroll
  for (int i=0;i<8;++i) raw|=codes[i]>=expert_scales::kEscape;
  raw=__ballot(raw)!=0;
#pragma unroll
  for (int r=0;r<Count;++r)
#pragma unroll
    for (int i=0;i<8;++i) sum[r][i]=0;
  Sums<Count> part={};
  int at[Depth];
  unsigned word[Depth];
  unsigned offset=0;
  auto load=[&](int d) {
    at[d]=columns.Next();
    // After the last column, read the same line again. The list ends first.
    if (at[d]>=0) offset=w2::Offset(s.line,((s.first+(at[d]>>3))&15)*256+chain*8+(at[d]&7));
    word[d]=__builtin_amdgcn_raw_buffer_load_b32(s.weights,lane*4,offset,Cache);
  };
#pragma unroll
  for (int d=0;d<Depth;++d) load(d);
  for (;;) {
#pragma unroll
    for (int d=0;d<Depth;++d) {
      if (at[d]<0) return;
      const int step=at[d]>>3, t=(s.first+step)&15;
      const NemoHalf8 w=linear::Unpack(word[d]);
#pragma unroll
      for (int r=0;r<Count;++r) {
        const float v=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[r][t>>2]),(t&3)*8+(at[d]&7)));
#pragma unroll
        for (int i=0;i<8;++i) part[r][i]=fmaf(float(w[i]),v,part[r][i]);
      }
      load(d);
      const int peer=at[(d+1)%Depth];
      if (peer>=0 && (peer>>3)==step) continue;
      const unsigned code=codes[t>>1], bits=code>>((t&1)*16);
      float scale[8];
#pragma unroll
      for (int i=0;i<8;++i) scale[i]=__uint_as_float((expert_scales::kBase+((bits>>(2*i))&3))<<23);
      if (raw && code>=expert_scales::kEscape) {
        const auto quad=__builtin_amdgcn_raw_buffer_load_b64(s.scales,((code&65535)+(t&1)*2)*4,0,0);
#pragma unroll
        for (int i=0;i<8;++i) scale[i]=format::Scale(quad[i/4]>>(i%4*8));
      }
      // Rows outside their 16 steps add a zero. This needs no second copy of
      // the sums. The clamped activations keep every partial sum finite.
      const bool active=unsigned(step-s.delay)<16u;
#pragma unroll
      for (int i=0;i<8;++i) scale[i]=active ? scale[i] : 0;
#pragma unroll
      for (int r=0;r<Count;++r)
#pragma unroll
        for (int i=0;i<8;++i) {
          sum[r][i]=fmaf(part[r][i],scale[i],sum[r][i]);
          part[r][i]=0;
        }
    }
  }
}

// The dense kernel folds 32 chains at distances 16, 8, 4, 2, 1. A wave folds
// its own chains first. Span=1 is a chain, Span=2 has distance 16.
template<int Span,int Count,int Depth,int Cache>
__device__ __forceinline__ void Fold(const Source& s,const float* const (&src)[Count],int chain,Sums<Count>& sum) {
  if constexpr (Span==1) Chain<Count,Depth,Cache>(s,src,chain,sum);
  else {
    Fold<Span/2,Count,Depth,Cache>(s,src,chain,sum);
    Sums<Count> peer;
    Fold<Span/2,Count,Depth,Cache>(s,src,chain+32/Span,peer);
#pragma unroll
    for (int r=0;r<Count;++r)
#pragma unroll
      for (int i=0;i<8;++i) sum[r][i]+=peer[r][i];
  }
}

// One workgroup computes 256 rows for up to four routes of one expert.
template<int Count,int Waves,int Depth,int Cache>
__device__ __forceinline__ void Group(ExpertTable table,int expert,const int* slots,const float* x,float* y,float* folds) {
  // The compiler cannot see that the wave index is uniform. A divergent
  // column address would become a waterfall loop around each load.
  const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/32);
  const int lane=threadIdx.x&31, line=blockIdx.x;
  const int first=w2::FirstPhase(line);
  const Source source{StreamRsrc(reinterpret_cast<const uint32_t*>(table[kIndex+expert]),w2::kBytes),
                      StreamRsrc(reinterpret_cast<const uint32_t*>(table[kIndex+kExperts+expert]),2*w2::kScaleCodes),line,first,
                      (line*w2::kLineRows+lane*8)/w2::kPhaseRows-first};
  const float* src[Count];
#pragma unroll
  for (int r=0;r<Count;++r) src[r]=x+size_t(slots[r])*w2::kIn;
  // Park the first half of the chains in LDS. This saves one set of sums.
  constexpr int span=32/Waves, halves=span>1 ? 2 : 1;
  auto* own=reinterpret_cast<Float4*>(folds)+wave*Count*(w2::kLineRows/4)+lane*2;
#pragma unroll
  for (int h=0;h<halves;++h) {
    Sums<Count> sum;
    Fold<span/halves,Count,Depth,Cache>(source,src,wave+h*Waves,sum);
#pragma unroll
    for (int r=0;r<Count;++r)
#pragma unroll
      for (int i=0;i<2;++i) {
        auto& dst=own[r*(w2::kLineRows/4)+i];
        const Float4 v{sum[r][i*4],sum[r][i*4+1],sum[r][i*4+2],sum[r][i*4+3]};
        dst=h ? dst+v : v;
      }
  }
  __syncthreads();
  for (int i=threadIdx.x;i<Count*w2::kLineRows;i+=Waves*32) {
    float v[Waves];
#pragma unroll
    for (int w=0;w<Waves;++w) v[w]=folds[w*Count*w2::kLineRows+i];
#pragma unroll
    for (int d=Waves/2;d;d/=2)
#pragma unroll
      for (int w=0;w<d;++w) v[w]+=v[w+d];
    y[size_t(slots[i/w2::kLineRows])*w2::kOut+w2::Row(line*w2::kLineRows+i%w2::kLineRows)]=v[0];
  }
  __syncthreads();
}

__device__ __forceinline__ void Clear(const int* slots,int count,float* y) {
  for (int i=threadIdx.x;i<count*w2::kLineRows;i+=blockDim.x)
    y[size_t(slots[i/w2::kLineRows])*w2::kOut+blockIdx.x*w2::kLineRows+i%w2::kLineRows]=0;
}
constexpr int kRoutes=4;
// Settings of the launch functions and of the fused grids.
constexpr int kSparseDepth=4, kSparseWaves=16, kSparseCache=kCacheSlcDlc;
constexpr int kSparseThreads=kSparseWaves*32;

template<int Max,int Waves,int Depth,int Cache>
__device__ __forceinline__ void Routes(ExpertTable table,int expert,const int* slots,int count,
                                       const float* x,float* y,float* folds) {
  if (unsigned(expert)>=kExperts) return Clear(slots,count,y);
  if (count==1) Group<1,Waves,Depth,Cache>(table,expert,slots,x,y,folds);
  if constexpr (Max>1) {
    if (count==2) Group<2,Waves,Depth,Cache>(table,expert,slots,x,y,folds);
    else if (count==3) Group<3,Waves,Depth,Cache>(table,expert,slots,x,y,folds);
    else if (count==4) Group<4,Waves,Depth,Cache>(table,expert,slots,x,y,folds);
  }
}
template<int Max,int Waves> constexpr int kFolds=Max*Waves*w2::kLineRows;

template<int Waves,int Depth,int Cache>
__global__ void __launch_bounds__(Waves*32) SlotKernel(ExpertTable table,const int* ids,const float* x,float* y) {
  __shared__ __attribute__((aligned(16))) float folds[kFolds<1,Waves>];
  const int slot=blockIdx.y;
  Routes<1,Waves,Depth,Cache>(table,ids[slot],&slot,1,x,y,folds);
}

// Bit-exact 6-route sparse W2 group for hot back-queue tiles (span > 4).
// Splits the 256-row wave output into two 128-row LDS reductions (48 KiB LDS)
// so 16 waves stay spill-free on gfx1151 and execute the exact 32-chain tree of m=1.
constexpr int kWideRoutes=6;

template<int Waves,int Depth,int Cache>
__device__ __forceinline__ void GroupWide(ExpertTable table,int expert,const int* slots,int count,
                                          const float* x,float* y,float* folds) {
  static_assert(Waves==16);
  const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/32);
  const int lane=threadIdx.x&31, line=blockIdx.x;
  const int first=w2::FirstPhase(line);
  const Source source{StreamRsrc(reinterpret_cast<const uint32_t*>(table[kIndex+expert]),w2::kBytes),
                      StreamRsrc(reinterpret_cast<const uint32_t*>(table[kIndex+kExperts+expert]),2*w2::kScaleCodes),line,first,
                      (line*w2::kLineRows+lane*8)/w2::kPhaseRows-first};
  const float* src[kWideRoutes];
#pragma unroll
  for (int r=0;r<kWideRoutes;++r) src[r]=x+size_t(slots[min(r,count-1)])*w2::kIn;
  auto* own=reinterpret_cast<Float4*>(folds)+wave*kWideRoutes*32+lane;
  Float4 hi_half[kWideRoutes];
#pragma unroll
  for (int h=0;h<2;++h) {
    Sums<kWideRoutes> sum;
    Chain<kWideRoutes,Depth,Cache>(source,src,wave+h*Waves,sum);
#pragma unroll
    for (int r=0;r<kWideRoutes;++r) {
      const Float4 lo{sum[r][0],sum[r][1],sum[r][2],sum[r][3]};
      const Float4 hi{sum[r][4],sum[r][5],sum[r][6],sum[r][7]};
      own[r*32]=h ? own[r*32]+lo : lo;
      hi_half[r]=h ? hi_half[r]+hi : hi;
    }
  }
  auto reduce_half=[&](int half_off) {
    __syncthreads();
    for (int i=threadIdx.x;i<count*128;i+=Waves*32) {
      float v[Waves];
#pragma unroll
      for (int w=0;w<Waves;++w) v[w]=folds[w*(kWideRoutes*128)+i];
#pragma unroll
      for (int d=Waves/2;d;d/=2)
#pragma unroll
        for (int w=0;w<d;++w) v[w]+=v[w+d];
      const int r=i/128, elem=i%128;
      const int row_in_line=(elem/4)*8+half_off+(elem%4);
      y[size_t(slots[r])*w2::kOut+w2::Row(line*w2::kLineRows+row_in_line)]=v[0];
    }
    __syncthreads();
  };
  reduce_half(0);
#pragma unroll
  for (int r=0;r<kWideRoutes;++r) own[r*32]=hi_half[r];
  reduce_half(4);
}

// GroupRoutes<true> packs groups of at most four routes from the front of the
// queue and larger groups from the back. When MaxSpan > 0, back-queue tiles
// wider than MaxSpan are left for the bit-exact WideQueueKernel.
template<int Waves,int Depth,int Cache,int MaxSpan>
__device__ __forceinline__ void Queue(ExpertTable table,const Tile* tiles,const int* perm,int slots,int groups,
                                      const float* x,float* y,float* folds) {
  // One call site for both ends. A second copy would double the code.
#pragma nounroll
  for (int back=0;back<(MaxSpan==4 ? 1 : 2);++back)
#pragma nounroll
    for (int i=blockIdx.y;i<slots;i+=groups) {
      const Tile tile=tiles[back ? slots-1-i : i];
      if (!tile.span || (tile.span>4)!=back) break;
      if constexpr (MaxSpan>0) if (back && tile.span>MaxSpan) continue;
#pragma nounroll
      for (int j=0;j<tile.span;j+=kRoutes)
        Routes<kRoutes,Waves,Depth,Cache>(table,tile.expert,perm+tile.first+j,min(kRoutes,tile.span-j),x,y,folds);
    }
}

template<int Waves,int Depth,int Cache,int MaxSpan>
__global__ void __launch_bounds__(Waves*32) QueueKernel(ExpertTable table,const Tile* tiles,const int* perm,int slots,
                                                        const float* x,float* y) {
  __shared__ __attribute__((aligned(16))) float folds[kFolds<kRoutes,Waves>];
  Queue<Waves,Depth,Cache,MaxSpan>(table,tiles,perm,slots,gridDim.y,x,y,folds);
}

constexpr int kWideSparseDepth=2;

template<int Waves,int Depth,int Cache>
__global__ void __launch_bounds__(Waves*32) WideQueueKernel(ExpertTable table,const Tile* tiles,const int* perm,int slots,
                                                            const float* x,float* y) {
  __shared__ __attribute__((aligned(16))) float folds[kWideRoutes*Waves*128];
  for (int i=blockIdx.y;i<slots;i+=gridDim.y) {
    const Tile tile=tiles[slots-1-i];
    if (tile.span<=4) break;
    if (unsigned(tile.expert)>=kExperts) {
      Clear(perm+tile.first,tile.span,y);
      continue;
    }
#pragma nounroll
    for (int j=0;j<tile.span;j+=kWideRoutes) {
      const int count=min(kWideRoutes,tile.span-j);
      GroupWide<Waves,Depth,Cache>(table,tile.expert,perm+tile.first+j,count,x,y,folds);
    }
  }
}

// x and y keep the route order. Prepare x with mx=true.
inline hipError_t Decode(ExpertTable table,const int* ids,int slots,const float* x,float* y,hipStream_t stream) {
  if (!table || !ids || slots<1 || !x || !y) return hipErrorInvalidValue;
  SlotKernel<kSparseWaves,kSparseDepth,kSparseCache><<<dim3(w2::kLines,slots),kSparseThreads,0,stream>>>(table,ids,x,y);
  return hipGetLastError();
}
inline int Groups(int slots) { return slots<=4*linear::kTop ? slots : (slots+3)/4; }
template<int MaxSpan=0>
inline hipError_t DecodeGrouped(ExpertTable table,const Tile* tiles,const int* perm,int slots,
                                const float* x,float* y,hipStream_t stream) {
  if (!table || !tiles || !perm || slots<1 || slots>32*linear::kTop || !x || !y) return hipErrorInvalidValue;
  QueueKernel<kSparseWaves,kSparseDepth,kSparseCache,MaxSpan><<<dim3(w2::kLines,Groups(slots)),kSparseThreads,0,stream>>>(table,tiles,perm,slots,x,y);
  return hipGetLastError();
}
inline hipError_t DecodeGroupedWide(ExpertTable table,const Tile* tiles,const int* perm,int slots,
                                    const float* x,float* y,hipStream_t stream) {
  if (!table || !tiles || !perm || slots<1 || slots>32*linear::kTop || !x || !y) return hipErrorInvalidValue;
  const int wide=slots/5;
  if (!wide) return hipSuccess;
  WideQueueKernel<kSparseWaves,kWideSparseDepth,kSparseCache><<<dim3(w2::kLines,wide),kSparseThreads,0,stream>>>(table,tiles,perm,slots,x,y);
  return hipGetLastError();
}

// Reorder row-major E2M1 matrices in place at load time. Each block of 8 rows
// by 8 inputs moves to eight lines. work holds one copy of every matrix.
static __global__ void CopyKernel(uint8_t* const* planes,uint8_t* work,int first) {
  const unsigned i=blockIdx.x*256+threadIdx.x;
  reinterpret_cast<U32x4*>(work+size_t(blockIdx.y)*w2::kBytes)[i]=
      reinterpret_cast<const U32x4*>(planes[first+blockIdx.y])[i];
}
static __global__ void ReorderKernel(uint8_t* const* planes,const uint8_t* work,int first) {
  const unsigned i=blockIdx.x*256+threadIdx.x;
  // Eight adjacent threads read 32 consecutive bytes of the same eight rows.
  const int column=i%(w2::kIn/8)*8, at=i/(w2::kIn/8)*8;
  const auto* src=work+size_t(blockIdx.y)*w2::kBytes;
  uint32_t v[8];
#pragma unroll
  for (int r=0;r<8;++r) v[r]=*reinterpret_cast<const uint32_t*>(src+w2::Row(at+r)*(w2::kIn/2)+column/2);
  w2::Transpose(v);
  auto* dst=planes[first+blockIdx.y];
#pragma unroll
  for (int k=0;k<8;++k)
    *reinterpret_cast<uint32_t*>(dst+w2::Offset(at/w2::kLineRows,column+k)+at%w2::kLineRows/2)=v[k];
}
inline hipError_t Reorder(uint8_t* const* planes,int first,int count,uint8_t* work,hipStream_t stream) {
  if (!planes || !work || first<0 || count<1) return hipErrorInvalidValue;
  CopyKernel<<<dim3(w2::kBytes/4096,count),256,0,stream>>>(planes,work,first);
  auto status=hipGetLastError();
  if (status!=hipSuccess) return status;
  ReorderKernel<<<dim3(w2::kBytes/8192,count),256,0,stream>>>(planes,work,first);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::sparse
