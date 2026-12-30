// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"
#include "flash_schema.h"
#include "ops.h"

namespace crucible::nemochonk::flash::groups {
// Group by expert (which fixes both bit rates and the compacted width),
// then by arithmetic. A larger prompt pass may combine several old panels,
// but crossing their 16-route WMMA threshold would change the dot order.
inline constexpr int kPanels = 4, kRows = kPanels*kExactChunk;
inline constexpr int kRoutes = kRows*kTop, kShort = 4, kWide = 64;
struct Tile { int id, first, row, count; };
struct Place { int first, row; };
struct Plan {
  int small, large;
  Tile gemv[kRoutes/kShort+kExperts], wmma[kRoutes/kWide+kExperts];
  Place places[kRoutes];
};

// Each route owns one output. The order inside a group cannot change the
// reduction: the scatter restores the original rank before the weighted sum.
static __global__ void Schedule(Plan* plan, const int* ids, int slots, int panel, bool decode) {
  __shared__ int counts[kPanels][kExperts], starts[2][kExperts], sizes[2][kExperts];
  __shared__ int next, small, large;
  const int id=threadIdx.x;
  for (int j=0;j<kPanels;j++) counts[j][id]=0;
  if (!id) next=small=large=0;
  __syncthreads();
  for (int s=id;s<slots;s+=kExperts) atomicAdd(&counts[s/panel][ids[s]],1);
  __syncthreads();
  int n[2]={};
  for (int j=0;j<kPanels;j++) n[!decode && counts[j][id]>=16]+=counts[j][id];
  for (int wide=0;wide<2;wide++) {
    if (!n[wide]) continue;
    int first=atomicAdd(&next,n[wide]);
    starts[wide][id]=first;
    sizes[wide][id]=0;
    const int step=wide?kWide:kShort;
    const int base=atomicAdd(wide?&large:&small,(n[wide]+step-1)/step);
    auto* tasks=wide?plan->wmma:plan->gemv;
    for (int r=0;r<n[wide];r+=step) tasks[base+r/step]={id,first,r,min(n[wide]-r,step)};
  }
  __syncthreads();
  if (!id) { plan->small=small; plan->large=large; }
  for (int s=id;s<slots;s+=kExperts) {
    const int e=ids[s], wide=!decode && counts[s/panel][e]>=16;
    plan->places[s]={starts[wide][e],atomicAdd(&sizes[wide][e],1)};
  }
}

// The allocation reserves the maximum width per route, but each group
// uses its true stride. Neither transform reads the holes between groups.
template<int Stage>
static __global__ void Map(const Plan* plan, const ExpertView* table, const int* ids, int top,
                           const float* x, float* y, uint16_t* xh) {
  const int s=blockIdx.y, id=ids[s];
  const auto p=plan->places[s];
  const int c=blockIdx.x*512+threadIdx.x*4;
  const int rank=(p.first+p.row)*kRank+c;
  float v[4];
  if constexpr (Stage==0) {
    const auto* src=x+(s/top)*kRank+c;
#pragma unroll
    for (int i=0;i<4;i++) v[i]=src[i];
    exl3::TransformIn(v,table[id].su+c,xh+rank);
  } else if constexpr (Stage==1) {
    const int width=table[id].out;
    if (c>=width) return;
    const int off=p.first*kExpert+p.row*width+c;
    LinOutLane<true>(x+off,reinterpret_cast<const __half*>(table[id].sv+c),v);
#pragma unroll
    for (int i=0;i<4;i++) vector_ops::Activate{v,true}(i);
    exl3::TransformIn(v,table[kExperts+id].su+c,xh+off);
  } else {
    LinOutLane<true>(x+rank,reinterpret_cast<const __half*>(table[kExperts+id].sv+c),v);
#pragma unroll
    for (int i=0;i<4;i++) y[s*kRank+c+i]=v[i];
  }
}

template<int K, int R>
__device__ __forceinline__ void ShortTile(const Exl3GemmJob& a, int b, uint32_t* lds) {
  LinJob job{};
  job.tiles=a.tiles;
  job.xh=const_cast<__half*>(a.x);
  job.partial=a.partial;
  job.I=a.I; job.O=a.O; job.S=1; job.R=R;
  LinGemvBody<K,R,kCacheSlcDlc,false,true,kCbMul1,8,kPrefetch,true>(job,{0,0,b,8},lds,false);
}

template<int K, bool Wide>
__device__ __forceinline__ void Multiply(const Exl3GemmJob& a, int b, uint32_t* lds) {
  if constexpr (Wide) {
    Exl3GemmBody<K,4,true,false,2,false,false,true,false>(a,{0,0,0,b},lds);
  } else {
    switch (a.M) {
      case 1: ShortTile<K,1>(a,b,lds); break;
      case 2: ShortTile<K,2>(a,b,lds); break;
      case 3: ShortTile<K,3>(a,b,lds); break;
      case 4: ShortTile<K,4>(a,b,lds); break;
    }
  }
}

template<bool Wide>
static __global__ void __launch_bounds__(Wide?128:256) Product(const Plan* plan,const ExpertView* table,
    const uint16_t* xh,float* y,bool down) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int n=Wide?plan->large:plan->small;
  const int b=blockIdx.x*(Wide?4:8);
  for (int i=blockIdx.y;i<n;i+=gridDim.y) {
    const auto tile=Wide?plan->wmma[i]:plan->gemv[i];
    const auto w=table[tile.id];
    if (b*16>=w.out) continue;
    const int src=tile.first*(down?kExpert:kRank)+tile.row*w.in;
    const int dst=tile.first*(down?kRank:kExpert)+tile.row*w.out;
    const Exl3GemmJob a{w.tiles,reinterpret_cast<const __half*>(xh+src),y+dst,nullptr,
                        w.in,w.out,tile.count,1,w.k,tile.count,0};
    switch (w.k) {
      case 1: Multiply<1,Wide>(a,b,lds); break;
      case 15: Multiply<15,Wide>(a,b,lds); break;
      case 2: Multiply<2,Wide>(a,b,lds); break;
      case 25: Multiply<25,Wide>(a,b,lds); break;
    }
  }
}

inline void Run(Plan* plan,const ExpertView* table,const int* ids,int rows,int top,const float* x,
                float* middle,uint16_t* xh,float* output,bool decode) {
  if (rows<=0 || rows>kRows || top<=0 || top>kTop) throw std::invalid_argument("invalid Flash route shape");
  const int slots=rows*top;
  Schedule<<<1,kExperts>>>(plan,ids,slots,kExactChunk*top,decode);
  HIP_OK(hipGetLastError());
  constexpr int waves=4;
  static_assert(kRank%(128*waves)==0 && kExpert%(128*waves)==0);
  const dim3 grid(kRank/(128*waves),slots);
  Map<0><<<grid,32*waves>>>(plan,table,ids,top,x,nullptr,xh);
  HIP_OK(hipGetLastError());
  auto product=[&](bool down) {
    const int in=down?kExpert:kRank,out=down?kRank:kExpert;
    const auto* w=table+(down?kExperts:0);
    const int lds=std::min(slots,kShort)*in*2;
    Product<false><<<dim3(out/128,std::min(slots,128)),256,lds>>>(plan,w,xh,middle,down);
    HIP_OK(hipGetLastError());
    if (rows>=16 && !decode) {
      Product<true><<<dim3(out/64,std::min(slots/16,128)),128,kGemmWeightWords*4>>>(plan,w,xh,middle,down);
      HIP_OK(hipGetLastError());
    }
  };
  product(false);
  Map<1><<<dim3(kExpert/(128*waves),slots),32*waves>>>(plan,table,ids,top,middle,nullptr,xh);
  HIP_OK(hipGetLastError());
  product(true);
  Map<2><<<grid,32*waves>>>(plan,table,ids,top,middle,output,nullptr);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash::groups
