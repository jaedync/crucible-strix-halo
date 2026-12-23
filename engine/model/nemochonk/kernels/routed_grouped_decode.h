// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "batch_decode.h"
#include "g64.h"
#include "sparse_decode.h"

namespace crucible::nemochonk::kernels::routed {
using linear::kExperts;
constexpr int kLatent=768,kInner=4096;

struct Scratch {
  Tile* tiles;
  int *perm,*ordinal,*slot_row;
};

// Shared W1 is independent of expert W2. Both use two columns per wave.
struct Shared {
  g64::Matrix w;
  const float* x;
  float* mid;
  uint16_t* packed;
};
constexpr int kSharedRows=16;

template<class Plan>
__device__ __forceinline__ void RouteRow(Plan plan,typename Plan::Router batch,int* slot_row,float* down,int row) {
  __shared__ int ranked[Plan::kRanks];
  const auto op=plan.Row(batch,row);
  // All 32 lanes of each MX group read the same row before writing it.
  down+=row*kLatent;
  for (int i=threadIdx.x;i<kLatent;i+=kExperts)
    down[i]=format::Expand(linear::InputValue<false>(down,i,true));
  RankRow(op,ranked,plan.Select(row));
  if (!threadIdx.x) plan.Finish(op,ranked,slot_row,row);
}

template<class Plan>
__global__ void Route(Plan plan,typename Plan::Router batch,int* slot_row,float* down) {
  RouteRow(plan,batch,slot_row,down,blockIdx.x);
}

template<class Plan>
__global__ void __launch_bounds__(vector_ops::kNormThreads) MixNorm(
    Plan plan,float* out,const float* x,const float* weights,const uint16_t* gain,
    int rows,float* shared,uint16_t* packed) {
  constexpr int step=vector_ops::kNormThreads,cols=kLatent/step;
  static_assert(kLatent%step==0 && kInner%step==0);
  const int row=blockIdx.x,lane=threadIdx.x;
  if (row>=rows) {
    const int i=(row-rows)*step+lane;
    const auto bits=linear::InputValue<true>(shared,i,true);
    if (packed) g64::StoreDecodeBits(packed,i,bits);
    else shared[i]=format::Expand(bits);
    return;
  }
  const int base=plan.Offset(row),k=plan.Width(row);
  x+=base*kLatent;
  weights+=base;
  float mixed[cols]={};
  for (int e=0;e<k;++e) {
#pragma unroll
    for (int j=0;j<cols;++j)
      mixed[j]=fmaf(RoundBf(x[e*kLatent+lane+j*step]),weights[e],mixed[j]);
  }
  float sum=0;
#pragma unroll
  for (int j=0;j<cols;++j) {
    mixed[j]=RoundBf(mixed[j]);
    sum=fmaf(mixed[j],mixed[j],sum);
  }
  const float inv=1.f/sqrtf(vector_ops::Sum(sum)/kLatent+1e-5f);
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=lane+j*step;
    out[row*kLatent+col]=RoundBf(fmaf(RoundBf(mixed[j]*inv),UnpackBf(gain[col]),0.f));
  }
}

template<class Plan>
inline hipError_t LaunchMixNorm(const Plan& plan,float* out,const float* x,const float* weights,
                                const uint16_t* gain,float* shared=nullptr,uint16_t* packed=nullptr) {
  const int blocks=plan.rows+(shared ? plan.rows*kInner/vector_ops::kNormThreads : 0);
  MixNorm<<<blocks,vector_ops::kNormThreads>>>(plan,out,x,weights,gain,plan.rows,shared,packed);
  return hipGetLastError();
}

template<class Plan>
__global__ void Mix(Plan plan,float* dst,const float* x,const float* weights,float* shared,uint16_t* packed) {
  const int col=blockIdx.x*blockDim.x+threadIdx.x;
  if (col<kLatent) {
    plan.Mix(dst,x,weights,blockIdx.y,col,kLatent);
    return;
  }
  // W2 no longer reads the routed intermediate. Its storage can now
  // hold the packed shared activation for ProjectWide.
  const int i=blockIdx.y*kInner+col-kLatent;
  const auto bits=linear::InputValue<true>(shared,i,true);
  if (packed) g64::StoreDecodeBits(packed,i,bits);
  else shared[i]=format::Expand(bits);
}

// ExpertRows hardcodes slot/10 for W1. Keep its lane order, FMA chains
// and fold, but broadcast input rows independently of output slots.
template<int Count,bool Packed>
__device__ __forceinline__ void W1(ExpertTable table,int id,const int* slots,const int* slot_row,
                                    const float* x,float* y,int valid) {
  constexpr int cols=Packed ? 2 : 1;
  const int lane=threadIdx.x&31;
  const int slot=slots ? slots[min(lane,valid-1)] : int(blockIdx.y);
  const int input=slot_row ? slot_row[slot] : 0;
  const auto w=StreamRsrc(reinterpret_cast<const uint32_t*>(table[id]),kInner*kLatent/2);
  const auto* scales=reinterpret_cast<const uint32_t*>(table[id+kExperts]);
  const int first=linear::ExpertRow<kLatent,kInner,cols>(0);
  unsigned exps[cols];
#pragma unroll
  for (int c=0;c<cols;++c) {
    constexpr int quads=kLatent/128;
    const int q=(first+c)*quads+min(lane,quads-1);
    if constexpr (Packed) exps[c]=expert_scales::UnpackScaleQuad<false>(scales,q);
    else exps[c]=scales[q];
  }
  float sum[Count*cols]={};
#pragma clang loop unroll_count(1)
  for (int j=0;j<kLatent;j+=256) {
    float scale[cols];
    linear::NemoHalf8 a[cols];
#pragma unroll
    for (int c=0;c<cols;++c) {
      const int offset=(first+c)*(kLatent/2)+lane*4+j/2;
      a[c]=linear::Unpack(__builtin_amdgcn_raw_buffer_load_b32(w,offset,0,linear::kCold));
      const unsigned s=__shfl(exps[c],j/128+(lane>>4),32);
      scale[c]=format::Scale(s>>((lane&12)*2));
    }
#pragma unroll
    for (int r=0;r<Count;++r) {
      const float* src=x+__shfl(input,r,32)*kLatent+j+lane*8;
#pragma unroll
      for (int c=0;c<cols;++c) {
        float part=0;
#pragma unroll
        for (int i=0;i<8;++i) part=fmaf(float(a[c][i]),src[i],part);
        sum[r*cols+c]=fmaf(part,scale[c],sum[r*cols+c]);
      }
    }
  }
  if constexpr (Packed) {
    const int r=__builtin_bitreverse32(unsigned(lane))>>28;
    const int dst=__shfl(slot,r,32);
    const float v=linear::ExpertFold<16>(sum);
    if (r<valid) y[dst*kInner+first+(lane>>4)]=format::ClampedSquare(format::Expand(format::Bfloat(v)));
  } else {
#pragma unroll
    for (int r=0;r<Count;++r) {
      const int dst=__shfl(slot,r,32);
      const float v=linear::Sum(sum[r]);
      if (!lane && r<valid) y[dst*kInner+first]=format::ClampedSquare(format::Expand(format::Bfloat(v)));
    }
  }
}

// GroupRoutes' 128-row queue is compact even beyond the stock 320-slot
// decode limit. Iterate over its live prefix in a single grid per projection.
template<bool Down,bool Packed,int Max>
__global__ void __launch_bounds__(linear::kNemoThreads) Project(
    ExpertTable table,Scratch scratch,int bound,const float* x,float* y,int groups) {
  static_assert(!(Down && Packed));
  constexpr int cols=Packed ? 2 : 1;
  for (int i=blockIdx.y;i<bound;i+=groups) {
    const Tile tile=scratch.tiles[i];
    if (!tile.count) return;
    if constexpr (Down) {
      if (Max==4 || tile.count<=4) {
        for (int j=0;j<tile.count;j+=4) {
          const int n=min(4,tile.count-j);
          linear::DecodeGroup<kInner,kLatent,true,4,cols,Packed>(
              table,{tile.expert,tile.first+j,n,n},scratch.perm,x,y,false);
        }
      } else linear::DecodeGroup<kInner,kLatent,true,Max,cols,Packed>(table,tile,scratch.perm,x,y,false);
    } else {
      for (int start=0;start<tile.count;start+=Max) {
        const int n=min(Max,tile.count-start);
        auto run=[&]<int Count>() {
          W1<Count,Packed>(table,tile.expert,scratch.perm+tile.first+start,scratch.slot_row,x,y,n);
        };
        if (n==1) run.template operator()<1>();
        else if (n==2) run.template operator()<2>();
        else if (n<=4) run.template operator()<4>();
        else if constexpr (Max>4) {
          if (n<=8) run.template operator()<8>();
          else if constexpr (Max>8) run.template operator()<Max>();
        }
      }
    }
  }
}

// The sparse W2 of the packed layout. Shared W1 uses the rest of the grid.
template<int Max>
__global__ void __launch_bounds__(sparse::kSparseThreads) SparseProject(
    ExpertTable table,Scratch scratch,int bound,const float* x,float* y,int groups,Shared shared,int rows) {
  if (int(blockIdx.y)>=groups) {
    constexpr int cols=g64::kLowCols<5,Max>;
    const unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*sparse::kSparseWaves+threadIdx.x/32;
    const unsigned col=wave*cols;
    if (col<unsigned(shared.w.n))
      g64::LowDot<5,Max,false,true>(shared.w,shared.x,shared.mid,col,rows,shared.w.n,true);
    return;
  }
  __shared__ __attribute__((aligned(16))) float folds[sparse::kFolds<sparse::kRoutes,sparse::kSparseWaves>];
  for (int i=blockIdx.y;i<bound;i+=groups) {
    const Tile tile=scratch.tiles[i];
    if (!tile.count) return;
    for (int j=0;j<tile.count;j+=sparse::kRoutes)
      sparse::Routes<sparse::kRoutes,sparse::kSparseWaves,sparse::kSparseDepth,sparse::kSparseCache>(
          table,tile.expert,scratch.perm+tile.first+j,min(sparse::kRoutes,tile.count-j),x,y,folds);
  }
}

template<bool Down,bool Packed>
inline hipError_t Launch(ExpertTable table,Scratch scratch,int slots,int rows,const float* x,float* y,Shared shared) {
  constexpr int blocks=(Down ? kLatent : kInner)/(linear::kWaves*(Packed ? 2 : 1));
  const int bound=TileBound<128>(slots);
  const int groups=std::min(bound,(slots+3)/4);
  // Each ranked list contains an expert at most once. Keep the short
  // verification grids free of the eight-route register allocation.
  auto run=[&]<int Max>() {
    if constexpr (Down && Packed) {
      constexpr int tile=w2::kLines*sparse::kSparseWaves*g64::kLowCols<5,Max>;
      const int extra=shared.mid ? (shared.w.n+tile-1)/tile : 0;
      SparseProject<Max><<<dim3(w2::kLines,groups+extra),sparse::kSparseThreads>>>(table,scratch,bound,x,y,groups,shared,rows);
    } else Project<Down,Packed,Max><<<dim3(blocks,groups),linear::kNemoThreads>>>(table,scratch,bound,x,y,groups);
  };
  if (rows<=4) run.template operator()<4>();
  else if (rows<=8) run.template operator()<8>();
  else run.template operator()<kSharedRows>();
  return hipGetLastError();
}

template<class Plan>
inline hipError_t Grouped(const Plan& plan,ExpertTable table,typename Plan::Router batch,float* down,
                          float* mid,float* out,float* mixture,Scratch scratch,bool exact,
                          Shared shared={}) {
  if (shared.mid && (exact || plan.rows>kSharedRows)) return hipErrorInvalidValue;
  const int n=plan.Slots();
  Route<<<plan.rows,kExperts>>>(plan,batch,scratch.slot_row,down);
  auto status=hipGetLastError();
  if (status!=hipSuccess) return status;
  status=GroupRoutes<false,128>(batch.ids,n,scratch.tiles,scratch.perm,scratch.ordinal,nullptr);
  if (status!=hipSuccess) return status;
  auto w1=exact ? Launch<false,false> : Launch<false,true>;
  auto w2=exact ? Launch<true,false> : Launch<true,true>;
  status=w1(table,scratch,n,plan.rows,down,mid,{});
  if (status!=hipSuccess) return status;
  status=PrepareInput(mid,mid,n*kInner,true,nullptr);
  if (status!=hipSuccess) return status;
  status=w2(table,scratch,n,plan.rows,mid,out,shared);
  if (status!=hipSuccess) return status;
  static_assert(kLatent%256==0 && kInner%256==0);
  const int blocks=(kLatent+(shared.mid ? kInner : 0))/256;
  Mix<<<dim3(blocks,plan.rows),256>>>(plan,mixture,out,batch.weights,shared.mid,shared.packed);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::routed
