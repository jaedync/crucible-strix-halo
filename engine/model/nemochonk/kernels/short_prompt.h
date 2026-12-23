// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "panel.h"

// Prompt kernels for few rows. The wide panels wait for each weight strip, which
// only pays off when many rows share it. These kernels keep Depth strips in flight
// as raw registers. They give WMMA the same operands in the same order, so the
// result has the bits of the wide panel.
namespace crucible::nemochonk::kernels::brief {
using linear::Float8;
using linear::Short16;

// An expert with more routes keeps PackedW1.
constexpr int kFirstRoutes=16, kFirstDepth=8;

template<int M> struct FirstStage { U32x4 a[4][M],b[4][128]; };

// W1 of one expert for 128 outputs. A cache line holds eight strips of a row.
template<int M,int Depth>
__device__ __forceinline__ void FirstBody(FirstStage<M>& stage,linear::PanelExpert w,const uint16_t* x,
                                          uint16_t* y,int span) {
  constexpr int groups=M/16, strips=768/32;
  static_assert((M==16 || M==32) && strips%Depth==0);
  const int t=threadIdx.x, first=blockIdx.x*128, col=first+t, c0=t/32*32+(t&15);
  const int plane=t/M, row=min(t%M,span-1);
  const auto* codes=reinterpret_cast<const uint32_t*>(w.scale);
  uint32_t words[2];
  __builtin_memcpy(words,codes+col*2,sizeof(words));
  struct Raw { U32x4 weight,input; };
  Raw ring[Depth];
  auto read=[&](Raw& r,int s) {
    if (s>=strips) return;
    __builtin_memcpy(&r.weight,w.weight+(col*768+s*32)/2,sizeof(r.weight));
    if (plane<4) r.input=reinterpret_cast<const U32x4*>(x)[(s*4+plane)*w.slots+w.base+row];
  };
#pragma unroll
  for (int d=0;d<Depth;++d) read(ring[d],d);
  Float8 acc[groups][2]={};
#pragma unroll 1
  for (int q=0;q<strips;q+=Depth) {
#pragma unroll
    for (int d=0;d<Depth;++d) {
      const int s=q+d;
      const Raw raw=ring[d];
      read(ring[d],s+Depth);
      const format::BfTable lut(expert_scales::FromWord<false>(codes,words[s>=strips/2],col*24+s));
      if (s) linear::PanelSync();
      if (plane<4) stage.a[plane][t%M]=raw.input;
#pragma unroll
      for (int p=0;p<4;++p) {
        unsigned v[4];
        lut.Unpack(raw.weight[p],v);
        stage.b[p][t]=__builtin_bit_cast(U32x4,v);
      }
      linear::PanelSync();
#pragma unroll
      for (int p=0;p<4;p+=2) {
        const Short16 b0=linear::Join(stage.b,c0,p), b1=linear::Join(stage.b,c0+16,p);
#pragma unroll
        for (int m=0;m<groups;++m) {
          const Short16 a=linear::Join(stage.a,16*m+(t&15),p);
          acc[m][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b0,acc[m][0]);
          acc[m][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b1,acc[m][1]);
        }
      }
    }
  }
#pragma unroll
  for (int m=0;m<groups;++m) {
    const int r=16*m+t/16%2, c=first+c0;
    if (r>=span) break;
    linear::StoreGroup(y+(c/64*w.slots+w.base+r)*64+c%64,acc[m],r,span,t&15,w.activation);
  }
}

template<int M,int Depth>
static __global__ void __launch_bounds__(128) FirstW1(ExpertTable table,const Tile* tiles,const uint16_t* x,
                                                     uint16_t* y,const uint16_t* activation,int slots) {
  const Tile tile=tiles[blockIdx.y];
  if (!tile.span || tile.span>M || tile.expert==linear::kExperts) return;
  __shared__ FirstStage<M> stage;
  FirstBody<M,Depth>(stage,{table[tile.expert],table[tile.expert+linear::kExperts],activation,slots,tile.first},x,y,tile.span);
}

// W1 of a prompt pass. Wide tiles share each weight strip in PackedW1.
inline hipError_t First(ExpertTable table,const Tile* tiles,const uint16_t* x,uint16_t* y,
                        const uint16_t* activation,int slots,int rows) {
  const int bound=TileBound<128>(slots);
  if (!table || !tiles || !x || !y || !activation || !bound || rows<1) return hipErrorInvalidValue;
  const dim3 grid(w2::kIn/128,bound);
  if (rows>linear::kShortPass) {
    linear::PackedW1<true><<<grid,128>>>(table,tiles,x,y,activation,slots,0);
    return hipGetLastError();
  }
  FirstW1<kFirstRoutes,kFirstDepth><<<grid,128>>>(table,tiles,x,y,activation,slots);
  const auto status=hipGetLastError();
  if (status!=hipSuccess || rows<=kFirstRoutes) return status;
  linear::PackedW1<true><<<grid,128>>>(table,tiles,x,y,activation,slots,kFirstRoutes);
  return hipGetLastError();
}

// A dense product for at most M rows and 128 outputs. Source::Read returns raw
// words. A conversion there would wait for the load.
template<class Source,bool Round,int M,int Depth>
static __global__ void __launch_bounds__(128) Dense(Source source,const float* x,float* y,int rows,int n,int k) {
  constexpr int groups=M/16, loads=(M+31)/32;
  struct Stage { U32x4 a[4][M],b[4][128]; };
  __shared__ Stage stages[2];
  const int t=threadIdx.x, first=blockIdx.x*128, c0=t/32*32+(t&15), col=min(first+t,n-1);
  typedef uint32_t U32x8 __attribute__((ext_vector_type(8)));
  struct Raw { typename Source::Raw weight[2]; U32x8 input[loads]; };
  Raw ring[Depth];
  auto read=[&](Raw& r,int j) {
    if (j>=k) return;
#pragma unroll
    for (int h=0;h<2;++h) r.weight[h]=source.Read(size_t(col)*k+j+16*h);
#pragma unroll
    for (int i=0;i<loads;++i) {
      const int at=t+i*128;
      if (at<4*M) __builtin_memcpy(&r.input[i],x+size_t(min(at/4,rows-1))*k+j+at%4*8,sizeof(U32x8));
    }
  };
#pragma unroll
  for (int d=0;d<Depth;++d) read(ring[d],32*d);
  Float8 acc[groups][2]={};
#pragma unroll 1
  for (int q=0;q<k;q+=32*Depth) {
#pragma unroll
    for (int d=0;d<Depth;++d) {
      auto& stage=stages[d&1];
      const Raw raw=ring[d];
      read(ring[d],q+32*(d+Depth));
#pragma unroll
      for (int i=0;i<loads;++i) {
        const int at=t+i*128;
        if (at<4*M) stage.a[at%4][at/4]=linear::Prepared(reinterpret_cast<const float*>(&raw.input[i]));
      }
#pragma unroll
      for (int h=0;h<2;++h) {
        const Short16 w=Source::Decode(raw.weight[h]);
        U32x4 pair[2];
        __builtin_memcpy(pair,&w,sizeof(w));
        stage.b[2*h][t]=pair[0];
        stage.b[2*h+1][t]=pair[1];
      }
      linear::PanelSync();
#pragma unroll
      for (int p=0;p<4;p+=2) {
        const Short16 b0=linear::Join(stage.b,c0,p), b1=linear::Join(stage.b,c0+16,p);
#pragma unroll
        for (int m=0;m<groups;++m) {
          const Short16 a=linear::Join(stage.a,16*m+(t&15),p);
          acc[m][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b0,acc[m][0]);
          acc[m][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b1,acc[m][1]);
        }
      }
    }
  }
#pragma unroll
  for (int i=0;i<groups*8;++i) {
    const int r=2*i+t/16%2;
    if (r>=rows) continue;
#pragma unroll
    for (int h=0;h<2;++h) {
      const int dst=first+c0+16*h;
      const float v=acc[i/8][h][i%8];
      if (dst<n) y[size_t(r)*n+dst]=Round ? format::Expand(format::Bfloat(v)) : v;
    }
  }
}

constexpr int kDenseRows=64;
inline constexpr bool DenseFits(int rows,int k) { return rows>0 && rows<=kDenseRows && k>0 && k%128==0; }
template<bool Round,class Source>
inline hipError_t LaunchDense(Source source,const float* x,float* y,int rows,int n,int k) {
  if (!x || !y || !DenseFits(rows,k) || n<=0) return hipErrorInvalidValue;
  const int blocks=(n+127)/128;
  if (rows<=16) Dense<Source,Round,16,4><<<blocks,128>>>(source,x,y,rows,n,k);
  else if (rows<=32) Dense<Source,Round,32,4><<<blocks,128>>>(source,x,y,rows,n,k);
  else Dense<Source,Round,64,2><<<blocks,128>>>(source,x,y,rows,n,k);  // The inputs take twice the registers.
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::brief
