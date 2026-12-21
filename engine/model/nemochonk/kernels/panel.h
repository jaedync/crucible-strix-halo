// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tiled.h"

namespace crucible::nemochonk::kernels {
namespace linear {
// A stage has four planes of eight adjacent BF16 values. Each WMMA
// half-wave reads consecutive vectors in each plane, independent of K.
struct PanelStage {
  U32x4 a[4][128], b[4][128];
};

__device__ __forceinline__ void PanelSync() {
  // As in GemmGroupSync, only LDS is shared between waves. Keep global
  // prefetches independent from the fence between the two LDS stages.
  PackedSync();
}

template<int Rows>
__device__ __forceinline__ Short16 Join(const U32x4 (&plane)[4][Rows],int row,int p) {
  const U32x4 pair[2]={plane[p][row],plane[p+1][row]};
  return __builtin_bit_cast(Short16,pair);
}

// PrepareInput already rounded each FP32 value to BF16. Extract the
// high halves in pairs without a second conversion or a global copy.
__device__ __forceinline__ U32x4 Prepared(const float* x) {
  U32x4 out;
#pragma unroll
  for (int i=0;i<4;++i)
    out[i]=__builtin_amdgcn_perm(__float_as_uint(x[2*i+1]),__float_as_uint(x[2*i]),0x07060302u);
  return out;
}

struct PanelExpert {
  const uint8_t* weight;
  const uint8_t* scale;
  const uint16_t* activation;
  int slots, base;
  __device__ __forceinline__ void Store(PanelStage& stage,int t,size_t offset) const {
    U32x4 raw;
    __builtin_memcpy(&raw,weight+offset/2,sizeof(raw));
    const format::BfTable lut(scale[offset/32]);
#pragma unroll
    for (int p=0;p<4;++p) {
      unsigned v[4];
      lut.Unpack(raw[p],v);
      stage.b[p][t]=__builtin_bit_cast(U32x4,v);
    }
  }
};

template<class Weight> struct PanelDense {
  Weight weight;
  __device__ __forceinline__ void Store(PanelStage& stage,int t,size_t offset) const {
    const int p=(t&1)*2;
    const Short16 data=weight(offset+8*p);
    U32x4 pair[2];
    __builtin_memcpy(pair,&data,sizeof(data));
    stage.b[p][t/2]=pair[0];
    stage.b[p+1][t/2]=pair[1];
  }
};

// A nonnegative BF16 input already fits the group's E4M3 range. Adding a
// power of two places its ULP at the E4M3 quantum, including the fixed
// subnormal step scale/512. Scale up first to normalize tiny BF16 inputs.
__device__ __forceinline__ uint16_t RoundActivated(uint16_t raw,int biased) {
  const float x=format::Expand(raw);
  const int exponent=int(__float_as_uint(x*65536.f)>>23)-16;
  const int floor=(biased ? biased : -1)-6;
  const float bias=__uint_as_float(unsigned(max(exponent,floor)+20)<<23);
  return __float_as_uint(__fadd_rn(x,bias)-bias)>>16;
}

// W1 rounds its accumulator before the clamp. Compute the exact device
// result once per BF16 input instead of evaluating tanh for every route.
constexpr int kActivationCount=1<<16;
static __global__ void InitActivation(uint16_t* table,uint16_t* dense) {
  const int i=blockIdx.x*256+threadIdx.x;
  table[i]=format::Bfloat(format::ClampedSquare(format::Expand(i)));
  if (dense) {
    // The dense path does not round the result of the clamp before squaring.
    const float z=fmaxf(0.f,16.f*tanhf(format::Expand(i)/16.f));
    dense[i]=format::Bfloat(z*z);
  }
}

inline hipError_t InitActivationTable(uint16_t* table,uint16_t* dense=nullptr) {
  InitActivation<<<kActivationCount/256,256>>>(table,dense);
  return hipGetLastError();
}

// Each half-wave owns one activation group in two 16-column fragments.
// Apply the same power-of-two rounding as InputKernel before the W2 read.
template<int Gap=16>
__device__ __forceinline__ void StoreActivated(uint16_t* dst,float a,float b,const uint16_t* activation) {
  const uint16_t x=activation[format::Bfloat(a)], y=activation[format::Bfloat(b)];
  int peak=max(int(x),int(y));
#pragma unroll
  for (int d=8;d;d/=2) peak=max(peak,__shfl_xor(peak,d,16));
  const int biased=max(0,(peak>>7)-8+((peak&127)>96));
  dst[0]=RoundActivated(x,biased);
  dst[Gap]=RoundActivated(y,biased);
}

template<int M,int K,bool Round=false,bool Full=false,class Weight,class Output,class Input>
__device__ __forceinline__ void PanelBody(PanelStage* stages,Weight weight, const int* perm,
                                         const Input* x,Output* y,int span,int n,int k,int stride,bool activate) {
  constexpr bool routed=K!=0;
  constexpr int threads=routed ? 128 : 256;
  constexpr int groups=routed ? M/16 : 4;
  constexpr int loads=(M*4+threads-1)/threads;
  const int t=threadIdx.x, first=blockIdx.x*128, lane=t&31;
  const int r0=(t/128)*64, c0=((t/32)&3)*32+(lane&15);
  const int col=Full ? first+t/2 : min(first+(routed ? t : t/2),n-1);
  constexpr bool packed=std::is_same_v<Input,uint16_t>;
  static_assert(!packed || !routed || Full || K==768);
  const Input* src[loads];
#pragma unroll
  for (int i=0;i<loads;++i) {
    int r=(t+i*threads)/4;
    if constexpr (!Full) r=min(r,span-1);
    if constexpr (routed) r=perm[r]/(K==768 ? kTop : 1);
    src[i]=x+size_t(r)*k+(t&3)*8;
  }
  Float8 acc[groups][2]={};
  // One barrier per K block. Each wave reads only the previous stage
  // while other waves can start filling the alternate stage.
#pragma unroll 2
  for (int j=0;j<k;j+=32) {
    auto& stage=stages[(j/32)&1];
    weight.Store(stage,t,size_t(col)*k+j);
#pragma unroll
    for (int i=0;i<loads;++i) {
      const int r=(t+i*threads)/4;
      if constexpr (packed && routed) {
        const int row=i*32+t%32;
        const int index=(j/8+t/32)*weight.slots+weight.base+min(row,span-1);
        if (row<M) stage.a[t/32][row]=reinterpret_cast<const U32x4*>(x)[index];
      } else if constexpr (packed) {
        const auto* tile=reinterpret_cast<const U32x4*>(x+j*128);
        stage.a[2*i+t/128][t%128]=tile[i*threads+t];
      } else if (r<M) stage.a[t&3][r]=Prepared(src[i]+j);
    }
    PanelSync();
#pragma unroll
    for (int p=0;p<4;p+=2) {
      const Short16 b0=Join(stage.b,c0,p), b1=Join(stage.b,c0+16,p);
#pragma unroll
      for (int i=0;i<groups;++i) {
        const Short16 a=Join(stage.a,r0+16*i+(lane&15),p);
        acc[i][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b0,acc[i][0]);
        acc[i][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b1,acc[i][1]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<groups*8;++i) {
    const int r=r0+2*i+(lane>>4);
    if (!Full && r>=span) continue;
    const int out=routed ? perm[r] : r;
    if constexpr (std::is_same_v<Output,uint16_t>) {
      // W2 consumes the same grouped rows in 64-column strips. Leave them
      // in route order until its final scatter to avoid random gathers.
      const int col=first+c0;
      const int offset=(col/kStrip*weight.slots+weight.base+r)*kStrip+col%kStrip;
      StoreActivated(y+offset,acc[i/8][0][i%8],acc[i/8][1][i%8],weight.activation);
      continue;
    }
#pragma unroll
    for (int h=0;h<2;++h) {
      const int dst=first+c0+h*16;
      const float v=acc[i/8][h][i%8];
      if (Full || dst<n) {
        const float rounded=format::Expand(format::Bfloat(v));
        y[size_t(out)*stride+dst]=activate ? format::ClampedSquare(rounded) : Round ? rounded : v;
      }
    }
  }
}

// A balanced 4096-token batch has 80 routes per expert. Fold a tail
// of at most 16 into the preceding 64 to avoid reading the matrix twice.
// GroupRoutes keeps the 16-row descriptors for an expert contiguous.
__host__ __device__ inline int PanelSpan(const Tile* tiles,int i,int bound) {
  const Tile tile=tiles[i];
  if (!tile.span) return 0;
  if (tile.span<=16 && i>=4 && tiles[i-4].expert==tile.expert && tiles[i-4].span==64) return 0;
  if (tile.span==64 && i+4<bound) {
    const Tile tail=tiles[i+4];
    if (tail.expert==tile.expert && tail.span<=16) return 64+tail.span;
  }
  return tile.span;
}

// A prompt reuses each route across 32 output tiles. Store contiguous
// vectors of eight BF16 values in the same order as the expert panels.
[[maybe_unused]] static __global__ void GroupInput(const float* x,uint16_t* dst,const int* perm,int slots) {
  constexpr int vectors=768/8;
  const int i=blockIdx.x*256+threadIdx.x;
  const int r=i/vectors, col=i%vectors;
  if (r<slots) reinterpret_cast<U32x4*>(dst)[col*slots+r]=Prepared(x+(perm[r]/kTop)*768+col*8);
}

// One LDS stage fits four workgroups. Prefetch the next 32-element strip
// into registers while the other waves consume the current stage.
template<int M,bool Packed>
__device__ __forceinline__ void FirstBody(PanelStage& stage,PanelExpert w,const uint16_t* x,uint16_t* y,int span) {
  constexpr int groups=M/16,loads=(M+31)/32;
  const int t=threadIdx.x,first=blockIdx.x*128;
  const int col=first+t,c0=t/32*32+(t&15);
  // A complete W1 row has two code words. Only escapes need another load.
  const auto* codes=reinterpret_cast<const uint32_t*>(w.scale);
  uint32_t words[2];
  if constexpr (Packed) __builtin_memcpy(words,codes+col*2,sizeof(words));
  Float8 acc[groups][2]={};
#pragma unroll 1
  for (int j=0;j<768;j+=32) {
    U32x4 inputs[loads];
#pragma unroll
    for (int i=0;i<loads;++i) {
      const int r=i*32+t%32;
      inputs[i]=reinterpret_cast<const U32x4*>(x)[(j/8+t/32)*w.slots+w.base+min(r,span-1)];
    }
    const int at=col*768+j;
    U32x4 raw;
    __builtin_memcpy(&raw,w.weight+at/2,sizeof(raw));
    const format::BfTable lut(Packed ? expert_scales::FromWord<false>(codes,words[j>=384],at/32)
                                     : w.scale[at/32]);
    if (j) PanelSync();
#pragma unroll
    for (int i=0;i<loads;++i) {
      const int r=i*32+t%32;
      if (r<M) stage.a[t/32][r]=inputs[i];
    }
#pragma unroll
    for (int p=0;p<4;++p) {
      unsigned v[4];
      lut.Unpack(raw[p],v);
      stage.b[p][t]=__builtin_bit_cast(U32x4,v);
    }
    PanelSync();
#pragma unroll
    for (int p=0;p<4;p+=2) {
      const Short16 b0=Join(stage.b,c0,p),b1=Join(stage.b,c0+16,p);
#pragma unroll
      for (int m=0;m<groups;++m) {
        const Short16 a=Join(stage.a,16*m+(t&15),p);
        acc[m][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b0,acc[m][0]);
        acc[m][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b1,acc[m][1]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<groups*8;++i) {
    const int r=2*i+(t/16%2);
    if (r>=span) continue;
    const int c=first+c0;
    const int off=(c/64*w.slots+w.base+r)*64+c%64;
    StoreActivated(y+off,acc[i/8][0][i%8],acc[i/8][1][i%8],w.activation);
  }
}

template<bool Packed=false>
static __global__ void __launch_bounds__(128) PackedW1(
    ExpertTable table,const Tile* tiles,const uint16_t* x,uint16_t* y,const uint16_t* activation,int slots) {
  const Tile tile=tiles[blockIdx.y];
  const int span=tile.span;
  if (!span || tile.expert==kExperts) return;
  __shared__ PanelStage stage;
  PanelExpert w{table[tile.expert],table[tile.expert+kExperts],activation,slots,tile.first};
  if (span<=16) FirstBody<16,Packed>(stage,w,x,y,span);
  else if (span<=32) FirstBody<32,Packed>(stage,w,x,y,span);
  else if (span<=64) FirstBody<64,Packed>(stage,w,x,y,span);
  else if (span<=96) FirstBody<96,Packed>(stage,w,x,y,span);
  else FirstBody<128,Packed>(stage,w,x,y,span);
}

template<int K,class Output,class Input>
__global__ void __launch_bounds__(128) ExpertPanelKernel(ExpertTable table,const Tile* tiles,
    const int* perm,const Input* x,Output* y,bool activate,const uint16_t* activation,int slots) {
  Tile tile=tiles[blockIdx.y];
  tile.span=PanelSpan(tiles,blockIdx.y,gridDim.y);
  if (!tile.span) return;
  constexpr int n=K==768 ? 4096 : 768;
  perm+=tile.first;
  if (tile.expert==kExperts) {
    // W2 writes zeros for padding and never reads its intermediates.
    if constexpr (std::is_same_v<Output,float>)
      for (int i=0;i<tile.span;++i) y[size_t(perm[i])*n+blockIdx.x*128+threadIdx.x]=0;
    return;
  }
  __shared__ PanelStage stages[2];
  const int index=tile.expert+(K==768 ? 0 : 2*kExperts);
  PanelExpert w{table[index],table[index+kExperts],activation,slots,tile.first};
  if (tile.span<=16) PanelBody<16,K>(stages,w,perm,x,y,tile.span,n,K,n,activate);
  else if (tile.span<=32) PanelBody<32,K>(stages,w,perm,x,y,tile.span,n,K,n,activate);
  else if (tile.span<=48) PanelBody<48,K>(stages,w,perm,x,y,tile.span,n,K,n,activate);
  else if (tile.span<=64) PanelBody<64,K>(stages,w,perm,x,y,tile.span,n,K,n,activate);
  else PanelBody<80,K>(stages,w,perm,x,y,tile.span,n,K,n,activate);
}

template<class Weight,bool Round=false>
__global__ void __launch_bounds__(256) DensePanelKernel(Weight weight,const float* x,float* y,
                                                        int rows,int n,int k,int stride) {
  __shared__ PanelStage stages[2];
  const int first=blockIdx.y*128;
  PanelBody<128,0,Round>(stages,PanelDense<Weight>{weight},nullptr,x+size_t(first)*k,y+size_t(first)*stride,
                   min(rows-first,128),n,k,stride,false);
}
}  // namespace linear

inline hipError_t ExpertPanel(ExpertTable table,const Tile* tiles,const int* perm,int slots,
                             const float* x,float* y,bool down,bool activate,hipStream_t stream) {
  const dim3 grid((down ? 768 : 4096)/128,TileBound(slots));
  if (down) linear::ExpertPanelKernel<4096><<<grid,128,0,stream>>>(table,tiles,perm,x,y,false,nullptr,slots);
  else linear::ExpertPanelKernel<768><<<grid,128,0,stream>>>(table,tiles,perm,x,y,activate,nullptr,slots);
  return hipGetLastError();
}

inline hipError_t DensePanel(const uint16_t* w,const float* x,float* y,int rows,
                            int n,int k,int stride,hipStream_t stream) {
  const dim3 grid((n+127)/128,(rows+127)/128);
  linear::DensePanelKernel<<<grid,256,0,stream>>>(linear::DenseBf{w},x,y,rows,n,k,stride);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
