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

typedef unsigned short Pair16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t PairMax(uint32_t a,uint32_t b) {
  return __builtin_bit_cast(uint32_t,__builtin_elementwise_max(__builtin_bit_cast(Pair16,a),__builtin_bit_cast(Pair16,b)));
}

// Find the peak of 32 columns for the eight rows of a half-wave. Every lane
// starts with its own peaks, two rows in each word. The lanes first halve
// the rows that they reduce, then exchange the results. This takes eight
// shuffles. A separate reduction of each row takes 32.
__device__ __forceinline__ void RowPeaks(uint32_t (&p)[4],int lane) {
  const bool high=lane&8, odd=lane&4;
  uint32_t a=high ? p[2] : p[0], b=high ? p[3] : p[1];
  a=PairMax(a,__shfl_xor(high ? p[0] : p[2],8,16));
  b=PairMax(b,__shfl_xor(high ? p[1] : p[3],8,16));
  uint32_t v=PairMax(odd ? b : a,__shfl_xor(odd ? a : b,4,16));
  v=PairMax(v,__shfl_xor(v,2,16));
  v=PairMax(v,__shfl_xor(v,1,16));
  const uint32_t peer=__shfl_xor(v,4,16);
  a=odd ? peer : v;
  b=odd ? v : peer;
  const uint32_t c=__shfl_xor(a,8,16), d=__shfl_xor(b,8,16);
  p[0]=high ? c : a;
  p[1]=high ? d : b;
  p[2]=high ? a : c;
  p[3]=high ? b : d;
}

// Store one 16-row group with the rounding of StoreActivated.
__device__ __forceinline__ void StoreGroup(uint16_t* y,const Float8 (&acc)[2],int first,int span,int lane,
                                           const uint16_t* activation) {
  uint16_t a[8],b[8];
  uint32_t peaks[4];
#pragma unroll
  for (int i=0;i<8;++i) {
    a[i]=activation[format::Bfloat(acc[0][i])];
    b[i]=activation[format::Bfloat(acc[1][i])];
  }
#pragma unroll
  for (int i=0;i<4;++i)
    peaks[i]=PairMax(a[2*i]|uint32_t(a[2*i+1])<<16,b[2*i]|uint32_t(b[2*i+1])<<16);
  RowPeaks(peaks,lane);
#pragma unroll
  for (int i=0;i<8;++i) {
    if (first+2*i>=span) break;
    const int peak=(peaks[i/2]>>(i%2*16))&0xffff;
    const int biased=max(0,(peak>>7)-8+((peak&127)>96));
    y[i*128]=RoundActivated(a[i],biased);
    y[i*128+16]=RoundActivated(b[i],biased);
  }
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
  for (int m=0;m<groups;++m) {
    const int r=16*m+t/16%2, c=first+c0;
    if (r>=span) break;
    StoreGroup(y+(c/64*w.slots+w.base+r)*64+c%64,acc[m],r,span,t&15,w.activation);
  }
}

// Tiles of at most `skip` routes belong to the short prompt kernel.
template<bool Packed=false>
static __global__ void __launch_bounds__(128) PackedW1(
    ExpertTable table,const Tile* tiles,const uint16_t* x,uint16_t* y,const uint16_t* activation,int slots,int skip) {
  const Tile tile=tiles[blockIdx.y];
  const int span=tile.span;
  if (span<=skip || tile.expert==kExperts) return;
  __shared__ PanelStage stage;
  PanelExpert w{table[tile.expert],table[tile.expert+kExperts],activation,slots,tile.first};
  if (span<=16) FirstBody<16,Packed>(stage,w,x,y,span);
  else if (span<=32) FirstBody<32,Packed>(stage,w,x,y,span);
  else if (span<=48) FirstBody<48,Packed>(stage,w,x,y,span);
  else if (span<=64) FirstBody<64,Packed>(stage,w,x,y,span);
  else if (span<=80) FirstBody<80,Packed>(stage,w,x,y,span);
  else if (span<=96) FirstBody<96,Packed>(stage,w,x,y,span);
  else if (span<=112) FirstBody<112,Packed>(stage,w,x,y,span);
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

// Single-pass BF16 WMMA W1 for decode back-queue hot experts (span in [5..32]).
// Uses packed W1 palette scales (expert_scales::FromWord<false>), single-stage
// LDS for 4-workgroup occupancy, and direct FP32 prepared inputs / activated outputs.
template<int M>
__device__ __forceinline__ void DecodeW1WideBody(PanelStage& stage,ExpertTable table,Tile tile,
                                                 const int* perm,const float* x,float* y) {
  constexpr int groups=M/16, loads=(M+31)/32;
  const int t=threadIdx.x, lane=t&31, first=blockIdx.x*128;
  const int col=first+t, c0=(t/32)*32+(lane&15);
  const uint8_t* weight=table[tile.expert];
  const uint32_t* codes=reinterpret_cast<const uint32_t*>(table[tile.expert+kExperts]);
  uint32_t words[2];
  __builtin_memcpy(words,codes+col*2,sizeof(words));
  const float* src[loads];
#pragma unroll
  for (int i=0;i<loads;++i) {
    const int r=i*32+(t&31);
    src[i]=x+size_t(perm[tile.first+min(r,tile.span-1)]/kTop)*768+(t/32)*8;
  }
  Float8 acc[groups][2]={};
#pragma unroll 1
  for (int j=0;j<768;j+=32) {
    U32x4 inputs[loads];
#pragma unroll
    for (int i=0;i<loads;++i) inputs[i]=Prepared(src[i]+j);
    const int at=col*768+j;
    U32x4 raw;
    __builtin_memcpy(&raw,weight+at/2,sizeof(raw));
    const format::BfTable lut(expert_scales::FromWord<false>(codes,words[j>=384],at/32));
    if (j) PanelSync();
#pragma unroll
    for (int i=0;i<loads;++i) {
      const int r=i*32+(t&31);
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
      const Short16 b0=Join(stage.b,c0,p), b1=Join(stage.b,c0+16,p);
#pragma unroll
      for (int m=0;m<groups;++m) {
        const Short16 a=Join(stage.a,16*m+(lane&15),p);
        acc[m][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b0,acc[m][0]);
        acc[m][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b1,acc[m][1]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<groups*8;++i) {
    const int r=2*i+(lane>>4);
    if (r>=tile.span) continue;
    const int out=perm[tile.first+r];
#pragma unroll
    for (int h=0;h<2;++h) {
      const float rounded=format::Expand(format::Bfloat(acc[i/8][h][i%8]));
      y[size_t(out)*4096+first+c0+h*16]=format::ClampedSquare(rounded);
    }
  }
}

static __global__ void __launch_bounds__(128) DecodeW1Wide(
    ExpertTable table,const Tile* tiles,const int* perm,const float* x,float* y,int slots) {
  const Tile tile=tiles[slots-1-blockIdx.y];
  if (tile.span<=4) return;
  if (tile.expert==kExperts) {
    for (int i=threadIdx.x;i<tile.span*128;i+=128)
      y[size_t(perm[tile.first+i/128])*4096+blockIdx.x*128+i%128]=0;
    return;
  }
  __shared__ PanelStage stage;
  for (int off=0;off<tile.span;off+=32) {
    const int rem=min(32,tile.span-off);
    const Tile sub{tile.expert,tile.first+off,rem,rem};
    if (rem<=16) DecodeW1WideBody<16>(stage,table,sub,perm,x,y);
    else DecodeW1WideBody<32>(stage,table,sub,perm,x,y);
  }
}

inline hipError_t LaunchDecodeW1Wide(ExpertTable table,const Tile* tiles,const int* perm,
                                     const float* x,float* y,int slots,hipStream_t stream) {
  const int wide=slots/5;
  if (!wide) return hipSuccess;
  DecodeW1Wide<<<dim3(4096/128,wide),128,0,stream>>>(table,tiles,perm,x,y,slots);
  return hipGetLastError();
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
