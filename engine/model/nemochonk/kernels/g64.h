// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "g32.h"

namespace crucible::nemochonk::kernels::g64 {
// Group 32 rows by their 64-byte strips. A prefill wave reads both halves
// of each strip in consecutive iterations. The two heads stay row-major.
__device__ __forceinline__ unsigned PanelOffset(unsigned row, unsigned j) {
  return (row&~31u)*3072+(j/64)*2048+(row&31)*64+j%64;
}

// The K=4096 projections have full 64-row panels. Transpose their 128-byte
// strips at load time so neighboring waves do not all hit the same channel.
__device__ __forceinline__ unsigned Offset(unsigned i, int k) {
  return k==4096 ? mx8::StripOffset(i) : i;
}

template<bool Four>
__global__ void PackGroups(const uint16_t* src, Matrix a, int* bad) {
  constexpr int limit=Four ? 7 : 127;
  const unsigned i=(blockIdx.x*blockDim.x+threadIdx.x)*2;
  if (i>=unsigned(a.n*a.k)) return;
  const float x=format::Expand(src[i]), y=format::Expand(src[i+1]);
  if (!isfinite(x) || !isfinite(y)) atomicExch(bad,1);
  float peak=fmaxf(fabsf(x),fabsf(y));
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
  const uint16_t bits=format::Bfloat(peak/limit);
  const float scale=format::Expand(bits);
  const unsigned group=Offset(i,a.k);
  const unsigned dst=a.panel ? PanelOffset(i/3072,i%3072) : group;
  if (!(i&63)) a.scales[group/64]=bits;
  auto code=[=](float v) {
    return scale ? int(fminf(limit,fmaxf(-limit,rintf(v/scale)))) : 0;
  };
  if constexpr (Four) a.values[dst/2]=(code(x)&15)|((code(y)&15)<<4);
  else {
    a.values[dst]=uint8_t(code(x));
    a.values[dst+1]=uint8_t(code(y));
  }
}

template<bool Four>
inline hipError_t Pack(const uint16_t* src, Matrix a, int* bad) {
  PackGroups<Four><<<(a.n*a.k+511)/512,256>>>(src,a,bad);
  return hipGetLastError();
}

template<bool Four>
__device__ __forceinline__ float Signed(unsigned word, int i) {
  constexpr int bits=Four ? 4 : 8;
  return float(int(word<<(32-bits-i*bits))>>(32-bits));
}

template<bool Panel> struct Q8G64Prefill {
  Matrix a;
  __device__ __forceinline__ linear::Short16 operator()(size_t i) const {
    const unsigned off=Panel ? i : Offset(i,a.k);
    const unsigned start=Panel ? PanelOffset(off/3072,off%3072) : off;
    const auto raw=*reinterpret_cast<const U32x4*>(a.values+start);
    const float scale=format::Expand(a.scales[off/64]);
    linear::Short16 fragment;
#pragma unroll
    for (int j=0;j<16;++j) {
      // PackGroups rejects nonfinite inputs. Round ties to the even BF16.
      const unsigned bits=__float_as_uint(Signed<false>(raw[j/4],j%4)*scale);
      fragment[j]=short((bits+0x7fff+((bits>>16)&1))>>16);
    }
    return fragment;
  }
};

// The 3072-wide projections have no partial column tiles. Use a compile-time
// K so the strip address and the row pitch stay outside the WMMA loop.
template<bool Round,bool Full,class Input>
__global__ void __launch_bounds__(256) Panel3072(Matrix a,const Input* x,float* y,int rows) {
  __shared__ linear::PanelStage stages[2];
  const int first=blockIdx.y*128;
  linear::PanelBody<128,0,Round,Full>(stages,linear::PanelDense<Q8G64Prefill<true>>{{a}},nullptr,
      x+first*3072,y+first*a.n,min(rows-first,128),a.n,3072,a.n,false);
}

// Each 128-row strip reuses the same activations across 144 GDP output
// tiles. Match the LDS plane order so every wave reads a contiguous strip.
template<int K,bool Prepare,bool Activate>
__global__ void PackPanel(const float* x,uint16_t* dst) {
  const unsigned tid=blockIdx.x*256+threadIdx.x;
  const unsigned i=Prepare ? tid/8 : tid;
  const unsigned row=i/(K/8), col=i%(K/8);
  const unsigned offset=(row/128*(K/8)+col)*128+row%128;
  if constexpr (Prepare) dst[offset*8+tid%8]=linear::InputValue<Activate>(x,tid,true);
  else reinterpret_cast<U32x4*>(dst)[offset]=linear::Prepared(x+i*8);
}

template<int K>
__global__ void __launch_bounds__(256) PackedDense(Matrix a,const uint16_t* x,float* y) {
  __shared__ linear::PanelStage stages[2];
  const int first=blockIdx.y*128;
  linear::PanelBody<128,0,true,true>(stages,linear::PanelDense<Q8G64Prefill<false>>{{a}},nullptr,
      x+first*K,y+first*a.n,128,a.n,K,a.n,false);
}

template<bool Prepare=false,bool Activate=false,bool Round=true>
inline hipError_t ProjectPanel(Matrix a,const float* x,float* y,int rows,uint16_t* packed,uint16_t* tile=nullptr) {
  if (a.n%128 || rows<=0 || rows%128) return hipErrorInvalidValue;
  auto launch=[&]<int K>() {
    PackPanel<K,Prepare,Activate><<<rows*K/(Prepare ? 256 : 2048),256>>>(x,packed);
    auto status=hipGetLastError();
    if (status!=hipSuccess) return status;
    if (tile && a.bits!=8 && rows%512==0) return ProjectTiles<Round>(a,packed,y,rows,tile);
    if constexpr (!Round) return hipErrorInvalidValue;
    dim3 grid(a.n/128,rows/128);
    if (a.bits==4) LowPanel<4><<<grid,256>>>(a,packed,y);
    else if (a.bits==5) LowPanel<5><<<grid,256>>>(a,packed,y);
    else if (a.bits==6) LowPanel<6><<<grid,256>>>(a,packed,y);
    else if constexpr (K==3072) Panel3072<true,true><<<grid,256>>>(a,packed,y,rows);
    else PackedDense<K><<<grid,256>>>(a,packed,y);
    return hipGetLastError();
  };
  if ((a.panel || a.bits!=8) && a.k==3072) return launch.template operator()<3072>();
  if (a.bits!=8 && a.k==1536 && tile && rows%512==0) return launch.template operator()<1536>();
  if (!a.panel && a.k==4096) return launch.template operator()<4096>();
  if (!a.panel && a.k==linear::kMaxDenseK) return launch.template operator()<linear::kMaxDenseK>();
  return hipErrorInvalidValue;
}

// Keep the same FMA and reduction trees for AR and verification. During
// four-row verification a pair of panel columns shares the activation loads.
template<int Rows,bool Four,bool Round,int K,bool Panel=false,bool Indexed=false>
__device__ __forceinline__ void Dot(Matrix a,const float* x,float* y,unsigned id=0) {
  constexpr int width=Four ? 32 : 16, cols=Panel && Rows==4 ? 2 : 1;
  const unsigned row=Indexed ? id : (blockIdx.x*linear::kWaves+threadIdx.x/32)*cols, lane=threadIdx.x&31;
  if (!Panel && row>=unsigned(a.n)) return;
  const int k=K ? K : a.k;
  const auto wr=StreamRsrc(reinterpret_cast<const uint32_t*>(a.values),a.n*k/(Four ? 2 : 1));
  const auto xr=StreamRsrc(reinterpret_cast<const uint32_t*>(x),Rows*k*sizeof(float));
  float sums[cols][Rows]={};
  // Panel reads span more cache lines per wave than the row-major head.
  constexpr int single=K==3072 && !Four && !Panel ? 6 : 3;
  constexpr int unroll=Rows==1 ? single : K==3072 ? 2 : 1;
#pragma clang loop unroll_count(unroll)
  for (unsigned base=0;base<unsigned(k);base+=32*width) {
    const unsigned j=base+lane*width;
    if (!K && j>=unsigned(k)) break;
    U32x4 raw[cols];
    float scale[cols];
#pragma unroll
    for (int c=0;c<cols;++c) {
      const unsigned off=Offset((row+c)*k+j,k);
      const unsigned address=Panel ? PanelOffset(row+c,j) : off/(Four ? 2 : 1);
      raw[c]=LoadB128<linear::kCold>(wr,address,0);
      scale[c]=format::Expand(a.scales[off/64]);
    }
    float parts[cols][Rows][4]={};
#pragma unroll
    for (int t=0;t<width;t+=4) {
      mx8::Four v[Rows];
#pragma unroll
      for (int r=0;r<Rows;++r) v[r]=__builtin_bit_cast(mx8::Four,LoadB128<0>(xr,(r*k+j+t)*4,0));
#pragma unroll
      for (int c=0;c<cols;++c) {
#pragma unroll
        for (int i=0;i<4;++i) {
          const float weight=Signed<Four>(raw[c][t/(width/4)],t%(width/4)+i);
#pragma unroll
          for (int r=0;r<Rows;++r) parts[c][r][i]=fmaf(weight,v[r][i],parts[c][r][i]);
        }
      }
    }
#pragma unroll
    for (int c=0;c<cols;++c)
#pragma unroll
      for (int r=0;r<Rows;++r) {
        const auto& p=parts[c][r];
        sums[c][r]=fmaf((p[0]+p[1])+(p[2]+p[3]),scale[c],sums[c][r]);
      }
  }
#pragma unroll
  for (int c=0;c<cols;++c)
#pragma unroll
    for (int r=0;r<Rows;++r) {
      const float v=linear::Sum(sums[c][r]);
      if (!lane) y[r*a.n+row+c]=Round ? format::Expand(format::Bfloat(v)) : v;
    }
}

template<int Rows,bool Round,int K,bool Panel=false>
__global__ void __launch_bounds__(linear::kNemoThreads) Q8G64Decode(Matrix a,const float* x,float* y) {
  Dot<Rows,false,Round,K,Panel>(a,x,y);
}

static __global__ void __launch_bounds__(linear::kNemoThreads) Q4G64DraftHead(Matrix a,const float* x,float* y) {
  Dot<1,true,false,3072>(a,x,y);
}

// Rare tokens are not uniformly distributed among Tekken ranks. Keep
// the best contextual candidate in each 32-token band outside the prefix.
static __global__ void __launch_bounds__(linear::kNemoThreads) DraftTailKernel(
    Matrix a,const float* x,float* y,const float* prior,int prefix) {
  const int lane=threadIdx.x&31;
  const unsigned first=prefix+blockIdx.x*linear::kNemoThreads+(threadIdx.x&~31u);
  const float v=prior[first+lane];
  float peak=v;
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
  const unsigned mask=__ballot(v==peak);
  const int selected=mask ? __ffs(mask)-1 : 0;
  if (lane!=selected) y[first+lane]=-INFINITY;
  Dot<1,false,false,3072,false,true>(a,x,y,first+selected);
}

inline hipError_t DraftTail(Matrix a,const float* x,float* y,const float* prior,int prefix) {
  if (prefix<0 || prefix>=a.n || (a.n-prefix)%linear::kNemoThreads || a.k!=3072 || a.panel || a.bits!=8)
    return hipErrorInvalidValue;
  DraftTailKernel<<<(a.n-prefix)/linear::kNemoThreads,linear::kNemoThreads>>>(a,x,y,prior,prefix);
  return hipGetLastError();
}

inline hipError_t Draft(Matrix a,const float* x,float* y) {
  Q4G64DraftHead<<<(a.n+linear::kWaves-1)/linear::kWaves,linear::kNemoThreads>>>(a,x,y);
  return hipGetLastError();
}

template<bool Round>
inline hipError_t Project(Matrix a,const float* x,float* y,int rows,bool prefill=false) {
  if (a.bits==4) return ProjectLow<4,Round>(a,x,y,rows,prefill);
  if (a.bits==5) return ProjectLow<5,Round>(a,x,y,rows,prefill);
  if (a.bits==6) return ProjectLow<6,Round>(a,x,y,rows,prefill);
  constexpr int threads=linear::kNemoThreads;
  const unsigned blocks=(a.n+linear::kWaves-1)/linear::kWaves;
  auto launch=[&]<int R>() {
    if (a.panel) Q8G64Decode<R,Round,3072,true><<<blocks/(R==4 ? 2 : 1),threads>>>(a,x,y);
    else if (a.k==3072) Q8G64Decode<R,Round,3072><<<blocks,threads>>>(a,x,y);
    else if (a.k==4096) Q8G64Decode<R,Round,4096><<<blocks,threads>>>(a,x,y);
    else Q8G64Decode<R,Round,0><<<blocks,threads>>>(a,x,y);
  };
  switch (prefill ? 0 : rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default:
      const dim3 grid((a.n+127)/128,(rows+127)/128);
      if (a.panel && rows%128==0) Panel3072<Round,true><<<grid,256>>>(a,x,y,rows);
      else if (a.panel) Panel3072<Round,false><<<grid,256>>>(a,x,y,rows);
      else linear::DensePanelKernel<Q8G64Prefill<false>,Round><<<grid,256>>>(
          Q8G64Prefill<false>{a},x,y,rows,a.n,a.k,a.n);
  }
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::g64
