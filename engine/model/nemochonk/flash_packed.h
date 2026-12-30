// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"

namespace crucible::nemochonk::flash::packed {
// Eight rows of width 5,632 need 88 KiB before any partial sums. Store the
// transformed pairs interleaved in L1 instead of duplicating the weights
// across two LDS-limited products. Keep the two independent FP32 chains.
static __global__ void Pack(uint32_t* out,const float* x,const uint16_t* su,int in,int rows) {
  const int lane=threadIdx.x&31, r=threadIdx.x/32, c=128*blockIdx.x+4*lane;
  const int row=blockIdx.y*8+r;
  // All lanes read two vectors of four pairs, including the final group.
  const int src=min(row,rows-1);
  float v[4];
#pragma unroll
  for (int i=0;i<4;i++) v[i]=x[size_t(src)*in+c+i];
  uint16_t encoded[4];
  exl3::TransformIn(v,su+c,encoded);
#pragma unroll
  for (int j=0;j<2;j++) {
    uint32_t word;
    __builtin_memcpy(&word,encoded+2*j,sizeof(word));
    out[(size_t(blockIdx.y)*(in/2)+c/2+j)*8+r]=word;
  }
}

template<int K>
static __global__ void __launch_bounds__(256) Product(float* y,const uint32_t* x,const uint32_t* tiles,
                                                     const uint16_t* sv,int in,int out,int rows) {
  using U4=uint32_t __attribute__((ext_vector_type(4)));
  constexpr int T=TileDwords(K), PF=4;
  const int lane=threadIdx.x&31, wave=__builtin_amdgcn_readfirstlane(threadIdx.x/32), q=lane&3;
  const int col=blockIdx.x*128, b=col/16+wave, blocks=in/16;
  const LaneWindow<K> win(lane);
  const auto rs=StreamRsrc(tiles+size_t(b)*blocks*T,blocks*T*4);
  const auto* packed=reinterpret_cast<const U4*>(x+size_t(blockIdx.y)*in*4);
  float lo[8][2]={},hi[8][2]={};
  uint32_t words[PF][3];
  auto load=[&](int a,int f) {
#pragma unroll
    for (int j=0;j<3;j++)
      words[f][j]=__builtin_amdgcn_raw_buffer_load_b32(rs,4*((win.d0+j)%T)+a*T*4,0,kCacheSlcDlc);
  };
#pragma unroll
  for (int f=0;f<PF;f++) load(f,f);
  for (int base=0;base<blocks;base+=PF) {
#pragma unroll
    for (int f=0;f<PF;f++) {
      int a=base+f;
      U4 xs[2][2];
#pragma unroll
      for (int j=0;j<2;j++) {
        xs[0][j]=packed[a*16+q*2+j];
        xs[1][j]=packed[a*16+q*2+8+j];
      }
      __half2 p[4];
      DecodeLane<K,kMulMode>(words[f][0],words[f][1],words[f][2],win.shift,p);
      load(a+PF,f);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int r=0;r<8;r++) {
        // Materialize each dword before reinterpreting its two FP16 lanes.
        uint32_t xa=xs[0][r/4][r%4], xb=xs[1][r/4][r%4];
        auto low=__builtin_bit_cast(__half2,xa);
        auto high=__builtin_bit_cast(__half2,xb);
        lo[r][0]=Dot2(p[0],low,lo[r][0]); hi[r][0]=Dot2(p[1],high,hi[r][0]);
        lo[r][1]=Dot2(p[2],low,lo[r][1]); hi[r][1]=Dot2(p[3],high,hi[r][1]);
      }
    }
  }
  __shared__ float partial[8][128];
#pragma unroll
  for (int r=0;r<8;r++) {
#pragma unroll
    for (int j=0;j<2;j++) {
      float sum=lo[r][j]+hi[r][j];
      sum+=__shfl_xor(sum,1);
      sum+=__shfl_xor(sum,2);
      if (!q) partial[r][wave*16+(lane>>2)+j*8]=sum;
    }
  }
  __syncthreads();
  if (int(blockIdx.y)*8+wave>=rows) return;
  float v[4];
  LinOutLane<false>(partial[wave]+4*lane,reinterpret_cast<const __half*>(sv+col+4*lane),v);
#pragma unroll
  for (int j=0;j<4;j++) y[(size_t(blockIdx.y)*8+wave)*out+col+4*lane+j]=v[j];
}

// One-row and narrow matrices already fit in one LDS pass. For a short
// tail use that kernel instead of computing eight padded rows.
inline bool Use(int rows,int in,int out) {
  return rows>=3 && in>=5632 && out>=1536 && rows>linear_gpu::RowsPerGroup(in);
}
inline void Linear(float* y,const float* x,const uint32_t* tiles,const uint16_t* su,const uint16_t* sv,
                   int rows,int in,int out,int k,uint32_t* scratch) {
  linear_gpu::CheckShape(rows,in,out,k);
  const int tail=rows%8;
  const int n=rows-(Use(tail,in,out)?0:tail);
  if (n) {
    if (!scratch || !x || !y || !tiles || !su || !sv || (k!=35 && k!=5 && k!=6))
      throw std::invalid_argument("invalid packed Flash projection");
    const int blocks=(n+7)/8;
    Pack<<<dim3(in/128,blocks),256>>>(scratch,x,su,in,n);
    HIP_OK(hipGetLastError());
    auto run=[&]<int K>() {
      Product<K><<<dim3(out/128,blocks),256>>>(y,scratch,tiles,sv,in,out,n);
      HIP_OK(hipGetLastError());
    };
    if (k==35) run.template operator()<35>();
    else if (k==6) run.template operator()<6>();
    else run.template operator()<5>();
  }
  if (rows>n) GpuLinear(y+size_t(n)*out,x+size_t(n)*in,tiles,su,sv,rows-n,in,out,k,nullptr);
}
}  // namespace crucible::nemochonk::flash::packed
