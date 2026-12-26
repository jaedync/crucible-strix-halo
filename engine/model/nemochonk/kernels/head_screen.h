// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "g64.h"

namespace crucible::nemochonk::kernels::screen {
constexpr int kScreenWidth=3072, vocab=262144, max_rows=32, seeds=256;

// This table never replaces the target. It bounds the score of each
// vocabulary row in the runtime's Q8_G64 and Q6_G32 matrices.
struct Table {
  uint8_t codes[vocab*kScreenWidth/2];
  uint16_t scales[vocab*kScreenWidth/64];
  uint32_t packed[max_rows*kScreenWidth/2];
  float hidden[max_rows*kScreenWidth];  // Unmodified input for a later full-logit request.
  float radius[vocab];
  float peaks[max_rows][seeds];
  float2 cutoff[max_rows];
};
constexpr size_t kBytes=sizeof(Table);
// The original reservation charges a BF16 head. Both target matrices,
// the draft prefix and this table together still fit in that allocation.
static_assert(kBytes+65536ULL*kScreenWidth*33/32+196608ULL*kScreenWidth*13/16+16384ULL*kScreenWidth*17/32<=2ULL*vocab*kScreenWidth);

// Inputs and scales must already be BF16. With magnitudes in [2^-30,
// 2^30] or zero, products, squared errors, reductions and unscaled FMAs
// stay in normal FP32 range or equal zero. Rescore other values.
__device__ __forceinline__ bool Safe(float v) {
  const unsigned bits=__float_as_uint(v)&0x7fffffff;
  return !bits || (!(bits&0xffff) && bits>=0x30800000 && bits<=0x4e800000);
}

template<int Bits>
__global__ void Pack(g64::Matrix src,Table* dst,int first) {
  __shared__ float2 partial[4];
  const int t=threadIdx.x, lane=t%32, row=blockIdx.x, id=row+first;
  float ww=0,ee=0;
  for (int j=2*t;j<kScreenWidth;j+=256) {
    float scale,u,v;
    if constexpr (Bits==8) {
      scale=format::Expand(src.scales[(row*kScreenWidth+j)/64]);
      u=int8_t(src.values[row*kScreenWidth+j])*scale;
      v=int8_t(src.values[row*kScreenWidth+j+1])*scale;
    } else {
      const g64::Block<6> b(src,row,j&~15);
      scale=b.scale;
      u=b.Value(j%16)*scale;
      v=b.Value(j%16+1)*scale;
    }
    if (!Safe(scale)) { ee=INFINITY; u=v=0; }
    float peak=fabsf(u)>fabsf(v) ? u : v;
#pragma unroll
    for (int d=16;d;d/=2) {
      const float z=__shfl_xor(peak,d,32);
      if (fabsf(z)>fabsf(peak) || (fabsf(z)==fabsf(peak) && z<peak)) peak=z;
    }
    auto code=[](float x,float s) {
      return s ? int(fminf(7.f,fmaxf(-8.f,rintf(x/s)))) : 0;
    };
    float s=-peak/7.5f;
    for (int iter=0;iter<3;++iter) {
      const int a=code(u,s),b=code(v,s);
      float xy=a*u+b*v, xx=a*a+b*b;
#pragma unroll
      for (int d=16;d;d/=2) {
        xy+=__shfl_xor(xy,d,32);
        xx+=__shfl_xor(xx,d,32);
      }
      s=xx ? xy/xx : 0;
    }
    s=format::Expand(format::Bfloat(s));
    if (!Safe(s)) { ee=INFINITY; s=0; }
    const int a=code(u,s), b=code(v,s);
    if (!lane) dst->scales[(id*kScreenWidth+j)/64]=format::Bfloat(s);
    dst->codes[(id*kScreenWidth+j)/2]=(a&15)|((b&15)<<4);
    const float x=u-a*s,y=v-b*s;
    ee+=x*x+y*y;
    ww+=u*u+v*v;
  }
  const float2 sum{linear::Sum(ee),linear::Sum(ww)};
  if (!lane) partial[t/32]=sum;
  __syncthreads();
  if (t) return;
  ee=ww=0;
  for (auto p:partial) { ee+=p.x; ww+=p.y; }
  // Let E=W-Q. Each decoded integer times a BF16 scale is exact in
  // FP32. The wide residual reader already rounded x to BF16, so both
  // scalar LowDot (<32 roundings per leaf) and CoarseWmma (4 sequential
  // 16-wide FP32 WMMAs per 64-element group plus 48 group FMAs, at most
  // 67 roundings per leaf) satisfy error <= gamma(67)*||x||*||Q|| with
  // gamma(67) <= 4.0e-6. Norm reductions have fewer than 128 roundings
  // per leaf (gamma(128) < 8e-6). Inflate both factors and use ||Q|| <= ||W||+||E||.
  dst->radius[id]=1.0005f*sqrtf(ee)+0.0005f*sqrtf(ww);
}
inline hipError_t Build(g64::Matrix hi,g64::Matrix lo,Table* table) {
  if (!table || !g64::HeadShape(hi,lo) || hi.n+lo.n!=vocab) return hipErrorInvalidValue;
  Pack<8><<<hi.n,128>>>(hi,table,0);
  auto status=hipGetLastError();
  if (status!=hipSuccess) return status;
  Pack<6><<<lo.n,128>>>(lo,table,hi.n);
  return hipGetLastError();
}

// Replay precisely the four FMA chains, group scale and reduction of
// Dot and LowDot. Only lane zero has the target score.
__device__ __forceinline__ float Score(g64::Matrix hi,g64::Matrix lo,const float* x,int id) {
  const int lane=threadIdx.x%32;
  float sum=0;
#pragma unroll 2
  for (int j=lane*16;j<kScreenWidth;j+=512) {
    float p[4]={},scale;
    if (id<hi.n) {
      const int off=id*kScreenWidth+j;
      const auto w=*reinterpret_cast<const U32x4*>(hi.values+off);
      scale=format::Expand(hi.scales[off/64]);
#pragma unroll
      for (int i=0;i<16;++i) p[i%4]=fmaf(g64::Signed<false>(w[i/4],i%4),x[j+i],p[i%4]);
    } else {
      const g64::Block<6,true> b(lo,id-hi.n,j);
      scale=b.scale;
#pragma unroll
      for (int i=0;i<16;++i) p[i%4]=fmaf(b.Value(i),x[j+i],p[i%4]);
    }
    sum=fmaf((p[0]+p[1])+(p[2]+p[3]),scale,sum);
  }
  return linear::Sum(sum);
}

// Any exact score lower-bounds the maximum. Use one candidate from
// each shard so the lower bound stays tight even with a close race.
static __global__ void Seed(g64::Matrix hi,g64::Matrix lo,const float* x,const float* rough,Table* table) {
  const int r=blockIdx.y, shard=blockIdx.x*4+threadIdx.x/32;
  const int first=shard*(vocab/seeds), lane=threadIdx.x%32;
  // Preserve the input for lazy full readout before teacher forcing
  // reuses the workspace. Each lane copies at most one element.
  static_assert(seeds*32>=kScreenWidth);
  const int col=shard*32+lane;
  if (col<kScreenWidth) table->hidden[r*kScreenWidth+col]=x[r*kScreenWidth+col];
  int id=first+lane;
  float best=-INFINITY;
#pragma unroll
  for (int i=first+lane;i<first+vocab/seeds;i+=32) {
    float v=rough[r*vocab+i];
    if (v>best) { best=v; id=i; }
  }
#pragma unroll
  for (int d=16;d;d/=2) {
    float v=__shfl_down(best,d,32);
    int i=__shfl_down(id,d,32);
    if (v>best) { best=v; id=i; }
  }
  const float score=Score(hi,lo,x+r*kScreenWidth,__shfl(id,0,32));
  if (!lane) table->peaks[r][shard]=score;
}

static __global__ void Prepare(const float* x,Table* table) {
  const int r=blockIdx.x,t=threadIdx.x;
  float xx=0,peak=-INFINITY;
  for (int j=t;j<kScreenWidth;j+=32) {
    const float v=x[r*kScreenWidth+j];
    xx=Safe(v) ? fmaf(v,v,xx) : INFINITY;
  }
  for (int i=t;i<seeds;i+=32) peak=fmaxf(peak,table->peaks[r][i]);
  xx=linear::Sum(xx);
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_down(peak,d,32));
  if (!t) table->cutoff[r]={peak,1.0005f*sqrtf(xx)};
}

// Form the upper score first. Rounding cannot move it below an exact
// FP32 target. Then subtract the seed as in Gather. Subtracting the
// seed first can lose the allowance for a very small target score.
__host__ __device__ inline bool MayWin(float coarse,float peak,float norm,float radius,double margin) {
  const double upper=double(coarse)+double(norm)*radius;
  const double delta=upper-peak;
  return !(delta<margin && delta>-INFINITY);
}

static __global__ void Rescore(g64::Matrix hi,g64::Matrix lo,const float* x,const float* rough,
                               float* y,const Table* table,double margin) {
  const int r=blockIdx.y,i=blockIdx.x*128+threadIdx.x,lane=i%32;
  const auto bound=table->cutoff[r];
  // Keep ties and invalid candidates. The ordinary sampler handles them.
  unsigned mask=__ballot(MayWin(rough[r*vocab+i],bound.x,bound.y,table->radius[i],margin));
  float v=-INFINITY;
  while (mask) {
    const int j=__ffs(mask)-1;
    const float total=Score(hi,lo,x+r*kScreenWidth,(i&~31)+j);
    const float score=__shfl(total,0,32);
    if (lane==j) v=score;
    mask&=mask-1;
  }
  y[r*vocab+i]=v;
}

// Reuse activation loads across several vocabulary rows and let each
// batch row use the same 16-value FMA chains as the full low-bit path.
template<int Rows>
__global__ void Coarse(g64::Matrix a,const float* x,float* y,int rows) {
  constexpr bool packed=Rows>4;
  const unsigned row=(blockIdx.x*4+threadIdx.x/32)*g64::kLowCols<4,Rows,packed>;
  g64::LowDot<4,Rows,packed,false,true>(a,x,y,row,rows,vocab,false);
}

// BF16 WMMA coarse screen for batched verify (rows in [9..32]). Signed 4-bit
// codes [-8, 7] convert exactly to BF16; each 64-element group accumulates in
// FP32 before multiplying by its BF16 scale, keeping error well inside Pack's
// 0.0005*||W|| bound while running at full memory bandwidth and ~64 VGPRs.
template<int RM>
__global__ void __launch_bounds__(128) CoarseWmma(
    const uint8_t* __restrict__ codes,const uint16_t* __restrict__ scales,
    const float* __restrict__ x,float* __restrict__ y,int rows) {
  using linear::Float8;
  using linear::Short16;
  constexpr int kTileM=RM*16;
  __shared__ uint16_t xs[kTileM][64];
  const int t=threadIdx.x, wave=t>>5, lane=t&31;
  const int v=blockIdx.x*64+wave*16+(lane&15);
  const uint8_t* w_base=codes+size_t(v)*(kScreenWidth/2);
  const uint16_t* s_base=scales+size_t(v)*(kScreenWidth/64);
  Float8 acc[RM]={};
#pragma unroll 1
  for (int j=0;j<kScreenWidth;j+=64) {
#pragma unroll
    for (int idx=t;idx<kTileM*16;idx+=128) {
      const int r=idx>>4, c4=(idx&15)*4;
      if (r<rows) {
        const float* p=x+size_t(r)*kScreenWidth+j+c4;
        xs[r][c4+0]=format::Bfloat(p[0]);
        xs[r][c4+1]=format::Bfloat(p[1]);
        xs[r][c4+2]=format::Bfloat(p[2]);
        xs[r][c4+3]=format::Bfloat(p[3]);
      } else {
        xs[r][c4+0]=xs[r][c4+1]=xs[r][c4+2]=xs[r][c4+3]=0;
      }
    }
    __syncthreads();
    uint32_t raw[8];
    __builtin_memcpy(raw,w_base+j/2,sizeof(raw));
    const float sc=format::Expand(s_base[j/64]);
    Float8 gacc[RM]={};
#pragma unroll
    for (int p=0;p<4;++p) {
      Short16 b;
      const uint32_t w0=raw[2*p], w1=raw[2*p+1];
#pragma unroll
      for (int i=0;i<8;++i) {
        const int s0=int(w0<<(28-4*i))>>28;
        const int s1=int(w1<<(28-4*i))>>28;
        b[i]=short(__float_as_uint(float(s0))>>16);
        b[8+i]=short(__float_as_uint(float(s1))>>16);
      }
#pragma unroll
      for (int m=0;m<RM;++m) {
        Short16 a;
        __builtin_memcpy(&a,&xs[m*16+(lane&15)][p*16],sizeof(a));
        gacc[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,gacc[m]);
      }
    }
#pragma unroll
    for (int m=0;m<RM;++m)
#pragma unroll
      for (int z=0;z<8;++z) acc[m][z]=fmaf(gacc[m][z],sc,acc[m][z]);
    __syncthreads();
  }
#pragma unroll
  for (int m=0;m<RM;++m) {
#pragma unroll
    for (int z=0;z<8;++z) {
      const int r=m*16+2*z+(lane>>4);
      if (r<rows) y[size_t(r)*vocab+v]=acc[m][z];
    }
  }
}

inline hipError_t Project(g64::Matrix hi,g64::Matrix lo,Table* table,const float* x,float* rough,
                          float* sparse,int rows,double margin) {
  if (!table || !g64::HeadShape(hi,lo) || hi.n+lo.n!=vocab || rows<1 || rows>max_rows)
    return hipErrorInvalidValue;
  g64::Matrix a{table->codes,table->scales,vocab,kScreenWidth,false,4};
  auto launch=[&]<int R>() {
    constexpr int blocks=vocab/(4*g64::kLowCols<4,R,(R>4)>);
    if constexpr (R>4) {
      g64::PackDecode<<<(rows*kScreenWidth+2047)/2048,256>>>(x,table->packed,rows*kScreenWidth);
      Coarse<R><<<blocks,128>>>(a,reinterpret_cast<float*>(table->packed),rough,rows);
    } else Coarse<R><<<blocks,128>>>(a,x,rough,rows);
    return hipGetLastError();
  };
  hipError_t status;
  if (rows==1) status=g64::Draft(a,x,rough);
  else if (rows==2) status=launch.template operator()<2>();
  else if (rows==3) status=launch.template operator()<3>();
  else if (rows==4) status=launch.template operator()<4>();
  else if (rows==5) status=launch.template operator()<5>();
  else if (rows==6) status=launch.template operator()<6>();
  else if (rows<=8) status=launch.template operator()<8>();
  else if (rows<=16) {
    CoarseWmma<1><<<vocab/64,128>>>(table->codes,table->scales,x,rough,rows);
    status=hipGetLastError();
  } else {
    CoarseWmma<2><<<vocab/64,128>>>(table->codes,table->scales,x,rough,rows);
    status=hipGetLastError();
  }
  if (status!=hipSuccess) return status;
  Seed<<<dim3(seeds/4,rows),128>>>(hi,lo,x,rough,table);
  Prepare<<<rows,32>>>(x,table);
  Rescore<<<dim3(vocab/128,rows),128>>>(hi,lo,x,rough,sparse,table,margin);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::screen
