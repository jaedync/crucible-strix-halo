// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_schema.h"
#include "gdp.h"
#include "ops.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/wht128_dpp.h"

namespace crucible::nemochonk::flash::scan {
using namespace gdp_detail;
constexpr int kThreads=512, kWaves=kThreads/32, kRows=value_dim/kWaves;
constexpr int kValueBegin=128, kGateBegin=kValueBegin+updates*value_dim, kLogits=kGateBegin+value_dim;

__device__ inline float Exp(float x) { return static_cast<float>(exp(double(x))); }
__device__ inline float Swish(float x) { return x/(1.f+Exp(-x)); }
__device__ inline float Sum(float x) {
  x+=XorLaneMov<16>(x);
  x+=XorLaneMov<8>(x);
  x+=XorLaneMov<4>(x);
  x+=XorLaneMov<2>(x);
  return x+XorLaneMov<1>(x);
}
__device__ inline float Dot(const float* x,const float* y) {
  float s=0;
#pragma unroll
  for (int i=0;i<4;i++) s=fmaf(x[i],y[i],s);
  return Sum(s);
}
struct History {
  float a,b,c;
  __device__ void Load(const float* p) { a=p[0]; b=p[kConvChannels]; c=p[2*kConvChannels]; }
  __device__ void Store(float* p) const { p[0]=a; p[kConvChannels]=b; p[2*kConvChannels]=c; }
  __device__ float Step(float x,const uint16_t* taps) {
    x=RoundBf(x);
    float s=fmaf(b,UnpackBf(taps[1]),a*UnpackBf(taps[0]));
    s=fmaf(c,UnpackBf(taps[2]),s);
    a=b; b=c; c=x;
    return RoundBf(Swish(fmaf(x,UnpackBf(taps[3]),s)));
  }
};
struct Coefficients {
  float qk[4][128], values[3*64], strength[3], retention, gates[64], result[64];
};

// Each head has a single writer for the whole panel. Keep all four raw
// convolution lanes and the recurrent matrix in registers between tokens.
static __global__ void __launch_bounds__(kThreads) Scan(float* y,const float* q,const float* k,const float* v,
    const float* gate,const float* decay,const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,
    const uint16_t* a_log,const uint16_t* dt_bias,const uint16_t* norm,float* matrix,int count) {
  const int h=blockIdx.x,t=threadIdx.x,lane=t%32,wave=t/32;
  const int base=h*64, vector=(wave==0 ? h : h*3+wave-1)*128+lane, value=h*192+t-kValueBegin;
  auto* raw=matrix+kGdpHeads*64*128;
  __shared__ Coefficients a;
  float s[kRows][4];
  History prior[4];
#pragma unroll
  for (int i=0;i<4;i++) {
    if (t<kValueBegin) prior[i].Load(raw+(wave==0?0:kQWidth)+vector+i*32);
#pragma unroll
    for (int r=0;r<kRows;r++) s[r][i]=matrix[(base+r*kWaves+wave)*128+i*32+lane];
  }
  if (t>=kValueBegin && t<kGateBegin) prior[0].Load(raw+kQWidth+kKWidth+value);
  for (int row=0;row<count;row++) {
    if (t<kValueBegin) {
      const float* x=wave==0?q+row*kQWidth:k+row*kKWidth;
      float vec[4];
#pragma unroll
      for (int i=0;i<4;i++) {
        const int c=vector+i*32;
        vec[i]=prior[i].Step(x[c],(wave==0?qc:kc)+4*c);
      }
      const float inv=1.f/sqrtf(Dot(vec,vec)+l2_eps);
#pragma unroll
      for (int i=0;i<4;i++) a.qk[wave][i*32+lane]=vec[i]*inv*(wave==0?q_scale:1.f);
    } else if (t<kGateBegin) {
      a.values[t-kValueBegin]=prior[0].Step(v[row*kVWidth+value],vc+4*value);
    } else if (t<kLogits) {
      a.gates[t-kGateBegin]=Swish(RoundBf(gate[row*kGateWidth+base+t-kGateBegin]));
    } else if (t<kLogits+3) {
      a.strength[t-kLogits]=1.f/(1.f+Exp(-RoundBf(beta[row*120+h*3+t-kLogits])));
    } else if (t==kLogits+3) {
      const float d=RoundBf(decay[row*40+h])+UnpackBf(dt_bias[h]);
      const float softplus=d>20.f?d:static_cast<float>(log1p(double(Exp(d))));
      a.retention=Exp(fmaxf(-Exp(UnpackBf(a_log[h]))*softplus,-20.f));
    }
    __syncthreads();
#pragma unroll
    for (int r=0;r<kRows;r++)
#pragma unroll
      for (int i=0;i<4;i++) s[r][i]*=a.retention;
#pragma unroll
    for (int u=0;u<3;u++) {
      float key[4];
#pragma unroll
      for (int i=0;i<4;i++) key[i]=a.qk[1+u][i*32+lane];
#pragma unroll
      for (int r=0;r<kRows;r++) {
        const float delta=a.strength[u]*(a.values[u*64+r*kWaves+wave]-Dot(s[r],key));
#pragma unroll
        for (int i=0;i<4;i++) s[r][i]=fmaf(delta,key[i],s[r][i]);
      }
    }
    float query[4];
#pragma unroll
    for (int i=0;i<4;i++) query[i]=a.qk[0][i*32+lane];
#pragma unroll
    for (int r=0;r<kRows;r++) {
      const float value=Dot(s[r],query);
      if (!lane) a.result[r*kWaves+wave]=RoundBf(value);
    }
    __syncthreads();
    if (!wave) {
      const float x=a.result[lane]*a.gates[lane],z=a.result[lane+32]*a.gates[lane+32];
      const float inv=1.f/sqrtf(Sum(fmaf(z,z,x*x))/64+rms_eps);
      y[row*kGateWidth+base+lane]=x*inv*UnpackBf(norm[base+lane]);
      y[row*kGateWidth+base+lane+32]=z*inv*UnpackBf(norm[base+lane+32]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i=0;i<4;i++) {
    if (t<kValueBegin) prior[i].Store(raw+(wave==0?0:kQWidth)+vector+i*32);
#pragma unroll
    for (int r=0;r<kRows;r++) matrix[(base+r*kWaves+wave)*128+i*32+lane]=s[r][i];
  }
  if (t>=kValueBegin && t<kGateBegin) prior[0].Store(raw+kQWidth+kKWidth+value);
}
inline void Run(float* y,const float* q,const float* k,const float* v,const float* gate,const float* decay,
                const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,const uint16_t* a_log,
                const uint16_t* dt_bias,const uint16_t* norm,float* bank,int count) {
  Scan<<<kGdpHeads,kThreads>>>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,bank,count);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash::scan
