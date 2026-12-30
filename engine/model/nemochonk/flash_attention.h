// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dsa.h"
#include "../../gfx1151/common.h"

namespace crucible::nemochonk::flash::attention {
using namespace dsa_detail;
// Keep the same FP8 codes, radix cutoff, chronological tie order and
// reduction trees as gpu_flash_dsa. Each query sees only its causal prefix.
constexpr int kBlock=64, kPanelContext=32768, kHeads=32, kThreads=256;
struct Query {
  float iq[8][128], weights[8];
  uint32_t keys[kPanelContext];
  int selected[topk];
  float logits[kHeads][topk], denom[kHeads];
};
struct Cache {
  void* const* segments;
  const int32_t* pages;
  __device__ Row<false>& operator[](int pos) const {
    const int id=pages[pos/64];
    return static_cast<Row<false>*>(segments[id>>10])[(id&1023)*64+pos%64];
  }
};
__device__ __forceinline__ float Sum(float x) {
#pragma unroll
  for (int d=16;d;d/=2) x+=__shfl_xor(x,d,32);
  return x;
}
__device__ __forceinline__ float Max(float x) {
#pragma unroll
  for (int d=16;d;d/=2) x=fmaxf(x,__shfl_xor(x,d,32));
  return x;
}

static __global__ void __launch_bounds__(13*32) Prepare(Cache cache,Query* scratch,const float* k,const float* v,const float* iq,
                               const float* ik,const float* iw,int pos) {
  const int r=blockIdx.x, lane=threadIdx.x%32, wave=threadIdx.x/32;
  if (pos+r<topk && wave>=5) return;
  const auto* x=wave<4 ? (wave<2?k:v)+256*r+(wave%2)*128 : wave==4 ? ik+128*r : iq+1024*r+(wave-5)*128;
  float vals[4],peak=0;
#pragma unroll
  for (int j=0;j<4;j++) {
    vals[j]=x[lane+j*32];
    peak=fmaxf(peak,fabsf(vals[j]));
  }
  const float scale=scale_for(Max(peak)), inv=scale==0 ? 0 : 1.f/scale;
  auto& row=cache[pos+r];
#pragma unroll
  for (int j=0;j<4;j++) {
    const int d=lane+j*32;
    const uint8_t code=pack_fp8(vals[j]*inv);
    if (wave<4) row.kv[wave/2][(wave%2)*128+d]=code;
    else if (wave==4) row.index.codes[d]=code;
    else scratch[r].iq[wave-5][d]=unpack_fp8(code);
  }
  if (!lane) {
    if (wave<4) row.scales[wave/2][wave%2]=scale;
    else if (wave==4) row.index.scale=scale;
    else scratch[r].weights[wave-5]=iw[8*r+wave-5]*scale*(1.f/32);
  }
}

static __global__ void __launch_bounds__(kThreads) Score(Cache cache,Query* scratch,int pos) {
  const int r=blockIdx.y, t=threadIdx.x, lane=t%32;
  if (pos+r<topk) return;
  __shared__ float lut[256];
  lut[t]=unpack_fp8(uint8_t(t));
  auto& query=scratch[r];
  float q[8][4];
#pragma unroll
  for (int h=0;h<8;h++)
#pragma unroll
    for (int j=0;j<4;j++) q[h][j]=query.iq[h][lane*4+j];
  __syncthreads();
  for (int i=blockIdx.x*8+t/32;i<=pos+r;i+=gridDim.x*8) {
    const auto& key=cache[i].index;
    uint32_t word;
    __builtin_memcpy(&word,key.codes+4*lane,4);
    float x[4];
#pragma unroll
    for (int j=0;j<4;j++) x[j]=lut[(word>>(8*j))&255u];
    float s=0;
#pragma unroll
    for (int h=0;h<8;h++) {
#pragma clang fp contract(off)
      float dot=0;
#pragma unroll
      for (int j=0;j<4;j++) dot=fmaf(q[h][j],x[j],dot);
      s+=fmaxf(0.f,Sum(dot))*query.weights[h];
    }
    if (!lane) query.keys[i]=score_key(s*key.scale);
  }
}

// Both halves of the packed count fit up to kPanelContext keys. The last lane
// publishes the inclusive sum for the next chronological tile.
__device__ __forceinline__ uint32_t Prefix(uint32_t x,uint32_t* sums) {
  const int wave=threadIdx.x/32, lane=threadIdx.x%32;
  uint32_t s=x;
#pragma unroll
  for (int d=1;d<32;d*=2) {
    uint32_t prev=__shfl_up(s,d,32);
    if (lane>=d) s+=prev;
  }
  if (lane==31) sums[wave]=s;
  __syncthreads();
#pragma unroll
  for (int j=0;j<7;j++) if (j<wave) s+=sums[j];
  return s-x;
}
static __global__ void __launch_bounds__(kThreads) Select(Query* scratch,int pos) {
  auto& q=scratch[blockIdx.x];
  const int n=pos+blockIdx.x+1, t=threadIdx.x;
  if (n<=topk) {
    for (int i=t;i<n;i+=kThreads) q.selected[i]=i;
    return;
  }
  __shared__ uint32_t bins[256], sums[8], prefix, rank, prior;
  if (!t) { prefix=prior=0; rank=topk; }
  for (int shift=24;shift>=0;shift-=8) {
    bins[t]=0;
    __syncthreads();
    const uint32_t match=prefix, k=rank;
    for (int i=t;i<n;i+=kThreads) {
      const uint32_t key=q.keys[i];
      if ((key&(0xffffff00u<<shift))==match) atomicAdd(&bins[(key>>shift)&255],1u);
    }
    __syncthreads();
    const uint32_t bin=255-t, count=bins[bin], before=Prefix(count,sums);
    if (before<k && k<=before+count) { prefix=match|(bin<<shift); rank=k-before; }
    __syncthreads();
  }
  for (int base=0;base<n;base+=kThreads) {
    const int i=base+t;
    const uint32_t key=i<n?q.keys[i]:0;
    const uint32_t flag=i>=n?0:key>prefix?1u:key==prefix?65536u:0u;
    const uint32_t offset=prior+Prefix(flag,sums);
    const uint32_t eq=offset>>16;
    if (flag==1 || (flag && eq<rank)) q.selected[(offset&65535u)+min(eq,rank)]=i;
    __syncthreads();
    if (t==255) prior=offset+flag;
    __syncthreads();
  }
}

// Each wave reuses both the decoded keys and the queries. Every dot and
// its lane-XOR tree still run in the same order as the one-row kernel.
static __global__ void __launch_bounds__(kThreads) Logits(Cache cache,Query* scratch,const float* q,int pos) {
  const int t=threadIdx.x, lane=t%32, r=blockIdx.z, h=blockIdx.y*4;
  const int first=blockIdx.x*32+(t/32)*4, last=min(pos+r,topk-1);
  if (first>last) return;
  auto& query=scratch[r];
  const Row<false>* keys[4];
#pragma unroll
  for (int i=0;i<4;i++) keys[i]=&cache[query.selected[min(first+i,last)]];
  float dots[4][4]={};
#pragma unroll
  for (int d=lane;d<256;d+=32) {
    float x[4];
#pragma unroll
    for (int i=0;i<4;i++) x[i]=unpack_fp8(keys[i]->kv[0][d])*keys[i]->scales[0][d/128];
#pragma unroll
    for (int j=0;j<4;j++) {
      const float u=q[r*8192+(h+j)*256+d];
#pragma unroll
      for (int i=0;i<4;i++) dots[j][i]=fmaf(u,x[i],dots[j][i]);
    }
  }
#pragma unroll
  for (int j=0;j<4;j++) {
#pragma unroll
    for (int i=0;i<4;i++) {
      const float s=Sum(dots[j][i]);
      if (!lane && first+i<=last) query.logits[h+j][first+i]=s/16.f;
    }
  }
}
static __global__ void __launch_bounds__(kThreads) Normalize(Query* scratch,int pos) {
  const int r=blockIdx.y, h=blockIdx.x, t=threadIdx.x, n=min(topk,pos+r+1);
  auto& query=scratch[r];
  float a[8], peak=-INFINITY;
#pragma unroll
  for (int j=0;j<8;j++) {
    const int i=t+j*256;
    a[j]=i<n?query.logits[h][i]:-INFINITY;
    peak=fmaxf(peak,a[j]);
  }
  __shared__ float maxima[8], sums[256];
  peak=Max(peak);
  if (t%32==0) maxima[t/32]=peak;
  __syncthreads();
#pragma unroll
  for (int j=0;j<8;j++) peak=fmaxf(peak,maxima[j]);
  float sum=0;
#pragma unroll
  for (int j=0;j<8;j++) if (t+j*256<n) {
    const float v=expf(a[j]-peak);
    query.logits[h][t+j*256]=v;
    sum+=v;
  }
  sums[t]=sum;
  __syncthreads();
#pragma unroll
  for (int stride=128;stride>=32;stride/=2) {
    if (t<stride) sums[t]+=sums[t+stride];
    __syncthreads();
  }
  if (t<32) {
    const float denom=Sum(sums[t]);
    if (!t) query.denom[h]=denom;
  }
}

static __global__ void __launch_bounds__(kThreads) Values(float* y,Cache cache,const Query* scratch,int pos) {
  const int t=threadIdx.x, lane=t%32, wave=t/32, r=blockIdx.z;
  const int d=blockIdx.x*128+lane*4, h=blockIdx.y*4, n=min(topk,pos+r+1);
  const auto& query=scratch[r];
  __shared__ float lut[256], partial[4][8][128];
  lut[t]=unpack_fp8(uint8_t(t));
  __syncthreads();
  float acc[4][4][2]={};
  for (int i=wave;i<n;i+=16) {
#pragma unroll
    for (int j=0;j<2;j++) {
      const int s=i+8*j;
      if (s<n) {
        const auto& row=cache[query.selected[s]];
        uint32_t word;
        __builtin_memcpy(&word,row.kv[1]+d,4);
        float x[4];
#pragma unroll
        for (int z=0;z<4;z++) x[z]=lut[(word>>(z*8))&255u]*row.scales[1][d/128];
#pragma unroll
        for (int a=0;a<4;a++) {
          const float weight=query.logits[h+a][s];
#pragma unroll
          for (int z=0;z<4;z++) acc[a][z][j]=fmaf(weight,x[z],acc[a][z][j]);
        }
      }
    }
  }
#pragma unroll
  for (int a=0;a<4;a++)
#pragma unroll
    for (int z=0;z<4;z++) partial[a][wave][z*32+lane]=acc[a][z][0]+acc[a][z][1];
  __syncthreads();
  const int head=wave/2;
#pragma unroll
  for (int j=0;j<2;j++) {
    const int z=(wave%2)*2+j;
    float sum=0;
#pragma unroll
    for (int a=0;a<8;a++) sum+=partial[head][a][z*32+lane];
    y[r*8192+(h+head)*256+d+z]=sum/query.denom[h+head];
  }
}
inline void Panel(float* y,const float* q,const float* k,const float* v,const float* iq,const float* ik,
                  const float* iw,void* const* segments,const int32_t* pages,Query* scratch,int pos,int rows) {
  if (rows<=0 || pos<0 || pos>kPanelContext-rows) throw std::invalid_argument("invalid Flash attention panel");
  const Cache cache{segments,pages};
  for (int b=0;b<rows;b+=kBlock) {
    const int n=std::min(kBlock,rows-b), start=pos+b;
    Prepare<<<n,13*32>>>(cache,scratch,k+b*256,v+b*256,iq+b*1024,ik+b*128,iw+b*8,start);
    HIP_OK(hipGetLastError());
    if (start+n>topk) {
      Score<<<dim3(128,n),256>>>(cache,scratch,start);
      HIP_OK(hipGetLastError());
    }
    Select<<<n,256>>>(scratch,start);
    HIP_OK(hipGetLastError());
    Logits<<<dim3((std::min(topk,start+n)+31)/32,8,n),256>>>(cache,scratch,q+b*8192,start);
    HIP_OK(hipGetLastError());
    Normalize<<<dim3(kHeads,n),256>>>(scratch,start);
    HIP_OK(hipGetLastError());
    Values<<<dim3(2,8,n),256>>>(y+b*8192,cache,scratch,start);
    HIP_OK(hipGetLastError());
  }
}
}  // namespace crucible::nemochonk::flash::attention
