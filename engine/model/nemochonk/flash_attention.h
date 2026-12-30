// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dsa.h"
#include "flash_schema.h"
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

using AttnHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using AttnFloat8 = float __attribute__((ext_vector_type(8)));

// FP16 WMMA sparse index scoring: tiles 8 queries (64 index heads) x 64 keys per block,
// reading each FP8 index key once for 8 queries. Every finite E4M3FN code is exact in FP16.
static __global__ void __launch_bounds__(kThreads) ScoreWmma(Cache cache, Query* scratch, int pos, int count) {
  const int r_base = int(blockIdx.y) * 8, k_base = int(blockIdx.x) * 64;
  const int max_r = min(r_base + 7, count - 1);
  if (pos + max_r < topk || k_base > pos + max_r) return;
  const int t = int(threadIdx.x), wave = t >> 5, lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int rw = wave >> 2, cw = wave & 3;
  __shared__ uint16_t lut16[256];
  __shared__ uint16_t sq[64][64];
  __shared__ uint16_t sk[64][64];
  __shared__ float k_scale[64];
  lut16[t] = __half_as_ushort(__float2half_rn(unpack_fp8(uint8_t(t))));
  __syncthreads();

  AttnFloat8 acc[2] = {};
#pragma unroll
  for (int half_d = 0; half_d < 2; ++half_d) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int idx = i * 256 + t;
      const int qh = idx >> 6, d_loc = idx & 63;
      const int r_load = r_base + (qh >> 3);
      const float val = r_load < count ? scratch[r_load].iq[qh & 7][half_d * 64 + d_loc] : 0.f;
      sq[qh][d_loc] = __half_as_ushort(__float2half_rn(val));
    }
    {
      const int k_sub = t >> 2, chunk = t & 3, k_idx = k_base + k_sub;
      if (k_idx <= pos + max_r) {
        const auto& key = cache[k_idx].index;
        uint4 raw;
        __builtin_memcpy(&raw, key.codes + half_d * 64 + chunk * 16, 16);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t v = words[w];
          sk[k_sub][chunk * 16 + w * 4 + 0] = lut16[(v >> 0) & 255u];
          sk[k_sub][chunk * 16 + w * 4 + 1] = lut16[(v >> 8) & 255u];
          sk[k_sub][chunk * 16 + w * 4 + 2] = lut16[(v >> 16) & 255u];
          sk[k_sub][chunk * 16 + w * 4 + 3] = lut16[(v >> 24) & 255u];
        }
        if (half_d == 0 && chunk == 0) k_scale[k_sub] = key.scale;
      } else {
#pragma unroll
        for (int u = 0; u < 16; ++u) sk[k_sub][chunk * 16 + u] = 0;
        if (half_d == 0 && chunk == 0) k_scale[k_sub] = 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      AttnHalf16 b, a0, a1;
      __builtin_memcpy(&b, sk[cw * 16 + l16] + j * 16, 32);
      __builtin_memcpy(&a0, sq[rw * 32 + l16] + j * 16, 32);
      __builtin_memcpy(&a1, sq[rw * 32 + 16 + l16] + j * 16, 32);
      acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0]);
      acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1]);
    }
    __syncthreads();
  }

  const int k_sub = cw * 16 + l16, k_idx = k_base + k_sub;
#pragma unroll
  for (int tq = 0; tq < 2; ++tq) {
#pragma unroll
    for (int qp = 0; qp < 2; ++qp) {
      const int r = r_base + rw * 4 + tq * 2 + qp;
      float sum_half = 0.f;
      if (r < count) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum_half += fmaxf(0.f, acc[tq][qp * 4 + j]) * scratch[r].weights[j * 2 + half_w];
        }
      }
      const float total = sum_half + __shfl_xor(sum_half, 16, 32);
      if (lane < 16 && r < count && pos + r >= topk && k_idx <= pos + r) {
        scratch[r].keys[k_idx] = score_key(total * k_scale[k_sub]);
      }
    }
  }
}

// FP16 WMMA attention logits: one block processes 128 selected keys across all 32 query heads,
// reading each cached FP8 key once for all 32 heads instead of 8 times.
static __global__ void __launch_bounds__(kThreads) LogitsWmma(Cache cache, Query* scratch, const float* q, int pos) {
  const int r = int(blockIdx.y), t = int(threadIdx.x), wave = t >> 5, lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int first = int(blockIdx.x) * 128 + wave * 16, last = min(pos + r, topk - 1);
  __shared__ uint16_t lut16[256];
  __shared__ uint16_t sq[32][256];
  lut16[t] = __half_as_ushort(__float2half_rn(unpack_fp8(uint8_t(t))));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int idx = i * 256 + t;
    const float val = fminf(fmaxf(q[size_t(r) * 8192 + idx], -65504.f), 65504.f);
    sq[idx >> 8][idx & 255] = __half_as_ushort(__float2half_rn(val));
  }
  __syncthreads();
  if (first > last) return;

  const int key_i = first + l16;
  const Row<false>* kp = &cache[scratch[r].selected[min(key_i, last)]];
  const float ks0 = kp->scales[0][0] * (1.f / 16.f), ks1 = kp->scales[0][1] * (1.f / 16.f);
  AttnFloat8 acc0[2] = {}, acc1[2] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint4 raw;
    __builtin_memcpy(&raw, kp->kv[0] + j * 16, 16);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint16_t b16[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t v = words[w];
      b16[w * 4 + 0] = lut16[(v >> 0) & 255u];
      b16[w * 4 + 1] = lut16[(v >> 8) & 255u];
      b16[w * 4 + 2] = lut16[(v >> 16) & 255u];
      b16[w * 4 + 3] = lut16[(v >> 24) & 255u];
    }
    const AttnHalf16 b = __builtin_bit_cast(AttnHalf16, b16);
    AttnHalf16 a0, a1;
    __builtin_memcpy(&a0, sq[l16] + j * 16, 32);
    __builtin_memcpy(&a1, sq[16 + l16] + j * 16, 32);
    acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0[0]);
    acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc0[1]);
  }
#pragma unroll
  for (int j = 8; j < 16; ++j) {
    uint4 raw;
    __builtin_memcpy(&raw, kp->kv[0] + j * 16, 16);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint16_t b16[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t v = words[w];
      b16[w * 4 + 0] = lut16[(v >> 0) & 255u];
      b16[w * 4 + 1] = lut16[(v >> 8) & 255u];
      b16[w * 4 + 2] = lut16[(v >> 16) & 255u];
      b16[w * 4 + 3] = lut16[(v >> 24) & 255u];
    }
    const AttnHalf16 b = __builtin_bit_cast(AttnHalf16, b16);
    AttnHalf16 a0, a1;
    __builtin_memcpy(&a0, sq[l16] + j * 16, 32);
    __builtin_memcpy(&a1, sq[16 + l16] + j * 16, 32);
    acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc1[0]);
    acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1[1]);
  }
  if (key_i <= last) {
#pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        scratch[r].logits[ht * 16 + 2 * i + half_w][key_i] = acc0[ht][i] * ks0 + acc1[ht][i] * ks1;
      }
    }
  }
}

// FP16 WMMA attention values: reads each FP8 value half once for all 32 heads,
// scaling per-tile effective weights by their per-head max to prevent FP16 underflow.
static __global__ void __launch_bounds__(kThreads) ValuesWmma(float* y, Cache cache, const Query* scratch, int pos) {
  const int half_d = int(blockIdx.x), r = int(blockIdx.y);
  const int t = int(threadIdx.x), wave = t >> 5, lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int n = min(topk, pos + r + 1);
  const auto& query = scratch[r];
  __shared__ uint16_t lut16[256];
  __shared__ uint8_t v_tile[16][132];
  __shared__ float v_scale[16];
  __shared__ uint16_t p_tile[32][16];
  __shared__ float p_scale[32];
  lut16[t] = __half_as_ushort(__float2half_rn(unpack_fp8(uint8_t(t))));
  __syncthreads();

  AttnFloat8 acc[2] = {};
  for (int s0 = 0; s0 < n; s0 += 16) {
    if (t < 128) {
      const int ki = t >> 3, chunk = t & 7;
      if (s0 + ki < n) {
        const auto& row = cache[query.selected[s0 + ki]];
        uint4 raw;
        __builtin_memcpy(&raw, row.kv[1] + half_d * 128 + chunk * 16, 16);
        __builtin_memcpy(v_tile[ki] + chunk * 16, &raw, 16);
        if (chunk == 0) v_scale[ki] = row.scales[1][half_d];
      } else {
        uint4 zero{};
        __builtin_memcpy(v_tile[ki] + chunk * 16, &zero, 16);
        if (chunk == 0) v_scale[ki] = 0.f;
      }
    }
    __syncthreads();
    {
      const int hw = t >> 4, pl = t & 15;
      const float vs = v_scale[pl];
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int h = pass * 16 + hw;
        const float w_eff = (s0 + pl < n) ? query.logits[h][s0 + pl] * vs : 0.f;
        float peak = w_eff;
        peak = fmaxf(peak, __shfl_xor(peak, 8, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 4, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 2, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 1, 16));
        if (pl == 0) p_scale[h] = peak;
        p_tile[h][pl] = __half_as_ushort(__float2half_rn(peak > 0.f ? w_eff / peak : 0.f));
      }
    }
    __syncthreads();
    uint16_t b16[16];
    const int d_loc = wave * 16 + l16;
#pragma unroll
    for (int ki = 0; ki < 16; ++ki) b16[ki] = lut16[v_tile[ki][d_loc]];
    const AttnHalf16 b = __builtin_bit_cast(AttnHalf16, b16);
    AttnHalf16 a0, a1;
    __builtin_memcpy(&a0, p_tile[l16], 32);
    __builtin_memcpy(&a1, p_tile[16 + l16], 32);
    AttnFloat8 t0 = {}, t1 = {};
    t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, t0);
    t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, t1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[0][i] = fmaf(t0[i], p_scale[2 * i + half_w], acc[0][i]);
      acc[1][i] = fmaf(t1[i], p_scale[16 + 2 * i + half_w], acc[1][i]);
    }
    __syncthreads();
  }
  const int d_out = half_d * 128 + wave * 16 + l16;
#pragma unroll
  for (int ht = 0; ht < 2; ++ht) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int h = ht * 16 + 2 * i + half_w;
      y[size_t(r) * 8192 + h * 256 + d_out] = acc[ht][i] / query.denom[h];
    }
  }
}

inline void Panel(float* y,const float* q,const float* k,const float* v,const float* iq,const float* ik,
                  const float* iw,void* const* segments,const int32_t* pages,Query* scratch,int pos,int rows,
                  bool fast=false) {
  if (rows<=0 || pos<0 || pos>kPanelContext-rows) throw std::invalid_argument("invalid Flash attention panel");
  const Cache cache{segments,pages};
  for (int b=0;b<rows;b+=kBlock) {
    const int n=std::min(kBlock,rows-b), start=pos+b;
    Prepare<<<n,13*32>>>(cache,scratch,k+size_t(b)*256,v+size_t(b)*256,iq+size_t(b)*1024,ik+size_t(b)*128,iw+size_t(b)*8,start);
    HIP_OK(hipGetLastError());
    if (fast) {
      if (start+n>topk) {
        ScoreWmma<<<dim3((start+n+63)/64,(n+7)/8),256>>>(cache,scratch,start,n);
        HIP_OK(hipGetLastError());
      }
      Select<<<n,256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      LogitsWmma<<<dim3((std::min(topk,start+n)+127)/128,n),256>>>(cache,scratch,q+size_t(b)*8192,start);
      HIP_OK(hipGetLastError());
      Normalize<<<dim3(kHeads,n),256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      ValuesWmma<<<dim3(2,n),256>>>(y+size_t(b)*8192,cache,scratch,start);
      HIP_OK(hipGetLastError());
    } else {
      if (start+n>topk) {
        Score<<<dim3(128,n),256>>>(cache,scratch,start);
        HIP_OK(hipGetLastError());
      }
      Select<<<n,256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      Logits<<<dim3((std::min(topk,start+n)+31)/32,8,n),256>>>(cache,scratch,q+size_t(b)*8192,start);
      HIP_OK(hipGetLastError());
      Normalize<<<dim3(kHeads,n),256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      Values<<<dim3(2,8,n),256>>>(y+size_t(b)*8192,cache,scratch,start);
      HIP_OK(hipGetLastError());
    }
  }
}

struct DecodeBatchArgs {
  int pos[kPackedRows];
  int page_off[kPackedRows];
};

template <class A>
__device__ __forceinline__ const DecodeBatchArgs& DerefArgs(const A& a) {
  if constexpr (std::is_pointer_v<A>) return *a;
  else return a;
}

template <class A>
static __global__ void __launch_bounds__(5 * 32) PrepareDecodeBatch(
    void* const* segments, const int32_t* pages, A args_in,
    const float* k, const float* v, const float* ik) {
  const auto& args = DerefArgs(args_in);
  const int r = int(blockIdx.x), lane = int(threadIdx.x) & 31, wave = int(threadIdx.x) >> 5;
  const Cache cache{segments, pages + args.page_off[r]};
  const float* x = wave < 4 ? (wave < 2 ? k : v) + size_t(r) * 256 + (wave & 1) * 128 : ik + size_t(r) * 128;
  float vals[4], peak = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    vals[j] = x[lane + j * 32];
    peak = fmaxf(peak, fabsf(vals[j]));
  }
  const float scale = scale_for(Max(peak)), inv = scale == 0.f ? 0.f : 1.f / scale;
  auto& row = cache[args.pos[r]];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    const uint8_t code = pack_fp8(vals[j] * inv);
    if (wave < 4) row.kv[wave >> 1][(wave & 1) * 128 + d] = code;
    else row.index.codes[d] = code;
  }
  if (!lane) {
    if (wave < 4) row.scales[wave >> 1][wave & 1] = scale;
    else row.index.scale = scale;
  }
}

template <class A>
static __global__ void __launch_bounds__(kThreads) LogitsDecodeBatch(
    void* const* segments, const int32_t* pages, A args_in,
    Query* scratch, const float* q) {
  const auto& args = DerefArgs(args_in);
  const int t = int(threadIdx.x), lane = t & 31, r = int(blockIdx.z), h = int(blockIdx.y) * 4;
  const int first = int(blockIdx.x) * 32 + (t >> 5) * 4, last = args.pos[r];
  if (first > last) return;
  const Cache cache{segments, pages + args.page_off[r]};
  const Row<false>* keys[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) keys[i] = &cache[min(first + i, last)];
  float dots[4][4] = {};
#pragma unroll
  for (int d = lane; d < 256; d += 32) {
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = unpack_fp8(keys[i]->kv[0][d]) * keys[i]->scales[0][d >> 7];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float u = q[size_t(r) * 8192 + (h + j) * 256 + d];
#pragma unroll
      for (int i = 0; i < 4; ++i) dots[j][i] = fmaf(u, x[i], dots[j][i]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s = Sum(dots[j][i]);
      if (!lane && first + i <= last) scratch[r].logits[h + j][first + i] = s / 16.f;
    }
  }
}

template <class A>
static __global__ void __launch_bounds__(kThreads) NormalizeDecodeBatch(Query* scratch, A args_in) {
  const auto& args = DerefArgs(args_in);
  const int r = int(blockIdx.y), h = int(blockIdx.x), t = int(threadIdx.x), n = args.pos[r] + 1;
  auto& query = scratch[r];
  float a[8], peak = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = t + j * 256;
    a[j] = i < n ? query.logits[h][i] : -INFINITY;
    peak = fmaxf(peak, a[j]);
  }
  __shared__ float maxima[8], sums[256];
  peak = Max(peak);
  if ((t & 31) == 0) maxima[t >> 5] = peak;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = fmaxf(peak, maxima[j]);
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) if (t + j * 256 < n) {
    const float v = expf(a[j] - peak);
    query.logits[h][t + j * 256] = v;
    sum += v;
  }
  sums[t] = sum;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride >= 32; stride >>= 1) {
    if (t < stride) sums[t] += sums[t + stride];
    __syncthreads();
  }
  if (t < 32) {
    const float denom = Sum(sums[t]);
    if (!t) query.denom[h] = denom;
  }
}

template <class A>
static __global__ void __launch_bounds__(kThreads) ValuesDecodeBatch(
    float* y, void* const* segments, const int32_t* pages, A args_in, const Query* scratch) {
  const auto& args = DerefArgs(args_in);
  const int t = int(threadIdx.x), lane = t & 31, wave = t >> 5, r = int(blockIdx.z);
  const int d = int(blockIdx.x) * 128 + lane * 4, h = int(blockIdx.y) * 4, n = args.pos[r] + 1;
  const Cache cache{segments, pages + args.page_off[r]};
  const auto& query = scratch[r];
  __shared__ float lut[256], partial[4][8][128];
  lut[t] = unpack_fp8(uint8_t(t));
  __syncthreads();
  float acc[4][4][2] = {};
  for (int i = wave; i < n; i += 16) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int s = i + 8 * j;
      if (s < n) {
        const auto& row = cache[s];
        uint32_t word;
        __builtin_memcpy(&word, row.kv[1] + d, 4);
        float x[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) x[z] = lut[(word >> (z * 8)) & 255u] * row.scales[1][d >> 7];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          const float weight = query.logits[h + a][s];
#pragma unroll
          for (int z = 0; z < 4; ++z) acc[a][z][j] = fmaf(weight, x[z], acc[a][z][j]);
        }
      }
    }
  }
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int z = 0; z < 4; ++z) partial[a][wave][z * 32 + lane] = acc[a][z][0] + acc[a][z][1];
  __syncthreads();
  const int head = wave >> 1;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int z = (wave & 1) * 2 + j;
    float sum = 0.f;
#pragma unroll
    for (int a = 0; a < 8; ++a) sum += partial[head][a][z * 32 + lane];
    y[size_t(r) * 8192 + (h + head) * 256 + d + z] = sum / query.denom[h + head];
  }
}

template <class A>
inline void LaunchDecodeBatch(float* y, const float* q, const float* k, const float* v, const float* ik,
                              void* const* segments, const int32_t* pages, Query* scratch,
                              A args, int rows, int grid_x) {
  PrepareDecodeBatch<<<rows, 5 * 32, 0, g_flash_stream>>>(segments, pages, args, k, v, ik);
  HIP_OK(hipGetLastError());
  LogitsDecodeBatch<<<dim3(grid_x, 8, rows), kThreads, 0, g_flash_stream>>>(segments, pages, args, scratch, q);
  HIP_OK(hipGetLastError());
  NormalizeDecodeBatch<<<dim3(kHeads, rows), kThreads, 0, g_flash_stream>>>(scratch, args);
  HIP_OK(hipGetLastError());
  ValuesDecodeBatch<<<dim3(2, 8, rows), kThreads, 0, g_flash_stream>>>(y, segments, pages, args, scratch);
  HIP_OK(hipGetLastError());
}

inline void DecodeBatch(float* y, const float* q, const float* k, const float* v, const float* ik,
                        void* const* segments, const int32_t* pages, Query* scratch,
                        const DecodeBatchArgs& args, int rows, int max_pos) {
  LaunchDecodeBatch(y, q, k, v, ik, segments, pages, scratch, args, rows, (max_pos + 32) / 32);
}



}  // namespace crucible::nemochonk::flash::attention
