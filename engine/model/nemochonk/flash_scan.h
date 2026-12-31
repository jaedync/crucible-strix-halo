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
// Certified float fast path for BF16-rounded Swish (0-ULP bit-exact for all 2^32 floats).
__device__ __forceinline__ float SwishBf(float x) {
  if (x > -80.f && x < 80.f) {
    const float q = x / (1.f + expf(-x));
    const uint32_t u = __builtin_bit_cast(uint32_t, q);
    const int dist = int(u & 0xffffu) - 0x8000;
    if ((u & 0x7f800000u) != 0x7f800000u && (dist > 64 || dist < -64)) return RoundBf(q);
  }
  return RoundBf(Swish(x));
}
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
    return SwishBf(fmaf(x,UnpackBf(taps[3]),s));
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
    const size_t r_idx=size_t(row);
    if (t<kValueBegin) {
      const float* x=wave==0?q+r_idx*kQWidth:k+r_idx*kKWidth;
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
      a.values[t-kValueBegin]=prior[0].Step(v[r_idx*kVWidth+value],vc+4*value);
    } else if (t<kLogits) {
      a.gates[t-kGateBegin]=Swish(RoundBf(gate[r_idx*kGateWidth+base+t-kGateBegin]));
    } else if (t<kLogits+3) {
      a.strength[t-kLogits]=1.f/(1.f+Exp(-RoundBf(beta[r_idx*120+h*3+t-kLogits])));
    } else if (t==kLogits+3) {
      const float d=RoundBf(decay[r_idx*40+h])+UnpackBf(dt_bias[h]);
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
      y[r_idx*kGateWidth+base+lane]=x*inv*UnpackBf(norm[base+lane]);
      y[r_idx*kGateWidth+base+lane+32]=z*inv*UnpackBf(norm[base+lane+32]);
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
struct BatchSlot {
  int first, count;
  float* bank;
  float* snapshots[3];
};
struct BatchArgs {
  BatchSlot slots[kMaxSlots];
};
constexpr size_t kLayerFloats=size_t(kGdpHeads)*64*128+3*size_t(kConvChannels);

// Run all active decode slots in one launch. Each slot keeps its state matrix
// in registers across speculative rows and writes coherent prefix snapshots for O(1) rollback.
static __global__ void __launch_bounds__(kThreads) ScanBatch(float* y,const float* q,const float* k,const float* v,
    const float* gate,const float* decay,const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,
    const uint16_t* a_log,const uint16_t* dt_bias,const uint16_t* norm,BatchArgs args,int layer) {
  const int h=blockIdx.x, t=threadIdx.x, lane=t%32, wave=t/32;
  const BatchSlot slot=args.slots[blockIdx.y];
  const size_t layer_off=size_t(layer)*kLayerFloats;
  float* matrix=slot.bank+layer_off;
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
  for (int j=0;j<slot.count;j++) {
    const size_t row=size_t(slot.first+j);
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
      const float val=Dot(s[r],query);
      if (!lane) a.result[r*kWaves+wave]=RoundBf(val);
    }
    __syncthreads();
    if (!wave) {
      const float x=a.result[lane]*a.gates[lane],z=a.result[lane+32]*a.gates[lane+32];
      const float inv=1.f/sqrtf(Sum(fmaf(z,z,x*x))/64+rms_eps);
      y[row*kGateWidth+base+lane]=x*inv*UnpackBf(norm[base+lane]);
      y[row*kGateWidth+base+lane+32]=z*inv*UnpackBf(norm[base+lane+32]);
    }
    if (j<3 && slot.snapshots[j]) {
      float* snap=slot.snapshots[j]+layer_off;
      auto* snap_raw=snap+kGdpHeads*64*128;
#pragma unroll
      for (int i=0;i<4;i++) {
        if (t<kValueBegin) prior[i].Store(snap_raw+(wave==0?0:kQWidth)+vector+i*32);
#pragma unroll
        for (int r=0;r<kRows;r++) snap[(base+r*kWaves+wave)*128+i*32+lane]=s[r][i];
      }
      if (t>=kValueBegin && t<kGateBegin) prior[0].Store(snap_raw+kQWidth+kKWidth+value);
    }
    if (j+1<slot.count) __syncthreads();
  }
#pragma unroll
  for (int i=0;i<4;i++) {
    if (t<kValueBegin) prior[i].Store(raw+(wave==0?0:kQWidth)+vector+i*32);
#pragma unroll
    for (int r=0;r<kRows;r++) matrix[(base+r*kWaves+wave)*128+i*32+lane]=s[r][i];
  }
  if (t>=kValueBegin && t<kGateBegin) prior[0].Store(raw+kQWidth+kKWidth+value);
}


struct alignas(16) PreparedHead {
  float qk[4][128];
  uint16_t values[updates * value_dim];
  float strength[updates];
  float retention;
};
constexpr int kScanTile = 128;
constexpr int kPrepChunk = 16;

// Parallel sliding-window preparation across (head, 16-token chunk): keeps the 3-tap conv1d
// history and tap weights in registers so q/k/v are read once per token (0 ULP, zero barriers).
static __global__ void __launch_bounds__(352) ScanPrep(
    PreparedHead* __restrict__ prep, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ decay, const float* __restrict__ beta,
    const uint16_t* __restrict__ qc, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
    const float* __restrict__ raw, int start, int tile_len) {
  const int h = int(blockIdx.x);
  const int local0 = int(blockIdx.y) * kPrepChunk;
  const int local_end = min(local0 + kPrepChunk, tile_len);
  const int t = int(threadIdx.x), lane = t & 31, wave = t >> 5;
  PreparedHead* head_dst = prep + size_t(h) * size_t(tile_len);
  const int row0 = start + local0;
  if (t < kValueBegin) {
    const int vector = (wave == 0 ? h : h * 3 + wave - 1) * 128 + lane;
    const float* src = wave == 0 ? q : k;
    const int width = wave == 0 ? kQWidth : kKWidth;
    const float* raw_base = raw + (wave == 0 ? 0 : kQWidth);
    const uint16_t* conv = wave == 0 ? qc : kc;
    float a0[4], b0[4], c0[4], tw[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = vector + i * 32;
      const uint16_t* taps = conv + 4 * c;
      tw[i][0] = UnpackBf(taps[0]); tw[i][1] = UnpackBf(taps[1]);
      tw[i][2] = UnpackBf(taps[2]); tw[i][3] = UnpackBf(taps[3]);
      const int r0 = row0 - 3, r1 = row0 - 2, r2 = row0 - 1;
      a0[i] = r0 < 0 ? raw_base[size_t(3 + r0) * kConvChannels + c] : RoundBf(src[size_t(r0) * width + c]);
      b0[i] = r1 < 0 ? raw_base[size_t(3 + r1) * kConvChannels + c] : RoundBf(src[size_t(r1) * width + c]);
      c0[i] = r2 < 0 ? raw_base[size_t(3 + r2) * kConvChannels + c] : RoundBf(src[size_t(r2) * width + c]);
    }
    const float qk_scale = wave == 0 ? q_scale : 1.f;
    for (int local = local0; local < local_end; ++local) {
      const int row = start + local;
      float vec[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = vector + i * 32;
        const float x0 = RoundBf(src[size_t(row) * width + c]);
        float s = fmaf(b0[i], tw[i][1], a0[i] * tw[i][0]);
        s = fmaf(c0[i], tw[i][2], s);
        vec[i] = SwishBf(fmaf(x0, tw[i][3], s));
        a0[i] = b0[i]; b0[i] = c0[i]; c0[i] = x0;
      }
      const float inv = 1.f / sqrtf(Dot(vec, vec) + l2_eps);
      PreparedHead& dst = head_dst[local];
#pragma unroll
      for (int i = 0; i < 4; ++i) dst.qk[wave][i * 32 + lane] = vec[i] * inv * qk_scale;
    }
  } else if (t < kGateBegin) {
    const int idx = t - kValueBegin;
    const int value = h * 192 + idx;
    const float* raw_base = raw + kQWidth + kKWidth;
    const uint16_t* taps = vc + 4 * value;
    const float tw0 = UnpackBf(taps[0]), tw1 = UnpackBf(taps[1]), tw2 = UnpackBf(taps[2]), tw3 = UnpackBf(taps[3]);
    const int r0 = row0 - 3, r1 = row0 - 2, r2 = row0 - 1;
    float a0 = r0 < 0 ? raw_base[size_t(3 + r0) * kConvChannels + value] : RoundBf(v[size_t(r0) * kVWidth + value]);
    float b0 = r1 < 0 ? raw_base[size_t(3 + r1) * kConvChannels + value] : RoundBf(v[size_t(r1) * kVWidth + value]);
    float c0 = r2 < 0 ? raw_base[size_t(3 + r2) * kConvChannels + value] : RoundBf(v[size_t(r2) * kVWidth + value]);
    for (int local = local0; local < local_end; ++local) {
      const int row = start + local;
      const float x0 = RoundBf(v[size_t(row) * kVWidth + value]);
      float s = fmaf(b0, tw1, a0 * tw0);
      s = fmaf(c0, tw2, s);
      const float out = SwishBf(fmaf(x0, tw3, s));
      head_dst[local].values[idx] = uint16_t(__float_as_uint(out) >> 16);
      a0 = b0; b0 = c0; c0 = x0;
    }
  } else {
    // FP64 terms: one lane for each token keeps the slow path at one pass for each chunk.
    const float bias = UnpackBf(dt_bias[h]), scale = -Exp(UnpackBf(a_log[h]));
#pragma unroll
    for (int i = lane; i < kPrepChunk * int(updates); i += 32) {
      const int local = local0 + i / int(updates), u = i % int(updates);
      if (local < local_end)
        head_dst[local].strength[u] = 1.f / (1.f + Exp(-RoundBf(beta[size_t(start + local) * 120 + h * 3 + u])));
    }
    const int local = local0 + lane;
    if (local < local_end) {
      const float d = RoundBf(decay[size_t(start + local) * 40 + h]) + bias;
      const float softplus = d > 20.f ? d : static_cast<float>(log1p(double(Exp(d))));
      head_dst[local].retention = Exp(fmaxf(scale * softplus, -20.f));
    }
  }
}

// Sum four wave-wide vectors in one XOR tree. The lane bits 16 and 8 select the row, so the
// result of row RowOf(lane) has the same bits as Sum(d[row]).
__device__ __forceinline__ int RowOf(int lane) { return (lane >> 4 & 1) | (lane >> 2 & 2); }
__device__ __forceinline__ float SumRows4(const float (&d)[4], int lane) {
  const bool hi = lane & 16, up = lane & 8;
  const float e0 = (hi ? d[1] : d[0]) + XorLaneMov<16>(hi ? d[0] : d[1]);
  const float e1 = (hi ? d[3] : d[2]) + XorLaneMov<16>(hi ? d[2] : d[3]);
  float x = (up ? e1 : e0) + XorLaneMov<8>(up ? e0 : e1);
  x += XorLaneMov<4>(x);
  x += XorLaneMov<2>(x);
  return x + XorLaneMov<1>(x);
}
__device__ __forceinline__ float RowValue(float x, int row) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), (row & 1) * 16 + (row >> 1) * 8));
}

// Pure-FMA recurrence across 4 independent blocks per head (160 blocks total, zero __syncthreads()).
static __global__ void __launch_bounds__(128) ScanCore(
    float* __restrict__ result, const PreparedHead* __restrict__ prep,
    float* __restrict__ matrix, int tile_len) {
  const int h = int(blockIdx.x), part = int(blockIdx.y);
  const int lane = int(threadIdx.x) & 31, wave = int(threadIdx.x) >> 5;
  const int base = h * 64, own = part * 16 + RowOf(lane) * 4 + wave;
  float s[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row_id = part * 16 + r * 4 + wave;
#pragma unroll
    for (int i = 0; i < 4; ++i) s[r][i] = matrix[(base + row_id) * 128 + i * 32 + lane];
  }
  const PreparedHead* head_prep = prep + size_t(h) * size_t(tile_len);
  for (int local = 0; local < tile_len; ++local) {
    const PreparedHead& p = head_prep[local];
    const float ret = p.retention;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[r][i] *= ret;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float str = p.strength[u];
      float key[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) key[i] = p.qk[1 + u][i * 32 + lane];
      float dots[4] = {};
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) dots[r] = fmaf(s[r][i], key[i], dots[r]);
      const float step = str * (UnpackBf(p.values[u * 64 + own]) - SumRows4(dots, lane));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float delta = RowValue(step, r);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[r][i] = fmaf(delta, key[i], s[r][i]);
      }
    }
    float query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) query[i] = p.qk[0][i * 32 + lane];
    float out_dots[4] = {};
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) out_dots[r] = fmaf(s[r][i], query[i], out_dots[r]);
    const float out = SumRows4(out_dots, lane);
    if (!(lane & 7)) result[size_t(local) * kGateWidth + base + own] = RoundBf(out);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row_id = part * 16 + r * 4 + wave;
#pragma unroll
    for (int i = 0; i < 4; ++i) matrix[(base + row_id) * 128 + i * 32 + lane] = s[r][i];
  }
}

static __global__ void __launch_bounds__(128) ScanPost(
    float* __restrict__ y, const float* __restrict__ result, const float* __restrict__ gate,
    const uint16_t* __restrict__ norm, int start, int tile_len) {
  const int h = int(blockIdx.x), wave = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int local = int(blockIdx.y) * 4 + wave;
  if (local >= tile_len) return;
  const int base = h * 64;
  const size_t row = size_t(start + local);
  const float* res = result + size_t(local) * kGateWidth + base;
  const float* g = gate + row * kGateWidth + base;
  const float x = res[lane] * Swish(RoundBf(g[lane]));
  const float z = res[lane + 32] * Swish(RoundBf(g[lane + 32]));
  const float inv = 1.f / sqrtf(Sum(fmaf(z, z, x * x)) / 64 + rms_eps);
  y[row * kGateWidth + base + lane] = x * inv * UnpackBf(norm[base + lane]);
  y[row * kGateWidth + base + lane + 32] = z * inv * UnpackBf(norm[base + lane + 32]);
}

static __global__ void __launch_bounds__(256) ScanSaveRaw(
    float* __restrict__ raw, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, int count) {
  const int ch = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (ch >= kConvChannels) return;
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const size_t r = size_t(count - 3 + s);
    float val;
    if (ch < kQWidth) val = q[r * kQWidth + ch];
    else if (ch < kQWidth + kKWidth) val = k[r * kKWidth + (ch - kQWidth)];
    else val = v[r * kVWidth + (ch - kQWidth - kKWidth)];
    raw[size_t(s) * kConvChannels + ch] = RoundBf(val);
  }
}

constexpr size_t kScanScratchBytes =
    size_t(kGdpHeads) * size_t(kScanTile) * sizeof(PreparedHead) +
    size_t(kScanTile) * size_t(kGateWidth) * sizeof(float);

inline void Run(float* y,const float* q,const float* k,const float* v,const float* gate,const float* decay,
                const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,const uint16_t* a_log,
                const uint16_t* dt_bias,const uint16_t* norm,float* bank,int count,float* scratch=nullptr) {
  if (scratch && count >= 16) {
    auto* prep = reinterpret_cast<PreparedHead*>(scratch);
    auto* res = reinterpret_cast<float*>(prep + size_t(kGdpHeads) * size_t(kScanTile));
    float* raw = bank + kGdpHeads * 64 * 128;
    for (int start = 0; start < count; start += kScanTile) {
      const int tile = count - start < kScanTile ? count - start : kScanTile;
      ScanPrep<<<dim3(kGdpHeads, (tile + kPrepChunk - 1) / kPrepChunk), 352>>>(prep, q, k, v, decay, beta, qc, kc, vc, a_log, dt_bias, raw, start, tile);
      HIP_OK(hipGetLastError());
      ScanCore<<<dim3(kGdpHeads, 4), 128>>>(res, prep, bank, tile);
      HIP_OK(hipGetLastError());
      ScanPost<<<dim3(kGdpHeads, (tile + 3) / 4), 128>>>(y, res, gate, norm, start, tile);
      HIP_OK(hipGetLastError());
    }
    ScanSaveRaw<<<(kConvChannels + 255) / 256, 256>>>(raw, q, k, v, count);
    HIP_OK(hipGetLastError());
    return;
  }
  Scan<<<kGdpHeads,kThreads>>>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,bank,count);
  HIP_OK(hipGetLastError());
}
// 512-thread (16-wave) single-row GDP kernel with streaming state R/W (0-ULP bit-identical to gdp_kernel<40>).
static __global__ void __launch_bounds__(512) GdpScalarWide(
    float* __restrict__ y, const float* q, const float* k, const float* v, const float* gate,
    const float* decay, const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, float* __restrict__ matrix) {
  constexpr int kW = 16, kR = 4;
  __shared__ float qk[4][128], values[3 * 64], strength[3], retention;
  __shared__ float gates[64], gain[64], result[64];
  const int h = int(blockIdx.x), tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int base = h * 64;
  float* history = matrix + kGdpHeads * 64 * 128;
  auto step_filter = [&](float x, const uint16_t* taps, float* prior) {
    const float x0 = RoundBf(x);
    const float a0 = prior[0], b0 = prior[kConvChannels], c0 = prior[2 * kConvChannels];
    float sum = fmaf(b0, UnpackBf(taps[1]), a0 * UnpackBf(taps[0]));
    sum = fmaf(c0, UnpackBf(taps[2]), sum);
    prior[0] = b0;
    prior[kConvChannels] = c0;
    prior[2 * kConvChannels] = x0;
    return SwishBf(fmaf(x0, UnpackBf(taps[3]), sum));
  };
  if (tid < kValueBegin) {
    const int offset = (wave == 0 ? h : h * 3 + wave - 1) * 128;
    const float* x = wave == 0 ? q : k;
    const uint16_t* taps = wave == 0 ? qc : kc;
    float* prior = history + (wave == 0 ? 0 : kQWidth);
    float vec[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = offset + i * 32 + lane;
      vec[i] = step_filter(x[c], taps + 4 * c, prior + c);
    }
    const float inv = 1.f / sqrtf(Dot(vec, vec) + l2_eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) qk[wave][i * 32 + lane] = vec[i] * inv * (wave == 0 ? q_scale : 1.f);
  } else if (tid < kGateBegin) {
    const int c = h * 192 + tid - kValueBegin;
    values[tid - kValueBegin] = step_filter(v[c], vc + 4 * c, history + kQWidth + kKWidth + c);
  } else if (tid < kLogits) {
    const int r = tid - kGateBegin;
    gates[r] = Swish(RoundBf(gate[base + r]));
    gain[r] = UnpackBf(norm[base + r]);
  } else if (tid < kLogits + 3) {
    const int u = tid - kLogits;
    strength[u] = 1.f / (1.f + Exp(-RoundBf(beta[h * 3 + u])));
  } else if (tid == kLogits + 3) {
    const float d = RoundBf(decay[h]) + UnpackBf(dt_bias[h]);
    const float softplus = d > 20.f ? d : static_cast<float>(log1p(double(Exp(d))));
    retention = Exp(fmaxf(-Exp(UnpackBf(a_log[h])) * softplus, -20.f));
  }
  __syncthreads();
  const auto mrs = StreamRsrc(reinterpret_cast<const uint32_t*>(matrix + size_t(base) * 128), 64 * 128 * 4);
  float key0[4], key1[4], key2[4], query[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    key0[i] = qk[1][i * 32 + lane];
    key1[i] = qk[2][i * 32 + lane];
    key2[i] = qk[3][i * 32 + lane];
    query[i] = qk[0][i * 32 + lane];
  }
  const float ret = retention, st0 = strength[0], st1 = strength[1], st2 = strength[2];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int row = r * kW + wave;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = __builtin_amdgcn_raw_buffer_load_b32(
          mrs, uint32_t((row * 128 + i * 32 + lane) * 4), 0, kCacheStream);
      s[i] = __uint_as_float(u) * ret;
    }
    const float d0 = st0 * (values[row] - Dot(s, key0));
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = fmaf(d0, key0[i], s[i]);
    const float d1 = st1 * (values[64 + row] - Dot(s, key1));
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = fmaf(d1, key1[i], s[i]);
    const float d2 = st2 * (values[128 + row] - Dot(s, key2));
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = fmaf(d2, key2[i], s[i]);
    const float readout = Dot(s, query);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      __builtin_amdgcn_raw_buffer_store_b32(
          __float_as_uint(s[i]), mrs, uint32_t((row * 128 + i * 32 + lane) * 4), 0, kCacheStream);
    if (!lane) result[row] = RoundBf(readout);
  }
  __syncthreads();
  if (wave == 0) {
    const float a = result[lane] * gates[lane], b = result[lane + 32] * gates[lane + 32];
    const float inv = 1.f / sqrtf(Sum(fmaf(b, b, a * a)) / 64.f + rms_eps);
    y[base + lane] = a * inv * gain[lane];
    y[base + lane + 32] = b * inv * gain[lane + 32];
  }
}

inline void RunScalar(float* y,const float* q,const float* k,const float* v,const float* gate,const float* decay,
                          const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,const uint16_t* a_log,
                          const uint16_t* dt_bias,const uint16_t* norm,float* bank) {
  GdpScalarWide<<<kGdpHeads,512>>>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,bank);
  HIP_OK(hipGetLastError());
}

inline void RunBatch(float* y,const float* q,const float* k,const float* v,const float* gate,const float* decay,
                     const float* beta,const uint16_t* qc,const uint16_t* kc,const uint16_t* vc,const uint16_t* a_log,
                     const uint16_t* dt_bias,const uint16_t* norm,const BatchArgs& args,int layer,int slots) {
  ScanBatch<<<dim3(kGdpHeads,slots),kThreads>>>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,args,layer);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash::scan
