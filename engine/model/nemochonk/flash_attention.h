// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dsa.h"
#include "flash_schema.h"
#include "flash_window.h"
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

// LDS tiles for WMMA hold 16-byte chunks as [chunk][row], so the lanes of one load hit different banks.
__device__ __forceinline__ void PackHalf(uint4& dst, const float* src, bool live) {
  uint16_t bits[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bits[i] = live ? __half_as_ushort(__float2half_rn(fminf(fmaxf(src[i], -65504.f), 65504.f))) : uint16_t(0);
  __builtin_memcpy(&dst, bits, sizeof(bits));
}
template <int Rows>
__device__ __forceinline__ AttnHalf16 LoadTile(const uint4 (*tile)[Rows], int chunk, int row) {
  const uint4 parts[2] = {tile[chunk][row], tile[chunk + 1][row]};
  return __builtin_bit_cast(AttnHalf16, parts);
}

// Eight finite E4M3FN codes to FP16, with the bits of unpack_fp8. The codes shift into the FP16 fields, which divides
// each value by 2^8, also for subnormal codes. The product restores the value. Do not move this factor behind the
// WMMA product: that changes result bits. A table read for each code would serialize on the LDS banks.
__device__ __forceinline__ uint4 DecodeCodes(uint2 words) {
  using H2 = _Float16 __attribute__((ext_vector_type(2)));
  auto decode = [](uint32_t word, uint32_t select) {
    const uint32_t pair = __builtin_amdgcn_perm(0u, word, select);
    const uint32_t fields = ((pair & 0x007f007fu) << 7) | ((pair & 0x00800080u) << 8);
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(H2, fields) * H2{256.f, 256.f});
  };
  constexpr uint32_t kLow = 0x0c010c00u, kHigh = 0x0c030c02u;
  return {decode(words.x, kLow), decode(words.x, kHigh), decode(words.y, kLow), decode(words.y, kHigh)};
}

// FP16 WMMA sparse index scoring: loads 8 queries (64 index heads x 128) ONCE into LDS
// and sweeps 4 x 64 = 256 keys per block (4x less query traffic; exact FP16 E4M3FN decode).
static __global__ void __launch_bounds__(kThreads) ScoreWmma(Cache cache, Query* scratch, int pos, int count) {
  const int r_base = int(blockIdx.y) * 8, k_blk_base = int(blockIdx.x) * 256;
  const int max_r = min(r_base + 7, count - 1);
  if (pos + max_r < topk || k_blk_base > pos + max_r) return;
  const int t = int(threadIdx.x), lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5), rw = wave >> 2, cw = wave & 3;
  __shared__ uint4 sq[16][64], sk[8][64];
  __shared__ float k_scale[64], weights[8][8];
  if (t < 64) weights[t >> 3][t & 7] = (t >> 3) + r_base < count ? scratch[r_base + (t >> 3)].weights[t & 7] : 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int item = i * 256 + t, qh = item >> 4, c = item & 15, row = r_base + (qh >> 3);
    PackHalf(sq[c][qh], scratch[min(row, count - 1)].iq[qh & 7] + c * 8, row < count && pos + row >= topk);
  }

  // The key codes of the next tile load during the products of this tile.
  struct Keys { uint2 words[2][2]; float scale; };
  const int k_load = t >> 2, chunk = t & 3;
  auto fetch = [&](int kt) {
    Keys keys{};
    const int k_idx = k_blk_base + kt * 64 + k_load;
    if (k_idx <= pos + max_r) {
      const auto& key = cache[k_idx].index;
#pragma unroll
      for (int h = 0; h < 2; ++h) __builtin_memcpy(keys.words[h], key.codes + h * 64 + chunk * 16, 16);
      if (chunk == 0) keys.scale = key.scale;
    }
    return keys;
  };
  Keys next = fetch(0);
  window::LocalBarrier();

  for (int kt = 0; kt < 4; ++kt) {
    const int k_base = k_blk_base + kt * 64;
    if (k_base > pos + max_r) break;
    const Keys cur = next;
    if (kt < 3) next = fetch(kt + 1);
    if (chunk == 0) k_scale[k_load] = cur.scale;
    AttnFloat8 acc[2] = {};
#pragma unroll
    for (int half_d = 0; half_d < 2; ++half_d) {
#pragma unroll
      for (int i = 0; i < 2; ++i) sk[chunk * 2 + i][k_load] = DecodeCodes(cur.words[half_d][i]);
      window::LocalBarrier();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const AttnHalf16 b = LoadTile(sk, j * 2, cw * 16 + l16);
#pragma unroll
        for (int tq = 0; tq < 2; ++tq) {
          const AttnHalf16 a = LoadTile(sq, half_d * 8 + j * 2, rw * 32 + tq * 16 + l16);
          acc[tq] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[tq]);
        }
      }
      window::LocalBarrier();
    }
    const int k_sub = cw * 16 + l16, k_idx = k_base + k_sub;
    const float scale = k_scale[k_sub];
#pragma unroll
    for (int tq = 0; tq < 2; ++tq) {
#pragma unroll
      for (int qp = 0; qp < 2; ++qp) {
        const int row = rw * 4 + tq * 2 + qp, r = r_base + row;
        float sum_half = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum_half += fmaxf(0.f, acc[tq][qp * 4 + j]) * weights[row][j * 2 + half_w];
        const float total = sum_half + __shfl_xor(sum_half, 16, 32);
        if (lane < 16 && r < count && pos + r >= topk && k_idx <= pos + r) scratch[r].keys[k_idx] = score_key(total * scale);
      }
    }
    window::LocalBarrier();
  }
}

// FP16 WMMA attention logits: one block processes 256 selected keys across all 32 query heads,
// reading each cached FP8 key once for all 32 heads instead of 8 times.
static __global__ void __launch_bounds__(kThreads) LogitsWmma(Cache cache, Query* scratch, const float* q, int pos) {
  constexpr int kKeyGroups = 2;  // 32 keys for each wave, 256 for each block
  const int r = int(blockIdx.y), t = int(threadIdx.x), wave = t >> 5, lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int first = int(blockIdx.x) * 256 + wave * 16 * kKeyGroups, last = min(pos + r, topk - 1);
  __shared__ uint4 sq[32][32];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int item = i * 256 + t;
    PackHalf(sq[item & 31][item >> 5], q + size_t(r) * 8192 + item * 8, true);
  }
  window::LocalBarrier();
  if (first > last) return;

  const Row<false>* kp[kKeyGroups];
  float ks[kKeyGroups][2];
#pragma unroll
  for (int g = 0; g < kKeyGroups; ++g) {
    kp[g] = &cache[scratch[r].selected[min(first + g * 16 + l16, last)]];
    ks[g][0] = kp[g]->scales[0][0] * (1.f / 16.f);
    ks[g][1] = kp[g]->scales[0][1] * (1.f / 16.f);
  }
  AttnFloat8 acc[2][kKeyGroups][2] = {};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const AttnHalf16 a[2] = {LoadTile(sq, j * 2, l16), LoadTile(sq, j * 2, 16 + l16)};
#pragma unroll
    for (int g = 0; g < kKeyGroups; ++g) {
      uint2 words[2];
      __builtin_memcpy(words, kp[g]->kv[0] + j * 16, 16);
      const uint4 parts[2] = {DecodeCodes(words[0]), DecodeCodes(words[1])};
      const AttnHalf16 b = __builtin_bit_cast(AttnHalf16, parts);
#pragma unroll
      for (int ht = 0; ht < 2; ++ht)
        acc[j >> 3][g][ht] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[ht], b, acc[j >> 3][g][ht]);
    }
  }
#pragma unroll
  for (int g = 0; g < kKeyGroups; ++g) {
    const int key_i = first + g * 16 + l16;
    if (key_i > last) continue;
#pragma unroll
    for (int ht = 0; ht < 2; ++ht)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        scratch[r].logits[ht * 16 + 2 * i + half_w][key_i] = acc[0][g][ht][i] * ks[g][0] + acc[1][g][ht][i] * ks[g][1];
  }
}

// FP16 WMMA attention values: reads each FP8 value half once for all 32 heads,
// scaling per-tile effective weights by their per-head max to prevent FP16 underflow.
static __global__ void __launch_bounds__(kThreads) ValuesWmma(float* y, Cache cache, const Query* scratch, int pos) {
  // Waves 0 to 3 own the first 128 value channels and waves 4 to 7 the second, so both halves share the weight reads.
  const int r = int(blockIdx.x), t = int(threadIdx.x), lane = t & 31, l16 = lane & 15, half_w = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 5), half_d = wave >> 2;
  const int n = min(topk, pos + r + 1);
  const auto& query = scratch[r];
  __shared__ uint4 v_tile[16][32];
  __shared__ float v_scale[2][16];
  alignas(16) __shared__ uint16_t p_tile[2][2][32][8];  // [half][chunk][head]
  __shared__ float p_scale[2][32];

  // The values and weights of the next 16 keys load during the products of this step.
  struct Step { uint2 codes[2]; float scale, logit[2]; };
  const int ki = t >> 4, chunk = t & 15, hw = t >> 4, pl = t & 15;
  auto fetch = [&](int s0) {
    Step s{};
    if (s0 + ki < n) {
      const auto& row = cache[query.selected[s0 + ki]];
      __builtin_memcpy(s.codes, row.kv[1] + chunk * 16, 16);
      if (chunk < 2) s.scale = row.scales[1][chunk];
    }
    if (s0 + pl < n) {
      s.logit[0] = query.logits[hw][s0 + pl];
      s.logit[1] = query.logits[16 + hw][s0 + pl];
    }
    return s;
  };
  Step next = fetch(0);
  window::LocalBarrier();

  AttnFloat8 acc[2][2] = {};
  for (int s0 = 0; s0 < n; s0 += 16) {
    const Step cur = next;
    if (s0 + 16 < n) next = fetch(s0 + 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) v_tile[ki][chunk * 2 + i] = DecodeCodes(cur.codes[i]);
    if (chunk < 2) v_scale[chunk][ki] = cur.scale;
    window::LocalBarrier();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int h = pass * 16 + hw;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const float w_eff = cur.logit[pass] * v_scale[d][pl];
        float peak = w_eff;
        peak = fmaxf(peak, __shfl_xor(peak, 8, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 4, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 2, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 1, 16));
        if (pl == 0) p_scale[d][h] = peak;
        p_tile[d][pl >> 3][h][pl & 7] = __half_as_ushort(__float2half_rn(peak > 0.f ? w_eff / peak : 0.f));
      }
    }
    window::LocalBarrier();
    const auto* codes = reinterpret_cast<const uint16_t(*)[256]>(v_tile);
    AttnHalf16 a[2];
#pragma unroll
    for (int ht = 0; ht < 2; ++ht)
      a[ht] = LoadTile(reinterpret_cast<const uint4(*)[32]>(p_tile[half_d]), 0, ht * 16 + l16);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint16_t b16[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) b16[k] = codes[k][wave * 32 + g * 16 + l16];
      const AttnHalf16 b = __builtin_bit_cast(AttnHalf16, b16);
#pragma unroll
      for (int ht = 0; ht < 2; ++ht) {
        const AttnFloat8 sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[ht], b, AttnFloat8{});
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][ht][i] = fmaf(sum[i], p_scale[half_d][ht * 16 + 2 * i + half_w], acc[g][ht][i]);
      }
    }
    window::LocalBarrier();
  }
#pragma unroll
  for (int g = 0; g < 2; ++g)
#pragma unroll
    for (int ht = 0; ht < 2; ++ht)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int h = ht * 16 + 2 * i + half_w;
        y[size_t(r) * 8192 + h * 256 + wave * 32 + g * 16 + l16] = acc[g][ht][i] / query.denom[h];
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
        ScoreWmma<<<dim3((start+n+255)/256,(n+7)/8),256>>>(cache,scratch,start,n);
        HIP_OK(hipGetLastError());
      }
      Select<<<n,256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      LogitsWmma<<<dim3((std::min(topk,start+n)+255)/256,n),256>>>(cache,scratch,q+size_t(b)*8192,start);
      HIP_OK(hipGetLastError());
      Normalize<<<dim3(kHeads,n),256>>>(scratch,start);
      HIP_OK(hipGetLastError());
      ValuesWmma<<<n,256>>>(y+size_t(b)*8192,cache,scratch,start);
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

static __global__ void __launch_bounds__(5 * 32) PrepareDecodeBatch(
    void* const* segments, const int32_t* pages, DecodeBatchArgs args,
    const float* k, const float* v, const float* ik) {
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

static __global__ void __launch_bounds__(kThreads) LogitsDecodeBatch(
    void* const* segments, const int32_t* pages, DecodeBatchArgs args,
    Query* scratch, const float* q) {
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

static __global__ void __launch_bounds__(kThreads) NormalizeDecodeBatch(Query* scratch, DecodeBatchArgs args) {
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

static __global__ void __launch_bounds__(kThreads) ValuesDecodeBatch(
    float* y, void* const* segments, const int32_t* pages, DecodeBatchArgs args, const Query* scratch) {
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

inline void DecodeBatch(float* y, const float* q, const float* k, const float* v, const float* ik,
                        void* const* segments, const int32_t* pages, Query* scratch,
                        const DecodeBatchArgs& args, int rows, int max_pos) {
  PrepareDecodeBatch<<<rows, 5 * 32>>>(segments, pages, args, k, v, ik);
  HIP_OK(hipGetLastError());
  LogitsDecodeBatch<<<dim3((max_pos + 32) / 32, 8, rows), kThreads>>>(segments, pages, args, scratch, q);
  HIP_OK(hipGetLastError());
  NormalizeDecodeBatch<<<dim3(kHeads, rows), kThreads>>>(scratch, args);
  HIP_OK(hipGetLastError());
  ValuesDecodeBatch<<<dim3(2, 8, rows), kThreads>>>(y, segments, pages, args, scratch);
  HIP_OK(hipGetLastError());
}



}  // namespace crucible::nemochonk::flash::attention
