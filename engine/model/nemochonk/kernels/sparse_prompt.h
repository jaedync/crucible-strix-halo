// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tiled.h"

// Prompt W2 for experts with few routes. PackedW2 adds one pair of inputs at a
// time to each output, in input order. A pair that is zero in every route adds
// an exact zero. This kernel applies the same BF16 dot product to the other
// pairs only, so both kernels return equal bits. It reads fewer weight lines.
namespace crucible::nemochonk::kernels::sparse {
// An expert with more routes keeps the dense panel.
constexpr int kPromptRoutes=8;
typedef __bf16 BfPair __attribute__((ext_vector_type(2)));

// Exponents of eight rows: even holds rows 0, 2, 4 and 6 in its bytes.
struct RowScales { uint32_t even,odd; };

__device__ __forceinline__ RowScales PaletteScales(uint32_t code,int half) {
  const uint32_t fields=code>>(16*half);
  auto spread=[](uint32_t v) {
    v&=0x3333u;
    v=(v|(v<<8))&0x00ff00ffu;
    return ((v|(v<<4))&0x0f0f0f0fu)+expert_scales::kBase*0x01010101u;
  };
  return {spread(fields),spread(fields>>2)};
}

// Four rows of one input: E2M1 times 2^(e-127) in BF16, as low and high bytes.
// Every exponent is at least 2, so no product is a BF16 subnormal.
struct ByteHalves { uint32_t low,high; };
__device__ __forceinline__ ByteHalves ScaleNibbles(uint32_t nibbles,uint32_t exponents) {
  const uint32_t code=nibbles&0x07070707u;
  const uint32_t live=__builtin_amdgcn_perm(~0u,0xffffff00u,code);
  const uint32_t mantissa=__builtin_amdgcn_perm(0x40004000u,0x40000000u,code);
  const uint32_t e=(exponents+((code>>1)&0x03030303u)-0x01010101u)&live;
  return {mantissa|((e<<7)&0x80808080u),((e>>1)&0x7f7f7f7fu)|((nibbles<<4)&0x80808080u)};
}

// Join two adjacent inputs of eight rows. Each nibble of a and b is one row.
__device__ __forceinline__ void ScalePairs(uint32_t a,uint32_t b,RowScales scales,uint32_t (&out)[8]) {
#pragma unroll
  for (int odd=0;odd<2;++odd) {
    const uint32_t e=odd ? scales.odd : scales.even;
    const ByteHalves u=ScaleNibbles(odd ? a>>4 : a,e), v=ScaleNibbles(odd ? b>>4 : b,e);
    const uint32_t u0=__builtin_amdgcn_perm(u.high,u.low,0x05010400u), u1=__builtin_amdgcn_perm(u.high,u.low,0x07030602u);
    const uint32_t v0=__builtin_amdgcn_perm(v.high,v.low,0x05010400u), v1=__builtin_amdgcn_perm(v.high,v.low,0x07030602u);
    out[odd]=__builtin_amdgcn_perm(v0,u0,0x05040100u);
    out[odd+2]=__builtin_amdgcn_perm(v0,u0,0x07060302u);
    out[odd+4]=__builtin_amdgcn_perm(v1,u1,0x05040100u);
    out[odd+6]=__builtin_amdgcn_perm(v1,u1,0x07060302u);
  }
}

// The tables cover the exponents 0 and 1, where a product can be subnormal.
__device__ __forceinline__ void ScalePairsAny(uint32_t a,uint32_t b,RowScales scales,uint32_t (&out)[8]) {
#pragma unroll
  for (int i=0;i<8;++i) {
    const uint32_t e=((i&1 ? scales.odd : scales.even)>>(i/2*8))&255u;
    uint32_t pairs[4];
    format::BfTable(e).Unpack(((a>>(4*i))&15u)|(((b>>(4*i))&15u)<<4),pairs);
    out[i]=pairs[0];
  }
}

// One wave owns 256 stored rows of one expert. A strip is 64 inputs, one pair
// for each lane. Depth pairs of weight loads stay in flight across strips.
template<int Routes,int Depth>
__device__ __forceinline__ void PromptLine(ExpertTable table,const Tile& tile,const int* perm,
                                           const uint16_t* x,float* y,int slots,int line) {
  constexpr int strips=w2::kIn/linear::kStrip;
  const int lane=threadIdx.x&31, index=kIndex+tile.expert;
  const auto weights=StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]),w2::kBytes);
  const auto* codes=reinterpret_cast<const uint32_t*>(table[index+kExperts]);
  const auto code_rows=StreamRsrc(codes,2*w2::kScaleCodes);
  const auto inputs=StreamRsrc(reinterpret_cast<const uint32_t*>(x),unsigned(slots)*w2::kIn*2);
  struct Strip { uint32_t x[Routes],code[2]; };
  Strip now={},ahead;
  auto fetch=[&](int s) {
    if (s>=strips) return;
#pragma unroll
    for (int r=0;r<Routes;++r)
      ahead.x[r]=__builtin_amdgcn_raw_buffer_load_b32(inputs,lane*4,(s*slots+tile.first+min(r,tile.span-1))*128,0);
#pragma unroll
    for (int h=0;h<2;++h) {
      const int block=2*s+h;
      ahead.code[h]=__builtin_amdgcn_raw_buffer_load_b32(code_rows,lane*32,
          ((line*8+block%8)*256+block/16)*4,0);
    }
  };
  RowScales scales[2]={};
  bool subnormal=false;
  int strip=-1;
  uint32_t mask=0;
  // Returns the next active pair, or -1 after the last strip.
  auto next=[&]() -> int {
    while (!mask) {
      if (++strip>=strips) return -1;
      now=ahead;
      fetch(strip+1);
      uint32_t any=0;
#pragma unroll
      for (int r=0;r<Routes;++r) any|=now.x[r];
      mask=__ballot((any&0x7fff7fffu)!=0);
      if (!mask) continue;
      const int half=strip/4%2;
      bool escape=false;
#pragma unroll
      for (int h=0;h<2;++h) {
        scales[h]=PaletteScales(now.code[h],half);
        escape|=now.code[h]>=expert_scales::kEscape;
      }
      subnormal=false;
      if (__ballot(escape)) {
        bool low=false;
#pragma unroll
        for (int h=0;h<2;++h) if (now.code[h]>=expert_scales::kEscape) {
          const uint32_t* quad=codes+(now.code[h]&65535u)+2*half;
          const uint32_t q0=quad[0], q1=quad[1];
          scales[h]={__builtin_amdgcn_perm(q1,q0,0x06040200u),__builtin_amdgcn_perm(q1,q0,0x07050301u)};
#pragma unroll
          for (int i=0;i<4;++i) low|=((q0>>(8*i))&255u)<2 || ((q1>>(8*i))&255u)<2;
        }
        subnormal=__ballot(low)!=0;
      }
    }
    const int pair=__builtin_ctz(mask);
    mask&=mask-1;
    return pair;
  };
  struct Load { uint32_t a,b,x[Routes]; RowScales scales; bool live,subnormal; };
  Load ring[Depth];
  auto load=[&](Load& l) {
    const int pair=next();
    l.live=pair>=0;
    if (!l.live) return;
    const unsigned column=w2::Offset(line,strip*linear::kStrip+2*pair);
    l.a=__builtin_amdgcn_raw_buffer_load_b32(weights,lane*4,column,kSparseCache);
    l.b=__builtin_amdgcn_raw_buffer_load_b32(weights,lane*4,column+w2::kLineBytes,kSparseCache);
#pragma unroll
    for (int r=0;r<Routes;++r) {
      l.x[r]=__builtin_amdgcn_readlane(now.x[r],pair);
      asm volatile("" : "+v"(l.x[r]));  // Depth times Routes values exceed the scalar registers.
    }
    l.scales=scales[pair/16];
    l.subnormal=subnormal;
  };
  float sum[Routes][8]={};
  fetch(0);
#pragma unroll
  for (int d=0;d<Depth;++d) load(ring[d]);
  for (bool more=true;more;) {
#pragma unroll
    for (int d=0;d<Depth;++d) {
      if (!ring[d].live) { more=false; break; }
      const Load& l=ring[d];
      uint32_t w[8];
      if (l.subnormal) ScalePairsAny(l.a,l.b,l.scales,w);
      else ScalePairs(l.a,l.b,l.scales,w);
#pragma unroll
      for (int r=0;r<Routes;++r)
#pragma unroll
        for (int i=0;i<8;++i)
          sum[r][i]=__builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(BfPair,l.x[r]),__builtin_bit_cast(BfPair,w[i]),sum[r][i],false);
      load(ring[d]);
    }
  }
#pragma unroll
  for (int r=0;r<Routes;++r) {
    if (r>=tile.span) break;
    float* out=y+size_t(perm[tile.first+r])*w2::kOut;
#pragma unroll
    for (int i=0;i<8;++i) out[w2::Row(line*w2::kLineRows+lane*8+i)]=sum[r][i];
  }
}

template<int Depth>
static __global__ void __launch_bounds__(32) PromptW2(ExpertTable table,const Tile* tiles,const int* perm,
                                                     const uint16_t* x,float* y,int slots) {
  const Tile tile=tiles[blockIdx.y];
  const int line=blockIdx.x;
  if (tile.expert==kExperts) {
    // Padding never reads its activations. A row can hold many such routes, so
    // this kernel clears a padding tile of any width.
    for (int i=threadIdx.x;i<tile.span*w2::kLineRows;i+=32)
      y[size_t(perm[tile.first+i/w2::kLineRows])*w2::kOut+line*w2::kLineRows+i%w2::kLineRows]=0;
    return;
  }
  if (!tile.span || tile.span>kPromptRoutes) return;
  if (tile.span==1) PromptLine<1,Depth>(table,tile,perm,x,y,slots,line);
  else if (tile.span==2) PromptLine<2,Depth>(table,tile,perm,x,y,slots,line);
  else if (tile.span<=4) PromptLine<4,Depth>(table,tile,perm,x,y,slots,line);
  else PromptLine<8,Depth>(table,tile,perm,x,y,slots,line);
}

// W2 of a prompt pass. An expert holds at most one route of each row, so a
// pass of kPromptRoutes rows has no dense tile.
template<int Depth=4>
inline hipError_t Prompt(ExpertTable table,const Tile* tiles,const int* perm,const uint16_t* x,float* y,
                         int slots,int rows) {
  const int bound=TileBound<128>(slots);
  if (!table || !tiles || !perm || !x || !y || !bound || rows<1) return hipErrorInvalidValue;
  if (rows>linear::kShortPass) {
    linear::PackedW2<<<dim3(w2::kOut/64,bound),128>>>(table,tiles,perm,x,y,slots,0);
    return hipGetLastError();
  }
  PromptW2<Depth><<<dim3(w2::kLines,bound),32>>>(table,tiles,perm,x,y,slots);
  const auto status=hipGetLastError();
  if (status!=hipSuccess || rows<=kPromptRoutes) return status;
  linear::PackedW2<<<dim3(w2::kOut/64,bound),128>>>(table,tiles,perm,x,y,slots,kPromptRoutes);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::sparse
