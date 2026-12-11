// Bulk prefill HC mix with the fp16 high half of t only (CRUCIBLE_HC_MIX_HI=1, hc_mix_hi.h), and the one launcher
// of the bulk mid and of the bulk mix (both numerics).
//
// PrefillHcMixHiKernel is PrefillHcMixWideKernel<true,FB> without the low chain, with RT 16-row tiles per wave
// (a block is 128 * RT rows of 16 hidden columns), so each up fragment serves RT WMMAs. For every output the
// k order of the one chain, g and the epilogue (H, 1 / rms, w1, the stream sum, the fp16 rounding) are those of
// PrefillHcMixWideKernel<true,FB>. With tlo = 0 that kernel's low chain is +0 and g = hi + 0 = hi (a -0 becomes
// +0, and Sigmoid gives the same value for both), so the bits equal PrefillHcMixWideKernel on a zero tlo
// (tests/hc_mix_hi_gpu_test.hip). A row's result depends only on its own row, so R and the row block do not change it.
#pragma once
#include <hip/hip_fp16.h>
#include "hc_mix_hi.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_HC_TU)
#include "prefill_hc.h"
#endif

namespace crucible {

#if defined(MODULAR_BUILD) && !defined(MODULAR_HC_TU)
void LaunchPrefillHcMidPack(bool hi,const float* dots,int M,const float* ss,__half* thi,__half* tlo,
    float* post,int R);
void LaunchPrefillHcMix(bool hi,const __half* up,const __half* upf,const float* w1,const __half* thi,
    const __half* tlo,const float* ss,const float* H,float* mixed,int R,__half* xh,int ldh,bool h_fp16=false);
#else
__device__ __forceinline__ prefill::H16 PrefillHcBufLoad16(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff) {
  const U32x4 lo = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 0);
  const U32x4 hi = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff + 16u, soff, 0);
  prefill::H16 out;
  *reinterpret_cast<U32x4*>(&out) = lo;
  *(reinterpret_cast<U32x4*>(&out) + 1) = hi;
  return out;
}

__device__ __forceinline__ void PrefillHcSigmoidF8(prefill::F8& v) {
#pragma unroll
  for (int z = 0; z < 8; ++z) v[z] = Sigmoid(v[z]);
}

__device__ __forceinline__ void PrefillHcWaveLdsSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

__device__ __forceinline__ void PrefillHcStoreOut8(const uint4 v, __half* xh, float* mixed, size_t off) {
  if (xh) *reinterpret_cast<uint4*>(xh + off) = v;
  if (mixed) {
    float4 f0, f1;
    Fp16Unpack2(v.x, f0.x, f0.y);
    Fp16Unpack2(v.y, f0.z, f0.w);
    Fp16Unpack2(v.z, f1.x, f1.y);
    Fp16Unpack2(v.w, f1.z, f1.w);
    *reinterpret_cast<float4*>(mixed + off) = f0;
    *reinterpret_cast<float4*>(mixed + off + 4) = f1;
  }
}

template<bool FB=false,int RT=kHcMixHiRowTiles,bool H_FP16=false>
__global__ void __launch_bounds__(256) PrefillHcMixHiKernel(const __half* up,const float* w1,
    const __half* thi,const float* ss,const float* H,float* mixed,int R,
    __half* xh=nullptr,int ldh=kWide) {
  const int lane=threadIdx.x&31,wave=threadIdx.x>>5;
  static_assert(!H_FP16 || RT == 1, "FP16 PrefillHcMixHiKernel uses 1 row tile x 2 col tiles");
  if constexpr (H_FP16) {
    // 1 row tile (16 rows) x 2 column tiles (32 cols = 64 B full sector) per wave; 8 waves = 128 rows x 32 cols.
    // Per-wave 2-stream LDS staging (2 KiB/wave = 16 KiB/block, zero workgroup barriers and no LDS occupancy cap)
    // overlaps coalesced 64 B full-sector H loads behind the exact Sigmoid transcendental/division latency and
    // stages xh/mixed into coalesced b128/float4 global stores.
    __shared__ __attribute__((aligned(16))) uint16_t smem[8][2][16][32];
    const int r0=blockIdx.y*128+wave*16;
    const int c0=blockIdx.x*32;
    const int d0=c0+(lane&15);
    if (r0>=R) return;
    const int rw=__builtin_amdgcn_readfirstlane(r0),live=min(16,R-rw);
    const auto thi_rs=StreamRsrc(reinterpret_cast<const uint32_t*>(thi+(size_t)rw*kRank),
        (uint32_t)(live*kRank*sizeof(__half)));
    const uint32_t a_voff=(uint32_t)((lane&15)*kRank*sizeof(__half));
    prefill::F8 hi[2][4]={};
    if constexpr (FB) {
      const int bx=__builtin_amdgcn_readfirstlane((int)blockIdx.x);
      const __half* up_col=up+(size_t)(bx*2)*(kRank/16)*256;
      const auto up_rs=StreamRsrc(reinterpret_cast<const uint32_t*>(up_col),
          (uint32_t)((4u*(kHidden/16)-(uint32_t)(bx*2))*(kRank/16)*256u*sizeof(__half)));
      const uint32_t b_voff=(uint32_t)((lane&15)*16*sizeof(__half));
      constexpr uint32_t kStreamBytes=(kHidden/16)*(kRank/16)*256u*sizeof(__half);
      constexpr uint32_t kColBytes=(kRank/16)*256u*sizeof(__half);
#pragma unroll 1
      for (int kt=0;kt<kRank/16;++kt) {
        const prefill::H16 ah=PrefillHcBufLoad16(thi_rs,a_voff,(uint32_t)(kt*32u));
#pragma unroll
        for (int nc=0;nc<2;++nc) {
#pragma unroll
          for (int s=0;s<4;++s) {
            const prefill::H16 b=PrefillHcBufLoad16(up_rs,b_voff,
                (uint32_t)(s*kStreamBytes+nc*kColBytes+kt*512u));
            hi[nc][s]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah,b,hi[nc][s]);
          }
        }
      }
    } else {
#pragma unroll 1
      for (int kt=0;kt<kRank/16;++kt) {
        const prefill::H16 ah=PrefillHcBufLoad16(thi_rs,a_voff,(uint32_t)(kt*32u));
#pragma unroll
        for (int nc=0;nc<2;++nc) {
          const int d=d0+nc*16;
#pragma unroll
          for (int s=0;s<4;++s) {
            const prefill::H16 b=PrefillLoad16(up+((size_t)s*kHidden+d)*kRank+kt*16);
            hi[nc][s]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah,b,hi[nc][s]);
          }
        }
      }
    }
    const uint16_t* H16=reinterpret_cast<const uint16_t*>(H)+(size_t)rw*ldh;
    const auto hrs=StreamRsrc(reinterpret_cast<const uint32_t*>(H16),(uint32_t)(live*ldh*sizeof(uint16_t)));
    const int lc=(lane&3)*8,lr0=lane>>2;
    const uint32_t vo0=(uint32_t)((min(lr0,live-1)*ldh+c0+lc)*sizeof(uint16_t));
    const uint32_t vo1=(uint32_t)((min(lr0+8,live-1)*ldh+c0+lc)*sizeof(uint16_t));
    constexpr uint32_t kHStr=kHidden*sizeof(uint16_t);
    // Issue streams 0..1 before Sigmoid(0..1) so DRAM latency overlaps exact division/exp ops.
    U32x4 h00=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo0,0*kHStr,0);
    U32x4 h01=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo1,0*kHStr,0);
    U32x4 h10=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo0,1*kHStr,0);
    U32x4 h11=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo1,1*kHStr,0);
    const float il0=rsqrtf(ss[min(r0+((2*lane+0)>>2),R-1)*4+((2*lane+0)&3)]/kHidden+kEps);
    const float il1=rsqrtf(ss[min(r0+((2*lane+1)>>2),R-1)*4+((2*lane+1)&3)]/kHidden+kEps);
    __builtin_amdgcn_sched_barrier(0);
    PrefillHcSigmoidF8(hi[0][0]); PrefillHcSigmoidF8(hi[0][1]);
    PrefillHcSigmoidF8(hi[1][0]); PrefillHcSigmoidF8(hi[1][1]);
    __builtin_amdgcn_sched_barrier(0);
    *reinterpret_cast<U32x4*>(&smem[wave][0][lr0][lc])=h00;
    *reinterpret_cast<U32x4*>(&smem[wave][0][lr0+8][lc])=h01;
    *reinterpret_cast<U32x4*>(&smem[wave][1][lr0][lc])=h10;
    *reinterpret_cast<U32x4*>(&smem[wave][1][lr0+8][lc])=h11;
    // Issue streams 2..3 immediately so they fly across streams 0..1 consumption and Sigmoid(2..3).
    h00=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo0,2*kHStr,0);
    h01=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo1,2*kHStr,0);
    h10=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo0,3*kHStr,0);
    h11=__builtin_amdgcn_raw_buffer_load_b128(hrs,vo1,3*kHStr,0);
    PrefillHcWaveLdsSync();
#pragma unroll
    for (int nc=0;nc<2;++nc) {
      const int d=d0+nc*16,cl=nc*16+(lane&15);
      const float w0=w1[0*kHidden+d],w1v=w1[1*kHidden+d];
#pragma unroll
      for (int z=0;z<8;++z) {
        const int fl=prefill::FragmentRow(z);
        const float inv0=__shfl(il0,(fl*4+0)>>1),inv1=__shfl(il1,(fl*4+1)>>1);
        const float v0=hi[nc][0][z]*Fp16ToFloat(smem[wave][0][fl][cl])*inv0*w0;
        const float v1=hi[nc][1][z]*Fp16ToFloat(smem[wave][1][fl][cl])*inv1*w1v;
        hi[nc][0][z]=v0+v1;
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    PrefillHcSigmoidF8(hi[0][2]); PrefillHcSigmoidF8(hi[0][3]);
    PrefillHcSigmoidF8(hi[1][2]); PrefillHcSigmoidF8(hi[1][3]);
    __builtin_amdgcn_sched_barrier(0);
    PrefillHcWaveLdsSync();
    *reinterpret_cast<U32x4*>(&smem[wave][0][lr0][lc])=h00;
    *reinterpret_cast<U32x4*>(&smem[wave][0][lr0+8][lc])=h01;
    *reinterpret_cast<U32x4*>(&smem[wave][1][lr0][lc])=h10;
    *reinterpret_cast<U32x4*>(&smem[wave][1][lr0+8][lc])=h11;
    PrefillHcWaveLdsSync();
#pragma unroll
    for (int nc=0;nc<2;++nc) {
      const int d=d0+nc*16,cl=nc*16+(lane&15);
      const float w2=w1[2*kHidden+d],w3=w1[3*kHidden+d];
#pragma unroll
      for (int z=0;z<8;++z) {
        const int fl=prefill::FragmentRow(z);
        const float inv2=__shfl(il0,(fl*4+2)>>1),inv3=__shfl(il1,(fl*4+3)>>1);
        const float v2=hi[nc][2][z]*Fp16ToFloat(smem[wave][0][fl][cl])*inv2*w2;
        const float v3=hi[nc][3][z]*Fp16ToFloat(smem[wave][1][fl][cl])*inv3*w3;
        const float x=RoundH((hi[nc][0][z]+(v2+v3))*.25f);
        smem[wave][0][fl][cl]=__half_as_ushort(__float2half(x));
      }
    }
    PrefillHcWaveLdsSync();
    if (r0+lr0<R) {
      const uint4 v=*reinterpret_cast<const uint4*>(&smem[wave][0][lr0][lc]);
      PrefillHcStoreOut8(v,xh,mixed,(size_t)(r0+lr0)*kHidden+c0+lc);
    }
    if (r0+lr0+8<R) {
      const uint4 v=*reinterpret_cast<const uint4*>(&smem[wave][0][lr0+8][lc]);
      PrefillHcStoreOut8(v,xh,mixed,(size_t)(r0+lr0+8)*kHidden+c0+lc);
    }
    return;
  }
  const int rb=blockIdx.y*128*RT+wave*16*RT;
  const int d=blockIdx.x*16+(lane&15);
  if (rb>=R) return;
  prefill::F8 hi[RT][4]={};
#pragma unroll 2
  for (int k=0;k<kRank;k+=16) {
    prefill::H16 ah[RT];
#pragma unroll
    for (int i=0;i<RT;++i) {
      const int ra=rb+16*i+(lane&15);
      ah[i]=ra<R ? PrefillLoad16(thi+(size_t)ra*kRank+k) : prefill::H16{};
    }
#pragma unroll
    for (int s=0;s<4;++s) {
      const prefill::H16 b=FB ? PrefillLoad16(up+(((size_t)s*(kHidden/16)+(d>>4))*(kRank/16)+(k>>4))*256+(lane&15)*16)
                              : PrefillLoad16(up+((size_t)s*kHidden+d)*kRank+k);
#pragma unroll
      for (int i=0;i<RT;++i) hi[i][s]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah[i],b,hi[i][s]);
    }
  }
  float w[4];
#pragma unroll
  for (int s=0;s<4;++s) w[s]=w1[s*kHidden+d];
  // The epilogue of PrefillHcMixWideKernel, one row tile at a time (see its comments).
#pragma unroll
  for (int i=0;i<RT;++i) {
    const int r0=rb+16*i;
    if (r0>=R) break;  // wave-uniform
    float g[8][4],hv[8][4],il[2];
#pragma unroll
    for (int z=0;z<8;++z)
#pragma unroll
      for (int s=0;s<4;++s) g[z][s]=hi[i][s][z];
    __builtin_amdgcn_sched_barrier(0);
    const int rw=__builtin_amdgcn_readfirstlane(r0),live=min(16,R-rw);
    const auto hrs=StreamRsrc(reinterpret_cast<const uint32_t*>(H+(size_t)rw*ldh),(uint32_t)(live*ldh*sizeof(float)));
#pragma unroll
    for (int z=0;z<8;++z) {
      const uint32_t ho=(uint32_t)((min(prefill::FragmentRow(z),live-1)*ldh+d)*sizeof(float));
#pragma unroll
      for (int s=0;s<4;++s)
        hv[z][s]=__uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(hrs,ho,s*kHidden*(int)sizeof(float),0));
    }
#pragma unroll
    for (int j=0;j<2;++j) {
      const int e=2*lane+j;
      il[j]=rsqrtf(ss[min(r0+(e>>2),R-1)*4+(e&3)]/kHidden+kEps);
    }
#pragma unroll
    for (int z=0;z<8;++z) {
      const int r=r0+prefill::FragmentRow(z);
      float v[4];
#pragma unroll
      for (int s=0;s<4;++s) {
        const float inv=__shfl(il[s&1],(prefill::FragmentRow(z)*4+s)>>1);
        v[s]=Sigmoid(g[z][s])*hv[z][s]*inv*w[s];
      }
      const float x=RoundH(((v[0]+v[1])+(v[2]+v[3]))*.25f);
      if (r>=R) continue;
      if (mixed) mixed[(size_t)r*kHidden+d]=x;
      if (xh) xh[(size_t)r*kHidden+d]=__float2half(x);
    }
#pragma unroll
    for (int z=0;z<8;++z)
#pragma unroll
      for (int s=0;s<4;++s) asm volatile("" :: "v"(hv[z][s]));
  }
}

// The bulk mid of engine.hip HcRead (R > 8): hi (the switch) writes no tlo (about 10 MB a call at 16,384 rows);
// thi and post have the trunk bits. Off launches the trunk kernel exactly as before.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchPrefillHcMidPack(bool hi,const float* dots,int M,const float* ss,__half* thi,__half* tlo,
    float* post,int R) {
  if (hi) PrefillHcMidPackKernel<false><<<R,256>>>(dots,M,ss,thi,nullptr,post,R);
  else PrefillHcMidPackKernel<<<R,256>>>(dots,M,ss,thi,tlo,post,R);
}

// The bulk mix of engine.hip HcRead (R > 8). upf: the fragment-order up (HcFragUpKernel) or null. hi: the switch
// (the engine passes hc_mix_hi_); off launches PrefillHcMixWideKernel exactly as before.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchPrefillHcMix(bool hi,const __half* up,const __half* upf,const float* w1,const __half* thi,
    const __half* tlo,const float* ss,const float* H,float* mixed,int R,__half* xh,int ldh,bool h_fp16
#ifndef MODULAR_BUILD
    = false
#endif
) {
#ifdef QWEN4_MODEL_TARGET
  if (h_fp16) {
    if (hi) {
      const dim3 grid(kHidden/32,(R+127)/128);
      if (upf) PrefillHcMixHiKernel<true,1,true><<<grid,256>>>(upf,w1,thi,ss,H,mixed,R,xh,ldh);
      else PrefillHcMixHiKernel<false,1,true><<<grid,256>>>(up,w1,thi,ss,H,mixed,R,xh,ldh);
      return;
    }
    if (upf) PrefillHcMixWideKernel<true,true,true><<<dim3(kHidden/16,(R+127)/128),256>>>(upf,w1,thi,tlo,ss,H,mixed,R,xh,ldh);
    else PrefillHcMixWideKernel<true,false,true><<<dim3(kHidden/16,(R+127)/128),256>>>(up,w1,thi,tlo,ss,H,mixed,R,xh,ldh);
    return;
  }
#else
  (void)h_fp16;
#endif
  if (hi) {
    const dim3 grid(kHidden/16,HcMixHiRowBlocks(R));
    if (upf) PrefillHcMixHiKernel<true><<<grid,256>>>(upf,w1,thi,ss,H,mixed,R,xh,ldh);
    else PrefillHcMixHiKernel<false><<<grid,256>>>(up,w1,thi,ss,H,mixed,R,xh,ldh);
    return;
  }
  // Fragment-order up: bench hc_frag R4096 1993 -> 1796 us, bitwise.
  if (upf) PrefillHcMixWideKernel<true,true><<<dim3(kHidden/16,(R+127)/128),256>>>(upf,w1,thi,tlo,ss,H,mixed,R,xh,ldh);
  else PrefillHcMixWideKernel<true><<<dim3(kHidden/16,(R+127)/128),256>>>(up,w1,thi,tlo,ss,H,mixed,R,xh,ldh);
}
#endif

}  // namespace crucible
