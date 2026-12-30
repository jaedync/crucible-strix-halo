// Compact expert transforms and stable combine preserve each router slot.
#pragma once
#include "moe_window_policy.h"
#include "prefill_moe_kset.h"
#include "ops.h"
#include "weight_views.h"
#include "../exl3/prefill_linear.h"
#include "kernels/prefill_moe.h"
#include "moe_routing_config.h"
#include "../switches.h"
#include "nonfinite_probe.h"
#if defined(CRUCIBLE_MOE_WINDOW_PROBE) && CRUCIBLE_MOE_WINDOW_PROBE
#include "../exl3/kernels/exl3_moe_window.h"
#endif

namespace crucible {
struct PrefillMoe {
  prefill::MoeDispatch dispatch;
  LinJob *gu, *down;
  Exl3GemmJob *g_gu, *g_down;
  Exl3GemmItem *i_gu, *i_down;
  int *item_counts, *inverse;
  int tile_rows;  // rows per GEMM item; one item decodes its weight tiles once
  bool packed;    // GEMM inputs use the packed [I/16][M][16] layout per expert
  float *pg, *pu, *pd;
  __half *xg, *xu, *xd;
  const float* x;
  const __half* xh;  // fp16 copy of x (x is fp16-exact); halves the gather reads
  // Fused input transform + gate/up (PrefillMoeFxKernel): X items, the first
  // unit (expert row tile) and X item of each expert, finished X items per
  // unit, and the queue counters [next X, next G, X item count].
  int *fx_items, *fx_uoff, *fx_xoff, *fx_ready, *fx_count;
  int top_k = kTopK;
};

__device__ __forceinline__ LinJob PrefillExpertJob(const uint32_t* tiles, const __half* suh,
    const __half* svh, __half* xh, float* partial, int I, int O, int M, int K) {
  LinJob j{};
  j.tiles=tiles; j.suh=suh; j.svh=svh; j.xh=xh; j.partial=partial;
  j.I=I; j.O=O; j.K=K; j.S=1; j.R=M; j.lds=I; j.ldd=O;
  return j;
}
// MoE bodies read engine-order tiles, so front_s stays 0 here and in
// PrefillUniform(Exl3GemmJob); ChoosePrefillRows rejects front-order MoE weights.
__device__ __forceinline__ Exl3GemmJob PrefillGemmJob(const LinJob& j) {
  return {j.tiles,j.xh,j.partial,nullptr,j.I,j.O,j.R,1,j.K,j.R};
}

// Packed MoE GEMM items cover kMoeNb column tiles per wave (64 * kMoeNb
// columns); unpacked items cover 64 columns.
constexpr int kMoeNb=2;
__device__ __forceinline__ int PrefillMoeNb(const PrefillMoe& a) { return a.packed ? kMoeNb : 1; }
// Gate/up items of expert e per row tile: (kMoeInter/64) / nb column groups x gate, up.
constexpr int kMoeGuGroups = kMoeInter / 64;
constexpr int kMoeDownGroups = kHidden / 64;
__device__ __forceinline__ int PrefillGateUpPer(const PrefillMoe& a) { return (2 * kMoeGuGroups)/PrefillMoeNb(a); }
__device__ __forceinline__ void PrefillGateUpItems(PrefillMoe a, int e, int first, int tiles) {
  const int T=a.tile_rows, nb=PrefillMoeNb(a), per=(2 * kMoeGuGroups)/nb;
  for (int m=0; m<tiles; ++m)
    for (int b=0; b<kMoeGuGroups/nb; ++b) {
      a.i_gu[first+m*per+b*2]={e*2,0,m*T,b*4*nb};
      a.i_gu[first+m*per+b*2+1]={e*2+1,0,m*T,b*4*nb};
    }
}
__device__ __forceinline__ void PrefillDownItemsOrdered(PrefillMoe a, int e, int M, int base_tile) {
  const int T=a.tile_rows, tiles=(M+T-1)/T, nb=PrefillMoeNb(a), per=kMoeDownGroups/nb;
  const int bd=base_tile*per;
  for (int m=0; m<tiles; ++m)
    for (int b=0; b<per; ++b) a.i_down[bd+m*per+b]={e,0,m*T,b*4*nb};
}
__device__ __forceinline__ void PrefillDownItems(PrefillMoe a, int e, int M) {
  const int T=a.tile_rows, tiles=(M+T-1)/T, nb=PrefillMoeNb(a), per=kMoeDownGroups/nb;
  const int bd=atomicAdd(a.item_counts+1,tiles*per);
  for (int m=0; m<tiles; ++m)
    for (int b=0; b<per; ++b) a.i_down[bd+m*per+b]={e,0,m*T,b*4*nb};
}
__device__ __forceinline__ void PrefillExpertItems(PrefillMoe a, int e, int M) {
  const int T=a.tile_rows, tiles=(M+T-1)/T;
  PrefillGateUpItems(a,e,atomicAdd(a.item_counts,tiles*PrefillGateUpPer(a)),tiles);
  PrefillDownItems(a,e,M);
}

// Jobs of expert e (thread e of a 512-thread plan); thread 0 also writes the
// shared expert's jobs.
__device__ __forceinline__ void PrefillMoeJobs(PrefillMoe a, const ExpertPtrs* experts,
    Lin sg, Lin su, Lin sd) {
  const int e=threadIdx.x, R=a.dispatch.rows;
  if (e < kExperts) {
    const int M=a.dispatch.counts[e], off=a.dispatch.offsets[e];
    const auto p=experts[e];
    a.gu[e*2]=PrefillExpertJob(p.tiles[0],p.suh[0],p.svh[0],a.xg+(size_t)off*kHidden,
                             a.pg+(size_t)off*kMoeInter,kHidden,kMoeInter,M,p.K[0]);
    a.gu[e*2+1]=PrefillExpertJob(p.tiles[1],p.suh[1],p.svh[1],a.xu+(size_t)off*kHidden,
                             a.pu+(size_t)off*kMoeInter,kHidden,kMoeInter,M,p.K[1]);
    a.down[e]=PrefillExpertJob(p.tiles[2],p.suh[2],p.svh[2],a.xd+(size_t)off*kMoeInter,
                             a.pd+(size_t)off*kHidden,kMoeInter,kHidden,M,p.K[2]);
    a.g_gu[e*2]=PrefillGemmJob(a.gu[e*2]); a.g_gu[e*2+1]=PrefillGemmJob(a.gu[e*2+1]);
    a.g_down[e]=PrefillGemmJob(a.down[e]);
  }
  const int tk = a.top_k;
  for (int i=e; i<R*tk; i+=512) a.inverse[a.dispatch.pairs[i]]=i;
  if (e==0) {
    const int off=R*tk, sh=kExperts;
    a.gu[sh*2]=PrefillExpertJob(sg.tiles,sg.suh,sg.svh,a.xg+(size_t)off*kHidden,
                             a.pg+(size_t)off*kMoeInter,kHidden,kMoeInter,R,sg.K);
    a.gu[sh*2+1]=PrefillExpertJob(su.tiles,su.suh,su.svh,a.xu+(size_t)off*kHidden,
                             a.pu+(size_t)off*kMoeInter,kHidden,kMoeInter,R,su.K);
    a.down[sh]=PrefillExpertJob(sd.tiles,sd.suh,sd.svh,a.xd+(size_t)off*kMoeInter,
                             a.pd+(size_t)off*kHidden,kMoeInter,kHidden,R,sd.K);
    a.g_gu[sh*2]=PrefillGemmJob(a.gu[sh*2]); a.g_gu[sh*2+1]=PrefillGemmJob(a.gu[sh*2+1]);
    a.g_down[sh]=PrefillGemmJob(a.down[sh]);
  }
}

#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_MOE_GEMM_F32_TU)
__global__ void __launch_bounds__(512) PrefillMoePlanKernel(PrefillMoe a,
    const ExpertPtrs* experts, Lin sg, Lin su, Lin sd) {
  PrefillMoeJobs(a,experts,sg,su,sd);
  const int e=threadIdx.x;
  if (e < kExperts) PrefillExpertItems(a,e,a.dispatch.counts[e]);
  if (e==0) PrefillExpertItems(a,kExperts,a.dispatch.rows);
}

__global__ void __launch_bounds__(512) PrefillMoePlanDynKernel(PrefillMoe a,
    const ExpertPtrs* experts, Lin sg, Lin su, Lin sd) {
  const int e = threadIdx.x, R = a.dispatch.rows, tk = a.top_k;
  if (e < kExperts) {
    const int M = a.dispatch.counts[e], off = a.dispatch.offsets[e];
    const auto p = experts[e];
    a.gu[e * 2] = PrefillExpertJob(p.tiles[0], p.suh[0], p.svh[0], a.xg + (size_t)off * kHidden,
                                   a.pg + (size_t)off * kMoeInter, kHidden, kMoeInter, M, p.K[0]);
    a.gu[e * 2 + 1] = PrefillExpertJob(p.tiles[1], p.suh[1], p.svh[1], a.xu + (size_t)off * kHidden,
                                       a.pu + (size_t)off * kMoeInter, kHidden, kMoeInter, M, p.K[1]);
    a.down[e] = PrefillExpertJob(p.tiles[2], p.suh[2], p.svh[2], a.xd + (size_t)off * kMoeInter,
                                 a.pd + (size_t)off * kHidden, kMoeInter, kHidden, M, p.K[2]);
    a.g_gu[e * 2] = PrefillGemmJob(a.gu[e * 2]);
    a.g_gu[e * 2 + 1] = PrefillGemmJob(a.gu[e * 2 + 1]);
    a.g_down[e] = PrefillGemmJob(a.down[e]);
  }
  const int total_routes = R * tk;
  for (int i = e; i < total_routes; i += 512) a.inverse[a.dispatch.pairs[i]] = i;
  if (e == 0) {
    const int off = total_routes, sh = kExperts;
    a.gu[sh * 2] = PrefillExpertJob(sg.tiles, sg.suh, sg.svh, a.xg + (size_t)off * kHidden,
                                    a.pg + (size_t)off * kMoeInter, kHidden, kMoeInter, R, sg.K);
    a.gu[sh * 2 + 1] = PrefillExpertJob(su.tiles, su.suh, su.svh, a.xu + (size_t)off * kHidden,
                                        a.pu + (size_t)off * kMoeInter, kHidden, kMoeInter, R, su.K);
    a.down[sh] = PrefillExpertJob(sd.tiles, sd.suh, sd.svh, a.xd + (size_t)off * kMoeInter,
                                  a.pd + (size_t)off * kHidden, kMoeInter, kHidden, R, sd.K);
    a.g_gu[sh * 2] = PrefillGemmJob(a.gu[sh * 2]);
    a.g_gu[sh * 2 + 1] = PrefillGemmJob(a.gu[sh * 2 + 1]);
    a.g_down[sh] = PrefillGemmJob(a.down[sh]);
  }
  if (e < kExperts) PrefillExpertItems(a, e, a.dispatch.counts[e]);
  if (e == 0) PrefillExpertItems(a, kExperts, R);
}
#endif  // !MODULAR_BUILD || MODULAR_PREFILL_MOE_GEMM_F32_TU

// Exclusive prefix sum over a 512-thread block; *total gets the block sum.
__device__ __forceinline__ int PrefillBlockScan512(int v, int* s, int* total) {
  const int t=threadIdx.x, lane=t&31, wave=t>>5;
  int x=v;
#pragma unroll
  for (int o=1; o<32; o<<=1) { const int y=__shfl_up(x,o); if (lane>=o) x+=y; }
  if (lane==31) s[wave]=x;
  __syncthreads();
  if (t<16) {
    int w=s[t];
#pragma unroll
    for (int o=1; o<16; o<<=1) { const int y=__shfl_up(w,o,16); if (t>=o) w+=y; }
    s[t]=w;
  }
  __syncthreads();
  const int r=(wave ? s[wave-1] : 0)+x-v;
  *total=s[15];
  __syncthreads();
  return r;
}

// Units (expert row tiles) and X items use the same expert order.
// Each unit has PrefillGateUpPer(a) consecutive gate/up items. X items of expert
// e are fx_items[xoff[e] + 2 * group + which], one per 16 compact rows.
__device__ __forceinline__ void PrefillFxUnits(PrefillMoe a, int e, int M, int ut, int ux) {
  const int T=a.tile_rows, tiles=(M+T-1)/T, groups=(M+15)/16;
  a.fx_uoff[e]=ut; a.fx_xoff[e]=ux;
  for (int m=0; m<tiles; ++m) a.fx_ready[ut+m]=0;
  PrefillGateUpItems(a,e,ut*PrefillGateUpPer(a),tiles);
  for (int g=0; g<groups; ++g) {
    a.fx_items[ux+g*2]=e<<16|g<<1;
    a.fx_items[ux+g*2+1]=e<<16|g<<1|1;
  }
}
#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_MOE_GEMM_F32_TU)
__global__ void __launch_bounds__(512) PrefillMoeFxPlanKernel(PrefillMoe a,
    const ExpertPtrs* experts, Lin sg, Lin su, Lin sd, bool pc = false) {
  __shared__ int scan[16];
  PrefillMoeJobs(a,experts,sg,su,sd);
  const int t = threadIdx.x, R = a.dispatch.rows, T = a.tile_rows;
  int e = t;
#ifdef QWEN4_MODEL_TARGET
  // Only PC launches use the matching one-block-per-item down grid.
  const bool sorted = pc;
  if (sorted) {
    __shared__ int counts[kExperts], order[kExperts];
    if (t < kExperts) counts[t] = a.dispatch.counts[t];
    __syncthreads();
    if (t < kExperts) order[PrefillMoeRank(counts, t, kExperts)] = t;
    __syncthreads();
    if (t < kExperts) e = order[t];
  }
#else
  constexpr bool sorted = false;
#endif
  const int M = e < kExperts ? a.dispatch.counts[e] : 0;
  const int n = (M + T - 1) / T;
  int tiles, xs;
  const int ut = PrefillBlockScan512(n, scan, &tiles);
  const int ux = PrefillBlockScan512(2 * ((M + 15) / 16), scan, &xs);
  const int sh_tiles = (R + T - 1) / T;
  const int sh_xs = 2 * ((R + 15) / 16);
  const int per_down = kMoeDownGroups / PrefillMoeNb(a);
  if (e < kExperts) {
    // The ring reuses units in gate/up order. X items must follow that
    // same order. Down reverses the routed ranges, not the tiles within one expert.
    PrefillFxUnits(a, e, M, sorted ? sh_tiles + ut : ut, sorted ? sh_xs + ux : ux);
    PrefillDownItemsOrdered(a, e, M, sorted ? sh_tiles + tiles - ut - n : ut);
  }
  if (t == 0) {
    PrefillFxUnits(a, kExperts, R, sorted ? 0 : tiles, sorted ? 0 : xs);
    PrefillDownItemsOrdered(a, kExperts, R, sorted ? 0 : tiles);
    a.item_counts[0]=(tiles+sh_tiles)*PrefillGateUpPer(a);
    a.item_counts[1]=(tiles+sh_tiles)*per_down;
    a.fx_count[0]=0; a.fx_count[1]=0; a.fx_count[2]=xs+sh_xs;
  }
}

__global__ void __launch_bounds__(256) PrefillMoeInputKernel(PrefillMoe a) {
  constexpr int kInBlocks = kHidden / 128;
  const int w=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
  const int rows=a.dispatch.rows*kSlots;
  if (w>=rows*(2*kInBlocks)) return;
  const int p=w/(2*kInBlocks), which=(w/kInBlocks)&1, blk=w%kInBlocks;
  const bool shared=p>=a.dispatch.rows*kTopK;
  const int pair=shared ? p-a.dispatch.rows*kTopK : a.dispatch.pairs[p];
  const int e=shared ? kExperts : a.dispatch.selected[pair];
  const int src=shared ? pair : pair/kTopK;
  const int r=shared ? pair : p-a.dispatch.offsets[e];
  const LinJob j=a.gu[e*2+which];
  const int d=blk*128+lane*4;
  float v[4];
#pragma unroll
  for (int i=0; i<4; ++i) v[i]=RoundH(RoundH(a.x[(size_t)src*kHidden+d+i])*__half2float(j.suh[d+i]));
  Wht128(v);
  __half* dst=a.packed ? j.xh+PackedIndex(r,d,j.R) : j.xh+(size_t)r*kHidden+d;
#pragma unroll
  for (int i=0; i<4; ++i) dst[i]=__float2half(v[i]*kHadNorm);
}

// Packed variant: a block transforms one 128-column block of 16 consecutive
// compact rows, then stores each 16-column group of those rows as one run, so
// rows of the same expert give 512-byte writes instead of 32-byte pieces.
__global__ void __launch_bounds__(256) PrefillMoeInputPackedKernel(PrefillMoe a) {
  __shared__ __attribute__((aligned(16))) __half tile[16][136];
  __shared__ __half* base[16];
  __shared__ int local[16], height[16];
  const int lane=threadIdx.x&31, wave=threadIdx.x>>5, t=threadIdx.x;
  // The 40 blocks of one row group run back to back, so the gathered x rows
  // stay in L2 for all of them.
  constexpr int kInBlocks = kHidden / 128;
  const int which=blockIdx.x/kInBlocks, blk=blockIdx.x%kInBlocks, p0=blockIdx.y*16;
  const int rows=a.dispatch.rows*kSlots, d=blk*128+lane*4;
#pragma unroll
  for (int i=0; i<2; ++i) {
    const int lr=wave*2+i, p=p0+lr;
    if (p>=rows) { if (lane==0) base[lr]=nullptr; continue; }
    const bool shared=p>=a.dispatch.rows*kTopK;
    const int pair=shared ? p-a.dispatch.rows*kTopK : a.dispatch.pairs[p];
    const int e=shared ? kExperts : a.dispatch.selected[pair];
    const int src=shared ? pair : pair/kTopK;
    const LinJob j=a.gu[e*2+which];
    float v[4];
#pragma unroll
    for (int k=0; k<4; ++k) v[k]=RoundH(__half2float(a.xh[(size_t)src*kHidden+d+k])*__half2float(j.suh[d+k]));
    Wht128(v);
#pragma unroll
    for (int k=0; k<4; ++k) tile[lr][lane*4+k]=__float2half(v[k]*kHadNorm);
    if (lane==0) {
      base[lr]=j.xh; local[lr]=shared ? pair : p-a.dispatch.offsets[e]; height[lr]=j.R;
    }
  }
  __syncthreads();
  const int g=t>>5, lr=(t>>1)&15, h=t&1;
  if (!base[lr]) return;
  const int c=blk*128+g*16+h*8;
  *reinterpret_cast<uint4*>(base[lr]+PackedIndex(local[lr],c,height[lr]))=
      *reinterpret_cast<const uint4*>(&tile[lr][g*16+h*8]);
}

__global__ void __launch_bounds__(256) PrefillMoeInputDynKernel(PrefillMoe a) {
  constexpr int kInBlocks = kHidden / 128;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int tk = a.top_k, slots = tk + 1;
  const int rows = a.dispatch.rows * slots;
  if (w >= rows * (2 * kInBlocks)) return;
  const int p = w / (2 * kInBlocks), which = (w / kInBlocks) & 1, blk = w % kInBlocks;
  const bool shared = p >= a.dispatch.rows * tk;
  const int pair = shared ? p - a.dispatch.rows * tk : a.dispatch.pairs[p];
  const int e = shared ? kExperts : a.dispatch.selected[pair];
  const int src = shared ? pair : pair / tk;
  const int r = shared ? pair : p - a.dispatch.offsets[e];
  const LinJob j = a.gu[e * 2 + which];
  const int d = blk * 128 + lane * 4;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = RoundH(RoundH(a.x[(size_t)src * kHidden + d + i]) * __half2float(j.suh[d + i]));
  Wht128(v);
  __half* dst = a.packed ? j.xh + PackedIndex(r, d, j.R) : j.xh + (size_t)r * kHidden + d;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * kHadNorm);
}

__global__ void __launch_bounds__(256) PrefillMoeInputPackedDynKernel(PrefillMoe a) {
  __shared__ __attribute__((aligned(16))) __half tile[16][136];
  __shared__ __half* base[16];
  __shared__ int local[16], height[16];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, t = threadIdx.x;
  constexpr int kInBlocks = kHidden / 128;
  const int tk = a.top_k, slots = tk + 1;
  const int which = blockIdx.y / kInBlocks, blk = blockIdx.y % kInBlocks, p0 = blockIdx.x * 16;
  const int rows = a.dispatch.rows * slots, d = blk * 128 + lane * 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int lr = wave * 2 + i, p = p0 + lr;
    if (p >= rows) { if (lane == 0) base[lr] = nullptr; continue; }
    const bool shared = p >= a.dispatch.rows * tk;
    const int pair = shared ? p - a.dispatch.rows * tk : a.dispatch.pairs[p];
    const int e = shared ? kExperts : a.dispatch.selected[pair];
    const int src = shared ? pair : pair / tk;
    const LinJob j = a.gu[e * 2 + which];
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = RoundH(__half2float(a.xh[(size_t)src * kHidden + d + k]) * __half2float(j.suh[d + k]));
    Wht128(v);
#pragma unroll
    for (int k = 0; k < 4; ++k) tile[lr][lane * 4 + k] = __float2half(v[k] * kHadNorm);
    if (lane == 0) {
      base[lr] = j.xh; local[lr] = shared ? pair : p - a.dispatch.offsets[e]; height[lr] = j.R;
    }
  }
  __syncthreads();
  const int g = t >> 5, lr = (t >> 1) & 15, h = t & 1;
  if (!base[lr]) return;
  const int c = blk * 128 + g * 16 + h * 8;
  *reinterpret_cast<uint4*>(base[lr] + PackedIndex(local[lr], c, height[lr])) =
      *reinterpret_cast<const uint4*>(&tile[lr][g * 16 + h * 8]);
}
#endif  // !MODULAR_BUILD || MODULAR_PREFILL_MOE_GEMM_F32_TU

// Items with more than 32 live rows skip their padded row tiles at run time.
// Packed items use exl3-gemm's measured compact choice for every row count.
// HALF (down projection, fp16 pd) needs the packed body.
// COPY > 0: the same code in separate instantiations of the bodies, for the K7 jobs of the
// kPrefillMoeK7Half kernels. The bodies hold lambdas that the inliner treats by their number of
// callers, so a K7 body shared with new kernels changed the KMAX 7 kernels' code (isa_same).
template<int K,int RM,bool P,bool HALF=false,int COPY=0> __device__ __forceinline__ void PrefillMoeGemmBody(const Exl3GemmJob& j,
    const Exl3GemmItem& it, uint32_t* ws) {
  static_assert(P || !HALF);
#if defined(CRUCIBLE_MOE_WINDOW_PROBE) && CRUCIBLE_MOE_WINDOW_PROBE
  // Keep short prompts and all dense consumers on their current bodies.
  if constexpr(P&&RM==6) {
    static_assert(kMoeNb==2);MoeLiveWindowBody<K,RM,HALF,COPY>(j,it,ws);return;
  }
#endif
  if (P) PrefillWideBody<K,RM,kMoeNb,true,true,true,HALF,false,COPY>(j,it,ws);
  else if (j.M-it.m0<=16) Exl3GemmBody<K,1,true,false,1,P,P,false,P>(j,it,ws);
  else if (RM==2 || j.M-it.m0<=32) Exl3GemmBody<K,2,true,false,1,P,P,false,P>(j,it,ws);
  else Exl3GemmBody<K,RM,true,false,1,P,P,true,P>(j,it,ws);
}
// Items and jobs come from device lists, so the compiler cannot prove they are
// wave-uniform. Without readfirstlane every buffer load of the GEMM body runs
// in a waterfall loop over its resource descriptor (about 180 extra
// instructions per k block with 8 row tiles).
__device__ __forceinline__ int PrefillUniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
template<class T> __device__ __forceinline__ T* PrefillUniform(T* p) {
  const uint64_t u=reinterpret_cast<uint64_t>(p);
  const uint64_t lo=(uint32_t)PrefillUniform((int)(uint32_t)u), hi=(uint32_t)PrefillUniform((int)(u>>32));
  return reinterpret_cast<T*>(lo|(hi<<32));
}
__device__ __forceinline__ Exl3GemmItem PrefillUniform(Exl3GemmItem it) {
  return {PrefillUniform(it.job),PrefillUniform(it.s),PrefillUniform(it.m0),PrefillUniform(it.b0)};
}
__device__ __forceinline__ Exl3GemmJob PrefillUniform(Exl3GemmJob j) {
  return {PrefillUniform(j.tiles),PrefillUniform(j.x),PrefillUniform(j.partial),PrefillUniform(j.row_ids),
          PrefillUniform(j.I),PrefillUniform(j.O),PrefillUniform(j.M),PrefillUniform(j.S),
          PrefillUniform(j.K),PrefillUniform(j.Xrows)};
}
// KMAX 6 adds the K6 body (4.05); KMAX 5 keeps the K3..5 kernels' registers. KMAX 7 or 8 (the
// h6_ng8 packs' shared experts) adds the K7 or K8 body next to K3..5; kPrefillMoeK7Half (decode_support.h)
// adds K7 and K3.5 (code 35: 3.18, 3.68); kPrefillMoeK6Low adds K2, K2.5 (code 25) and copies of the K3
// and K6 bodies (2.18, 2.68); any other width traps.
template<int RM,bool P,int KMAX=5,bool HALF=false> __global__ void __launch_bounds__(128) PrefillMoeGemmKernel(const Exl3GemmJob* jobs,
    const Exl3GemmItem* items, const int* count) {
#if defined(CRUCIBLE_MOE_WINDOW_PROBE) && CRUCIBLE_MOE_WINDOW_PROBE
  constexpr int words=P&&RM==6?kGemmPairWords:kGemmWeightWords;
  __shared__ uint32_t ws[words];
#else
  __shared__ uint32_t ws[kGemmWeightWords];
#endif
  const int n=PrefillUniform(*count);
  for (int i=blockIdx.x; i<n; i+=gridDim.x) {
    const auto it=PrefillUniform(items[i]); const auto j=PrefillUniform(jobs[it.job]);
    if constexpr (KMAX==kPrefillMoeK6Low) {
      if (j.K==2) PrefillMoeGemmBody<2,RM,P,HALF>(j,it,ws);
      else if (j.K==25) PrefillMoeGemmBody<25,RM,P,HALF>(j,it,ws);
      else if (j.K==3) PrefillMoeGemmBody<3,RM,P,HALF,1>(j,it,ws);
      else if (j.K==5) PrefillMoeGemmBody<5,RM,P,HALF,1>(j,it,ws);
      else if (j.K==6) PrefillMoeGemmBody<6,RM,P,HALF,1>(j,it,ws);
      else __builtin_trap();
    }
    else if (j.K==3) PrefillMoeGemmBody<3,RM,P,HALF>(j,it,ws);
    else if (j.K==4) PrefillMoeGemmBody<4,RM,P,HALF>(j,it,ws);
    else if (j.K==5) PrefillMoeGemmBody<5,RM,P,HALF>(j,it,ws);
    else if constexpr (KMAX==6) { if (j.K==6) PrefillMoeGemmBody<6,RM,P,HALF>(j,it,ws); }
    else if constexpr (KMAX==kPrefillMoeK7Half) {
      if (j.K==7) PrefillMoeGemmBody<7,RM,P,HALF,1>(j,it,ws);
      else if (j.K==35) PrefillMoeGemmBody<35,RM,P,HALF>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX==kPrefillMoeK8Half) {
      if (j.K==8) PrefillMoeGemmBody<8,RM,P,HALF,1>(j,it,ws);
      else if (j.K==35) PrefillMoeGemmBody<35,RM,P,HALF,1>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX==8) {
      if (j.K==6) PrefillMoeGemmBody<6,RM,P,HALF>(j,it,ws);
      else if (j.K==8) PrefillMoeGemmBody<8,RM,P,HALF>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX>=7) { if (j.K==KMAX) PrefillMoeGemmBody<KMAX,RM,P,HALF>(j,it,ws); else __builtin_trap(); }
    __syncthreads();
  }
}
// half: fp16 partial output (the down projection's pd); packed RM 2, 4 or 6.
inline bool PrefillMoeHalfOut(PrefillGemmShape g) { return g.packed && (g.rm==6 || g.rm==4 || g.rm==2); }
#if defined(MODULAR_BUILD) && !defined(MODULAR_PREFILL_MOE_GEMM_F32_TU) && !defined(MODULAR_PREFILL_MOE_GEMM_F16_TU)
void LaunchPrefillMoeGemmF32Modular(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                    const int* count, int kmax);
void LaunchPrefillMoeGemmF16Modular(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                    const int* count, int kmax);
inline void LaunchPrefillMoeGemmK(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                  const int* count, int kmax, bool half = false) {
  if (half) LaunchPrefillMoeGemmF16Modular(g, jobs, items, count, kmax);
  else LaunchPrefillMoeGemmF32Modular(g, jobs, items, count, kmax);
}
#elif !defined(MODULAR_SKIP_SHARED_GLOBALS) || defined(MODULAR_PREFILL_MOE_GEMM_F32_TU) || defined(MODULAR_PREFILL_MOE_GEMM_F16_TU)
// KW 7, 8, kPrefillMoeK7Half or kPrefillMoeK6Low: packed RM 2, 4 and 6 only, as K6.
template <int KW, bool HALF>
inline void LaunchPrefillMoeGemmWideHalf(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                         const int* count) {
  if (!g.packed || (g.rm != 6 && g.rm != 4 && g.rm != 2)) {
    std::fprintf(stderr, "K%d MoE GEMM supports packed RM 2, 4 and 6\n", KW); std::abort();
  }
  if (g.rm==6) PrefillMoeGemmKernel<6,true,KW,HALF><<<2048,128>>>(jobs,items,count);
  else if (g.rm==4) PrefillMoeGemmKernel<4,true,KW,HALF><<<2048,128>>>(jobs,items,count);
  else PrefillMoeGemmKernel<2,true,KW,HALF><<<2048,128>>>(jobs,items,count);
}
#ifndef MODULAR_BUILD
template <int KW>
inline void LaunchPrefillMoeGemmWide(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                     const int* count, bool half) {
  if (half) LaunchPrefillMoeGemmWideHalf<KW, true>(g, jobs, items, count);
  else LaunchPrefillMoeGemmWideHalf<KW, false>(g, jobs, items, count);
}
inline void LaunchPrefillMoeGemm(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                 const int* count, bool k6 = false, bool half = false) {
  if (half) {
    if (!PrefillMoeHalfOut(g)) { std::fprintf(stderr, "fp16 MoE output needs packed RM 2, 4 or 6\n"); std::abort(); }
    if (k6) {
      if (g.rm==6) PrefillMoeGemmKernel<6,true,6,true><<<2048,128>>>(jobs,items,count);
      else if (g.rm==4) PrefillMoeGemmKernel<4,true,6,true><<<2048,128>>>(jobs,items,count);
      else PrefillMoeGemmKernel<2,true,6,true><<<2048,128>>>(jobs,items,count);
    } else {
      if (g.rm==6) PrefillMoeGemmKernel<6,true,5,true><<<2048,128>>>(jobs,items,count);
      else if (g.rm==4) PrefillMoeGemmKernel<4,true,5,true><<<2048,128>>>(jobs,items,count);
      else PrefillMoeGemmKernel<2,true,5,true><<<2048,128>>>(jobs,items,count);
    }
    return;
  }
  if (k6) {
    if (!g.packed || (g.rm != 6 && g.rm != 4 && g.rm != 2)) {
      std::fprintf(stderr, "K6 MoE GEMM supports packed RM 2, 4 and 6\n"); std::abort();
    }
    if (g.rm==6) PrefillMoeGemmKernel<6,true,6><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true,6><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true,6><<<2048,128>>>(jobs,items,count);
    return;
  }
  if (g.packed) {
    if (g.rm==8) PrefillMoeGemmKernel<8,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==7) PrefillMoeGemmKernel<7,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==6) PrefillMoeGemmKernel<6,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true><<<2048,128>>>(jobs,items,count);
    return;
  }
  if (g.rm==8) PrefillMoeGemmKernel<8,false><<<2048,128>>>(jobs,items,count);
  else if (g.rm==4) PrefillMoeGemmKernel<4,false><<<2048,128>>>(jobs,items,count);
  else PrefillMoeGemmKernel<2,false><<<2048,128>>>(jobs,items,count);
}
#endif
#ifdef MODULAR_PREFILL_MOE_GEMM_F32_TU
void LaunchPrefillMoeGemmF32Modular(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                    const int* count, int kmax) {
  if (kmax == kPrefillMoeK7Half) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK7Half, false>(g, jobs, items, count); return; }
  if (kmax == kPrefillMoeK8Half) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK8Half, false>(g, jobs, items, count); return; }
  if (kmax == kPrefillMoeK6Low) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK6Low, false>(g, jobs, items, count); return; }
  if (kmax == 7) { LaunchPrefillMoeGemmWideHalf<7, false>(g, jobs, items, count); return; }
  if (kmax == 8) { LaunchPrefillMoeGemmWideHalf<8, false>(g, jobs, items, count); return; }
  if (kmax == 6) {
    if (!g.packed || (g.rm != 6 && g.rm != 4 && g.rm != 2)) {
      std::fprintf(stderr, "K6 MoE GEMM supports packed RM 2, 4 and 6\n"); std::abort();
    }
    if (g.rm==6) PrefillMoeGemmKernel<6,true,6><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true,6><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true,6><<<2048,128>>>(jobs,items,count);
    return;
  }
  if (g.packed) {
    if (g.rm==8) PrefillMoeGemmKernel<8,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==7) PrefillMoeGemmKernel<7,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==6) PrefillMoeGemmKernel<6,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true><<<2048,128>>>(jobs,items,count);
    return;
  }
  if (g.rm==8) PrefillMoeGemmKernel<8,false><<<2048,128>>>(jobs,items,count);
  else if (g.rm==4) PrefillMoeGemmKernel<4,false><<<2048,128>>>(jobs,items,count);
  else PrefillMoeGemmKernel<2,false><<<2048,128>>>(jobs,items,count);
}
#endif
#ifdef MODULAR_PREFILL_MOE_GEMM_F16_TU
void LaunchPrefillMoeGemmF16Modular(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                    const int* count, int kmax) {
  if (kmax == kPrefillMoeK7Half) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK7Half, true>(g, jobs, items, count); return; }
  if (kmax == kPrefillMoeK8Half) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK8Half, true>(g, jobs, items, count); return; }
  if (kmax == kPrefillMoeK6Low) { LaunchPrefillMoeGemmWideHalf<kPrefillMoeK6Low, true>(g, jobs, items, count); return; }
  if (kmax == 7) { LaunchPrefillMoeGemmWideHalf<7, true>(g, jobs, items, count); return; }
  if (kmax == 8) { LaunchPrefillMoeGemmWideHalf<8, true>(g, jobs, items, count); return; }
  if (!PrefillMoeHalfOut(g)) { std::fprintf(stderr, "fp16 MoE output needs packed RM 2, 4 or 6\n"); std::abort(); }
  if (kmax == 6) {
    if (g.rm==6) PrefillMoeGemmKernel<6,true,6,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true,6,true><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true,6,true><<<2048,128>>>(jobs,items,count);
  } else {
    if (g.rm==6) PrefillMoeGemmKernel<6,true,5,true><<<2048,128>>>(jobs,items,count);
    else if (g.rm==4) PrefillMoeGemmKernel<4,true,5,true><<<2048,128>>>(jobs,items,count);
    else PrefillMoeGemmKernel<2,true,5,true><<<2048,128>>>(jobs,items,count);
  }
}
#endif
#endif  // MODULAR_BUILD / MODULAR_SKIP_SHARED_GLOBALS

// X item: the packed input transform of 16 compact rows of one expert for
// gate or up, all 2560 columns; the same arithmetic as
// PrefillMoeInputPackedKernel. Wave w transforms rows 4w..4w+3 of each
// 128-column block; the block stores each 16-column group as one 512-byte run.
// The loads run kFxDepth column blocks ahead and the LDS tile is double
// buffered (one barrier per column block), so an X item does not wait for a
// load latency per column block. t is the thread's index in its 128-thread
// group: a 256-thread block runs two X items at once, one per group (every
// barrier is block-wide, so both groups take the same barrier count).
constexpr int kFxDepth=2;
__device__ __forceinline__ void PrefillFxTransform(const PrefillMoe& a, int x, __half (*tile)[16][136], int t) {
  const int code=PrefillUniform(a.fx_items[x]), e=code>>16, rg=(code>>1)&0x7fff, which=code&1;
  const int lane=t&31, wave=t>>5;
  const __half* suh=PrefillUniform(a.gu[e*2+which].suh);
  __half* dst=PrefillUniform(a.gu[e*2+which].xh);
  const int M=PrefillUniform(a.gu[e*2+which].R);
  const bool shared=e==kExperts;
  const int off=shared ? 0 : a.dispatch.offsets[e];
  const __half* src[4];
#pragma unroll
  for (int i=0; i<4; ++i) {
    const int l=rg*16+wave*4+i;
    const int r=l<M ? (shared ? l : a.dispatch.row_ids[off+l]) : -1;
    // Wave-uniform row pointers keep the row branches scalar.
    src[i]=r>=0 ? PrefillUniform(a.xh+(size_t)r*kHidden) : nullptr;
  }
  uint2 xv[kFxDepth][4], sv[kFxDepth];
  auto load=[&](int slot, int cb) {
    sv[slot]=*reinterpret_cast<const uint2*>(suh+cb*128+lane*4);
#pragma unroll
    for (int i=0; i<4; ++i) if (src[i]) xv[slot][i]=*reinterpret_cast<const uint2*>(src[i]+cb*128+lane*4);
  };
#pragma unroll
  for (int k=0; k<kFxDepth; ++k) load(k,k);
  static_assert(kHidden/128%kFxDepth==0);
  for (int cb0=0; cb0<kHidden/128; cb0+=kFxDepth) {
#pragma unroll
    for (int k=0; k<kFxDepth; ++k) {
      const int cb=cb0+k;
      __half (*tl)[136]=tile[k&1];
      // The fp16 product of two fp16 values is RoundH(x * s) exactly: the
      // fp32 product is exact and both round once to nearest even.
      const __half2 s01=*reinterpret_cast<const __half2*>(&sv[k].x), s23=*reinterpret_cast<const __half2*>(&sv[k].y);
#pragma unroll
      for (int i=0; i<4; ++i) {
        if (!src[i]) continue;
        const float2 p01=__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&xv[k][i].x),s01));
        const float2 p23=__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&xv[k][i].y),s23));
        float v[4]={p01.x,p01.y,p23.x,p23.y};
        Wht128Dpp(v);
        __half2 h[2]={__floats2half2_rn(v[0]*kHadNorm,v[1]*kHadNorm),__floats2half2_rn(v[2]*kHadNorm,v[3]*kHadNorm)};
        *reinterpret_cast<uint2*>(&tl[wave*4+i][lane*4])=*reinterpret_cast<const uint2*>(h);
      }
      if (cb+kFxDepth<kHidden/128) load(k,cb+kFxDepth);
      __syncthreads();
#pragma unroll
      for (int h=0; h<2; ++h) {
        const int idx=t+h*128, g=idx>>5, lr=(idx>>1)&15, l=rg*16+lr;
        if (l<M)
          *reinterpret_cast<uint4*>(dst+PackedIndex(l,cb*128+g*16+(idx&1)*8,M))=
              *reinterpret_cast<const uint4*>(&tl[lr][g*16+(idx&1)*8]);
      }
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
  __syncthreads();
  if (t==0) atomicAdd(a.fx_ready+a.fx_uoff[e]+rg*16/a.tile_rows,1);
  // Without this barrier the compiler sinks the lane-0 increment out of the
  // X loop (into the loop exit block), and a G wait that needs it deadlocks.
  __syncthreads();
}

// Fused MoE input transform and gate/up GEMM. The persistent blocks take two
// queues. A block claims the next G (gate/up) item, then claims X items until
// the X queue is kFxLead items past the last X item that the G item needs,
// then waits for its unit's X items. X items never wait and every awaited X
// item is held by a running block, so the queues cannot deadlock. Each
// transformed row is written shortly before the GEMM reads it, so the A reads
// mostly hit the MALL, and the transform overlaps the GEMM.
constexpr int kFxLead=128;
template<int RM,int KMAX=5> __global__ void __launch_bounds__(128) PrefillMoeFxKernel(PrefillMoe a, int lead) {
  // The GEMM B exchange and the X tiles never live at the same time.
  constexpr int kTileWords=2*16*136/2;
  static_assert(kTileWords>=kGemmWeightWords);
#if defined(CRUCIBLE_MOE_WINDOW_PROBE) && CRUCIBLE_MOE_WINDOW_PROBE
  static_assert(kTileWords>=kGemmPairWords);
#endif
  __shared__ __attribute__((aligned(16))) uint32_t lds[kTileWords];
#if defined(CRUCIBLE_MOE_WINDOW_PROBE) && CRUCIBLE_MOE_WINDOW_PROBE
  // The final X padding word is outside all B exchanges. Reuse it for the
  // claim so the live-window body stays within8704 bytes, including queue state.
  static_assert(kTileWords-1>=kGemmPairWords);
  static_assert((2*(kTileWords-1))%136>=128);
  int& claim=*reinterpret_cast<int*>(lds+kTileWords-1);
#else
  __shared__ int claim;
#endif
  uint32_t* ws=lds;
  auto* tile=reinterpret_cast<__half (*)[16][136]>(lds);
  const int t=threadIdx.x, T=a.tile_rows;
  const int ng=PrefillUniform(a.item_counts[0]), nx=PrefillUniform(a.fx_count[2]);
  for (;;) {
    if (t==0) claim=atomicAdd(a.fx_count+1,1);
    __syncthreads();
    const int g=PrefillUniform(claim);
    __syncthreads();
    Exl3GemmItem it{}; Exl3GemmJob j{};
    int need=nx;
    if (g<ng) {
      it=PrefillUniform(a.i_gu[g]); j=PrefillUniform(a.g_gu[it.job]);
      need=min(nx,a.fx_xoff[it.job>>1]+2*min((j.M+15)/16,(it.m0+T)/16));
    }
    const int limit=min(nx,need+lead);
    for (;;) {
      if (t==0) claim=__hip_atomic_load(a.fx_count,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)<limit
                      ? atomicAdd(a.fx_count,1) : nx;
      __syncthreads();
      const int x=PrefillUniform(claim);
      __syncthreads();
      if (x>=nx) break;
      PrefillFxTransform(a,x,tile,threadIdx.x);
    }
    if (g>=ng) return;
    const int target=2*((min(j.M,it.m0+T)-it.m0+15)/16);
    if (t==0)
      while (__hip_atomic_load(a.fx_ready+g/((2*kMoeGuGroups)/kMoeNb),__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)<target)
        __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if constexpr (KMAX==kPrefillMoeK6Low) {
      if (j.K==2) PrefillMoeGemmBody<2,RM,true>(j,it,ws);
      else if (j.K==25) PrefillMoeGemmBody<25,RM,true>(j,it,ws);
      else if (j.K==3) PrefillMoeGemmBody<3,RM,true,false,1>(j,it,ws);
      else if (j.K==5) PrefillMoeGemmBody<5,RM,true,false,1>(j,it,ws);
      else if (j.K==6) PrefillMoeGemmBody<6,RM,true,false,1>(j,it,ws);
      else __builtin_trap();
    }
    else if (j.K==3) PrefillMoeGemmBody<3,RM,true>(j,it,ws);
    else if (j.K==4) PrefillMoeGemmBody<4,RM,true>(j,it,ws);
    else if (j.K==5) PrefillMoeGemmBody<5,RM,true>(j,it,ws);
    else if constexpr (KMAX==6) { if (j.K==6) PrefillMoeGemmBody<6,RM,true>(j,it,ws); }
    else if constexpr (KMAX==kPrefillMoeK7Half) {
      if (j.K==7) PrefillMoeGemmBody<7,RM,true,false,1>(j,it,ws);
      else if (j.K==35) PrefillMoeGemmBody<35,RM,true>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX==kPrefillMoeK8Half) {
      if (j.K==8) PrefillMoeGemmBody<8,RM,true,false,1>(j,it,ws);
      else if (j.K==35) PrefillMoeGemmBody<35,RM,true,false,1>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX==8) {
      if (j.K==6) PrefillMoeGemmBody<6,RM,true>(j,it,ws);
      else if (j.K==8) PrefillMoeGemmBody<8,RM,true>(j,it,ws);
      else __builtin_trap();
    }
    else if constexpr (KMAX>=7) { if (j.K==KMAX) PrefillMoeGemmBody<KMAX,RM,true>(j,it,ws); else __builtin_trap(); }
    __syncthreads();
  }
}
inline int PrefillFxLead() { return kFxLead; }
#if defined(MODULAR_BUILD) && !defined(MODULAR_PREFILL_MOE_FX_TU)
void LaunchPrefillMoeFxK(int rm, const PrefillMoe& a, int kmax);
#elif !defined(MODULAR_SKIP_SHARED_GLOBALS) || defined(MODULAR_PREFILL_MOE_FX_TU)
inline void LaunchPrefillMoeFx(int rm, const PrefillMoe& a, bool k6 = false) {
  const int lead=PrefillFxLead();
  if (k6) {
    if (rm!=6 && rm!=4 && rm!=2) { std::fprintf(stderr,"K6 MoE queue supports RM 2, 4 and 6\n"); std::abort(); }
    if (rm==6) PrefillMoeFxKernel<6,6><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,6><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,6><<<2048,128>>>(a,lead);
    return;
  }
  if (rm==8) PrefillMoeFxKernel<8><<<2048,128>>>(a,lead);
  else if (rm==7) PrefillMoeFxKernel<7><<<2048,128>>>(a,lead);
  else if (rm==6) PrefillMoeFxKernel<6><<<2048,128>>>(a,lead);
  else if (rm==4) PrefillMoeFxKernel<4><<<2048,128>>>(a,lead);
  else PrefillMoeFxKernel<2><<<2048,128>>>(a,lead);
}

#ifndef MODULAR_BUILD
// The engine's MoE launches by the layer's PrefillMoeKmax (decode_support.h): 6 selects the K6
// kernels as before; 7, 8, kPrefillMoeK7Half and kPrefillMoeK6Low the wide kernels (packed RM 2, 4 and 6 only).
inline void LaunchPrefillMoeGemmK(PrefillGemmShape g, const Exl3GemmJob* jobs, const Exl3GemmItem* items,
                                  const int* count, int kmax, bool half = false) {
  if (kmax == kPrefillMoeK7Half) LaunchPrefillMoeGemmWide<kPrefillMoeK7Half>(g, jobs, items, count, half);
  else if (kmax == kPrefillMoeK8Half) LaunchPrefillMoeGemmWide<kPrefillMoeK8Half>(g, jobs, items, count, half);
  else if (kmax == kPrefillMoeK6Low) LaunchPrefillMoeGemmWide<kPrefillMoeK6Low>(g, jobs, items, count, half);
  else if (kmax == 7) LaunchPrefillMoeGemmWide<7>(g, jobs, items, count, half);
  else if (kmax == 8) LaunchPrefillMoeGemmWide<8>(g, jobs, items, count, half);
  else LaunchPrefillMoeGemm(g, jobs, items, count, kmax == 6, half);
}
#endif
#ifndef MODULAR_BUILD
inline
#endif
void LaunchPrefillMoeFxK(int rm, const PrefillMoe& a, int kmax) {
  if (kmax < 7) return LaunchPrefillMoeFx(rm, a, kmax == 6);
  if (rm!=6 && rm!=4 && rm!=2) { std::fprintf(stderr,"K%d MoE queue supports RM 2, 4 and 6\n",kmax); std::abort(); }
  const int lead=PrefillFxLead();
  if (kmax == kPrefillMoeK7Half) {
    if (rm==6) PrefillMoeFxKernel<6,kPrefillMoeK7Half><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,kPrefillMoeK7Half><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,kPrefillMoeK7Half><<<2048,128>>>(a,lead);
  } else if (kmax == kPrefillMoeK8Half) {
    if (rm==6) PrefillMoeFxKernel<6,kPrefillMoeK8Half><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,kPrefillMoeK8Half><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,kPrefillMoeK8Half><<<2048,128>>>(a,lead);
  } else if (kmax == kPrefillMoeK6Low) {
    if (rm==6) PrefillMoeFxKernel<6,kPrefillMoeK6Low><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,kPrefillMoeK6Low><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,kPrefillMoeK6Low><<<2048,128>>>(a,lead);
  } else if (kmax == 7) {
    if (rm==6) PrefillMoeFxKernel<6,7><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,7><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,7><<<2048,128>>>(a,lead);
  } else {
    if (rm==6) PrefillMoeFxKernel<6,8><<<2048,128>>>(a,lead);
    else if (rm==4) PrefillMoeFxKernel<4,8><<<2048,128>>>(a,lead);
    else PrefillMoeFxKernel<2,8><<<2048,128>>>(a,lead);
  }
}
#endif  // MODULAR_BUILD / MODULAR_SKIP_SHARED_GLOBALS (FX)

#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_MOE_GEMM_F32_TU)
// One wave per row: ten rounds of a wave argmax (ties to the lower expert),
// so the k-th winner has the same rank as in MoeRouteKernel, and the weights
// use the same expressions and sum order. Equal to MoeRouteKernel for rows
// with at least kTopK non-NaN logits (NaN logits are never selected).
__global__ void __launch_bounds__(256) PrefillMoeRouteWaveKernel(const float* __restrict__ logits,
    int* __restrict__ sel, float* __restrict__ wts, int R) {
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= R) return;
  const float* lg = logits + (size_t)r * (kExperts + 1);
  constexpr int kPer = kExperts / 32;
  float v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) v[j] = lg[lane + 32 * j];
#if CRUCIBLE_DEBUG_NONFINITE & 1
  bool bad = false;
  for (int j = 0; j < kPer; ++j) bad |= NanOrPosInf(v[j]);
  if (bad) FlagNonfinite(kNfPrefillRoute);
#endif
  unsigned taken = 0;
  float sl[kTopK];
  int my_sel = 0;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = 0.f;
    int bi = -1;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      // Ascending j is ascending expert index, so a strict > keeps the lower one.
      if (!(taken >> j & 1u) && v[j] == v[j] && (bi < 0 || v[j] > bv)) { bv = v[j]; bi = lane + 32 * j; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o);
      const int oi = __shfl_xor(bi, o);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (bi >= 0 && (bi & 31) == lane) taken |= 1u << (bi >> 5);
    sl[k] = bv;
    if (lane == k) my_sel = bi;
  }
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) sum += __expf(sl[k] - sl[0]);
  float mine = sl[0];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) if (lane == k) mine = sl[k];
  if (lane < kTopK) {
    // A row with fewer than kTopK non-NaN logits leaves the rest unwritten, as
    // MoeRouteKernel does, so no expert index is out of range.
    if (my_sel >= 0) sel[r * kTopK + lane] = my_sel;
    wts[r * kSlots + lane] = __expf(mine - sl[0]) / sum;
  }
  if (lane == 0) wts[r * kSlots + kTopK] = Sigmoid(lg[kExperts]);
}

// Runtime top_k + Eq. 4 per-token alpha_norm prefill router (one Wave32 per row, 1 KB LDS for sl).
__global__ void __launch_bounds__(256) PrefillMoeRouteWaveDynKernel(const float* __restrict__ logits,
    int* __restrict__ sel, float* __restrict__ wts, int R, int top_k, int alpha_norm) {
  __shared__ float s_sl[8][kMaxRuntimeMoeTopK];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + wave;
  if (r >= R) return;
  const int denom_k = alpha_norm ? kTopK : top_k;
  const int need_k = top_k > denom_k ? top_k : denom_k;
  if (top_k < 1 || need_k > kMaxRuntimeMoeTopK || need_k > kExperts) __builtin_trap();
  const float* lg = logits + (size_t)r * (kExperts + 1);
  constexpr int kPer = kExperts / 32;
  float v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) v[j] = lg[lane + 32 * j];
#if CRUCIBLE_DEBUG_NONFINITE & 1
  bool bad = false;
  for (int j = 0; j < kPer; ++j) bad |= NanOrPosInf(v[j]);
  if (bad) FlagNonfinite(kNfPrefillRoute);
#endif
  unsigned taken = 0;
  int my_sel = -1;
  for (int k = 0; k < need_k; ++k) {
    float bv = 0.f;
    int bi = -1;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (!(taken >> j & 1u) && v[j] == v[j] && (bi < 0 || v[j] > bv)) { bv = v[j]; bi = lane + 32 * j; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o);
      const int oi = __shfl_xor(bi, o);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (bi >= 0 && (bi & 31) == lane) taken |= 1u << (bi >> 5);
    if (lane == 0) s_sl[wave][k] = bv;
    if (lane == k) my_sel = bi;
  }
  __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
  __builtin_amdgcn_wave_barrier();
  const float* sl = s_sl[wave];
  float sum = 0.f;
  for (int k = 0; k < denom_k; ++k) sum += __expf(sl[k] - sl[0]);
  const int slots = top_k + 1;
  if (lane < top_k) {
    if (my_sel >= 0) sel[(size_t)r * top_k + lane] = my_sel;
    wts[(size_t)r * slots + lane] = __expf(sl[lane] - sl[0]) / sum;
  }
  if (lane == 0) wts[(size_t)r * slots + top_k] = Sigmoid(lg[kExperts]);
}

__global__ void __launch_bounds__(256) PrefillMoeMidKernel(PrefillMoe a) {
  constexpr int kMidBlocks = kMoeInter / 128;
  const int w=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
  if (w>=a.dispatch.rows*kSlots*kMidBlocks) return;
  const int p=w/kMidBlocks, blk=w%kMidBlocks;
  const bool shared=p>=a.dispatch.rows*kTopK;
  const int pair=shared ? p-a.dispatch.rows*kTopK : a.dispatch.pairs[p];
  const int e=shared ? kExperts : a.dispatch.selected[pair];
  const int r=shared ? pair : p-a.dispatch.offsets[e];
  float gv[4],uv[4],v[4];
  LinOutBlock(a.gu[e*2],r,blk,gv); LinOutBlock(a.gu[e*2+1],r,blk,uv);
  const LinJob d=a.down[e]; const int c=blk*128+lane*4;
#pragma unroll
  for (int i=0; i<4; ++i) v[i]=RoundH(RoundH(Silu(gv[i])*uv[i])*__half2float(d.suh[c+i]));
  Wht128(v);
  __half* dst=a.packed ? d.xh+PackedIndex(r,c,d.R) : d.xh+(size_t)r*kMoeInter+c;
#pragma unroll
  for (int i=0; i<4; ++i) dst[i]=__float2half(v[i]*kHadNorm);
}

__global__ void __launch_bounds__(256) PrefillMoeMidDynKernel(PrefillMoe a) {
  constexpr int kMidBlocks = kMoeInter / 128;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int tk = a.top_k, slots = tk + 1;
  if (w >= a.dispatch.rows * slots * kMidBlocks) return;
  const int p = w / kMidBlocks, blk = w % kMidBlocks;
  const bool shared = p >= a.dispatch.rows * tk;
  const int pair = shared ? p - a.dispatch.rows * tk : a.dispatch.pairs[p];
  const int e = shared ? kExperts : a.dispatch.selected[pair];
  const int r = shared ? pair : p - a.dispatch.offsets[e];
  float gv[4], uv[4], v[4];
  LinOutBlock(a.gu[e * 2], r, blk, gv);
  LinOutBlock(a.gu[e * 2 + 1], r, blk, uv);
  const LinJob d = a.down[e];
  const int c = blk * 128 + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = RoundH(RoundH(Silu(gv[i]) * uv[i]) * __half2float(d.suh[c + i]));
  Wht128(v);
  __half* dst = a.packed ? d.xh + PackedIndex(r, c, d.R) : d.xh + (size_t)r * kMoeInter + c;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * kHadNorm);
}
#endif  // !MODULAR_BUILD || MODULAR_PREFILL_MOE_GEMM_F32_TU

// LinOutBlock (S = 1) over an fp16 partial: 0 + p, then the same transform. Wht128Dpp gives Wht128's bits
// without the ds_bpermute round trips; the combine calls it with whole waves.
__device__ __forceinline__ uint2 MoeCombLoadNT64(const void* p) {
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  const U32x2 v = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
  return make_uint2(v.x, v.y);
}
__device__ __forceinline__ void LinOutBlockHalfFromWords(uint2 pw, uint2 sw, float v[4]) {
  const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&pw.x));
  const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&pw.y));
  v[0] = 0.f + p01.x;
  v[1] = 0.f + p01.y;
  v[2] = 0.f + p23.x;
  v[3] = 0.f + p23.y;
  Wht128Dpp(v);
  const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sw.x));
  const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sw.y));
  v[0] *= kHadNorm * s01.x;
  v[1] *= kHadNorm * s01.y;
  v[2] *= kHadNorm * s23.x;
  v[3] *= kHadNorm * s23.y;
}
__device__ __forceinline__ void LinOutBlockHalf(const LinJob& j, int r, int blk, float v[4]) {
  const int c0 = blk * 128 + (threadIdx.x & 31) * 4;
  const uint2 pw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(j.partial) + (size_t)r * j.O + c0);
  const uint2 sw = *reinterpret_cast<const uint2*>(&j.svh[c0]);
  LinOutBlockHalfFromWords(pw, sw, v);
}

template<bool HALF, bool UNROLL_K = true>
__device__ __forceinline__ void PrefillMoeCombineAccumNative(const PrefillMoe& a, const float* weights, int r, int blk,
                                                             int lane, float y[4], float& wt_shared) {
  y[0] = y[1] = y[2] = y[3] = 0.f;
  if constexpr (HALF) {
    // Coalesced wave-wide metadata preload + 4-deep non-temporal pd loads keep 923 MB/layer
    // of one-use pd out of MALL and hide pointer-chase + DRAM latency (bit-exact k=0..kSlots-1 order).
    const int c0 = blk * 128 + lane * 4;
    const int sel_lane = lane < kTopK ? a.dispatch.selected[r * kTopK + lane] : kExperts;
    const int inv_lane = lane < kTopK ? a.inverse[r * kTopK + lane] : r;
    const float wt_lane = lane < kSlots ? weights[r * kSlots + lane] : 0.f;
    const int off_lane = lane < kTopK ? a.dispatch.offsets[sel_lane] : 0;
    const int loc_lane = lane < kTopK ? (inv_lane - off_lane) : r;
    wt_shared = __shfl(wt_lane, kTopK);
    auto step4 = [&](int k0) {
      uint2 pw[4], sw[4];
      float wt[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = k0 + q;
        if (k < kSlots) {
          const int e = PrefillUniform(__shfl(sel_lane, k));
          const int local = PrefillUniform(__shfl(loc_lane, k));
          wt[q] = __shfl(wt_lane, k);
          const LinJob& j = a.down[e];
          pw[q] = MoeCombLoadNT64(reinterpret_cast<const __half*>(j.partial) + (size_t)local * j.O + c0);
          sw[q] = *reinterpret_cast<const uint2*>(&j.svh[c0]);
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (k0 + q < kSlots) {
          float v[4];
          LinOutBlockHalfFromWords(pw[q], sw[q], v);
#pragma unroll
          for (int i = 0; i < 4; ++i) y[i] += wt[q] * v[i];
        }
      }
    };
    if constexpr (UNROLL_K) {
      for (int k0 = 0; k0 < kSlots; k0 += 4) step4(k0);
    } else {
#pragma unroll 1
      for (int k0 = 0; k0 < kSlots; k0 += 4) step4(k0);
    }
  } else {
    wt_shared = weights[r * kSlots + kTopK];
    for (int k = 0; k < kSlots; ++k) {
      const int pair = r * kTopK + k;
      const int e = k < kTopK ? PrefillUniform(a.dispatch.selected[pair]) : kExperts;
      const int local = k < kTopK ? PrefillUniform(a.inverse[pair] - a.dispatch.offsets[e]) : r;
      float v[4];
      LinOutBlock(a.down[e], local, blk, v);
      const float weight = weights[r * kSlots + k];
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] += weight * v[i];
    }
  }
}

template<bool HALF>
__device__ __forceinline__ void PrefillMoeCombineAccumDyn(const PrefillMoe& a, const float* weights, int r, int blk,
                                                          int lane, float y[4], float& wt_shared) {
  const int tk = a.top_k, slots = tk + 1;
  y[0] = y[1] = y[2] = y[3] = 0.f;
  if constexpr (HALF) {
    if (slots <= 32) {
      const int c0 = blk * 128 + lane * 4;
      const int sel_lane = lane < tk ? a.dispatch.selected[(size_t)r * tk + lane] : kExperts;
      const int inv_lane = lane < tk ? a.inverse[(size_t)r * tk + lane] : r;
      const float wt_lane = lane < slots ? weights[(size_t)r * slots + lane] : 0.f;
      const int off_lane = lane < tk ? a.dispatch.offsets[sel_lane] : 0;
      const int loc_lane = lane < tk ? (inv_lane - off_lane) : r;
      wt_shared = __shfl(wt_lane, tk);
      for (int k0 = 0; k0 < slots; k0 += 4) {
        uint2 pw[4], sw[4];
        float wt[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int k = k0 + q;
          if (k < slots) {
            const int e = PrefillUniform(__shfl(sel_lane, k));
            const int local = PrefillUniform(__shfl(loc_lane, k));
            wt[q] = __shfl(wt_lane, k);
            const LinJob& j = a.down[e];
            pw[q] = MoeCombLoadNT64(reinterpret_cast<const __half*>(j.partial) + (size_t)local * j.O + c0);
            sw[q] = *reinterpret_cast<const uint2*>(&j.svh[c0]);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (k0 + q < slots) {
            float v[4];
            LinOutBlockHalfFromWords(pw[q], sw[q], v);
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] += wt[q] * v[i];
          }
        }
      }
      return;
    }
    wt_shared = weights[(size_t)r * slots + tk];
    for (int k = 0; k < slots; ++k) {
      const int pair = r * tk + k;
      const int e = k < tk ? PrefillUniform(a.dispatch.selected[pair]) : kExperts;
      const int local = k < tk ? PrefillUniform(a.inverse[pair] - a.dispatch.offsets[e]) : r;
      float v[4];
      LinOutBlockHalf(a.down[e], local, blk, v);
      const float weight = weights[(size_t)r * slots + k];
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] += weight * v[i];
    }
  } else {
    wt_shared = weights[(size_t)r * slots + tk];
    for (int k = 0; k < slots; ++k) {
      const int pair = r * tk + k;
      const int e = k < tk ? PrefillUniform(a.dispatch.selected[pair]) : kExperts;
      const int local = k < tk ? PrefillUniform(a.inverse[pair] - a.dispatch.offsets[e]) : r;
      float v[4];
      LinOutBlock(a.down[e], local, blk, v);
      const float weight = weights[(size_t)r * slots + k];
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] += weight * v[i];
    }
  }
}

template<bool STORE_Y, bool H_FP16>
__device__ __forceinline__ void PrefillMoeCombineStore(const float y[4], const float* post, float* H, int ldh, int r,
                                                       int c) {
  if constexpr (STORE_Y) {
#pragma unroll
    for (int i = 0; i < 4; ++i) H[(size_t)r * kHidden + c + i] = y[i];
    return;
  }
  if constexpr (H_FP16) {
    uint16_t* base = reinterpret_cast<uint16_t*>(H) + (size_t)r * ldh + c;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const float gate = post[r * kStreams + s];
      Fp16ResidualAdd4(base + s * kHidden, y, gate);
    }
    return;
  }
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const float gate = post[r * kStreams + s];
#pragma unroll
    for (int i = 0; i < 4; ++i) H[(size_t)r * ldh + s * kHidden + c + i] += gate * y[i];
  }
}

// HALF: the down projection stored pd as fp16 (approved prefill numerics).
// STORE_Y (ablation.h): store y to H as [R][kHidden]; post and ldh are unused.
// H_FP16: H is stored as FP16 uint16_t (Qwen4 bulk prefill); accumulations remain FP32 with clamped RNE store.
template<bool HALF=false, bool STORE_Y=false, bool H_FP16=false>
__global__ void __launch_bounds__(256) PrefillMoeCombineKernel(PrefillMoe a,
    const float* weights, const float* post, float* H,int ldh=kWide) {
  constexpr int kCombBlocks = kHidden / 128;
  const int w=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
  if (w>=a.dispatch.rows*kCombBlocks) return;
  const int r=w/kCombBlocks, blk=w%kCombBlocks;
  float y[4], wt_shared = 0.f;
  PrefillMoeCombineAccumNative<HALF>(a, weights, r, blk, lane, y, wt_shared);
  PrefillMoeCombineStore<STORE_Y, H_FP16>(y, post, H, ldh, r, blk * 128 + lane * 4);
}

template<bool HALF=false, bool STORE_Y=false, bool H_FP16=false>
__global__ void __launch_bounds__(256) PrefillMoeCombineDynKernel(PrefillMoe a,
    const float* weights, const float* post, float* H, int ldh = kWide) {
  constexpr int kCombBlocks = kHidden / 128;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (w >= a.dispatch.rows * kCombBlocks) return;
  const int r = w / kCombBlocks, blk = w % kCombBlocks;
  float y[4], wt_shared = 0.f;
  PrefillMoeCombineAccumDyn<HALF>(a, weights, r, blk, lane, y, wt_shared);
  PrefillMoeCombineStore<STORE_Y, H_FP16>(y, post, H, ldh, r, blk * 128 + lane * 4);
}

#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_MOE_GEMM_F32_TU)
template<bool HALF, bool STORE_Y, bool H_FP16, bool BF16_B, bool DYN>
__device__ __forceinline__ void PrefillMoeCombineLoraBody(
    PrefillMoe a, const float* weights, const float* post, float* H, int ldh,
    const float* __restrict__ lora_mid, const void* __restrict__ lora_b_t, int lora_rank) {
  __shared__ __attribute__((aligned(16))) float sB[32][128];
  const int blk = static_cast<int>(blockIdx.x);
  const int r0 = static_cast<int>(blockIdx.y) * 64;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int c0 = blk * 128;
  const int c = c0 + lane * 4;
  const int k_lds = (lora_rank < 32) ? lora_rank : 32;
  const int k_lds_vec = k_lds & ~3;
  const bool mid_vec4 = ((lora_rank & 3) == 0) && ((reinterpret_cast<uintptr_t>(lora_mid) & 15u) == 0u);

  for (int idx = tid; idx < k_lds * 32; idx += 256) {
    const int k = idx >> 5;
    const int col4 = (idx & 31) * 4;
    const size_t off = static_cast<size_t>(k) * kHidden + static_cast<size_t>(c0 + col4);
    if constexpr (BF16_B) {
      const uint2 bw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(lora_b_t) + off);
      *reinterpret_cast<float4*>(&sB[k][col4]) = make_float4(
          Bf16(static_cast<uint16_t>(bw.x & 0xFFFFu)), Bf16(static_cast<uint16_t>(bw.x >> 16)),
          Bf16(static_cast<uint16_t>(bw.y & 0xFFFFu)), Bf16(static_cast<uint16_t>(bw.y >> 16)));
    } else {
      *reinterpret_cast<float4*>(&sB[k][col4]) = *reinterpret_cast<const float4*>(static_cast<const float*>(lora_b_t) + off);
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int t = 0; t < 8; ++t) {
    const int r = r0 + t * 8 + wave;
    if (r >= a.dispatch.rows) break;
    float y[4], wt_shared = 0.f;
    if constexpr (DYN) PrefillMoeCombineAccumDyn<HALF>(a, weights, r, blk, lane, y, wt_shared);
    else PrefillMoeCombineAccumNative<HALF, false>(a, weights, r, blk, lane, y, wt_shared);

    float lora_acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int r_u = PrefillUniform(r);
    const float* __restrict__ const mid_row = lora_mid + static_cast<size_t>(r_u) * static_cast<size_t>(lora_rank);
    if (mid_vec4) {
#pragma unroll 2
      for (int k = 0; k < k_lds_vec; k += 4) {
        const float4 mv = *reinterpret_cast<const float4*>(mid_row + k);
        const float4 bv0 = *reinterpret_cast<const float4*>(&sB[k + 0][lane * 4]);
        const float4 bv1 = *reinterpret_cast<const float4*>(&sB[k + 1][lane * 4]);
        const float4 bv2 = *reinterpret_cast<const float4*>(&sB[k + 2][lane * 4]);
        const float4 bv3 = *reinterpret_cast<const float4*>(&sB[k + 3][lane * 4]);
        lora_acc[0] = __fmaf_rn(mv.x, bv0.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv.x, bv0.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv.x, bv0.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv.x, bv0.w, lora_acc[3]);
        lora_acc[0] = __fmaf_rn(mv.y, bv1.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv.y, bv1.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv.y, bv1.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv.y, bv1.w, lora_acc[3]);
        lora_acc[0] = __fmaf_rn(mv.z, bv2.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv.z, bv2.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv.z, bv2.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv.z, bv2.w, lora_acc[3]);
        lora_acc[0] = __fmaf_rn(mv.w, bv3.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv.w, bv3.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv.w, bv3.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv.w, bv3.w, lora_acc[3]);
      }
      for (int k = k_lds_vec; k < k_lds; ++k) {
        const float mv = mid_row[k];
        const float4 bv = *reinterpret_cast<const float4*>(&sB[k][lane * 4]);
        lora_acc[0] = __fmaf_rn(mv, bv.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv, bv.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv, bv.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv, bv.w, lora_acc[3]);
      }
    } else {
      for (int k = 0; k < k_lds; ++k) {
        const float mv = mid_row[k];
        const float4 bv = *reinterpret_cast<const float4*>(&sB[k][lane * 4]);
        lora_acc[0] = __fmaf_rn(mv, bv.x, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv, bv.y, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv, bv.z, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv, bv.w, lora_acc[3]);
      }
    }
    if (lora_rank > 32) {
      for (int k = k_lds; k < lora_rank; ++k) {
        const float mv = mid_row[k];
        float b0, b1, b2, b3;
        if constexpr (BF16_B) {
          const uint2 bw = *reinterpret_cast<const uint2*>(
              static_cast<const uint16_t*>(lora_b_t) + static_cast<size_t>(k) * kHidden + static_cast<size_t>(c));
          b0 = Bf16(static_cast<uint16_t>(bw.x & 0xFFFFu));
          b1 = Bf16(static_cast<uint16_t>(bw.x >> 16));
          b2 = Bf16(static_cast<uint16_t>(bw.y & 0xFFFFu));
          b3 = Bf16(static_cast<uint16_t>(bw.y >> 16));
        } else {
          const float4 bw = *reinterpret_cast<const float4*>(
              static_cast<const float*>(lora_b_t) + static_cast<size_t>(k) * kHidden + static_cast<size_t>(c));
          b0 = bw.x;
          b1 = bw.y;
          b2 = bw.z;
          b3 = bw.w;
        }
        lora_acc[0] = __fmaf_rn(mv, b0, lora_acc[0]);
        lora_acc[1] = __fmaf_rn(mv, b1, lora_acc[1]);
        lora_acc[2] = __fmaf_rn(mv, b2, lora_acc[2]);
        lora_acc[3] = __fmaf_rn(mv, b3, lora_acc[3]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmaf_rn(wt_shared, lora_acc[i], y[i]);
    PrefillMoeCombineStore<STORE_Y, H_FP16>(y, post, H, ldh, r, c);
  }
}

// Column-block-first fused MoE combine + shared_expert.down_proj PEFT LoRA: stages B_T in 16 KiB LDS once
// per 64 rows and adds wt_shared * (mid @ B_T) in FP32 before the single HC residual RMW.
template<bool HALF, bool STORE_Y, bool H_FP16, bool BF16_B>
__global__ void __launch_bounds__(256) PrefillMoeCombineLoraKernel(
    PrefillMoe a, const float* weights, const float* post, float* H, int ldh,
    const float* __restrict__ lora_mid, const void* __restrict__ lora_b_t, int lora_rank) {
  PrefillMoeCombineLoraBody<HALF, STORE_Y, H_FP16, BF16_B, false>(a, weights, post, H, ldh, lora_mid, lora_b_t,
                                                                  lora_rank);
}

template<bool HALF, bool STORE_Y, bool H_FP16, bool BF16_B>
__global__ void __launch_bounds__(256) PrefillMoeCombineDynLoraKernel(
    PrefillMoe a, const float* weights, const float* post, float* H, int ldh,
    const float* __restrict__ lora_mid, const void* __restrict__ lora_b_t, int lora_rank) {
  PrefillMoeCombineLoraBody<HALF, STORE_Y, H_FP16, BF16_B, true>(a, weights, post, H, ldh, lora_mid, lora_b_t,
                                                                 lora_rank);
}

inline void DispatchPrefillMoeCombineLora(bool half_pd, bool store_y, int R, PrefillMoe a,
                                          const float* weights, const float* post, float* H, int ldh, bool h_fp16,
                                          const float* lora_mid, const void* lora_b_t, int lora_rank,
                                          bool lora_b_bf16) {
  const dim3 grid(static_cast<unsigned>(kHidden / 128), static_cast<unsigned>((R + 63) / 64));
  auto launch = [&](auto bf16_tag) {
    constexpr bool B16 = decltype(bf16_tag)::value;
    if (a.top_k == kTopK) {
      if (store_y) {
        if (half_pd) PrefillMoeCombineLoraKernel<true, true, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineLoraKernel<false, true, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      } else if (h_fp16) {
        if (half_pd) PrefillMoeCombineLoraKernel<true, false, true, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineLoraKernel<false, false, true, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      } else {
        if (half_pd) PrefillMoeCombineLoraKernel<true, false, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineLoraKernel<false, false, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      }
    } else {
      if (store_y) {
        if (half_pd) PrefillMoeCombineDynLoraKernel<true, true, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineDynLoraKernel<false, true, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      } else if (h_fp16) {
        if (half_pd) PrefillMoeCombineDynLoraKernel<true, false, true, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineDynLoraKernel<false, false, true, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      } else {
        if (half_pd) PrefillMoeCombineDynLoraKernel<true, false, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
        else PrefillMoeCombineDynLoraKernel<false, false, false, B16><<<grid, 256>>>(a, weights, post, H, ldh, lora_mid, lora_b_t, lora_rank);
      }
    }
  };
  if (lora_b_bf16) launch(std::true_type{});
  else launch(std::false_type{});
}
#endif  // !MODULAR_BUILD || MODULAR_PREFILL_MOE_GEMM_F32_TU

#ifdef MODULAR_BUILD
void LaunchPrefillMoeRouteWaveModular(const float* logits, int* sel, float* wts, int R, int top_k = kTopK,
                                      bool alpha_norm = false);
void LaunchPrefillMoePlanModular(bool fused, bool pc, PrefillMoe a, const ExpertPtrs* experts, Lin sg, Lin su, Lin sd);
void LaunchPrefillMoeInputModular(bool packed, int R, PrefillMoe a);
void LaunchPrefillMoeMidModular(int R, PrefillMoe a);
void LaunchPrefillMoeCombineModular(bool half_pd, bool store_y, int R, PrefillMoe a,
                                    const float* weights, const float* post, float* H, int ldh,
                                    bool h_fp16 = false);
void LaunchPrefillMoeCombineLoraModular(bool half_pd, bool store_y, int R, PrefillMoe a,
                                        const float* weights, const float* post, float* H, int ldh, bool h_fp16,
                                        const float* lora_mid, const void* lora_b_t, int lora_rank,
                                        bool lora_b_bf16);
#endif
#ifdef MODULAR_PREFILL_MOE_GEMM_F32_TU
void LaunchPrefillMoeRouteWaveModular(const float* logits, int* sel, float* wts, int R, int top_k, bool alpha_norm) {
  if (top_k == kTopK) PrefillMoeRouteWaveKernel<<<(R + 7) / 8, 256>>>(logits, sel, wts, R);
  else PrefillMoeRouteWaveDynKernel<<<(R + 7) / 8, 256>>>(logits, sel, wts, R, top_k, alpha_norm ? 1 : 0);
}
void LaunchPrefillMoePlanModular(bool fused, bool pc, PrefillMoe a, const ExpertPtrs* experts, Lin sg, Lin su, Lin sd) {
  if (fused) PrefillMoeFxPlanKernel<<<1, 512>>>(a, experts, sg, su, sd, pc);
  else if (a.top_k != kTopK) PrefillMoePlanDynKernel<<<1, 512>>>(a, experts, sg, su, sd);
  else PrefillMoePlanKernel<<<1, 512>>>(a, experts, sg, su, sd);
}
void LaunchPrefillMoeInputModular(bool packed, int R, PrefillMoe a) {
  constexpr int kInBlocks = kHidden / 128;
  const int slots = a.top_k + 1;
  if (a.top_k == kTopK) {
    if (packed) PrefillMoeInputPackedKernel<<<dim3(2 * kInBlocks, (R * kSlots + 15) / 16), 256>>>(a);
    else PrefillMoeInputKernel<<<(R * kSlots * (2 * kInBlocks) + 7) / 8, 256>>>(a);
  } else {
    if (packed) PrefillMoeInputPackedDynKernel<<<dim3((R * slots + 15) / 16, 2 * kInBlocks), 256>>>(a);
    else PrefillMoeInputDynKernel<<<(R * slots * (2 * kInBlocks) + 7) / 8, 256>>>(a);
  }
}
void LaunchPrefillMoeMidModular(int R, PrefillMoe a) {
  if (a.top_k == kTopK) PrefillMoeMidKernel<<<(R * kSlots * (kMoeInter / 128) + 7) / 8, 256>>>(a);
  else PrefillMoeMidDynKernel<<<(R * (a.top_k + 1) * (kMoeInter / 128) + 7) / 8, 256>>>(a);
}
void LaunchPrefillMoeCombineModular(bool half_pd, bool store_y, int R, PrefillMoe a,
                                    const float* weights, const float* post, float* H, int ldh,
                                    bool h_fp16) {
  const int blocks = (R * (kHidden / 128) + 7) / 8;
  if (a.top_k == kTopK) {
    if (store_y) {
      if (half_pd) PrefillMoeCombineKernel<true, true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineKernel<false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
    } else if (h_fp16) {
      if (half_pd) PrefillMoeCombineKernel<true, false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineKernel<false, false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
    } else {
      if (half_pd) PrefillMoeCombineKernel<true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineKernel<false><<<blocks, 256>>>(a, weights, post, H, ldh);
    }
  } else {
    if (store_y) {
      if (half_pd) PrefillMoeCombineDynKernel<true, true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineDynKernel<false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
    } else if (h_fp16) {
      if (half_pd) PrefillMoeCombineDynKernel<true, false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineDynKernel<false, false, true><<<blocks, 256>>>(a, weights, post, H, ldh);
    } else {
      if (half_pd) PrefillMoeCombineDynKernel<true><<<blocks, 256>>>(a, weights, post, H, ldh);
      else PrefillMoeCombineDynKernel<false><<<blocks, 256>>>(a, weights, post, H, ldh);
    }
  }
}
void LaunchPrefillMoeCombineLoraModular(bool half_pd, bool store_y, int R, PrefillMoe a,
                                        const float* weights, const float* post, float* H, int ldh, bool h_fp16,
                                        const float* lora_mid, const void* lora_b_t, int lora_rank,
                                        bool lora_b_bf16) {
  DispatchPrefillMoeCombineLora(half_pd, store_y, R, a, weights, post, H, ldh, h_fp16, lora_mid, lora_b_t, lora_rank,
                                lora_b_bf16);
}
#endif
}  // namespace crucible
