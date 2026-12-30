// Batched EXL3 plans share the engine's transforms and epilogues with decode.
#pragma once
#include "exl3.h"
#include "front_order.h"
#include "prefill_items.h"
#include "prefill_half.h"
#include "kernels/exl3_gemm.h"
#include "../switches.h"
#include <algorithm>
#include <atomic>
#include <type_traits>
#include <utility>
#include <vector>

namespace crucible {
// Widest EXL3 K the prefill GEMM bodies handle. K6 (the 4.05 checkpoint) uses
// separate kernel instantiations, so K3..5 keep their register budgets.
constexpr int kPrefillMaxK = 6;
// K7 and K8 (the h6_ng8 packs) run in groups of one width through the fused dense kernel
// (PrefillGemmOutWideKernel) and the KMAX 7 and 8 MoE kernels (prefill_moe.h).
inline bool PrefillWidthSupported(int K) { return (K >= 3 && K <= kPrefillMaxK) || K == 7 || K == 8; }
// Row tiles per GEMM item: 2, 4, 8 or 16; other values fall back to 2.
inline int ParseRows(int n) { return n == 4 || n == 8 || n == 16 ? n : 2; }
template<class T> inline T* PrefillUpload(const std::vector<T>& values) {
  if (values.empty()) return nullptr;
  T* dst = nullptr;
  HIP_OK(hipMalloc(&dst, values.size()*sizeof(T)));
  try {
    HIP_OK(hipMemcpy(dst, values.data(), values.size()*sizeof(T), hipMemcpyHostToDevice));
  } catch (...) {
    HIP_OK_CLEANUP(hipFree(std::exchange(dst, nullptr)));
    throw;
  }
  return dst;
}

// Packed GEMM input [I/16][R][16]: one k block of all rows is contiguous, so a
// wave's A fragment is one 512-byte read instead of 16 row-strided reads.
__device__ __forceinline__ size_t PackedIndex(int r, int c, int R) {
  return ((size_t)(c >> 4) * R + r) * 16 + (c & 15);
}
// Input transform item w. Without a list (items == nullptr) every job has the
// same R and I, and item w is the w-th of the list that Build would write:
// jobs in order, rows in order, then 128-column blocks. A list costs 12 bytes a
// row and block (about 220 MiB in a 4096-row plan, linear in R).
__host__ __device__ inline XfItem PrefillInItem(const LinJob* jobs, const XfItem* items, int w) {
  if (items) return items[w];
  const PrefillInIndex i = PrefillInItemAt(jobs[0].R, jobs[0].I, w);
  return {i.job, i.r, i.blk};
}
#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_LINEAR_TU)
__global__ void __launch_bounds__(256) PrefillLinInPackedKernel(const LinJob* __restrict__ jobs,
    const XfItem* __restrict__ items, int n) {
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (w >= n) return;
  const int lane = threadIdx.x & 31;
  const XfItem it = PrefillInItem(jobs, items, w);
  const LinJob& j = jobs[it.job];
  const int c0 = it.blk * 128 + lane * 4;
  const float* s = j.src + (size_t)it.r * j.lds + c0;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = RoundH(RoundH(s[i]) * __half2float(j.suh[c0 + i]));
  Wht128(v);
  __half* d = j.xh + PackedIndex(it.r, c0, j.R);
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * kHadNorm);
}
// The HC mix already rounds x to fp16. Reading that half copy removes the
// wider store and reload without changing a transform's rounding boundary.
template<bool PACKED>
__global__ void __launch_bounds__(256) PrefillLinInHalfKernel(const LinJob* __restrict__ jobs,
    const XfItem* __restrict__ items, int n, const __half* __restrict__ source) {
  const int w=blockIdx.x*8+(threadIdx.x>>5);
  if (w>=n) return;
  const XfItem it=PrefillInItem(jobs,items,w); const LinJob& j=jobs[it.job];
  const int c=it.blk*128+(threadIdx.x&31)*4;
  const __half* src=source+(size_t)it.r*j.lds+c;
  float v[4];
#pragma unroll
  for (int i=0;i<4;++i) v[i]=RoundH(__half2float(src[i])*__half2float(j.suh[c+i]));
  Wht128(v);
  __half* dst=j.xh+(PACKED ? PackedIndex(it.r,c,j.R) : (size_t)it.r*j.I+c);
#pragma unroll
  for (int i=0;i<4;++i) dst[i]=__float2half(v[i]*kHadNorm);
}

// PrefillLinInHalfKernel<true> for a group whose jobs share R, I and the
// source (no item list): one wave per row and 128-column block reads the
// fp16 source once and writes the transform of every job. The job-major
// kernel reads the source once per job (the whole source does not stay in
// the MALL between the passes). Same arithmetic per element: bitwise equal
// (bench/dense_next.hip R8192: 2 jobs 924 -> 773 us, 4 jobs 1,749 -> 1,610 us).
__global__ void __launch_bounds__(256) PrefillLinInHalfJobsKernel(const LinJob* __restrict__ jobs,
    int njobs,int n,const __half* __restrict__ source) {
  const int w=blockIdx.x*8+(threadIdx.x>>5);
  if (w>=n) return;
  const LinJob& j0=jobs[0];
  const int blocks=j0.I/128, r=w/blocks, blk=w-r*blocks;
  const int c=blk*128+(threadIdx.x&31)*4;
  const __half* src=source+(size_t)r*j0.lds+c;
  float s[4];
#pragma unroll
  for (int i=0;i<4;++i) s[i]=__half2float(src[i]);
  for (int jj=0;jj<njobs;++jj) {
    const LinJob& j=jobs[jj];
    float v[4];
#pragma unroll
    for (int i=0;i<4;++i) v[i]=RoundH(s[i]*__half2float(j.suh[c+i]));
    Wht128Dpp(v);  // Wht128's bits; whole waves only (the w test is per wave)
    __half* dst=j.xh+PackedIndex(r,c,j.R);
#pragma unroll
    for (int i=0;i<4;++i) dst[i]=__float2half(v[i]*kHadNorm);
  }
}

// Repacks a row-major [R][I] fp16 input that another kernel wrote (I % 128
// == 0). A wave moves 4 rows x 8 column groups: it reads 256-byte runs of
// each row and writes whole 128-byte lines of the packed layout. The old
// row-strided order ran at about 10 GB/s at R4096.
__host__ __device__ inline int PackRowsThreads(int R, int I) { return (R + 3) / 4 * (I / 128) * 32; }
__global__ void __launch_bounds__(256) PrefillPackRowsKernel(const __half* src, __half* dst,
                                                            int R, int I) {
  const int g = blockIdx.x * 256 + threadIdx.x;
  if (g >= PackRowsThreads(R, I)) return;
  const int run = g >> 5, groups = I / 128;
  const int r = run / groups * 4 + (g & 3), a = run % groups * 8 + (g >> 2 & 7);
  if (r >= R) return;
  const uint4* p = reinterpret_cast<const uint4*>(src + (size_t)r * I + a * 16);
  uint4* q = reinterpret_cast<uint4*>(dst + ((size_t)a * R + r) * 16);
  q[0] = p[0]; q[1] = p[1];
}
#endif  // !MODULAR_BUILD || MODULAR_PREFILL_LINEAR_TU

#ifdef MODULAR_BUILD
void LaunchPrefillLinInPackedModular(const LinJob* jobs, const XfItem* items, int n, hipStream_t stream = nullptr);
void LaunchPrefillLinInHalfModular(bool packed, const LinJob* jobs, const XfItem* items, int n, const __half* source);
void LaunchPrefillLinInHalfJobsModular(const LinJob* jobs, int njobs, int n, const __half* source);
void LaunchPrefillPackRowsModular(const __half* src, __half* dst, int R, int I);
#endif
#ifdef MODULAR_PREFILL_LINEAR_TU
void LaunchPrefillLinInPackedModular(const LinJob* jobs, const XfItem* items, int n, hipStream_t stream) {
  PrefillLinInPackedKernel<<<(n + 7) / 8, 256, 0, stream>>>(jobs, items, n);
}
void LaunchPrefillLinInHalfModular(bool packed, const LinJob* jobs, const XfItem* items, int n, const __half* source) {
  if (packed) PrefillLinInHalfKernel<true><<<(n + 7) / 8, 256>>>(jobs, items, n, source);
  else PrefillLinInHalfKernel<false><<<(n + 7) / 8, 256>>>(jobs, items, n, source);
}
void LaunchPrefillLinInHalfJobsModular(const LinJob* jobs, int njobs, int n, const __half* source) {
  PrefillLinInHalfJobsKernel<<<(n + 7) / 8, 256>>>(jobs, njobs, n, source);
}
void LaunchPrefillPackRowsModular(const __half* src, __half* dst, int R, int I) {
  PrefillPackRowsKernel<<<(PackRowsThreads(R, I) + 255) / 256, 256>>>(src, dst, R, I);
}
#endif

// GEMM item shape: row tiles per item and the activation layout.
struct PrefillGemmShape {
  int rm = 2;
  bool packed = false;
};
#if defined(MODULAR_BUILD) && !defined(MODULAR_PREFILL_LINEAR_TU)
void LaunchPrefillGemm(PrefillGemmShape g, const Exl3GemmJob* jobs,
                       const Exl3GemmItem* items, int count);
#elif !defined(MODULAR_SKIP_SHARED_GLOBALS) || defined(MODULAR_PREFILL_LINEAR_TU)
#ifndef MODULAR_BUILD
inline
#endif
void LaunchPrefillGemm(PrefillGemmShape g, const Exl3GemmJob* jobs,
                       const Exl3GemmItem* items, int count) {
  // exl3-gemm's measured dense choice: packed, register A order, no skips.
  if (g.packed) {
    if (g.rm == 16) Exl3GemmKernel<16,true,false,1,true,true,false,false><<<count,128>>>(jobs,items,count);
    else if (g.rm == 8) Exl3GemmKernel<8,true,false,1,true,true,false,false><<<count,128>>>(jobs,items,count);
    else if (g.rm == 4) Exl3GemmKernel<4,true,false,1,true,true,false,false><<<count,128>>>(jobs,items,count);
    else Exl3GemmKernel<2,true,false,1,true,true,false,false><<<count,128>>>(jobs,items,count);
    return;
  }
  if (g.rm == 16) Exl3GemmKernel<16,true,false,1,false,false,true><<<count,128>>>(jobs,items,count);
  else if (g.rm == 8) Exl3GemmKernel<8,true,false,1,false,false,true><<<count,128>>>(jobs,items,count);
  else if (g.rm == 4) Exl3GemmKernel<4,true,false,1,false,false,true><<<count,128>>>(jobs,items,count);
  else Exl3GemmKernel<2,true,false,1,false><<<count,128>>>(jobs,items,count);
}
#endif  // MODULAR_BUILD / MODULAR_SKIP_SHARED_GLOBALS

// k-step walk over the tiles of one column block in the front order
// (front_order.h, split S): FrontTile(b, a) = base(a) + Col(b). base walks
// tile f in a chunk, then chunk row q (S * B/8 chunks apart), then split s,
// all in scalar registers.
struct PrefillTileWalk {
  int base = 0, f = 0, q = 0, s = 0, chunks = 0, jump = 0, split = 0;
  __device__ explicit PrefillTileWalk(const Exl3GemmJob& j) {
    const int A = j.I / 16, groups = j.O / 16 / kFrontCols;
    chunks = j.front_s > 0 ? A / j.front_s / kFrontTiles : 0;
    split = groups * kFrontCols * kFrontTiles;
    jump = j.front_s * split;
  }
  __device__ static int Col(int b) {
    return (b / kFrontCols) * kFrontCols * kFrontTiles + (b % kFrontCols) * kFrontTiles;
  }
  // Past the last tile base points at the next split or past the matrix;
  // those prefetches are unused and out-of-range loads return 0.
  __device__ void Next() {
    if (++f < kFrontTiles) { ++base; return; }
    f = 0;
    if (++q < chunks) { base += jump - (kFrontTiles - 1); return; }
    q = 0; ++s; base = s * split;
  }
};

// Packed GEMM body: NB column tiles per wave, so each A fragment feeds NB
// WMMAs, and the A loads of a k step are issued before its trellis decode,
// which then hides their latency. Each output tile sees the same WMMA
// sequence as in Exl3GemmBody, so results are bitwise equal. Row tiles past
// M are skipped. S must be 1. With keep, the accumulators go to keep[n * RM
// + r] instead of partial. HALF_OUT stores the partial as fp16 (round to
// nearest even; magnitudes above 65504 saturate, NaN stays NaN). FRONT reads
// tiles in the front order (j.front_s > 0); the WMMA sequence is the same, so
// the results are bitwise equal. COPY > 0 only makes a separate instantiation (the same code): see
// PrefillMoeGemmBody.
template<int K,int RM,int NB,bool EARLY_A=true,bool SKIP=true,bool ORDER=SKIP,bool HALF_OUT=false,bool FRONT=false,int COPY=0,
         int WeightAux=kCacheDefault, class Columns=std::nullptr_t> __device__ __forceinline__ void PrefillWideBody(const Exl3GemmJob& j,
    const Exl3GemmItem& it, uint32_t* ws, GemmF8* keep=nullptr, Columns columns=nullptr) {
  constexpr bool packet_order = !std::is_same_v<Columns, std::nullptr_t>;
  static_assert(!FRONT || !packet_order);
  constexpr int T=TileDwords(K);
  const int lane=threadIdx.x&31, wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>5);
  const int b=it.b0+wave*NB;
  if (b*16>=j.O) return;
  const int A=j.I/16;
  const LaneWindow<K> win(lane);
  __amdgpu_buffer_rsrc_t rs[NB];
#pragma unroll
  for (int n=0; n<NB; ++n) {
    if constexpr (packet_order) {
      const size_t col=columns.base+n*columns.column_step;
      rs[n]=StreamRsrc(j.tiles+col*T,columns.Extent(A)*T*4);
    } else if constexpr (FRONT) {
      const size_t col=PrefillTileWalk::Col(b+n), total=(size_t)A*(j.O/16);
      rs[n]=StreamRsrc(j.tiles+col*T,(uint32_t)((total-col)*T*4));
    } else {
      rs[n]=StreamRsrc(j.tiles+(size_t)(b+n)*A*T,A*T*4);
    }
  }
  PrefillTileWalk walk(j);
  GemmF8 acc[NB][RM]={};
  const uint32_t xbytes=(uint32_t)j.Xrows*j.I*2;
  const auto xrs=StreamRsrc(reinterpret_cast<const uint32_t*>(j.x),xbytes);
  const int astep=j.Xrows*32;
  uint32_t xo[RM];
#pragma unroll
  for (int r=0; r<RM; ++r) {
    const int row=it.m0+r*16+(lane&15);
    xo[r]=row<j.M ? (uint32_t)row*32 : xbytes;
  }
  uint32_t* w=ws+wave*kGemmWaveWords;
  const int o0=win.d0*4, o1=((win.d0+1)%T)*4, o2=((win.d0+2)%T)*4;
  uint32_t raw[NB][3];
#pragma unroll
  for (int n=0; n<NB; ++n) {
    raw[n][0]=__builtin_amdgcn_raw_buffer_load_b32(rs[n],o0,0,WeightAux);
    raw[n][1]=__builtin_amdgcn_raw_buffer_load_b32(rs[n],o1,0,WeightAux);
    raw[n][2]=K>=5 ? __builtin_amdgcn_raw_buffer_load_b32(rs[n],o2,0,WeightAux) : 0;
  }
  for (int a=0; a<A; ++a) {
    GemmH16 afr[RM];
    auto load_a=[&] {
#pragma unroll
      for (int r=0; r<RM; ++r) {
        if (SKIP && it.m0+r*16>=j.M) break;
        afr[r]=GemmAFragment<false>(xrs,xo[r],a,nullptr,0,astep);
      }
      // Keeps the A loads ahead of the weight refills (and, with EARLY_A, the
      // decode). Dense full tiles schedule better without it.
      if constexpr (ORDER) asm volatile("" ::: "memory");
    };
    if constexpr (EARLY_A) load_a();
    int next=(a+1)*T*4;
    if constexpr (FRONT) { walk.Next(); next=walk.base*T*4; }
    if constexpr (packet_order) next=columns.Offset(a+1)*T*4;
    GemmH16 bfs[EARLY_A ? 1 : NB];
    if constexpr (!EARLY_A) {
      // Exl3GemmBody's order: decode and exchange first, then A, then refill.
      uint32_t wv[NB][3];
#pragma unroll
      for (int n=0; n<NB; ++n) {
        wv[n][0]=raw[n][0]; wv[n][1]=raw[n][1]; wv[n][2]=raw[n][2];
        __half2 p[4];
        DecodeLane<K,kMulTrue16>(wv[n][0],wv[n][1],wv[n][2],win.shift,p);
        bfs[n]=GemmBFragment<true>(p,w,lane);
      }
      load_a();
    }
#pragma unroll
    for (int n=0; n<NB; ++n) {
      const uint32_t w0=raw[n][0], w1=raw[n][1], w2=raw[n][2];
      raw[n][0]=__builtin_amdgcn_raw_buffer_load_b32(rs[n],o0+next,0,WeightAux);
      raw[n][1]=__builtin_amdgcn_raw_buffer_load_b32(rs[n],o1+next,0,WeightAux);
      if constexpr (K>=5) raw[n][2]=__builtin_amdgcn_raw_buffer_load_b32(rs[n],o2+next,0,WeightAux);
      GemmH16 bf;
      if constexpr (EARLY_A) {
        __half2 p[4];
        DecodeLane<K,kMulTrue16>(w0,w1,w2,win.shift,p);
        bf=GemmBFragment<true>(p,w,lane);
      } else {
        bf=bfs[n];
      }
#pragma unroll
      for (int r=0; r<RM; ++r) {
        if (SKIP && it.m0+r*16>=j.M) break;
        acc[n][r]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r],bf,acc[n][r]);
      }
    }
  }
  if (keep) {
#pragma unroll
    for (int n=0; n<NB; ++n)
#pragma unroll
      for (int r=0; r<RM; ++r) keep[n*RM+r]=acc[n][r];
    return;
  }
  constexpr uint32_t kOutBytes=HALF_OUT ? 2 : 4;
  const auto ps=StreamRsrc(reinterpret_cast<const uint32_t*>(j.partial),(uint32_t)j.M*j.O*kOutBytes);
#pragma unroll
  for (int n=0; n<NB; ++n) {
    const uint32_t po=((uint32_t)(it.m0+lane/16)*j.O+(b+n)*16+(lane&15))*kOutBytes;
#pragma unroll
    for (int r=0; r<RM; ++r) {
      if (SKIP && it.m0+r*16>=j.M) break;
#pragma unroll
      for (int z=0; z<8; ++z) {
        if constexpr (HALF_OUT) {
          const float v=acc[n][r][z];
          const __half h=__float2half(fabsf(v)>65504.f ? copysignf(65504.f,v) : v);
          __builtin_amdgcn_raw_buffer_store_b16(__half_as_ushort(h),ps,
                                                po+(uint32_t)(r*16+2*z)*j.O*2,0,0);
        } else {
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(acc[n][r][z]),ps,
                                                po+(uint32_t)(r*16+2*z)*j.O*4,0,0);
        }
      }
    }
  }
}

// Packed dense GEMM with the output transform fused. A block owns 128 output
// columns (8 / NB waves of NB column tiles; NB = 2 with early A loads is about
// 5 percent faster at 4K), so after the k loop it stages each 16-row tile in LDS
// and runs LinOutBlock's arithmetic (S = 1) on whole 128-column blocks: the
// fp32 partial never goes to memory. Results are bitwise equal to the GEMM
// plus LinOutKernel. Needs O % 128 == 0 (PrefillLinear::Build checks it).
constexpr int kFusedWaves = 8, kFusedPad = 16 * kFusedWaves + 4;
static_assert(16 * kFusedWaves == kPrefillFusedOutAlign, "fusable output alignment (prefill_items.h)");
// NB column tiles per wave (PrefillWideBody), 8 / NB waves per block.
// K6 instantiations take only K6 jobs: a K6 branch next to K3..5 makes the
// K3..5 code spill (544 B scratch at RM8 NB2).
// EPI (at most one): a caller-supplied epilogue for one group (the GDN input
// projection, an earlier change). It runs after the block has stored its rows, with
// Run(dst, ldd, first row, end row, first column). With no EPI the kernel is
// the shared dense kernel.
template <int Rows, int NB, bool EARLY, bool K6, bool FRONT, class... EPI>
__device__ __forceinline__ void PrefillGemmOutRows(const LinJob* __restrict__ lin, const Exl3GemmJob& j,
                                                   const Exl3GemmItem& it, float* stage) {
  constexpr int RM = Rows == 16 ? 8 : Rows;
  constexpr int kWaves = kFusedWaves / NB;
  uint32_t* ws = reinterpret_cast<uint32_t*>(stage);
  GemmF8 acc[NB * RM];
  if constexpr (K6) PrefillWideBody<6,RM,NB,EARLY,false,false,false,FRONT>(j,it,ws,acc);
  else if (j.K == 3) PrefillWideBody<3,RM,NB,EARLY,false,false,false,FRONT>(j,it,ws,acc);
  else if (j.K == 4) PrefillWideBody<4,RM,NB,EARLY,false,false,false,FRONT>(j,it,ws,acc);
  else PrefillWideBody<5,RM,NB,EARLY,false,false,false,FRONT>(j,it,ws,acc);
  // Load by value after PrefillWideBody so L does not add SGPR pressure to the GEMM loop or reload across L.dst stores.
  const LinJob L = lin[it.job];
  if constexpr (sizeof...(EPI) > 0 || Rows > 8) {
    if (L.epi == kEpiResidualFp16) __builtin_trap();
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = it.b0 * 16 + lane * 4;
  float svh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) svh[i] = __half2float(L.svh[c + i]);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row0 = it.m0 + r * 16;
    if (row0 >= j.M) break;
    __syncthreads();  // B exchanges and earlier readers are done with stage
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * NB + nb) * 16 + (lane & 15)] = acc[nb * RM + r][z];
    __syncthreads();
#ifdef QWEN4_MODEL_TARGET
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int h = 0; h < 16 / kWaves; ++h) {
      const int lr = wave * (16 / kWaves) + h, row = row0 + lr;
      if (row >= j.M) break;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.f + stage[lr * kFusedPad + lane * 4 + i];
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= kHadNorm * svh[i];
      if (L.epi == kEpiStore) {
        float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = v[i];
      }
      else if (sizeof...(EPI) == 0 && Rows <= 8 && L.epi == kEpiResidualFp16) {
        uint16_t* base = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * (L.ldd ? L.ldd : kWide) + c;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          Fp16ResidualAdd4(base + s * kHidden, v, g);
        }
      }
      else {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          float* d = L.dst + (size_t)row * (L.ldd ? L.ldd : kWide) + s * kHidden + c;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] += g * v[i];
        }
      }
    }
  }
}

template <int RM, int NB, bool EARLY, bool K6 = false, bool FRONT = false, class... EPI>
__global__ void __launch_bounds__(32 * kFusedWaves / NB) PrefillGemmOutKernel(const LinJob* __restrict__ lin,
    const Exl3GemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items, int n, EPI... epi) {
  static_assert(sizeof...(EPI) <= 1);
  constexpr int kWaves = kFusedWaves / NB;
  static_assert(kWaves * kGemmWaveWords <= 16 * kFusedPad);
  __shared__ float stage[16 * kFusedPad];
  if ((int)blockIdx.x >= n) return;
  const Exl3GemmItem it = items[blockIdx.x];
  const Exl3GemmJob j = jobs[it.job];
  // RM16 needs 256 accumulators per lane before any operands. Reuse the same LDS and registers
  // for two RM8 strips, but keep one epilogue so the convolution history crosses the strip boundary.
  if constexpr (RM == 16) {
    constexpr int strip_rows = 8 * 16;
#pragma unroll 1
    for (int r = 0; r < RM * 16; r += strip_rows) {
      Exl3GemmItem part = it;
      part.m0 += r;
      if (part.m0 >= j.M) break;
      if (r) __syncthreads();  // finish the previous strip's LDS reads before the next weight exchange
      PrefillGemmOutRows<RM, NB, EARLY, K6, FRONT, EPI...>(lin, j, part, stage);
    }
  } else {
    PrefillGemmOutRows<RM, NB, EARLY, K6, FRONT, EPI...>(lin, j, it, stage);
  }
  if constexpr (sizeof...(EPI) == 1) {
    static_assert(NB == 2, "GdnPrepEpi is built and tested with NB 2 only");
    __syncthreads();  // the block's stores are visible to the whole block
    const LinJob L = lin[it.job];
    (epi.Run(L.dst, L.ldd, it.m0, min(it.m0 + RM * 16, j.M), it.b0 * 16), ...);
  }
}

// PrefillGemmOutKernel for groups whose jobs all have the width KW (7 or 8, the h6_ng8 packs); one
// width per instantiation, as for K6. A copy of PrefillGemmOutKernel, not a shared inline store
// function: that refactor changed the code of the train 23 kernels (isa_same).
template <int RM, int NB, bool EARLY, int KW, bool FRONT = false, int WeightAux = kCacheDefault, class... EPI>
__global__ void __launch_bounds__(32 * kFusedWaves / NB) PrefillGemmOutWideKernel(const LinJob* __restrict__ lin,
    const Exl3GemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items, int n, EPI... epi) {
  static_assert(sizeof...(EPI) <= 1 && (KW == 7 || KW == 8));
  constexpr int kWaves = kFusedWaves / NB;
  static_assert(kWaves * kGemmWaveWords <= 16 * kFusedPad);
  __shared__ float stage[16 * kFusedPad];
  if ((int)blockIdx.x >= n) return;
  const Exl3GemmItem it = items[blockIdx.x];
  const Exl3GemmJob j = jobs[it.job];
  uint32_t* ws = reinterpret_cast<uint32_t*>(stage);
  GemmF8 acc[NB * RM];
  PrefillWideBody<KW,RM,NB,EARLY,false,false,false,FRONT,0,WeightAux>(j,it,ws,acc);
  // Load by value after PrefillWideBody so L does not add SGPR pressure to the GEMM loop or reload across L.dst stores.
  const LinJob L = lin[it.job];
  if constexpr (sizeof...(EPI) > 0 || RM > 8) {
    if (L.epi == kEpiResidualFp16) __builtin_trap();
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = it.b0 * 16 + lane * 4;
  float svh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) svh[i] = __half2float(L.svh[c + i]);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row0 = it.m0 + r * 16;
    if (row0 >= j.M) break;
    __syncthreads();  // B exchanges and earlier readers are done with stage
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(2 * z + (lane >> 4)) * kFusedPad + (wave * NB + nb) * 16 + (lane & 15)] = acc[nb * RM + r][z];
    __syncthreads();
#ifdef QWEN4_MODEL_TARGET
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int h = 0; h < 16 / kWaves; ++h) {
      const int lr = wave * (16 / kWaves) + h, row = row0 + lr;
      if (row >= j.M) break;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.f + stage[lr * kFusedPad + lane * 4 + i];
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= kHadNorm * svh[i];
      if (L.epi == kEpiStore) {
        float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = v[i];
      }
      else if (sizeof...(EPI) == 0 && RM <= 8 && L.epi == kEpiResidualFp16) {
        uint16_t* base = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * (L.ldd ? L.ldd : kWide) + c;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          Fp16ResidualAdd4(base + s * kHidden, v, g);
        }
      }
      else {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          float* d = L.dst + (size_t)row * (L.ldd ? L.ldd : kWide) + s * kHidden + c;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] += g * v[i];
        }
      }
    }
  }
  if constexpr (sizeof...(EPI) == 1) {
    static_assert(NB == 2, "GdnPrepEpi is built and tested with NB 2 only");
    __syncthreads();  // the block's stores are visible to the whole block
    (epi.Run(L.dst, L.ldd, it.m0, min(it.m0 + RM * 16, j.M), it.b0 * 16), ...);
  }
}

#if defined(QWEN4_MODEL_TARGET) && (!defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_LINEAR_TU))
// 8-wave (NB=1), 4-tile front-order chunked K6 WMMA body with non-temporal weight loads (CACHE=4).
// Exploits kFrontTiles == 4 contiguity so PrefillTileWalk runs once per 4 K-steps and 4 tiles stay
// in flight (raw[4][3]), avoiding Clang 24's loop-edge vmcnt(0) drain. Bitwise equal to PrefillWideBody.
template <int RM>
__device__ __forceinline__ void VerifyWmmaK6FrontBody(const Exl3GemmJob& j, const Exl3GemmItem& it,
                                                      uint32_t* ws, GemmF8* keep) {
  constexpr int K = 6;
  constexpr int T = TileDwords(K);  // 48
  constexpr int kTileBytes = T * 4;
  constexpr int kCacheNT = kCacheSlcDlc;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = it.b0 + wave;
  if (b * 16 >= j.O) return;
  const int A = j.I / 16, B = j.O / 16;
  const LaneWindow<K> win(lane);
  const size_t col = PrefillTileWalk::Col(b), total = (size_t)A * B;
  const __amdgpu_buffer_rsrc_t rs = StreamRsrc(j.tiles + col * T, (uint32_t)((total - col) * kTileBytes));
  const int groups = B / kFrontCols;
  const int chunks_per_s = A / j.front_s / kFrontTiles;
  const int split_tiles = groups * kFrontCols * kFrontTiles;
  const int jump_tiles = j.front_s * split_tiles;
  const int total_chunks = A / kFrontTiles;

  GemmF8 acc[RM] = {};
  const uint32_t xbytes = (uint32_t)j.Xrows * j.I * 2;
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.x), xbytes);
  const int astep = j.Xrows * 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = it.m0 + r * 16 + (lane & 15);
    xo[r] = row < j.M ? (uint32_t)row * 32 : xbytes;
  }
  uint32_t* w = ws + wave * kGemmWaveWords;
  const int o0 = win.d0 * 4, o1 = ((win.d0 + 1) % T) * 4, o2 = ((win.d0 + 2) % T) * 4;

  uint32_t raw[kFrontTiles][3];
#pragma unroll
  for (int f = 0; f < kFrontTiles; ++f) {
    raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + f * kTileBytes, 0, kCacheNT);
    raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + f * kTileBytes, 0, kCacheNT);
    raw[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2 + f * kTileBytes, 0, kCacheNT);
  }
  int s = 0, q = 0, base_tile = 0;
#pragma unroll 1
  for (int ck = 0; ck < total_chunks; ++ck) {
    int next_so = 0x40000000;
    if (ck + 1 < total_chunks) {
      if (++q < chunks_per_s) {
        base_tile += jump_tiles;
      } else {
        q = 0;
        ++s;
        base_tile = s * split_tiles;
      }
      next_so = base_tile * kTileBytes;
    }
#pragma unroll
    for (int f = 0; f < kFrontTiles; ++f) {
      const int a = ck * kFrontTiles + f;
      GemmH16 afr[RM];
#pragma unroll
      for (int r = 0; r < RM; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
      const uint32_t w0 = raw[f][0], w1 = raw[f][1], w2 = raw[f][2];
      __half2 p[4];
      DecodeLane<K, kMulTrue16>(w0, w1, w2, win.shift, p);
      raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + f * kTileBytes, next_so, kCacheNT);
      raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + f * kTileBytes, next_so, kCacheNT);
      raw[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2 + f * kTileBytes, next_so, kCacheNT);
      const GemmH16 bf = GemmBFragment<true>(p, w, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[r]);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) keep[r] = acc[r];
}

template <int RM>
__global__ void __launch_bounds__(256) VerifyWmmaK6FrontKernel(
    const LinJob* __restrict__ lin, const Exl3GemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items,
    int n) {
  static_assert(kFusedWaves * kGemmWaveWords <= 16 * kFusedPad);
  __shared__ float stage[16 * kFusedPad];
  if ((int)blockIdx.x >= n) return;
  const Exl3GemmItem it = items[blockIdx.x];
  const Exl3GemmJob j = jobs[it.job];
  uint32_t* ws = reinterpret_cast<uint32_t*>(stage);
  GemmF8 acc[RM];
  VerifyWmmaK6FrontBody<RM>(j, it, ws, acc);
  const LinJob L = lin[it.job];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = it.b0 * 16 + lane * 4;
  float svh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) svh[i] = __half2float(L.svh[c + i]);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row0 = it.m0 + r * 16;
    if (row0 >= j.M) break;
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z)
      stage[(2 * z + (lane >> 4)) * kFusedPad + wave * 16 + (lane & 15)] = acc[r][z];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lr = wave * 2 + h, row = row0 + lr;
      if (row >= j.M) break;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.f + stage[lr * kFusedPad + lane * 4 + i];
      Wht128Dpp(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= kHadNorm * svh[i];
      if (L.epi == kEpiStore) {
        float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = v[i];
      } else if (L.epi == kEpiResidualFp16) {
        uint16_t* base = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * (L.ldd ? L.ldd : kWide) + c;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          Fp16ResidualAdd4(base + s * kHidden, v, g);
        }
      } else {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float g = L.aux[row * kStreams + s];
          float* d = L.dst + (size_t)row * (L.ldd ? L.ldd : kWide) + s * kHidden + c;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] += g * v[i];
        }
      }
    }
  }
}

#endif

#if !defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_LINEAR_TU)
// Split-K front-order K5..K8 WMMA output projection for row-major j.xh (G.a_out at R = 17..32):
// launches dim3(O / 128, S) blocks of 8 waves (NB=1), streams weights with CACHE=4 and 4-tile
// prefetch, writes j.partial, and fuses the deterministic Wht128 + residual epilogue on the last split.
template <int K>
__global__ void __launch_bounds__(256) VerifyWmmaOutSplitKernel(const LinJob* __restrict__ jobs, int actual_R) {
  static_assert(K >= 5 && K <= 8, "VerifyWmmaOutSplitKernel supports K in 5..8");
  constexpr int T = TileDwords(K);
  constexpr int kTileBytes = T * 4;
  constexpr int kCacheNT = kCacheSlcDlc;
  constexpr int RM = 2;
  __shared__ uint32_t ws[kFusedWaves * kGemmWaveWords];
  __shared__ int last;
  const int col_blk = blockIdx.x;
  const int split_id = blockIdx.y;
  const LinJob j = jobs[0];
  if (col_blk == 0 && split_id == 0 && threadIdx.x == 0) PublishWeights(j.tiles);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = col_blk * 8 + wave;
  const int A = j.I / 16, B = j.O / 16;
  const int span = A / j.S;
  const int chunks = span / kFrontTiles;
  const int groups = B / kFrontCols;
  const int split_tiles = groups * kFrontCols * kFrontTiles;
  const int jump_tiles = j.S * split_tiles;
  const size_t base0 = (size_t)PrefillTileWalk::Col(b) + (size_t)split_id * split_tiles;
  const size_t total = (size_t)A * B;
  const __amdgpu_buffer_rsrc_t rs = StreamRsrc(j.tiles + base0 * T, (uint32_t)((total - base0) * kTileBytes));
  const LaneWindow<K> win(lane);

  const uint32_t xbytes = (uint32_t)actual_R * j.I * 2;
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.xh), xbytes);
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = row < actual_R ? (uint32_t)row * j.I * 2 : xbytes;
  }
  uint32_t* w = ws + wave * kGemmWaveWords;
  const int o0 = win.d0 * 4, o1 = ((win.d0 + 1) % T) * 4, o2 = ((win.d0 + 2) % T) * 4;

  uint32_t raw[kFrontTiles][3];
#pragma unroll
  for (int f = 0; f < kFrontTiles; ++f) {
    raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + f * kTileBytes, 0, kCacheNT);
    raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + f * kTileBytes, 0, kCacheNT);
    raw[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2 + f * kTileBytes, 0, kCacheNT);
  }
  GemmF8 acc[RM] = {};
  const int a_start = split_id * span;
#pragma unroll 1
  for (int q = 0; q < chunks; ++q) {
    const int next_so = (q + 1 < chunks) ? (q + 1) * jump_tiles * kTileBytes : 0x40000000;
#pragma unroll
    for (int f = 0; f < kFrontTiles; ++f) {
      const int a = a_start + q * kFrontTiles + f;
      GemmH16 afr[RM];
#pragma unroll
      for (int r = 0; r < RM; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, 32);
      const uint32_t w0 = raw[f][0], w1 = raw[f][1], w2 = raw[f][2];
      __half2 p[4];
      DecodeLane<K, kMulTrue16>(w0, w1, w2, win.shift, p);
      raw[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0 + f * kTileBytes, next_so, kCacheNT);
      raw[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1 + f * kTileBytes, next_so, kCacheNT);
      raw[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2 + f * kTileBytes, next_so, kCacheNT);
      const GemmH16 bf = GemmBFragment<true>(p, w, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[r]);
      __builtin_amdgcn_sched_barrier(0);
    }
  }

  float* p_split = j.partial + (size_t)split_id * j.R * j.O + b * 16 + (lane & 15);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = r * 16 + 2 * z + (lane >> 4);
      if (row < actual_R) p_split[(size_t)row * j.O] = acc[r][z];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    bool l = j.S == 1;
    if (!l) {
      l = __hip_atomic_fetch_add(j.done + col_blk, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
          unsigned(j.S - 1);
      if (l) __hip_atomic_store(j.done + col_blk, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    last = l;
  }
  __syncthreads();
  if (last) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    for (int r = wave; r < actual_R; r += 8) LinWriteBlock(j, r, col_blk);
  }
}

inline void LaunchVerifyWmmaOutSplit(int K, const LinJob* jobs, int actual_R, int col_blocks, int splits,
                                     hipStream_t stream = nullptr) {
  const dim3 grid(col_blocks, splits);
  switch (K) {
    case 5: VerifyWmmaOutSplitKernel<5><<<grid, 256, 0, stream>>>(jobs, actual_R); return;
    case 6: VerifyWmmaOutSplitKernel<6><<<grid, 256, 0, stream>>>(jobs, actual_R); return;
    case 7: VerifyWmmaOutSplitKernel<7><<<grid, 256, 0, stream>>>(jobs, actual_R); return;
    case 8: VerifyWmmaOutSplitKernel<8><<<grid, 256, 0, stream>>>(jobs, actual_R); return;
    default:
      std::fprintf(stderr, "internal error: VerifyWmmaOutSplit unsupported K=%d\n", K);
      std::abort();
  }
}
#endif

// front: every job of the group has front-order tiles (default body only).
template <class... EPI>
inline void LaunchPrefillGemmOut(int rm, const LinJob* lin, const Exl3GemmJob* jobs,
                                 const Exl3GemmItem* items, int count, bool k6 = false, bool front = false,
                                 const EPI&... epi) {
  if (k6) {
#if defined(QWEN4_MODEL_TARGET) && (!defined(MODULAR_BUILD) || defined(MODULAR_PREFILL_LINEAR_TU))
    if constexpr (sizeof...(EPI) == 0) {
      if (front && rm == 2) {
        VerifyWmmaK6FrontKernel<2><<<count, 256>>>(lin, jobs, items, count);
        return;
      }
    }
#endif
    // K6 (4.05) uses the default body variant only.
    auto g6 = [&](auto f) {
      constexpr bool F = decltype(f)::value;
      if (rm == 8) PrefillGemmOutKernel<8, 2, true, true, F, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
      else if (rm == 4) PrefillGemmOutKernel<4, 2, true, true, F, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
      else if (rm == 2) PrefillGemmOutKernel<2, 2, true, true, F, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
      else if (rm == 1) {
        if constexpr (sizeof...(EPI) == 0) {
          PrefillGemmOutKernel<1, 2, true, true, F><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count);
        } else {
          std::fprintf(stderr, "K6 fused output GEMM with epilogue supports RM 2, 4 and 8\n");
          std::abort();
        }
      } else { std::fprintf(stderr, "K6 fused output GEMM supports RM 1, 2, 4 and 8\n"); std::abort(); }
    };
    if (front) g6(std::true_type{});
    else g6(std::false_type{});
    return;
  }
  // The body: two N blocks and the early A loads.
  auto go = [&](auto rmc) {
    PrefillGemmOutKernel<decltype(rmc)::value, 2, true, false, false, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
  };
  if (front) {
    auto gf = [&](auto rmc) {
      PrefillGemmOutKernel<decltype(rmc)::value, 2, true, false, true, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    };
    if (rm == 16) gf(std::integral_constant<int,16>{});
    else if (rm == 8) gf(std::integral_constant<int,8>{});
    else if (rm == 4) gf(std::integral_constant<int,4>{});
    else if (rm == 1) {
      if constexpr (sizeof...(EPI) == 0) gf(std::integral_constant<int,1>{});
      else { std::fprintf(stderr, "fused output GEMM with epilogue supports RM 2, 4, 8 and 16\n"); std::abort(); }
    } else gf(std::integral_constant<int,2>{});
    return;
  }
  if (rm == 16) go(std::integral_constant<int,16>{});
  else if (rm == 8) go(std::integral_constant<int,8>{});
  else if (rm == 4) go(std::integral_constant<int,4>{});
  else if (rm == 1) {
    if constexpr (sizeof...(EPI) == 0) go(std::integral_constant<int,1>{});
    else { std::fprintf(stderr, "fused output GEMM with epilogue supports RM 2, 4, 8 and 16\n"); std::abort(); }
  } else go(std::integral_constant<int,2>{});
}

// A group of one wide width kw (7 or 8), engine or front tile order, RM 2, 4 or 8 (as K6).
template <class... EPI>
inline void LaunchPrefillGemmOutWide(int kw, int rm, bool front, int rows, const LinJob* lin, const Exl3GemmJob* jobs,
                                     const Exl3GemmItem* items, int count, const EPI&... epi) {
#ifdef QWEN4_MODEL_TARGET
  // Every item still covers the whole row range, including the GDN convolution halo.
  const int tile = PrefillStreamTile(kw, front, rm, rows);
  if (tile) {
    if (tile == 2) PrefillGemmOutWideKernel<2, 2, true, 8, true, kCacheStream, EPI...>
        <<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    else PrefillGemmOutWideKernel<4, 2, true, 8, true, kCacheStream, EPI...>
        <<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    return;
  }
#endif
  auto go = [&](auto kc, auto fc) {
    constexpr int KW = decltype(kc)::value;
    constexpr bool F = decltype(fc)::value;
    if (rm == 8) PrefillGemmOutWideKernel<8, 2, true, KW, F, kCacheDefault, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    else if (rm == 4) PrefillGemmOutWideKernel<4, 2, true, KW, F, kCacheDefault, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    else if (rm == 2) PrefillGemmOutWideKernel<2, 2, true, KW, F, kCacheDefault, EPI...><<<count, 32 * kFusedWaves / 2>>>(lin, jobs, items, count, epi...);
    else { std::fprintf(stderr, "K%d fused output GEMM supports RM 2, 4 and 8\n", KW); std::abort(); }
  };
  auto order = [&](auto kc) {
    if (front) go(kc, std::true_type{});
    else go(kc, std::false_type{});
  };
  if (kw == 7) order(std::integral_constant<int, 7>{});
  else if (kw == 8) order(std::integral_constant<int, 8>{});
  else { std::fprintf(stderr, "internal error: wide prefill GEMM with K%d\n", kw); std::abort(); }
}

#ifdef MODULAR_BUILD
void LaunchPrefillGemmOutModular(int rm, const LinJob* lin, const Exl3GemmJob* jobs,
                                 const Exl3GemmItem* items, int count, bool k6, bool front);
void LaunchPrefillGemmOutWideModular(int kw, int rm, bool front, int rows, const LinJob* lin, const Exl3GemmJob* jobs,
                                     const Exl3GemmItem* items, int count);
void LaunchVerifyWmmaOutSplitModular(int K, const LinJob* jobs, int actual_R, int col_blocks, int splits,
                                     hipStream_t stream = nullptr);
template <class Epi>
inline void LaunchPrefillGemmOutWithEpi(int rm, const LinJob* lin, const Exl3GemmJob* jobs,
                                        const Exl3GemmItem* items, int count, bool k6, bool front, const Epi& epi) {
  LaunchPrefillGemmOut(rm, lin, jobs, items, count, k6, front, epi);
}
template <class Epi>
inline void LaunchPrefillGemmOutWideWithEpi(int kw, int rm, bool front, int rows, const LinJob* lin, const Exl3GemmJob* jobs,
                                            const Exl3GemmItem* items, int count, const Epi& epi) {
  LaunchPrefillGemmOutWide(kw, rm, front, rows, lin, jobs, items, count, epi);
}
template <class Epi>
inline void LaunchHalfGemmOutWithEpi(const LinJob* lin, const HalfGemmJob* jobs, const Exl3GemmItem* items,
                                     int count, const Epi& epi) {
  HalfGemmOutKernel<kHalfKC, Epi><<<count, 128>>>(lin, jobs, items, count, epi);
}
#endif
#ifdef MODULAR_PREFILL_LINEAR_TU
void LaunchPrefillGemmOutModular(int rm, const LinJob* lin, const Exl3GemmJob* jobs,
                                 const Exl3GemmItem* items, int count, bool k6, bool front) {
  LaunchPrefillGemmOut(rm, lin, jobs, items, count, k6, front);
}
void LaunchPrefillGemmOutWideModular(int kw, int rm, bool front, int rows, const LinJob* lin, const Exl3GemmJob* jobs,
                                     const Exl3GemmItem* items, int count) {
  LaunchPrefillGemmOutWide(kw, rm, front, rows, lin, jobs, items, count);
}
void LaunchVerifyWmmaOutSplitModular(int K, const LinJob* jobs, int actual_R, int col_blocks, int splits,
                                     hipStream_t stream) {
  LaunchVerifyWmmaOutSplit(K, jobs, actual_R, col_blocks, splits, stream);
}
#endif

// Per-group GEMM shapes. By default they follow the chunk rows, as measured by
// exl3-gemm and in the engine: about 10R/512 rows per expert, and out
// projections need enough items for 40 CUs. CRUCIBLE_PF_TILES
// (moe_rm,moe_packed,in_rm,in_packed,out_rm,out_packed) fixes them for A/B tests.
struct PrefillTiles {
  bool fixed = false;
  PrefillGemmShape moe{2, true}, in{8, true}, out{4, true};
  // MoE row tiles for chunks of kPrefillMoeRm6Rows rows or more: 6 (96 rows) fits the about 80 rows per
  // expert at 4096, and RM8 with two column tiles per wave spills in the queue
  // kernel. RM6 is also the fastest at 1024 to 3072 rows (about 20 to 60 rows per expert; verify-moe trace,
  // Pair + Gemm ms per layer, RM 2/4/6: 1024 8.52/7.94/7.42, 2048 14.10/12.17/11.46, 3072 -/16.69/15.49;
  // probably the experts with the most rows, which need several RM2 or RM4 row tiles, cause not measured).
  static constexpr int kPrefillMoeRm6Rows = 1024;
  PrefillGemmShape Moe(int R) const {
    return fixed ? moe : PrefillGemmShape{PrefillMoeRowTiles(R), true};
  }
  // With the fused output transform, RM16 items run about 2x slower than RM8
  // in the engine at 4K (8-wave blocks; cause not found yet), so dense groups
  // stop at RM8.
  PrefillGemmShape In(int R) const { return fixed ? in : PrefillGemmShape{8, true}; }
  PrefillGemmShape Out(int R) const {
    return fixed ? out : PrefillGemmShape{R > 1024 ? 8 : 4, true};
  }
};
inline PrefillTiles PrefillTilesFromEnv(PrefillTiles t) {
  const char* e = crucible::SwitchText("CRUCIBLE_PF_TILES");
  int v[6];
  if (!e || std::sscanf(e, "%d,%d,%d,%d,%d,%d", v, v+1, v+2, v+3, v+4, v+5) != 6) return t;
  return {true, {std::min(8, ParseRows(v[0])), v[1] != 0}, {ParseRows(v[2]), v[3] != 0},
          {ParseRows(v[4]), v[5] != 0}};
}

#ifndef MODULAR_SKIP_SHARED_GLOBALS
struct PrefillLinear {
  std::vector<LinJob> jobs;
  LinJob* linear = nullptr;
  Exl3GemmJob* gemm = nullptr;
  Exl3GemmItem* items = nullptr;
  XfItem *input = nullptr, *output = nullptr;
  int count = 0, nin = 0, nout = 0;
  int count6 = 0;            // split: items [0, count6) belong to K6 jobs
  PrefillGemmShape shape;
  bool fused = false;        // packed shape: the GEMM applies the output transform
  bool front = false;        // tiles in the front order (fused path only)
  bool k6 = false;           // every job has K6 (fused output kernels take one width class)
  bool split = false;        // K6 and K3..5 jobs: one fused launch per width class
  int wide = 0;              // 7 or 8: every job has that width (PrefillGemmOutWideKernel)
  // Wide-mixed fused group (Vemloir Flash-Next: QSA q K6, k, v, indexer K8):
  // items are bucketed by PrefillClassRuns and Run issues one fused launch
  // per non-empty class run. 0 outside that case; the half path stays off
  // there (its gate rejects a wide-mixed group).
  int nruns = 0;
  PrefillClassRun runs[4];
  // Half path (prefill_half.h): each Run decodes the group's tiles once into `wcopy`, then one
  // fp16 GEMM launch covers every job. Same bytes as the fused EXL3 kernels.
  bool half = false;
  __half* wcopy = nullptr;
  HalfGemmJob* hjobs = nullptr;
  Exl3GemmItem* hitems = nullptr;
  int hcount = 0;
  std::vector<int> hfront;   // per job: the front split of its tiles (0: engine order)

  size_t DeviceBytes() const {
    return jobs.size() * (sizeof(LinJob) + sizeof(Exl3GemmJob)) +
           (size_t)(count + hcount) * sizeof(Exl3GemmItem) + (size_t)((input ? nin : 0) + nout) * sizeof(XfItem) +
           (hjobs ? jobs.size() * sizeof(HalfGemmJob) : 0);
  }

  // Releases the device plan arrays (the engine's plan cache evicts with it).
  // Detaches every pointer before HIP_OK_CLEANUP so destructors never throw and retries never double-free.
  void Free() noexcept {
    auto release = [](auto*& ptr) noexcept {
      if (auto* p = std::exchange(ptr, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    };
    release(linear);
    release(gemm);
    release(items);
    release(input);
    release(output);
    release(hjobs);
    release(hitems);
    count = 0;
    nin = 0;
    nout = 0;
    count6 = 0;
    nruns = 0;
    half = false;
    wcopy = nullptr;
    hcount = 0;
  }
  __half* repack = nullptr;  // packed copy of an input written row-major elsewhere

  // With a packed shape and no input transform, `repack` receives the
  // packed copy of jobs[0].xh before the GEMM.
  // front_s: per job, 0 for engine order or the front-order split (Lin::front_s).
  // wcopy (wcopy_cap halves): the half path's decode copy; nullptr keeps the EXL3 kernels.
  void Build(std::vector<LinJob> source, PrefillGemmShape g, __half* repack_dst, float* partial,
             size_t partial_cap, __half* xh, size_t xh_cap, const std::vector<int>& front_s = {},
             __half* wcopy_dst = nullptr, size_t wcopy_cap = 0) {
    PrefillLinear built;
    struct BuiltGuard {
      PrefillLinear& plan;
      bool armed = true;
      ~BuiltGuard() {
        if (armed) plan.Free();
      }
    } guard{built};
    size_t po = 0, xo = 0;
    built.nin = 0;
    built.nruns = 0;
    built.shape = g; built.repack = g.packed ? repack_dst : nullptr; built.front = false;
    std::vector<int> widths, outs;
    for (const LinJob& job : source) { widths.push_back(job.K); outs.push_back(job.O); }
    const bool fusable = PrefillGroupFusable(g.packed, outs.data(), (int)outs.size());
    const PrefillFusedClasses classes = PrefillFusedClassesOf(widths.data(), (int)widths.size(), fusable);
    built.fused = classes.fused; built.k6 = classes.k6; built.split = classes.split;
    built.wide = PrefillWideKOf(widths.data(), (int)widths.size());
    if (built.wide != 0 && !built.fused) {
      std::fprintf(stderr,"prefill GEMM: K7 and K8 need the fused packed GEMM\n");
      std::exit(2);
    }
    if (built.wide < 0) built.split = false;  // the class runs cover the split role
    const int step = built.fused ? kFusedWaves : 4;
    // Packed input transforms derive their items (PrefillInItem) when every
    // job has the same R and I; LinInKernel and mixed groups read a list.
    const bool listed = !g.packed || std::any_of(source.begin(), source.end(), [&](const LinJob& j) {
      return j.R != source[0].R || j.I != source[0].I;
    });
    std::vector<Exl3GemmJob> gj;
    std::vector<Exl3GemmItem> gi;
    std::vector<XfItem> in, out;
    for (size_t j = 0; j < source.size(); ++j) {
      LinJob job = source[j];
      if (!PrefillWidthSupported(job.K)) {
        std::fprintf(stderr,"prefill GEMM supports EXL3 K3..8 only\n");std::abort();
      }
      job.S = 1; job.partial = partial+po; job.xh = xh+xo;
      // A fused group never writes the fp32 partial (PrefillGemmOutKernel keeps the tile in registers and LDS), so
      // only an unfused group takes workspace; the fused jobs point at its start.
      if (!built.fused) po += (size_t)job.R*job.O;
      xo += (size_t)job.R*job.I;
      built.jobs.push_back(job);
      const int fs = j < front_s.size() ? front_s[j] : 0;
      if (j > 0 && (fs > 0) != built.front) {
        std::fprintf(stderr,"prefill linear group mixes front and engine tile orders\n"); std::exit(2);
      }
      built.front = fs > 0;
      if (built.front && (!built.fused || !FrontFitsShape(job.I/16,job.O/16,fs))) {
        std::fprintf(stderr,"front tile order needs the fused packed prefill GEMM\n"); std::exit(2);
      }
      gj.push_back({job.tiles,built.repack ? built.repack : job.xh,job.partial,nullptr,job.I,job.O,job.R,1,job.K,job.R,fs});
      for (int r = 0; r < job.R; r += 16*g.rm)
        for (int b = 0; b < job.O/16; b += step) gi.push_back({(int)j,0,r,b});
      // The fused GEMM applies the output transform itself, so Run never
      // reads output items there (about 322 MiB per 4096-row plan).
      built.nin += job.R*(job.I/128);
      for (int r = 0; r < job.R; ++r) {
        if (listed) for (int b = 0; b < job.I/128; ++b) in.push_back({(int)j,r,b});
        if (!built.fused) for (int b = 0; b < job.O/128; ++b) out.push_back({(int)j,r,b});
      }
    }
    // Split: K6 items first. The order of items does not change any output.
    built.count6 = built.split ? (int)(std::stable_partition(gi.begin(), gi.end(), [&](const Exl3GemmItem& it) {
      return source[it.job].K == 6;
    }) - gi.begin()) : 0;
    // A wide-mixed fused group runs one fused launch per width class. Items
    // are disjoint tiles, so the bucket order changes no output.
    if (built.wide < 0) {
      std::vector<int> item_k(gi.size());
      for (size_t i = 0; i < gi.size(); ++i) item_k[i] = source[gi[i].job].K;
      const std::vector<int> perm = PrefillClassRuns(item_k.data(), (int)gi.size(), built.runs);
      std::vector<Exl3GemmItem> bucketed(gi.size());
      for (size_t i = 0; i < perm.size(); ++i) bucketed[i] = gi[perm[i]];
      gi.swap(bucketed);
      built.nruns = 0;
      for (int r = 0; r < 4; ++r)
        if (built.runs[r].count > 0) built.runs[built.nruns++] = built.runs[r];
      static std::atomic<bool> mixed_logged{false};
      if (!mixed_logged.exchange(true)) {
        std::fprintf(stderr, "prefill GEMM: wide-mixed group, %d fused launches per run\n", built.nruns);
      }
    }
    if (po > partial_cap || xo > xh_cap || (built.repack && (source.size() != 1 || source[0].I % 128))) {
      std::fprintf(stderr,"prefill linear workspace is too small\n"); std::exit(1);
    }
    built.linear = PrefillUpload(built.jobs);
    built.gemm = PrefillUpload(gj);
    built.items = PrefillUpload(gi);
    built.input = PrefillUpload(in);
    built.output = PrefillUpload(out);
    built.count = (int)gi.size();
    built.nout = (int)out.size();
    built.BuildHalf(gj, front_s, wcopy_dst, wcopy_cap);
    Free();
    *this = std::move(built);
    guard.armed = false;
  }
  // The half path takes fused groups of supported widths (K3..8 on Qwen4, K3..6 on Flash-Next)
  // with at least kHalfMinRows rows whose decode copy fits.
  void BuildHalf(const std::vector<Exl3GemmJob>& gj, const std::vector<int>& front_s, __half* dst, size_t cap) {
    half = false;
    if (!PrefillHalfGroupAllowed(dst != nullptr, fused, wide)) return;
    size_t need = 0;
    std::vector<HalfGemmJob> hj;
    for (size_t j = 0; j < gj.size(); ++j) {
      const Exl3GemmJob& e = gj[j];
      if (!PrefillHalfWidthSupported(e.K) || e.M < kHalfMinRows || (e.I / 16) % kHalfKC) return;
      hj.push_back({e.x, dst + need, e.I, e.O, e.M, e.Xrows});
      need += (size_t)e.I * e.O;
    }
    if (need > cap) return;
    int columns = 0;
    for (const auto& e : gj) columns += e.O;
    const std::vector<Exl3GemmItem> hi = HalfItems(hj, HalfGroupFor(columns));
    hfront.assign(gj.size(), 0);
    for (size_t j = 0; j < gj.size() && j < front_s.size(); ++j) hfront[j] = front_s[j];
    hjobs = PrefillUpload(hj);
    hitems = PrefillUpload(hi);
    half = true;
    wcopy = dst;
    hcount = (int)hi.size();
  }
  // Every job reads the fp16 source with one stride and has the same R and I.
  bool SharedSource() const {
    return std::all_of(jobs.begin(), jobs.end(), [&](const LinJob& j) {
      return j.R == jobs[0].R && j.I == jobs[0].I && j.lds == jobs[0].lds;
    });
  }
  // mark(stage) runs after the input transform and after the GEMM.
  // input_packed: the producer already wrote `repack` (no repack kernel).
  // epi (at most one): the fused GEMM's caller epilogue (PrefillGemmOutKernel EPI).
  template <class Mark, class... EPI>
  void Run(bool transform_input, bool transform_output, Mark mark, bool input_packed = false,
           const __half* input_half = nullptr, const EPI&... epi) const {
    if (sizeof...(EPI) && !(fused && transform_output)) {
      std::fprintf(stderr,"prefill linear: an epilogue needs the fused output transform\n"); std::abort();
    }
    if (input_half && !transform_input) {
      std::fprintf(stderr,"prefill linear: fp16 source needs the input transform\n"); std::abort();
    }
    if (input_packed && (transform_input || !repack)) {
      std::fprintf(stderr,"prefill linear: packed input needs a repack target\n"); std::abort();
    }
    if (transform_input) {
      if (input_half) {
        if (shape.packed && !input && SharedSource()) {
          const int per = jobs[0].R * (jobs[0].I / 128);
#ifdef MODULAR_BUILD
          LaunchPrefillLinInHalfJobsModular(linear, (int)jobs.size(), per, input_half);
#else
          PrefillLinInHalfJobsKernel<<<(per+7)/8,256>>>(linear,(int)jobs.size(),per,input_half);
#endif
        } else {
#ifdef MODULAR_BUILD
          LaunchPrefillLinInHalfModular(shape.packed, linear, input, nin, input_half);
#else
          if (shape.packed) PrefillLinInHalfKernel<true><<<(nin+7)/8,256>>>(linear,input,nin,input_half);
          else PrefillLinInHalfKernel<false><<<(nin+7)/8,256>>>(linear,input,nin,input_half);
#endif
        }
      } else if (shape.packed) {
#ifdef MODULAR_BUILD
        LaunchPrefillLinInPackedModular(linear, input, nin);
#else
        PrefillLinInPackedKernel<<<(nin+7)/8,256>>>(linear,input,nin);
#endif
      } else LinInKernel<<<(nin+7)/8,256>>>(linear,input,nin);
    } else if (repack && !input_packed) {
      const LinJob& j = jobs[0];
#ifdef MODULAR_BUILD
      LaunchPrefillPackRowsModular(j.xh, repack, j.R, j.I);
#else
      PrefillPackRowsKernel<<<(PackRowsThreads(j.R,j.I)+255)/256,256>>>(j.xh,repack,j.R,j.I);
#endif
    }
    mark("lin_in");
    if (fused && transform_output) {
      if (nruns) {
        for (int i = 0; i < nruns; ++i) {
          const PrefillClassRun& rn = runs[i];
          if (rn.k >= 7) {
#ifdef MODULAR_BUILD
            if constexpr (sizeof...(EPI) == 0)
              LaunchPrefillGemmOutWideModular(rn.k, shape.rm, front, 0, linear, gemm, items + rn.off, rn.count);
            else
              LaunchPrefillGemmOutWideWithEpi(rn.k, shape.rm, front, 0, linear, gemm, items + rn.off, rn.count, epi...);
#else
            LaunchPrefillGemmOutWide(rn.k, shape.rm, front, 0, linear, gemm, items + rn.off, rn.count, epi...);
#endif
          } else {
#ifdef MODULAR_BUILD
            if constexpr (sizeof...(EPI) == 0)
              LaunchPrefillGemmOutModular(shape.rm, linear, gemm, items + rn.off, rn.count, rn.k == 6, front);
            else
              LaunchPrefillGemmOutWithEpi(shape.rm, linear, gemm, items + rn.off, rn.count, rn.k == 6, front, epi...);
#else
            LaunchPrefillGemmOut(shape.rm, linear, gemm, items + rn.off, rn.count, rn.k == 6, front, epi...);
#endif
          }
        }
        mark("lin_gemm");
        return;
      }
      // A split group (4.05 QSA input) ran unfused with LinOutKernel before
      // same values, 27 ms more per 4,096 rows.
      if (half) {
        for (size_t j = 0; j < jobs.size(); ++j) {
          const LinJob& J = jobs[j];
          LaunchHalfCopy(J.K, hfront[j], J.tiles, HalfCopyOf(j), J.I, J.O);
        }
#ifdef MODULAR_BUILD
        if constexpr (sizeof...(EPI) == 0) LaunchHalfGemmOutModular(linear, hjobs, hitems, hcount);
        else LaunchHalfGemmOutWithEpi(linear, hjobs, hitems, hcount, epi...);
#else
        HalfGemmOutKernel<kHalfKC, EPI...><<<hcount, 128>>>(linear, hjobs, hitems, hcount, epi...);
#endif
      } else if (wide) {
        // An explicit input list can contain different row counts or widths.
        const int rows = !input && jobs[0].I == kHidden ? jobs[0].R : 0;
#ifdef MODULAR_BUILD
        if constexpr (sizeof...(EPI) == 0) LaunchPrefillGemmOutWideModular(wide,shape.rm,front,rows,linear,gemm,items,count);
        else LaunchPrefillGemmOutWideWithEpi(wide,shape.rm,front,rows,linear,gemm,items,count,epi...);
#else
        LaunchPrefillGemmOutWide(wide,shape.rm,front,rows,linear,gemm,items,count,epi...);
#endif
      } else if (split) {
#ifdef MODULAR_BUILD
        if constexpr (sizeof...(EPI) == 0) {
          LaunchPrefillGemmOutModular(shape.rm,linear,gemm,items,count6,true,front);
          LaunchPrefillGemmOutModular(shape.rm,linear,gemm,items+count6,count-count6,false,front);
        } else {
          LaunchPrefillGemmOutWithEpi(shape.rm,linear,gemm,items,count6,true,front,epi...);
          LaunchPrefillGemmOutWithEpi(shape.rm,linear,gemm,items+count6,count-count6,false,front,epi...);
        }
#else
        LaunchPrefillGemmOut(shape.rm,linear,gemm,items,count6,true,front,epi...);
        LaunchPrefillGemmOut(shape.rm,linear,gemm,items+count6,count-count6,false,front,epi...);
#endif
      } else {
#ifdef MODULAR_BUILD
        if constexpr (sizeof...(EPI) == 0) LaunchPrefillGemmOutModular(shape.rm,linear,gemm,items,count,k6,front);
        else LaunchPrefillGemmOutWithEpi(shape.rm,linear,gemm,items,count,k6,front,epi...);
#else
        LaunchPrefillGemmOut(shape.rm,linear,gemm,items,count,k6,front,epi...);
#endif
      }
      mark("lin_gemm");
      return;
    }
    if (fused) { std::fprintf(stderr,"fused prefill linear needs the output transform\n"); std::abort(); }
    LaunchPrefillGemm(shape,gemm,items,count);
    mark("lin_gemm");
    if (transform_output) LinOutKernel<<<(nout+7)/8,256>>>(linear,output,nout);
  }
  // Job j's slice of the decode copy (the jobs in order, I * O halves each).
  __half* HalfCopyOf(size_t j) const {
    size_t o = 0;
    for (size_t i = 0; i < j; ++i) o += (size_t)jobs[i].I * jobs[i].O;
    return wcopy + o;
  }
  bool CanFuseHalfLora() const { return fused && half && !nruns && jobs.size() == 1; }
  // Runs a single-job half-path output projection with fused mid @ B_T LoRA add in the epilogue.
  template <class Mark>
  void RunWithLora(Mark mark, bool input_packed, const float* lora_mid, const void* lora_b_t, int lora_rank,
                   bool lora_b_bf16) const {
    if (!CanFuseHalfLora() || lora_mid == nullptr || lora_b_t == nullptr || lora_rank <= 0) {
      std::fprintf(stderr, "prefill linear: invalid fused LoRA half-path call\n");
      std::abort();
    }
    if (repack && !input_packed) {
      const LinJob& j = jobs[0];
#ifdef MODULAR_BUILD
      LaunchPrefillPackRowsModular(j.xh, repack, j.R, j.I);
#else
      PrefillPackRowsKernel<<<(PackRowsThreads(j.R, j.I) + 255) / 256, 256>>>(j.xh, repack, j.R, j.I);
#endif
    }
    mark("lin_in");
    const LinJob& J = jobs[0];
    LaunchHalfCopy(J.K, hfront[0], J.tiles, HalfCopyOf(0), J.I, J.O);
#ifdef MODULAR_BUILD
    LaunchHalfGemmOutLoraModular(lora_b_bf16, linear, hjobs, hitems, hcount, lora_mid, lora_b_t, lora_rank);
#else
    if (lora_b_bf16) {
      HalfGemmOutLoraKernel<kHalfKC, true><<<hcount, 128>>>(linear, hjobs, hitems, hcount, lora_mid, lora_b_t,
                                                            lora_rank);
    } else {
      HalfGemmOutLoraKernel<kHalfKC, false><<<hcount, 128>>>(linear, hjobs, hitems, hcount, lora_mid, lora_b_t,
                                                             lora_rank);
    }
#endif
    mark("lin_gemm");
  }
  void Run(bool transform_input = true, bool transform_output = true) const {
    Run(transform_input, transform_output, [](const char*) {});
  }
};
#endif  // MODULAR_SKIP_SHARED_GLOBALS

}  // namespace crucible
