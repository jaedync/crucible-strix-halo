// Exact fp32 indexer and split-K sparse attention for long-context decoding.
#pragma once
#include "ops.h"
#include "qsa_top_plan.h"

namespace crucible {

// Preserve serial dimension-order FMAs. Parallel reduction or fp16 WMMA can
// change a marginal top-512 decision even when their dot error is tiny.
template <class Args = QsaArgs, bool PoolBf16 = kQsaPoolBf16>
__global__ void __launch_bounds__(256) QsaScoreKernel(Args args) {
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.y >= a.R) return;
  const int r = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x;
  const int nb = (a.pos0 + r + 1) / 4;
  if (nb <= kSelBlocks) return;
  __shared__ float iq[512];
  for (int i = threadIdx.x; i < 512; i += 256) iq[i] = a.idx[(size_t)r*kQsaIdxWidth+i];
  __syncthreads();
  if (b >= nb) return;
  const bool paged = a.c.page_ids != nullptr;
  const uint8_t* pbase = paged ? QsaPoolPageBaseOf<PoolBf16>(a.c, b) : nullptr;
  const int bl = b & 15;
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  constexpr int PF = 64;
  static_assert(PF == 16 || PF == 32 || PF == 64 || PF == 128);
  for (int tile = 0; tile < 128; tile += PF) {
    if constexpr (PoolBf16) {
      // One word holds dims tile+j and tile+j+1 (DW = 2); the FMA order is the FP32 one.
      constexpr int DW = kQsaPoolDimsPerWordOf<true>;
      QsaPoolWordOf<true> keys[PF/DW];
#pragma unroll
      for (int j = 0; j < PF/DW; ++j)
        keys[j] = paged ? QsaPoolLoadPagedWordOf<true>(pbase, bl, tile + j * DW)
                        : QsaPoolLoadWordOf<true>(a.c.ik_pool, b, tile + j * DW);
#pragma unroll
      for (int j = 0; j < PF; ++j) {
        const int i = tile+j; const float k = QsaPoolWordDimOf<true>(keys[j/DW],j%DW);
        d0 = fmaf(iq[i], k, d0); d1 = fmaf(iq[128+i], k, d1);
        d2 = fmaf(iq[256+i], k, d2); d3 = fmaf(iq[384+i], k, d3);
      }
    } else {
      // Keep the direct float array load in the FP32 specialization so its ISA stays untouched.
      const float* pool_f32 = reinterpret_cast<const float*>(a.c.ik_pool);
      float keys[PF];
#pragma unroll
      for (int j = 0; j < PF; ++j)
        keys[j] = paged ? QsaPoolLoadPagedWordOf<false>(pbase, bl, tile + j)
                        : pool_f32[QsaPoolOffsetOf<false>(b, tile + j)];
#pragma unroll
      for (int j = 0; j < PF; ++j) {
        const int i = tile+j; const float k = keys[j];
        d0 = fmaf(iq[i], k, d0); d1 = fmaf(iq[128+i], k, d1);
        d2 = fmaf(iq[256+i], k, d2); d3 = fmaf(iq[384+i], k, d3);
      }
    }
  }
#if CRUCIBLE_DEBUG_NONFINITE & 1
  if (Nonfinite(d0) || Nonfinite(d1) || Nonfinite(d2) || Nonfinite(d3)) FlagNonfinite(kNfQsaScore);
#endif
  float s = fmaxf(d0,0.f);
  s += fmaxf(d1,0.f); s += fmaxf(d2,0.f); s += fmaxf(d3,0.f);
  a.scores[(size_t)r*a.sstride+b] = s * 0.08838834764831845f;
}

// One thread scores block b for all R rows of a verify window, so each pooled
// key is read once per forward, not once per row. Key loads of dimension tile
// t+1 are issued before the FMAs of tile t. Each (row, head) keeps the serial
// dimension-order FMA chain of QsaScoreKernel, so the scores are bitwise equal
// (bench/decode_long/score_rows.hip).
template<int R, bool PoolBf16 = kQsaPoolBf16, bool Paged = false>
__global__ void __launch_bounds__(256) QsaScoreRowsKernel(QsaArgs a) {
  constexpr int PF = (R == 8 && Paged) ? 16 : 32, DW = kQsaPoolDimsPerWordOf<PoolBf16>;
  // R = 8 (rocm10-retune): a sched_barrier after every 4 keys keeps the scheduler from hoisting the LDS reads of
  // later keys (249 VGPR on 7.2.4; 10.1 spilled 24 B). Now 229 VGPR, no scratch on both; the FMA chains are unchanged.
  // bench/retune/rk.hip (5 rotated reps): ctx 32K 0.999 (7.2.4) and 0.834 (10.1) of the old kernel, ctx 128K 1.004 and
  // 0.797. PF 16 was 16% slower on 7.2.4 at 128K. The final build measured 1.008 on 7.2.4 (6 reps), so the barrier is
  // for clang 24 only: the 7.2.4 build keeps its old code (no scratch there).
#if defined(__clang_major__) && __clang_major__ >= 24
  constexpr int QSB = R == 8 ? 4 : 0;
#else
  constexpr int QSB = 0;
#endif
  const int b = blockIdx.x * 256 + threadIdx.x;
  const int nb_max = (a.pos0 + R) / 4;
  if (nb_max <= kSelBlocks) return;
  __shared__ float iq[R][512];
  for (int i = threadIdx.x; i < R*512; i += 256) iq[i/512][i%512] = a.idx[(size_t)(i/512)*kQsaIdxWidth+i%512];
  __syncthreads();
  if (b >= nb_max) return;
  const uint8_t* pbase = nullptr;
  int bl = 0;
  if constexpr (Paged) {
    pbase = QsaPoolPageBaseOf<PoolBf16>(a.c, b);
    bl = b & 15;
  }
  auto load_pool_word = [&](int dim) -> QsaPoolWordOf<PoolBf16> {
    if constexpr (Paged) return QsaPoolLoadPagedWordOf<PoolBf16>(pbase, bl, dim);
    else return QsaPoolLoadWordOf<PoolBf16>(a.c.ik_pool, b, dim);
  };
  float d[R][4] = {};
  QsaPoolWordOf<PoolBf16> cur[PF/DW], nxt[PF/DW];
#pragma unroll
  for (int j = 0; j < PF/DW; ++j) cur[j] = load_pool_word(j*DW);
#pragma unroll 1
  for (int tile = 0; tile < 128; tile += PF) {
    if (tile + PF < 128) {
#pragma unroll
      for (int j = 0; j < PF/DW; ++j) nxt[j] = load_pool_word(tile+PF+j*DW);
    }
#pragma unroll
    for (int j = 0; j < PF; ++j) {
      const int i = tile+j; const float k = QsaPoolWordDimOf<PoolBf16>(cur[j/DW],j%DW);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        d[r][0] = fmaf(iq[r][i], k, d[r][0]); d[r][1] = fmaf(iq[r][128+i], k, d[r][1]);
        d[r][2] = fmaf(iq[r][256+i], k, d[r][2]); d[r][3] = fmaf(iq[r][384+i], k, d[r][3]);
      }
      if constexpr (QSB > 0) if (j % QSB == QSB - 1) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int j = 0; j < PF/DW; ++j) cur[j] = nxt[j];
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int nb = (a.pos0 + r + 1) / 4;
    if (nb <= kSelBlocks || b >= nb) continue;
#if CRUCIBLE_DEBUG_NONFINITE & 1
    if (Nonfinite(d[r][0]) || Nonfinite(d[r][1]) || Nonfinite(d[r][2]) || Nonfinite(d[r][3])) FlagNonfinite(kNfQsaScore);
#endif
    float s = fmaxf(d[r][0],0.f);
    s += fmaxf(d[r][1],0.f); s += fmaxf(d[r][2],0.f); s += fmaxf(d[r][3],0.f);
    a.scores[(size_t)r*a.sstride+b] = s * 0.08838834764831845f;
  }
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaScore(QsaArgs a, hipStream_t stream = nullptr);
#else
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaScore(QsaArgs a, hipStream_t stream = nullptr) {
  const int nb = (a.pos0+a.R)/4, grid = (nb+255)/256;
  auto launch = [&]<bool PoolBf16, bool Paged>() {
    switch (a.R) {
      case 1: QsaScoreRowsKernel<1, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 2: QsaScoreRowsKernel<2, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 3: QsaScoreRowsKernel<3, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 4: QsaScoreRowsKernel<4, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 5: QsaScoreRowsKernel<5, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 6: QsaScoreRowsKernel<6, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 7: QsaScoreRowsKernel<7, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      case 8: QsaScoreRowsKernel<8, PoolBf16, Paged><<<grid,256,0,stream>>>(a); break;
      default: QsaScoreKernel<QsaArgs, PoolBf16><<<dim3(grid,a.R),256,0,stream>>>(a);
    }
  };
  if (a.c.page_ids) {
    if (a.c.pool_bf16) launch.template operator()<true, true>();
    else launch.template operator()<false, true>();
  } else {
    if (a.c.pool_bf16) launch.template operator()<true, false>();
    else launch.template operator()<false, false>();
  }
}
#endif  // MODULAR_BUILD && !MODULAR_QSA_TU

// Small groups of waves share histograms to bound contention.
template<int HistWaves, int Threads = 1024>
__device__ __forceinline__ void QsaRadixPass(const float* sc, int nb, int shift, unsigned mask,
                                            unsigned hist[HistWaves][256], unsigned* prefix,
                                            unsigned& threshold, unsigned& remaining) {
  const int j = threadIdx.x, wave = (j/32)%HistWaves;
  static_assert(Threads >= 256 && Threads % 32 == 0);
  for (int i = j; i < HistWaves*256; i += Threads) hist[i/256][i%256] = 0;
  __syncthreads();
  unsigned last = 0, count = 0;
  for (int b = j; b < nb; b += Threads) {
    const unsigned u = __float_as_uint(sc[b]);
    if ((u & mask) != threshold) continue;
    const unsigned bin = (u >> shift)&255;
    if (count && bin != last) { atomicAdd(&hist[wave][last],count); count = 0; }
    last = bin; ++count;
  }
  if (count) atomicAdd(&hist[wave][last],count);
  __syncthreads();
  unsigned count_bin = 0, inclusive = 0;
  const unsigned target = remaining;
  if (j < 256) {
    for (int w = 0; w < HistWaves; ++w) count_bin += hist[w][255-j];
    inclusive = count_bin;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const unsigned v = __shfl_up(inclusive,step);
      if ((j&31) >= step) inclusive += v;
    }
    if ((j&31) == 31) prefix[j/32] = inclusive;
  }
  __syncthreads();
  if (j < 256) {
    for (int w = 0; w < j/32; ++w) inclusive += prefix[w];
    if (inclusive-count_bin < target && inclusive >= target) {
      threshold |= (unsigned)(255-j) << shift;
      remaining = target-(inclusive-count_bin);
    }
  }
  __syncthreads();
}

// Aligned wave spans avoid the strided reads of per-thread contiguous spans.
template<int Threads = 1024>
__device__ __forceinline__ void QsaEmitSelected(const float* sc, int nb, unsigned threshold,
                                               int* selected, unsigned* prefix_gt,
                                               unsigned* prefix_eq, const int* source_ids = nullptr,
                                               int base = 0, float* selected_scores = nullptr) {
  constexpr int Waves = Threads/32;
  static_assert(Waves >= 1 && Waves <= 32 && Threads % 32 == 0);
  const int j = threadIdx.x, wave = j/32, lane = j&31;
  const int span = ((nb+Threads-1)/Threads)*32, begin = wave*span, end = min(begin+span,nb);
  unsigned gt = 0, eq = 0;
  for (int b = begin+lane; b < end; b += 32) {
    const unsigned u = __float_as_uint(sc[b]);
    gt += u > threshold; eq += u == threshold;
  }
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    gt += __shfl_xor(gt,step); eq += __shfl_xor(eq,step);
  }
  if (lane == 0) { prefix_gt[wave] = gt; prefix_eq[wave] = eq; }
  __syncthreads();
  if (j < 32) {
    unsigned g = j < Waves ? prefix_gt[j] : 0, e = j < Waves ? prefix_eq[j] : 0;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const unsigned pg = __shfl_up(g,step), pe = __shfl_up(e,step);
      if (j >= step) { g += pg; e += pe; }
    }
    if (j < Waves) { prefix_gt[j] = g; prefix_eq[j] = e; }
  }
  __syncthreads();
  const unsigned need = kSelBlocks-prefix_gt[Waves-1];
  unsigned tie = prefix_eq[wave]-eq;
  unsigned out = prefix_gt[wave]-gt + min(tie,need);
  const unsigned lower = (1u<<lane)-1;
  for (int b = begin; b < end; b += 32) {
    const bool valid = b+lane < end;
    const unsigned u = valid ? __float_as_uint(sc[b+lane]) : 0;
    const unsigned eqmask = (unsigned)__ballot(valid && u == threshold);
    const bool keep = valid && (u > threshold || (u == threshold && tie+__popc(eqmask&lower) < need));
    const unsigned chosen = (unsigned)__ballot(keep);
    if (keep) {
      const unsigned slot = out+__popc(chosen&lower);
      selected[slot] = source_ids ? source_ids[b+lane] : base+b+lane;
      if (selected_scores) selected_scores[slot] = sc[b+lane];
    }
    tie += __popc(eqmask); out += __popc(chosen);
  }
}

// Four byte-radix scans replace 32 bitwise scans. All counts are integers.
template <class Args = QsaArgs>
__global__ void __launch_bounds__(1024) QsaTopKernel(Args args) {
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.x >= a.R) return;
  __shared__ unsigned hist[32][256], prefix_gt[32], prefix_eq[32];
  __shared__ unsigned threshold, remaining;
  const int r = blockIdx.x, nb = (a.pos0+r+1)/4;
  if (nb <= kSelBlocks) { if (threadIdx.x == 0) a.nsel[r] = -1; return; }
  const float* sc = a.scores + (size_t)r*a.sstride;
  if (threadIdx.x == 0) { threshold = 0; remaining = kSelBlocks; }
  __syncthreads();
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    QsaRadixPass<32>(sc,nb,shift,mask,hist,prefix_gt,threshold,remaining);
    mask |= 255u << shift;
  }
  QsaEmitSelected(sc,nb,threshold,a.sel+r*kSelBlocks,prefix_gt,prefix_eq);
  if (threadIdx.x == 0) a.nsel[r] = kSelBlocks;
}

static_assert(kQsaTopSelBlocks == kSelBlocks);

// A value outside a tile's top-512 cannot enter the global top-512. Tile
// outputs stay in ID order, so their concatenation preserves the tie rule.
// Each pass loads its score set once. All radix scans then use LDS.
// Threads 1024 is the train-10 shape and the only shape the engine launches;
// only that shape is proven. Other block sizes are bench-only and not exact:
// bench/qsa_top_threads at 256 threads gives other IDs (bitwise=DIFFER) at
// pos0 163,840 and 229,376 (train 14).
template<int Mode, class Args = QsaArgs, int Threads = 1024>  // 0: one cached pass, 1: tile candidates, 2: candidate merge
__global__ void __launch_bounds__(Threads) QsaTopPassKernel(Args args, float* scores, int* ids) {
  static_assert(Mode == 0 || !kPackedQsa<Args>, "only the scratch-free pass is packed");
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.x >= a.R) return;
  constexpr bool Final = Mode != 1, Merge = Mode == 2;
  constexpr int Capacity = Final ? kQsaCandidates : kQsaTopTile;
  __shared__ float cached[Capacity];
  constexpr int Hist = Threads/32 < 16 ? Threads/32 : 16;
  __shared__ unsigned hist[Hist][256], prefix_gt[32], prefix_eq[32], threshold, remaining;
  const int r = Final ? blockIdx.x : blockIdx.y, j = threadIdx.x;
  const int nb = (a.pos0+r+1)/4, part = Final ? 0 : blockIdx.x;
  if (nb <= kSelBlocks) { if (Final && j == 0) a.nsel[r] = -1; return; }
  const int base = part*kQsaTopTile;
  const int count = Merge ? nb/kQsaTopTile*kSelBlocks+min(nb%kQsaTopTile,kSelBlocks)
                          : (Final ? nb : min(kQsaTopTile,max(0,nb-base)));
  const size_t row = (size_t)r*kQsaCandidates;
  const float* source = Merge ? scores+row : a.scores+(size_t)r*a.sstride+base;
  int* selected = Final ? a.sel+r*kSelBlocks : ids+row+part*kSelBlocks;
  float* selected_scores = Final ? nullptr : scores+row+part*kSelBlocks;
  if (!Final && count <= kSelBlocks) {
    if (j < count) { selected[j] = base+j; selected_scores[j] = source[j]; }
    return;
  }
  for (int i = j; i < count; i += Threads) cached[i] = source[i];
  if (j == 0) { threshold = 0; remaining = kSelBlocks; }
  __syncthreads();
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    QsaRadixPass<Hist,Threads>(cached,count,shift,mask,hist,prefix_gt,threshold,remaining);
    mask |= 255u << shift;
  }
  QsaEmitSelected<Threads>(cached,count,threshold,selected,prefix_gt,prefix_eq,
                  Merge ? ids+row : nullptr,base,selected_scores);
  if (Final && j == 0) a.nsel[r] = kSelBlocks;
}

// One block per row keeps the row's scores in VGPRs: wave w, lane l, slot i
// holds ID w*span+l+32i, the emit layout of QsaEmitSelected. This replaces the
// tile pass, the candidate merge and their LDS reloads with one global read.
// The radix counts are integers and the emit runs in ID order, so sel equals
// the tile pass and merge bit for bit (bench/qsa_top_threads.hip).
template <int Threads, int PT>
__global__ void __launch_bounds__(Threads) QsaTopRegKernel(QsaArgs a) {
  constexpr int Waves = Threads / 32, Hist = Waves < 16 ? Waves : 16;
  static_assert(Waves <= 32 && Threads >= 256);
  __shared__ unsigned hist[Hist][256], prefix_gt[32], prefix_eq[32], threshold, remaining;
  const int r = blockIdx.x, j = threadIdx.x, wave = j / 32, lane = j & 31;
  const int nb = (a.pos0 + r + 1) / 4;
  if (nb <= kSelBlocks) { if (j == 0) a.nsel[r] = -1; return; }
  const int per = (nb + Threads - 1) / Threads;  // launcher guarantees per <= PT
  const int span = per * 32, begin = wave * span, end = min(begin + span, nb);
  const int cnt = end > begin + lane ? (end - begin - lane + 31) / 32 : 0;
  const float* sc = a.scores + (size_t)r * a.sstride;
  unsigned u[PT];
#pragma unroll
  for (int i = 0; i < PT; ++i) u[i] = i < cnt ? __float_as_uint(sc[begin + lane + 32 * i]) : 0u;
  if (j == 0) { threshold = 0; remaining = kSelBlocks; }
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = j; i < Hist * 256; i += Threads) hist[i / 256][i % 256] = 0;
    __syncthreads();
    const unsigned thr = threshold;
    unsigned last = 0, count = 0;
#pragma unroll
    for (int i = 0; i < PT; ++i) {
      if (i >= cnt || (u[i] & mask) != thr) continue;
      const unsigned bin = (u[i] >> shift) & 255;
      if (count && bin != last) { atomicAdd(&hist[wave % Hist][last], count); count = 0; }
      last = bin; ++count;
    }
    if (count) atomicAdd(&hist[wave % Hist][last], count);
    __syncthreads();
    unsigned count_bin = 0, inclusive = 0;
    const unsigned target = remaining;
    if (j < 256) {
      for (int w = 0; w < Hist; ++w) count_bin += hist[w][255 - j];
      inclusive = count_bin;
#pragma unroll
      for (int step = 1; step < 32; step *= 2) {
        const unsigned v = __shfl_up(inclusive, step);
        if ((j & 31) >= step) inclusive += v;
      }
      if ((j & 31) == 31) prefix_gt[j / 32] = inclusive;
    }
    __syncthreads();
    if (j < 256) {
      for (int w = 0; w < j / 32; ++w) inclusive += prefix_gt[w];
      if (inclusive - count_bin < target && inclusive >= target) {
        threshold |= (unsigned)(255 - j) << shift;
        remaining = target - (inclusive - count_bin);
      }
    }
    __syncthreads();
    mask |= 255u << shift;
  }
  const unsigned thr = threshold;
  unsigned gt = 0, eq = 0;
#pragma unroll
  for (int i = 0; i < PT; ++i) if (i < cnt) { gt += u[i] > thr; eq += u[i] == thr; }
#pragma unroll
  for (int step = 1; step < 32; step *= 2) { gt += __shfl_xor(gt, step); eq += __shfl_xor(eq, step); }
  if (lane == 0) { prefix_gt[wave] = gt; prefix_eq[wave] = eq; }
  __syncthreads();
  if (j < 32) {
    unsigned g = j < Waves ? prefix_gt[j] : 0, e = j < Waves ? prefix_eq[j] : 0;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const unsigned pg = __shfl_up(g, step), pe = __shfl_up(e, step);
      if (j >= step) { g += pg; e += pe; }
    }
    if (j < Waves) { prefix_gt[j] = g; prefix_eq[j] = e; }
  }
  __syncthreads();
  const unsigned need = kSelBlocks - prefix_gt[Waves - 1];
  unsigned tie = prefix_eq[wave] - eq;
  unsigned out = prefix_gt[wave] - gt + min(tie, need);
  const unsigned lower = (1u << lane) - 1;
  int* selected = a.sel + r * kSelBlocks;
#pragma unroll
  for (int i = 0; i < PT; ++i) {
    if (begin + 32 * i >= end) break;  // wave uniform
    const bool valid = i < cnt;
    const unsigned eqmask = (unsigned)__ballot(valid && u[i] == thr);
    const bool keep = valid && (u[i] > thr || (u[i] == thr && tie + __popc(eqmask & lower) < need));
    const unsigned chosen = (unsigned)__ballot(keep);
    if (keep) selected[out + __popc(chosen & lower)] = begin + 32 * i + lane;
    tie += __popc(eqmask); out += __popc(chosen);
  }
  if (j == 0) a.nsel[r] = kSelBlocks;
}

// Chunked tiled top-512 for contexts above kQsaTopMaxBlocks (512K, 1M and beyond).
// Each chunk processes up to 16 tiles (chunk 0) or 15 tiles (later chunks, with slot 0 holding
// the carried top-512) of `Tile` blocks (8192 blocks = 32 KB LDS + 16 KB hist <= 64 KB).
// Every score is read from DRAM once; tile and merge outputs stay in ascending ID order.
template <int Tile = kQsaTopLongTile, int Threads = 1024>
__global__ void __launch_bounds__(Threads) QsaTopChunkTileKernel(
    QsaArgs a, float* scores, int* ids, int start, int slot_offset) {
  constexpr int Hist = Threads / 32 < 16 ? Threads / 32 : 16;
  __shared__ float cached[Tile];
  __shared__ unsigned hist[Hist][256], prefix_gt[32], prefix_eq[32], threshold, remaining;
  const int r = blockIdx.y, part = blockIdx.x, j = threadIdx.x;
  const int nb = (a.pos0 + r + 1) / 4;
  if (nb <= kSelBlocks) return;
  const int base = start + part * Tile;
  const int count = min(Tile, max(0, nb - base));
  if (count <= 0) return;
  const size_t dst = (size_t)r * kQsaCandidates + (size_t)(slot_offset + part) * kSelBlocks;
  const float* source = a.scores + (size_t)r * a.sstride + base;
  int* selected = ids + dst;
  float* selected_scores = scores + dst;
  if (count <= kSelBlocks) {
    if (j < count) { selected[j] = base + j; selected_scores[j] = source[j]; }
    return;
  }
  for (int i = j; i < count; i += Threads) cached[i] = source[i];
  if (j == 0) { threshold = 0; remaining = kSelBlocks; }
  __syncthreads();
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    QsaRadixPass<Hist, Threads>(cached, count, shift, mask, hist, prefix_gt, threshold, remaining);
    mask |= 255u << shift;
  }
  QsaEmitSelected<Threads>(cached, count, threshold, selected, prefix_gt, prefix_eq, nullptr, base, selected_scores);
}

template <bool Final, int Tile = kQsaTopLongTile, int Threads = 1024>
__global__ void __launch_bounds__(Threads) QsaTopChunkMergeKernel(
    QsaArgs a, float* scores, int* ids, int start, int chunk_end, int slot_offset) {
  constexpr int Hist = Threads / 32 < 16 ? Threads / 32 : 16;
  static_assert(Hist >= 4 && kSelBlocks <= 512);
  __shared__ float cached[kQsaCandidates];
  __shared__ union {
    unsigned hist[Hist][256];
    struct { int ids[kSelBlocks]; float scores[kSelBlocks]; } tmp;
  } shared;
  __shared__ unsigned prefix_gt[32], prefix_eq[32], threshold, remaining;
  const int r = blockIdx.x, j = threadIdx.x;
  const int nb = (a.pos0 + r + 1) / 4;
  if (nb <= kSelBlocks) { if (Final && j == 0) a.nsel[r] = -1; return; }
  const int count = QsaTopMergeCount(nb, start, chunk_end, slot_offset, Tile);
  const size_t row = (size_t)r * kQsaCandidates;
  if (count <= kSelBlocks) {
    if constexpr (Final) {
      if (j < count) a.sel[r * kSelBlocks + j] = ids[row + j];
      if (j == 0) a.nsel[r] = kSelBlocks;
    }
    return;
  }
  for (int i = j; i < count; i += Threads) cached[i] = scores[row + i];
  if (j == 0) { threshold = 0; remaining = kSelBlocks; }
  __syncthreads();
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    QsaRadixPass<Hist, Threads>(cached, count, shift, mask, shared.hist, prefix_gt, threshold, remaining);
    mask |= 255u << shift;
  }
  if constexpr (Final) {
    QsaEmitSelected<Threads>(cached, count, threshold, a.sel + r * kSelBlocks, prefix_gt, prefix_eq,
                             ids + row, 0, nullptr);
    if (j == 0) a.nsel[r] = kSelBlocks;
  } else {
    // Stage the 512 winning candidates in dead histogram LDS before writing back to slot 0 in place.
    QsaEmitSelected<Threads>(cached, count, threshold, shared.tmp.ids, prefix_gt, prefix_eq,
                             ids + row, 0, shared.tmp.scores);
    __syncthreads();
    if (j < kSelBlocks) {
      ids[row + j] = shared.tmp.ids[j];
      scores[row + j] = shared.tmp.scores[j];
    }
  }
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaTopTiledLong(QsaArgs a, int nb, float* scratch, hipStream_t stream = nullptr);
void LaunchQsaTop(QsaArgs a, float* scratch = nullptr, hipStream_t stream = nullptr);
void LaunchQsaSelect(QsaArgs a, float* scratch = nullptr, hipStream_t stream = nullptr);
#else
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaTopTiledLong(QsaArgs a, int nb, float* scratch, hipStream_t stream = nullptr) {
  int* ids = reinterpret_cast<int*>(scratch + (size_t)a.R * kQsaCandidates);
  int start = 0;
  while (start < nb) {
    const QsaTopChunk c = QsaTopNextChunk(nb, start);
    QsaTopChunkTileKernel<kQsaTopLongTile><<<dim3(c.ntiles, a.R), 1024, 0, stream>>>(
        a, scratch, ids, c.start, c.slot_offset);
    if (c.final_chunk) {
      QsaTopChunkMergeKernel<true, kQsaTopLongTile><<<a.R, 1024, 0, stream>>>(
          a, scratch, ids, c.start, c.end, c.slot_offset);
    } else {
      QsaTopChunkMergeKernel<false, kQsaTopLongTile><<<a.R, 1024, 0, stream>>>(
          a, scratch, ids, c.start, c.end, c.slot_offset);
    }
    start = c.end;
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaTop(QsaArgs a, float* scratch = nullptr, hipStream_t stream = nullptr) {
  const int nb = (a.pos0+a.R)/4;
#ifdef QWEN4_MODEL_TARGET
  constexpr bool kQwen4Target = true;
#else
  constexpr bool kQwen4Target = false;
#endif
  if (nb > kSelBlocks && nb <= kQsaCandidates) {
    QsaTopPassKernel<0><<<a.R,1024,0,stream>>>(a,nullptr,nullptr);
  } else if (QsaTopUsesReg(nb, a.R, kQwen4Target)) {
    if (nb <= 1024*32) QsaTopRegKernel<1024,32><<<a.R,1024,0,stream>>>(a);
    else QsaTopRegKernel<1024,64><<<a.R,1024,0,stream>>>(a);
  } else if (scratch && nb > kQsaCandidates && nb <= kQsaTopMaxBlocks) {
    int* ids = reinterpret_cast<int*>(scratch+(size_t)a.R*kQsaCandidates);
    QsaTopPassKernel<1><<<dim3((nb+kQsaTopTile-1)/kQsaTopTile,a.R),1024,0,stream>>>(a,scratch,ids);
    QsaTopPassKernel<2><<<a.R,1024,0,stream>>>(a,scratch,ids);
  } else if (QsaTopUsesTiledLong(nb, scratch != nullptr)) {
    LaunchQsaTopTiledLong(a,nb,scratch,stream);
  } else QsaTopKernel<<<a.R,1024,0,stream>>>(a);
}

// scratch: QsaSelectScratchFloats(a.R) floats, needed when (pos0+R)/4 > kQsaCandidates.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaSelect(QsaArgs a, float* scratch = nullptr, hipStream_t stream = nullptr) {
  const int nb = (a.pos0+a.R)/4;
  if (nb > kSelBlocks) LaunchQsaScore(a,stream);
  LaunchQsaTop(a,scratch,stream);
}
#endif  // MODULAR_BUILD && !MODULAR_QSA_TU

#ifndef CRUCIBLE_QSA_SPLITS
#define CRUCIBLE_QSA_SPLITS 32
#endif
constexpr int kQsaSplits = CRUCIBLE_QSA_SPLITS;
static_assert(kQsaSplits == 16 || kQsaSplits == 32 || kQsaSplits == 64);
constexpr int kQsaSplitTokens = 2048/kQsaSplits;
constexpr int kQsaPart = 258;  // max, denominator, 256 weighted values
constexpr size_t QsaScratchFloats(int rows) { return (size_t)rows * kQHeads * kQsaSplits * kQsaPart; }
static_assert(QsaScratchFloats(1) >= QsaSelectScratchFloats(1));

__device__ __forceinline__ int QsaPosition(QsaArgs a, int r, int t, int ns, int nb) {
  return ns < 0 ? t : (t < ns*4 ? a.sel[r*kSelBlocks+t/4]*4+(t&3) : nb*4+t-ns*4);
}

// Twelve query waves share a tiled fp16 KV load. Staging 16 positions at a
// time amortizes barriers without rounding Q or softmax probabilities.
// Split `split` of KV group g for row r; partial is the row span's base.
__device__ __forceinline__ void QsaGqaSplitBody(const QsaArgs& a, float* partial, int g, int r, int split,
                                                uint4 (&keys)[16][32], uint4 (&values)[16][32]) {
  constexpr int kGqaThreads = kQsaGqa * 32;
  const int lane = threadIdx.x&31, h = g*kQsaGqa+threadIdx.x/32;
  const int ns = a.nsel[r], nb = (a.pos0+r+1)/4;
  const int n = ns < 0 ? a.pos0+r+1 : ns*4+(a.pos0+r+1)%4;
  const int begin = split*kQsaSplitTokens;
  const int end = split == kQsaSplits-1 ? n : min(begin+kQsaSplitTokens,n);
  const float* q = a.q+((size_t)r*kQHeads+h)*512;
  float qr[8], acc[8] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) qr[i] = q[lane*8+i];
  float m = -INFINITY, l = 0;
  for (int tile = begin; tile < end; tile += 16) {
    const int count = min(16,end-tile);
    for (int i = threadIdx.x; i < count*32; i += kGqaThreads) {
      const int p = QsaPosition(a,r,tile+i/32,ns,nb);
      const size_t local = size_t(g) * 256 + size_t(i % 32) * 8;
      keys[i/32][i%32] = *reinterpret_cast<const uint4*>(QsaCacheKHalfPosPtr(a.c, p) + local);
      values[i/32][i%32] = *reinterpret_cast<const uint4*>(QsaCacheVHalfPosPtr(a.c, p) + local);
    }
    __syncthreads();
    for (int t = 0; t < count; ++t) {
      const uint4 kr = keys[t][lane], vr = values[t][lane];
      const __half* kh = reinterpret_cast<const __half*>(&kr);
      const __half* vh = reinterpret_cast<const __half*>(&vr);
      float d = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += qr[i]*__half2float(kh[i]);
      d = WaveSum(d)*0.0625f;
      const float mn = fmaxf(m,d), old = __expf(m-mn), e = __expf(d-mn);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = acc[i]*old+e*__half2float(vh[i]);
      l = l*old+e; m = mn;
    }
    __syncthreads();
  }
  float* dst = partial+(((size_t)r*kQHeads+h)*kQsaSplits+split)*kQsaPart;
  if (lane == 0) { dst[0] = m; dst[1] = l; }
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[2+lane*8+i] = acc[i];
}

// Shared staging for inline Q8_0-g32 decode attention (8.5 KiB vs 16 KiB for FP16).
// Every lane (0..31) owns 8 contiguous dims inside one 32-element group (lane >> 2),
// so dequant multiplies by one FP16 scale per 8 elements with zero LDS LUT or bank conflicts.
struct QsaQ8Tile {
  uint2 kq[16][32];
  uint2 vq[16][32];
  alignas(16) __half ks[16][8];
  alignas(16) __half vs[16][8];
};
static_assert(sizeof(QsaQ8Tile) >= 256 * sizeof(float), "QsaAttnTailKernel aliases QsaQ8Tile as QsaMergeBody ob");

__device__ __forceinline__ void QsaGqaSplitBodyQ8(const QsaArgs& a, float* partial, int g, int r, int split,
                                                  QsaQ8Tile& tile_mem) {
  constexpr int kGqaThreads = kQsaGqa * 32;
  const int lane = threadIdx.x & 31, h = g * kQsaGqa + threadIdx.x / 32;
  const int ns = a.nsel[r], nb = (a.pos0 + r + 1) / 4;
  const int n = ns < 0 ? a.pos0 + r + 1 : ns * 4 + (a.pos0 + r + 1) % 4;
  const int begin = split * kQsaSplitTokens;
  const int end = split == kQsaSplits - 1 ? n : min(begin + kQsaSplitTokens, n);
  const float* q = a.q + ((size_t)r * kQHeads + h) * 512;
  float qr[8], acc[8] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) qr[i] = q[lane * 8 + i];
  const int grp = lane >> 2;
  float m = -INFINITY, l = 0;
  for (int tile = begin; tile < end; tile += 16) {
    const int count = min(16, end - tile);
    for (int i = threadIdx.x; i < count * 32; i += kGqaThreads) {
      const int ti = i >> 5, li = i & 31;
      const int p = QsaPosition(a, r, tile + ti, ns, nb);
      const uint8_t* kp = QsaCacheKPosPtr<kQsaQ8PosBytes>(a.c, p) + size_t(g) * kQsaQ8HeadBytes;
      const uint8_t* vp = QsaCacheVPosPtr<kQsaQ8PosBytes>(a.c, p) + size_t(g) * kQsaQ8HeadBytes;
      tile_mem.kq[ti][li] = *reinterpret_cast<const uint2*>(kp + li * 8);
      tile_mem.vq[ti][li] = *reinterpret_cast<const uint2*>(vp + li * 8);
      if (li == 0) {
        *reinterpret_cast<uint4*>(tile_mem.ks[ti]) = *reinterpret_cast<const uint4*>(kp + kHeadDim);
        *reinterpret_cast<uint4*>(tile_mem.vs[ti]) = *reinterpret_cast<const uint4*>(vp + kHeadDim);
      }
    }
    __syncthreads();
    for (int t = 0; t < count; ++t) {
      const uint2 kr = tile_mem.kq[t][lane], vr = tile_mem.vq[t][lane];
      const float kscale = __half2float(tile_mem.ks[t][grp]);
      const float vscale = __half2float(tile_mem.vs[t][grp]);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const QsaQ8Bytes k(i ? kr.y : kr.x);
        d += qr[4 * i] * float(k.lo[0]);
        d += qr[4 * i + 1] * float(k.lo[1]);
        d += qr[4 * i + 2] * float(k.hi[0]);
        d += qr[4 * i + 3] * float(k.hi[1]);
      }
      d = WaveSum(d * kscale) * 0.0625f;
      const float mn = fmaxf(m, d), old = __expf(m - mn), e = __expf(d - mn);
      const float ev = e * vscale;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const QsaQ8Bytes v(i ? vr.y : vr.x);
        acc[4 * i] = acc[4 * i] * old + ev * float(v.lo[0]);
        acc[4 * i + 1] = acc[4 * i + 1] * old + ev * float(v.lo[1]);
        acc[4 * i + 2] = acc[4 * i + 2] * old + ev * float(v.hi[0]);
        acc[4 * i + 3] = acc[4 * i + 3] * old + ev * float(v.hi[1]);
      }
      l = l * old + e;
      m = mn;
    }
    __syncthreads();
  }
  float* dst = partial + (((size_t)r * kQHeads + h) * kQsaSplits + split) * kQsaPart;
  if (lane == 0) { dst[0] = m; dst[1] = l; }
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[2 + lane * 8 + i] = acc[i];
}

// Shared staging for hybrid Q8_0-g32 K / affine Q4_1-g32 V decode attention (6,912 B vs 8,704 B Q8, 16 KiB FP16).
// Each lane (0..31) owns 8 contiguous dims inside one 32-element group (lane >> 2): uint2 (8 B) K + uint32_t (4 B) V.
struct QsaQ8Q4_1Tile {
  uint2 kq[16][32];
  uint32_t vq[16][32];
  alignas(16) __half ks[16][8];
  alignas(16) __half vs[16][8];
  alignas(16) __half vm[16][8];
};
static_assert(sizeof(QsaQ8Q4_1Tile) == 6912 && sizeof(QsaQ8Q4_1Tile) >= 256 * sizeof(float),
              "QsaAttnTailKernel aliases QsaQ8Q4_1Tile as QsaMergeBody ob");

// PackedOffset = true: wave32 packed-half nibble decode + factored running offset accumulator
// (acc[i] = old*acc[i] + (e*d)*q_i, bias = old*bias + e*m; store acc[i] + bias; 47 VGPRs, 78 vector insts/iter).
// PackedOffset = false: direct fmaf(q, d, m) value reconstruction (for A/B microbenchmark and oracle check).
template <bool PackedOffset = true>
__device__ __forceinline__ void QsaGqaSplitBodyQ8Q4_1(const QsaArgs& a, float* partial, int g, int r, int split,
                                                      QsaQ8Q4_1Tile& tile_mem) {
  constexpr int kGqaThreads = kQsaGqa * 32;
  const int lane = threadIdx.x & 31, h = g * kQsaGqa + threadIdx.x / 32;
  const int ns = a.nsel[r], nb = (a.pos0 + r + 1) / 4;
  const int n = ns < 0 ? a.pos0 + r + 1 : ns * 4 + (a.pos0 + r + 1) % 4;
  const int begin = split * kQsaSplitTokens;
  const int end = split == kQsaSplits - 1 ? n : min(begin + kQsaSplitTokens, n);
  const float* q = a.q + ((size_t)r * kQHeads + h) * 512;
  float qr[8], acc[8] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) qr[i] = q[lane * 8 + i];
  const int grp = lane >> 2;
  float m = -INFINITY, l = 0.f, bias = 0.f;
  for (int tile = begin; tile < end; tile += 16) {
    const int count = min(16, end - tile);
    for (int i = threadIdx.x; i < count * 32; i += kGqaThreads) {
      const int ti = i >> 5, li = i & 31;
      const int p = QsaPosition(a, r, tile + ti, ns, nb);
      const uint8_t* kp = QsaCacheKPosPtr<kQsaQ8PosBytes>(a.c, p) + size_t(g) * kQsaQ8HeadBytes;
      const uint8_t* vp = QsaCacheVPosPtr<kQsaQ4_1PosBytes>(a.c, p) + size_t(g) * kQsaQ4_1HeadBytes;
      tile_mem.kq[ti][li] = *reinterpret_cast<const uint2*>(kp + li * 8);
      tile_mem.vq[ti][li] = *reinterpret_cast<const uint32_t*>(vp + li * 4);
      if (li == 0) {
        *reinterpret_cast<uint4*>(tile_mem.ks[ti]) = *reinterpret_cast<const uint4*>(kp + kHeadDim);
        *reinterpret_cast<uint4*>(tile_mem.vs[ti]) = *reinterpret_cast<const uint4*>(vp + kQsaQ4_1ScaleOffset);
        *reinterpret_cast<uint4*>(tile_mem.vm[ti]) = *reinterpret_cast<const uint4*>(vp + kQsaQ4_1MinOffset);
      }
    }
    __syncthreads();
    for (int t = 0; t < count; ++t) {
      const uint2 kr = tile_mem.kq[t][lane];
      const uint32_t vr = tile_mem.vq[t][lane];
      const float kscale = __half2float(tile_mem.ks[t][grp]);
      const float vscale = __half2float(tile_mem.vs[t][grp]);
      const float vmin = __half2float(tile_mem.vm[t][grp]);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const QsaQ8Bytes k(i ? kr.y : kr.x);
        d += qr[4 * i] * float(k.lo[0]);
        d += qr[4 * i + 1] * float(k.lo[1]);
        d += qr[4 * i + 2] * float(k.hi[0]);
        d += qr[4 * i + 3] * float(k.hi[1]);
      }
      d = WaveSum(d * kscale) * 0.0625f;
      const float mn = fmaxf(m, d), old = __expf(m - mn), e = __expf(d - mn);
      if constexpr (PackedOffset) {
        const float ev = e * vscale;
        const QsaHalf2 hbias = {1024, 1024};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t u = (vr >> (4 * j)) & 0x0f0f0f0fu;
          const QsaHalf2 lo = __builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u)) - hbias;
          const QsaHalf2 hi = __builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u)) - hbias;
          acc[j] = acc[j] * old + ev * float(lo[0]);
          acc[2 + j] = acc[2 + j] * old + ev * float(lo[1]);
          acc[4 + j] = acc[4 + j] * old + ev * float(hi[0]);
          acc[6 + j] = acc[6 + j] * old + ev * float(hi[1]);
        }
        bias = bias * old + e * vmin;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float vf = fmaf(static_cast<float>((vr >> (4 * i)) & 15u), vscale, vmin);
          acc[i] = acc[i] * old + e * vf;
        }
      }
      l = l * old + e;
      m = mn;
    }
    __syncthreads();
  }
  float* dst = partial + (((size_t)r * kQHeads + h) * kQsaSplits + split) * kQsaPart;
  if (lane == 0) { dst[0] = m; dst[1] = l; }
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[2 + lane * 8 + i] = PackedOffset ? (acc[i] + bias) : acc[i];
}

template <class Args = QsaArgs, int KvLayout = kQsaKvLayoutFp16, bool Q4Packed = true>
__global__ void __launch_bounds__(kQsaGqa * 32) QsaGqaSplitKernel(Args args, float* partial) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  const unsigned span = blockIdx.z/kQsaSplits;
  const QsaArgs a = QsaSpanArgs(args, span);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.y >= a.R) return;
  partial += (size_t)QsaSpanBase(args, span)*kQHeads*kQsaSplits*kQsaPart;
  if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) {
    __shared__ QsaQ8Q4_1Tile q84_tile;
    QsaGqaSplitBodyQ8Q4_1<Q4Packed>(a, partial, blockIdx.x, blockIdx.y, blockIdx.z % kQsaSplits, q84_tile);
  } else if constexpr (KvLayout == kQsaKvLayoutQ8) {
    __shared__ QsaQ8Tile q8_tile;
    QsaGqaSplitBodyQ8(a, partial, blockIdx.x, blockIdx.y, blockIdx.z % kQsaSplits, q8_tile);
  } else {
    __shared__ uint4 keys[16][32], values[16][32];
    QsaGqaSplitBody(a, partial, blockIdx.x, blockIdx.y, blockIdx.z % kQsaSplits, keys, values);
  }
}

// The block and wave merges share the output rounding, including the dense no-transform path.
__device__ __forceinline__ float QsaGatedValue(const QsaArgs& a, int h, int r, int d, float o) {
  const size_t head = (size_t)r * kQHeads + h;
  if (a.context) a.context[head * kHeadDim + d] = o;
  o *= Sigmoid(a.q[head * (2 * kHeadDim) + kHeadDim + d]);
#ifdef QWEN4_MODEL_TARGET
  if (!a.suh_o) {
    a.xh_o[head * kHeadDim + d] = __float2half(o);
    return 0.f;
  }
#endif
  return RoundH(RoundH(o) * __half2float(a.suh_o[h * kHeadDim + d]));
}

__device__ __forceinline__ void QsaWriteFragment(const QsaArgs& a, int h, int r, int d, float v[4]) {
  Wht128(v);
  __half* dst = a.xh_o + (size_t)r * kQsaOutWidth + h * kHeadDim + d;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * kHadNorm);
}

// Head h of row r, output channel d = threadIdx.x (threads 0..255). Every
// thread of the block calls it (one barrier); ob holds 256 floats.
__device__ __forceinline__ void QsaMergeBody(const QsaArgs& a, const float* partial, int h, int r, float* ob) {
  const int d = threadIdx.x;
  if (d < 256) {
    const float* src = partial+((size_t)r*kQHeads+h)*kQsaSplits*kQsaPart;
    float m = -INFINITY;
    for (int s = 0; s < kQsaSplits; ++s) m = fmaxf(m,src[s*kQsaPart]);
    float l = 0, o = 0;
    for (int s = 0; s < kQsaSplits; ++s) {
      const float* p = src+s*kQsaPart;
      if (p[1] == 0) continue;
      const float f = __expf(p[0]-m);
      l += p[1]*f; o += p[2+d]*f;
    }
    ob[d] = QsaGatedValue(a, h, r, d, o / l);
  }
  __syncthreads();
  if (a.suh_o && d < 64) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ob[d * 4 + i];
    QsaWriteFragment(a, h, r, d * 4, v);
  }
}

#ifdef QWEN4_MODEL_TARGET
// After all split stores are visible, the last group has one wave per head. A lane owns
// one split header and four adjacent channels of each Hadamard half. Only the maximum
// is a tree reduction. The denominator and every output still visit splits in order.
__device__ __forceinline__ void QsaMergeWave(const QsaArgs& a, const float* partial, int g, int r) {
  const int lane = threadIdx.x & 31, h = g * kQsaGqa + (threadIdx.x >> 5);
  const float* src = partial + ((size_t)r * kQHeads + h) * kQsaSplits * kQsaPart;
  const float2 hdr = *reinterpret_cast<const float2*>(src + lane * kQsaPart);
  float m = hdr.x;
#pragma unroll
  for (int i = 16; i; i /= 2) m = fmaxf(m, __shfl_xor(m, i));
  const float factor = hdr.y == 0.f ? 0.f : __expf(hdr.x - m);
  float den = 0.f, sums[2][4] = {};
#pragma unroll 4
  for (int s = 0; s < 32; ++s) {
    const float f = __shfl(factor, s), weight = __shfl(hdr.y, s);
    den += weight * f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float* p = src + s * kQsaPart + 2 + QsaTailMergeChannel(lane, half);
#pragma unroll
      for (int i = 0; i < 4; ++i) sums[half][i] += p[i] * f;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int d = QsaTailMergeChannel(lane, half);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = QsaGatedValue(a, h, r, d + i, sums[half][i] / den);
    if (a.suh_o) QsaWriteFragment(a, h, r, d, v);
  }
}

#endif

template <class Args = QsaArgs>
__global__ void __launch_bounds__(256) QsaMergeKernel(Args args, const float* partial) {
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.y >= a.R) return;
  partial += (size_t)QsaSpanBase(args, blockIdx.z)*kQHeads*kQsaSplits*kQsaPart;
  __shared__ float ob[256];
  QsaMergeBody(a, partial, blockIdx.x, blockIdx.y, ob);
}

#ifndef MODULAR_SKIP_SHARED_GLOBALS
template <int KvLayout = kQsaKvLayoutFp16, bool Q4Packed = true>
__global__ void __launch_bounds__(kQsaGqa * 32) QsaAttnTailKernel(QsaArgs a, float* partial, unsigned* sync) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  const int g = blockIdx.x, split = blockIdx.z;
  float* ob_storage = nullptr;
  if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) {
    __shared__ QsaQ8Q4_1Tile q84_tile;
    QsaGqaSplitBodyQ8Q4_1<Q4Packed>(a, partial, g, 0, split, q84_tile);
    ob_storage = reinterpret_cast<float*>(&q84_tile);
  } else if constexpr (KvLayout == kQsaKvLayoutQ8) {
    __shared__ QsaQ8Tile q8_tile;
    QsaGqaSplitBodyQ8(a, partial, g, 0, split, q8_tile);
    ob_storage = reinterpret_cast<float*>(&q8_tile);
  } else {
    __shared__ uint4 keys[16][32], values[16][32];
    QsaGqaSplitBody(a, partial, g, 0, split, keys, values);
    ob_storage = reinterpret_cast<float*>(&keys[0][0]);
  }
  // The block barrier alone cannot release global stores from the other waves.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
#ifdef QWEN4_MODEL_TARGET
  if constexpr (kQsaSplits == 32) {
    __shared__ bool last;
    if (threadIdx.x == 0) {
      const unsigned old = __hip_atomic_fetch_add(sync + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      last = old + 1u == unsigned(kQsaSplits);
    }
    __syncthreads();
    if (!last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (threadIdx.x == 0) sync[g] = 0u;
    QsaMergeWave(a, partial, g, 0);
    return;
  }
#endif
  if (threadIdx.x == 0) __hip_atomic_fetch_add(sync + g, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  constexpr int kFirstMerger = kQsaSplits - kQsaGqa;
  if (split < kFirstMerger) return;
  if (threadIdx.x == 0)
    while (__hip_atomic_load(sync + g, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned)kQsaSplits)
      __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  QsaMergeBody(a, partial, g*kQsaGqa+split-kFirstMerger, 0, ob_storage);
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(sync + 2 + g, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == unsigned(kQsaGqa - 1)) {
    sync[g] = 0;
    sync[2 + g] = 0;
  }
}
#endif  // MODULAR_SKIP_SHARED_GLOBALS
static_assert(kQsaSplits >= kQsaGqa, "merging splits per group");

#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaAttn(QsaArgs a, float* scratch);
#else
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaAttn(QsaArgs a, float* scratch) {
  if (a.c.kv_layout == kQsaKvLayoutQ8Q4_1)
    QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8Q4_1><<<dim3(kKvHeads, a.R, kQsaSplits), kQsaGqa * 32>>>(a, scratch);
  else if (a.c.kv_layout == kQsaKvLayoutQ8)
    QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8><<<dim3(kKvHeads, a.R, kQsaSplits), kQsaGqa * 32>>>(a, scratch);
  else
    QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutFp16><<<dim3(kKvHeads, a.R, kQsaSplits), kQsaGqa * 32>>>(a, scratch);
  QsaMergeKernel<<<dim3(kQHeads, a.R), 256>>>(a, scratch);
}
#endif  // MODULAR_BUILD && !MODULAR_QSA_TU

}  // namespace crucible
