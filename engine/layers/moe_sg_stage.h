// Unified fused-stage stream-grid decode MoE kernel (CRUCIBLE_MOE_B128=13, R = 1..8).
//
// Fuses the full five-kernel decode MoE stage into one persistent b128 stream-grid launch:
//   1. Prologue (cooperative block, once per persistent workgroup):
//      - MoeSgStageRoute<R>: bit-exact top-K routing + softmax (MoeRouteKernel) and unique-expert
//        deduplication (MoeRowsUniqueBody) into compact LDS state (temporary route buffers alias the
//        per-wave x staging array in a __shared__ union so total LDS stays <= 11.1 KB on Qwen4).
//      - MoeSgStageSlots<R>: precomputes combine partial/svh pointers and packs per-job row lists.
//   2. Stream-grid gate/up, mid and down (wave-claimed, LookaheadHold active):
//      - Gate/up units run MoeSgUnitRouted<KR> / MoeSgUnitShared<KS> with StageX = true (on-the-fly Wht128Dpp into
//        per-wave LDS, eliminating global gu.xh writes and reads).
//      - The last gate/up unit of each (job, 128-col block) runs MoeSgMidRowsDispatchJobs<R> into dn.xh.
//      - Down units run MoeSgUnitRouted<KR> / MoeSgUnitShared<KS> with CBD consecutive column blocks (CBD=2).
//   3. Fused epilogue (per 128-col Hadamard block, deterministic arrival counter):
//      - Each down unit increments comb_cnt[cb / 8]; the last arriving wave of that 128-col block
//        runs MoeSgStageCombineBlock<R> in exact MoeRowsCombineKernel slot order (0..kSlots-1).
//      - The last wave to exit resets all control words to zero and clears LookaheadHold.
//
// Bitwise equal (0.000000 max_abs_diff, CRUCIBLE_EXACT=1 safe) to MoeRouteKernel + MoeRowsUniqueKernel +
// MoeRowsInSlotsKernel + MoeSgKernel + MoeRowsCombineKernel.
#pragma once

#include <type_traits>
#include "moe_routing_config.h"
#include "moe_sg.h"
#include "moe_stage.h"

namespace crucible {

struct MoeSgStageArgs {
  const LinJob* gu;
  const LinJob* dn;
  const float* logits;  // [R][kExperts + 1] router logits, shared gate last
  const ExpertPtrs* experts;
  const float* post;    // [R][kStreams] inject gates; nullptr => ablation store_y mode (writes H = abl_y_)
  float* H;             // [R][kStreams][kHidden] residual streams, or [R][kHidden] abl_y_ when post == nullptr
  unsigned* ctl;        // kSgCtlWords zeroed control words (left zeroed on exit)
  float* abl_ys = nullptr;   // optional [R][kHidden] pre-gate shared expert output (Qwen4 ablate.2)
  float* abl_wts = nullptr;  // optional [R][slots] shared gate weight at [r * slots + top_k] (Qwen4 ablate.2)
  int top_k = kTopK;         // active routed experts per token (read only by DynK = true specialization)
  int alpha_norm = 0;        // Eq. 4 alpha_norm denominator switch (read only by DynK = true specialization)
};

// Persistent per-block routing state (survives the prologue for all claimed units and combines).
// Temporary arrays (sel, map, mapj, rows) live in MoeSgRouteScratch so persistent LDS stays compact (<= 1.8 KB at R = 5).
template <int R>
struct MoeSgRouteState {
  static_assert(R >= 1 && R <= kMoeSgStageMaxR && kMoeSgStageMaxR <= kMaxRows);
  float wts[R * kSlots];
  int list[R * kTopK];
  int count[R * kTopK];
  uint32_t row_pack[R * kTopK];
  int n;
  const float* cpart[R * kSlots];
  const __half* csvh[R * kSlots];
};

// Dynamic top_k (1..kMaxRuntimeMoeTopK) routing state for R = 1 (-prime / CRUCIBLE_MOE_TOP_K).
template <int MaxK>
struct MoeSgRouteStateDyn {
  static_assert(MaxK >= 1 && MaxK <= kMaxRuntimeMoeTopK);
  static constexpr int kMaxSlots = MaxK + 1;
  float wts[kMaxSlots];
  int list[MaxK];
  int count[MaxK];
  uint32_t row_pack[MaxK];
  int n;
  int top_k;
  const float* cpart[kMaxSlots];
  const __half* csvh[kMaxSlots];
};

// Route up to 8 rows concurrently (all 8 waves of the block) with compact uint16_t ci and uint8_t rows
// so total LDS stays <= 32 KiB (2 blocks/CU) at R = 8 on both Qwen4 (256 experts) and Flash-Next (512 experts).
constexpr int kSgRouteWaves = 8;

// Temporary routing scratch used only during the prologue; aliased with per-wave x/weight LDS (`smem.run`).
template <int R>
struct MoeSgRouteScratch {
  static_assert(kExperts <= 65535 && kMoeSgStageMaxR <= 8);
  static constexpr int kBufRows = R < kSgRouteWaves ? R : kSgRouteWaves;
  float cv[kBufRows * kExperts];
  uint16_t ci[kBufRows * kExperts];
  int sel[R * kTopK];
  float top[R * kTopK];
  int occ[R * kTopK];
  int map[R * kTopK];
  int mapj[R * kTopK];
  uint8_t rows[R * kTopK * R];
};

template <int MaxK>
struct MoeSgRouteScratchDyn {
  static_assert(kExperts <= 65535 && MaxK >= 1 && MaxK <= kMaxRuntimeMoeTopK);
  float cv[kExperts];
  uint16_t ci[kExperts];
  int sel[MaxK];
  float top[MaxK];
  int occ[MaxK];
  int map[MaxK];
  int mapj[MaxK];
};

template <int R, bool DynK>
using MoeSgRouteStateOf = std::conditional_t<DynK, MoeSgRouteStateDyn<kMaxRuntimeMoeTopK>, MoeSgRouteState<R>>;
template <int R, bool DynK>
using MoeSgRouteScratchOf = std::conditional_t<DynK, MoeSgRouteScratchDyn<kMaxRuntimeMoeTopK>, MoeSgRouteScratch<R>>;

// Bit-exact top-K + softmax for row `r` (one wave using candidate buffer `slot_r`), matching MoeRouteKernel.
template <int R>
__device__ __forceinline__ void MoeSgStageRouteRow(const float* __restrict__ lg, int r, int slot_r,
                                                   MoeSgRouteState<R>& st, MoeSgRouteScratch<R>& rt) {
  const int lane = threadIdx.x & 31;
  constexpr int kPer = kExperts / 32;
  float v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) v[j] = lg[lane + 32 * j];
  if (lane < kTopK) {
    // Distinct fallback indices (0..kTopK-1) keep MoeRowsUnique count[u] <= R even on pathological all-NaN logits.
    rt.sel[r * kTopK + lane] = lane;
    rt.top[r * kTopK + lane] = 0.f;
  }
  float mx = v[0];
#pragma unroll
  for (int j = 1; j < kPer; ++j) mx = fmaxf(mx, v[j]);
  int rk = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float o = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), j));
    rk += (o > mx) || (o == mx && j < lane);
  }
  const unsigned at = (unsigned)__ballot(rk == kTopK - 1);
  const float T = at ? __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), __builtin_ctz(at))) : -INFINITY;
  float* cv = rt.cv + slot_r * kExperts;
  uint16_t* ci = rt.ci + slot_r * kExperts;
  const unsigned lower = (1u << lane) - 1;
  int n = 0;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const bool c = v[j] >= T;
    const unsigned m = (unsigned)__ballot(c);
    if (c) {
      const int q = n + __popc(m & lower);
      cv[q] = v[j];
      ci[q] = (uint16_t)(lane + 32 * j);
    }
    n += __popc(m);
  }
  MoeWaveSync();
  for (int i = lane; i < n; i += 32) {
    const float x = cv[i];
    const int e = (int)ci[i];
    int rank = 0;
    for (int q = 0; q < n; ++q) {
      const float o = cv[q];
      rank += (o > x) || (o == x && (int)ci[q] < e);
    }
    if (rank < kTopK) {
      rt.sel[r * kTopK + rank] = e;
      rt.top[r * kTopK + rank] = x;
    }
  }
  MoeWaveSync();
  const float* sl = rt.top + r * kTopK;
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) sum += __expf(sl[k] - sl[0]);
  if (lane < kTopK) st.wts[r * kSlots + lane] = __expf(sl[lane] - sl[0]) / sum;
  if (lane == 0) st.wts[r * kSlots + kTopK] = Sigmoid(lg[kExperts]);
}

// Cooperative block prologue: routes all R rows, deduplicates experts (MoeRowsUniqueBody's exact map),
// packs per-job source row lists, and populates combine partial/svh pointers.
template <int R>
__device__ __forceinline__ void MoeSgStagePrologue(const MoeSgStageArgs& a, MoeSgRouteState<R>& st,
                                                   MoeSgRouteScratch<R>& rt) {
  const int t = threadIdx.x, w = t >> 5, slots = R * kTopK;
  static_assert(R * kTopK <= 256 && R * kSlots <= 256, "prologue assumes single-pass slot threads");
  for (int r0 = 0; r0 < R; r0 += kSgRouteWaves) {
    if (w < kSgRouteWaves && r0 + w < R)
      MoeSgStageRouteRow<R>(a.logits + (size_t)(r0 + w) * (kExperts + 1), r0 + w, w, st, rt);
    if constexpr (R > kSgRouteWaves) __syncthreads();
  }
  if (t == 0) st.n = 0;
  __syncthreads();
  if (t < slots) rt.occ[t] = MoeSlotOcc(rt.sel, t);
  __syncthreads();
  if (t < slots) {
    const int u = MoeSlotJob(rt.sel, rt.occ, t), j = rt.occ[t] % kMaxRows;
    rt.map[t] = u;
    rt.mapj[t] = j;
    rt.rows[u * R + j] = (uint8_t)(t / kTopK);
    if (j == 0) {
      st.list[u] = rt.sel[t];
      st.count[u] = MoeSlotCount(rt.sel, rt.occ, R, t);
      atomicAdd(&st.n, 1);
    }
  }
  __syncthreads();
  if (t < st.n) st.row_pack[t] = MoeSgStagePackRows(&rt.rows[t * R], st.count[t]);
  if (t < R * kSlots) {
    const int r = t / kSlots, k = t - r * kSlots;
    const int u = k < kTopK ? rt.map[r * kTopK + k] : MoeSharedJob(R, r);
    const int j = k < kTopK ? rt.mapj[r * kTopK + k] : MoeSharedRow(r);
    const LinJob& d = a.dn[u];
    st.cpart[t] = d.partial + (size_t)j * d.O;
    st.csvh[t] = k < kTopK ? LinExpertOutScale(a.experts[st.list[u]], 2) : d.svh;
  }
  __syncthreads();
}

// Bit-exact dynamic top-K + Eq. 4 alpha_norm softmax for R = 1, matching MoeRouteDynKernel.
__device__ __forceinline__ void MoeSgStageRouteRowDyn(const float* __restrict__ lg, int top_k, int alpha_norm,
                                                      MoeSgRouteStateDyn<kMaxRuntimeMoeTopK>& st,
                                                      MoeSgRouteScratchDyn<kMaxRuntimeMoeTopK>& rt) {
  const int lane = threadIdx.x & 31;
  const int denom_k = alpha_norm ? kTopK : top_k;
  const int need_k = top_k > denom_k ? top_k : denom_k;
  if (top_k < 1 || need_k > kMaxRuntimeMoeTopK || need_k > kExperts) __builtin_trap();
  constexpr int kPer = kExperts / 32;
  float v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) v[j] = lg[lane + 32 * j];
  if (lane < top_k) rt.sel[lane] = lane;
  if (lane < need_k) rt.top[lane] = 0.f;
  float mx = v[0];
#pragma unroll
  for (int j = 1; j < kPer; ++j) mx = fmaxf(mx, v[j]);
  int rk = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float o = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), j));
    rk += (o > mx) || (o == mx && j < lane);
  }
  const unsigned at = (unsigned)__ballot(rk == need_k - 1);
  const float T = at ? __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), __builtin_ctz(at))) : -INFINITY;
  float* cv = rt.cv;
  uint16_t* ci = rt.ci;
  const unsigned lower = (1u << lane) - 1;
  int n = 0;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const bool c = v[j] >= T;
    const unsigned m = (unsigned)__ballot(c);
    if (c) {
      const int q = n + __popc(m & lower);
      cv[q] = v[j];
      ci[q] = (uint16_t)(lane + 32 * j);
    }
    n += __popc(m);
  }
  MoeWaveSync();
  for (int i = lane; i < n; i += 32) {
    const float x = cv[i];
    const int e = (int)ci[i];
    int rank = 0;
    for (int q = 0; q < n; ++q) {
      const float o = cv[q];
      rank += (o > x) || (o == x && (int)ci[q] < e);
    }
    if (rank < need_k) {
      if (rank < top_k) rt.sel[rank] = e;
      rt.top[rank] = x;
    }
  }
  MoeWaveSync();
  const float* sl = rt.top;
  float sum = 0.f;
  for (int k = 0; k < denom_k; ++k) sum += __expf(sl[k] - sl[0]);
  if (lane < top_k) st.wts[lane] = __expf(sl[lane] - sl[0]) / sum;
  if (lane == 0) st.wts[top_k] = Sigmoid(lg[kExperts]);
}

__device__ __forceinline__ void MoeSgStagePrologueDyn(const MoeSgStageArgs& a,
                                                      MoeSgRouteStateDyn<kMaxRuntimeMoeTopK>& st,
                                                      MoeSgRouteScratchDyn<kMaxRuntimeMoeTopK>& rt) {
  const int t = threadIdx.x, w = t >> 5;
  const int top_k = a.top_k;
  const int slots_k = top_k + 1;
  if (w == 0) MoeSgStageRouteRowDyn(a.logits, top_k, a.alpha_norm, st, rt);
  if (t == 0) {
    st.n = 0;
    st.top_k = top_k;
  }
  __syncthreads();
  if (t < top_k) rt.occ[t] = MoeSlotOcc(rt.sel, t);
  __syncthreads();
  if (t < top_k) {
    const int u = MoeSlotJob(rt.sel, rt.occ, t), j = rt.occ[t] % kMaxRows;
    rt.map[t] = u;
    rt.mapj[t] = j;
    if (j == 0) {
      st.list[u] = rt.sel[t];
      st.count[u] = MoeSlotCountDyn(rt.sel, rt.occ, top_k, t);
      atomicAdd(&st.n, 1);
    }
  }
  __syncthreads();
  if (t < st.n) st.row_pack[t] = 0u;  // R = 1: every compact row maps to activation row 0
  if (t < slots_k) {
    const int u = t < top_k ? rt.map[t] : top_k;
    const int j = t < top_k ? rt.mapj[t] : 0;
    const LinJob& d = a.dn[u];
    st.cpart[t] = d.partial + (size_t)j * d.O;
    st.csvh[t] = t < top_k ? LinExpertOutScale(a.experts[st.list[u]], 2) : d.svh;
  }
  __syncthreads();
}

// Planned job slot u with the routed expert pointers (m: 0 gate, 1 up, 2 down) without mutating global jobs.
template <int R, bool DynK = false>
__device__ __forceinline__ LinJob MoeSgStageJob(const LinJob* jobs, int index, int u, int m,
                                                const ExpertPtrs* __restrict__ experts,
                                                const MoeSgRouteStateOf<R, DynK>& st, int top_k = kTopK) {
  LinJob j = jobs[index];
  const int U = DynK ? R * top_k : R * kTopK;
  if (u >= U) return j;
  int K = 0, rows = j.R;
  if (u < st.n) {
    const ExpertPtrs& ep = experts[st.list[u]];
    LinJobSetExpert(j, ep, m);
    K = ep.K[m];
    rows = st.count[u];
  }
  j.K = K;
  j.R = rows;
  return j;
}

// One wave combines 128-column Hadamard block `blk` across all R rows in exact MoeRowsCombineKernel slot order.
// Uses compact slot batching (kG = 3 on Qwen4, 4 on Flash-Next) and loads residual streams after the slot loop
// to keep VGPR pressure strictly below the K4 stream-grid body (0 spills).
template <int R, bool DynK = false>
__device__ __forceinline__ void MoeSgStageCombineBlock(const MoeSgStageArgs& a, int blk,
                                                       const MoeSgRouteStateOf<R, DynK>& st) {
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  if constexpr (!DynK) {
    constexpr int kG = (kSlots % 3 == 0) ? 3 : 4;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
      float y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int k0 = 0; k0 < kSlots; k0 += kG) {
        float raw[kG][4], wk[kG];
        uint2 hs[kG];
#pragma unroll
        for (int q = 0; q < kG; ++q) {
          const int k = k0 + q;
          if (k >= kSlots) break;
          const float4 p = *reinterpret_cast<const float4*>(st.cpart[r * kSlots + k] + c0);
          raw[q][0] = p.x;
          raw[q][1] = p.y;
          raw[q][2] = p.z;
          raw[q][3] = p.w;
          hs[q] = *reinterpret_cast<const uint2*>(st.csvh[r * kSlots + k] + c0);
          wk[q] = st.wts[r * kSlots + k];
        }
#pragma unroll
        for (int q = 0; q < kG; ++q) {
          const int k = k0 + q;
          if (k >= kSlots) break;
          float v[4];
          LinOutLane<true>(raw[q], reinterpret_cast<const __half*>(&hs[q]), v);
          // Explicit fmaf keeps single-rounding accumulation in the same block before the optional
          // ablation branch so LLVM cannot hoist v_mul_f32 across the CFG edge (Issue #356).
#pragma unroll
          for (int i = 0; i < 4; ++i) y[i] = fmaf(wk[q], v[i], y[i]);
          if (k == kTopK && a.abl_ys) {
            float4 sv{v[0], v[1], v[2], v[3]};
            *reinterpret_cast<float4*>(a.abl_ys + (size_t)r * kHidden + c0) = sv;
          }
          if (k == kTopK && blk == 0 && lane == 0 && a.abl_wts) a.abl_wts[(size_t)r * kSlots + kTopK] = wk[q];
        }
      }
      if (!a.post) {
        float4 out{y[0], y[1], y[2], y[3]};
        *reinterpret_cast<float4*>(a.H + (size_t)r * kHidden + c0) = out;
        continue;
      }
      float gs[kStreams], hv[kStreams][4];
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        gs[s] = a.post[r * kStreams + s];
        const float4 h = *reinterpret_cast<const float4*>(a.H + ((size_t)r * kStreams + s) * kHidden + c0);
        hv[s][0] = h.x;
        hv[s][1] = h.y;
        hv[s][2] = h.z;
        hv[s][3] = h.w;
      }
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        float4 h;
        h.x = fmaf(gs[s], y[0], hv[s][0]);
        h.y = fmaf(gs[s], y[1], hv[s][1]);
        h.z = fmaf(gs[s], y[2], hv[s][2]);
        h.w = fmaf(gs[s], y[3], hv[s][3]);
        *reinterpret_cast<float4*>(a.H + ((size_t)r * kStreams + s) * kHidden + c0) = h;
      }
    }
  } else {
    static_assert(R == 1);
    const int top_k = __builtin_amdgcn_readfirstlane(st.top_k);
    const int slots = top_k + 1;
    float y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k = 0; k < slots; ++k) {
      const float4 p = *reinterpret_cast<const float4*>(st.cpart[k] + c0);
      const float raw[4] = {p.x, p.y, p.z, p.w};
      const uint2 hs = *reinterpret_cast<const uint2*>(st.csvh[k] + c0);
      const float wk = st.wts[k];
      float v[4];
      LinOutLane<true>(raw, reinterpret_cast<const __half*>(&hs), v);
      // Explicit fmaf before optional ablation branch keeps single-rounding FMA (Issue #356 / #360).
#pragma unroll
      for (int i = 0; i < 4; ++i) y[i] = fmaf(wk, v[i], y[i]);
      if (k == top_k && a.abl_ys) {
        float4 sv{v[0], v[1], v[2], v[3]};
        *reinterpret_cast<float4*>(a.abl_ys + c0) = sv;
      }
      if (k == top_k && blk == 0 && lane == 0 && a.abl_wts) a.abl_wts[top_k] = wk;
    }
    if (!a.post) {
      float4 out{y[0], y[1], y[2], y[3]};
      *reinterpret_cast<float4*>(a.H + c0) = out;
      return;
    }
    float gs[kStreams], hv[kStreams][4];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      gs[s] = a.post[s];
      const float4 h = *reinterpret_cast<const float4*>(a.H + (size_t)s * kHidden + c0);
      hv[s][0] = h.x;
      hv[s][1] = h.y;
      hv[s][2] = h.z;
      hv[s][3] = h.w;
    }
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float4 h;
      h.x = fmaf(gs[s], y[0], hv[s][0]);
      h.y = fmaf(gs[s], y[1], hv[s][1]);
      h.z = fmaf(gs[s], y[2], hv[s][2]);
      h.w = fmaf(gs[s], y[3], hv[s][3]);
      *reinterpret_cast<float4*>(a.H + (size_t)s * kHidden + c0) = h;
    }
  }
}

// Persistent fused-stage stream-grid kernel for R = 1..8 across supported (KR, KS) width pairs
// (plus R = 1, DynK = true for -prime / CRUCIBLE_MOE_TOP_K).
// Control word layout in a.ctl (all zeroed on entry and reset to zero by the last exiting wave):
//   [0]                        claim counter
//   [1]                        exiting-wave counter
//   [2 .. 2 + 8*J - 1]         per-job gate/up block counters [0..4] and mid-done counter [5]
//   [2 + 8*J .. +kSgCombBlocks) per-128-col-block combine arrival counters
template <int R, int D, int DS, int CACHE = 4, int MUT = 0, int WPE = 1, int CBG = 1, int CBD = 1, int NPO = 0,
          int KR = 4, int KS = 6, bool DynK = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE)))
MoeSgStageKernel(MoeSgStageArgs a) {
  static_assert(R >= 1 && R <= kMoeSgStageMaxR);
  static_assert(!DynK || R == 1, "DynK specialization serves R = 1");
  static_assert(2 + kSgJobWords * MoeExpertJobs(1, kMaxRuntimeMoeTopK) + kSgCombBlocks <=
                    MoeSgCtlWords(kMaxRuntimeMoeTopK),
                "ctl words must hold DynK combine counters");
  static_assert(CBG == 1, "StageX gate/up units span one column block");
  static_assert(8 % CBD == 0 && kSgDnUnits % CBD == 0, "CBD must divide 8 so each down unit maps to one 128-col block");
  constexpr int NP = NPO & 15, OPT = NPO >> 4;
  constexpr bool kShLast = (OPT & 1) != 0, kFastMid = (OPT & 2) != 0;
  constexpr bool kDefer = (OPT & 4) != 0;
  constexpr int kLead = (OPT >> 8) & 0xFF;
  constexpr bool kLate = kLead > 0, kHold = (OPT & 8) != 0;
  constexpr bool kHoldMid = kHold && (OPT & 16) != 0;
  constexpr unsigned kHoldBlocks = (OPT >> 16) & 7 ? (OPT >> 16) & 7 : 255u;
  constexpr unsigned kRelQ = (OPT >> 19) & 15, kStartQ = (OPT >> 23) & 15 ? (OPT >> 23) & 15 : 4u;
  static_assert(!kDefer, "MoeSgStageKernel uses synchronous gate/up completion");
  static_assert(NP >= 2 && NP <= 5, "MoeSgStageKernel uses MoeSgRowsSet bodies");

  constexpr bool kStagedK6 = MoeSgStageUseStagedK6(R, KS);
  constexpr int kWtDwords = SgWtLdsDwords(KR, KS, kStagedK6);
  __shared__ MoeSgRouteStateOf<R, DynK> st;
  alignas(16) __shared__ union {
    struct {
      alignas(16) uint32_t xl[8][2 * R * 32 + 32];
      alignas(16) uint32_t wt[kWtDwords > 0 ? 8 : 1][kWtDwords > 0 ? kWtDwords : 1];
    } run;
    MoeSgRouteScratchOf<R, DynK> rt;
  } smem;
  static_assert(sizeof(st) + sizeof(smem) <= 32768,
                "MoeSgStageKernel LDS must stay <= 32 KiB for >= 2 blocks/CU occupancy");

  if constexpr (kHold && !kHoldMid) {
    if (blockIdx.x == 0 && threadIdx.x == 0) LookaheadHold(kHoldBlocks);
  }
  if constexpr (!DynK) MoeSgStagePrologue<R>(a, st, smem.rt);
  else MoeSgStagePrologueDyn(a, st, smem.rt);

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  uint32_t* xw = smem.run.xl[wave];
  uint32_t* wt_w = kWtDwords > 0 ? smem.run.wt[wave] : nullptr;
  unsigned* ctl = a.ctl;

  auto get_top_k = [&]() -> int {
    if constexpr (!DynK) return kTopK;
    else return __builtin_amdgcn_readfirstlane(st.top_k);
  };
  constexpr int NS = 1;
  static_assert(DynK || MoeExpertJobs(R) - R * kTopK == 1, "R <= kMoeSgStageMaxR has one shared chunk");
  const int n = __builtin_amdgcn_readfirstlane(st.n);
  const int nj = NS + n;
  constexpr int GU = kSgGuUnits / CBG, DN = kSgDnUnits / CBD, GB = 8 / CBG;
  const unsigned n_gu = (unsigned)nj * GU, total = n_gu + (unsigned)nj * DN;

  unsigned c = __builtin_amdgcn_readfirstlane(__shfl(SgClaim(ctl, lane), 0));
  while (c < total) {
    if constexpr (kHoldMid) {
      if (c == gridDim.x * 2 * kStartQ && lane == 0) LookaheadHold(kHoldBlocks);
      if constexpr (kRelQ > 0) {
        if (c + gridDim.x * 2 * kRelQ == total && lane == 0) LookaheadHold(0u);
      }
    }
    const unsigned cn_raw = kLate ? 0u : SgClaim(ctl, lane);
    unsigned cn_late = 0;
    const bool is_gu = c < n_gu;
    const unsigned cc = is_gu ? c : c - n_gu;
    const int li = (int)(cc / (is_gu ? GU : DN));
    const int k = (int)(cc - li * (is_gu ? GU : DN));
    const int top_k_pre = get_top_k();
    const int U_pre = DynK ? top_k_pre : R * kTopK;
    const int u = kShLast && !is_gu ? (li < n ? li : U_pre + li - n) : (li < NS ? U_pre + li : li - NS);
    SgLate lt{nullptr, 0, nullptr};
    if constexpr (kLate) lt = SgLate{ctl, kLead, &cn_late};
    const int blk = k / (2 * GB);
    const int mat = is_gu ? (k / GB) % 2 : 2;
    const LinJob j = MoeSgStageJob<R, DynK>(is_gu ? a.gu : a.dn, is_gu ? 2 * u + mat : u, u, mat, a.experts, st, top_k_pre);
    const int cb = is_gu ? 8 * blk + CBG * (k % GB) : CBD * k;
    unsigned* jc = ctl + 2 + kSgJobWords * u;

    if (!is_gu && MUT != 12) {
      if (lane == 0)
        while (__hip_atomic_load(jc + 5, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned)kSgMidBlocks)
          __builtin_amdgcn_s_sleep(1);
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }

    const int K = __builtin_amdgcn_readfirstlane(j.K);
    const int rows = __builtin_amdgcn_readfirstlane(j.R);
    if (is_gu) {
      // Gate/up spans kHidden (32 steps on Qwen4, 40 on Flash-Next), always divisible by an even depth.
      // Using even kGuD avoids odd-D 2*D=10-step round pairing on Flash-Next (zero VGPR spills on both targets).
      constexpr int kGuD = (D & 1) ? (D - 1) : D;
      static_assert((kHidden / 64) % kGuD == 0, "gate/up depth must divide kHidden / 64");
      const uint32_t row_pack = u < U_pre ? __builtin_amdgcn_readfirstlane(st.row_pack[u]) : kMoeSgStageSharedRowPack;
      if constexpr (kLate)
        MoeSgRowsSet<R, NP, kGuD, DS, CACHE, MUT, CBG, true, SgLate, true, KR, KS, kStagedK6>(
            K, rows, j, cb, xw, lt, row_pack, wt_w);
      else
        MoeSgRowsSet<R, NP, kGuD, DS, CACHE, MUT, CBG, false, SgLate, true, KR, KS, kStagedK6>(
            K, rows, j, cb, xw, {}, row_pack, wt_w);

      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      unsigned old = 0;
      if (lane == 0) old = __hip_atomic_fetch_add(jc + blk, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      old = __builtin_amdgcn_readfirstlane(__shfl(old, 0));
      if (old == (unsigned)(2 * GB - 1)) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int top_k_mid = get_top_k();
        const LinJob jg = MoeSgStageJob<R, DynK>(a.gu, u * 2, u, 0, a.experts, st, top_k_mid);
        const LinJob ju = MoeSgStageJob<R, DynK>(a.gu, u * 2 + 1, u, 1, a.experts, st, top_k_mid);
        const LinJob jd = MoeSgStageJob<R, DynK>(a.dn, u, u, 2, a.experts, st, top_k_mid);
        const int drows = __builtin_amdgcn_readfirstlane(jd.R);
        const int mrows = rows < drows ? rows : drows;
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kFastMid) MoeSgMidRowsDispatchJobs<R>(jg, ju, jd, blk, mrows);
        else MoeSgMidJobs(jg, ju, jd, blk, mrows);
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (lane == 0) __hip_atomic_fetch_add(jc + 5, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    } else {
      if constexpr (kLate)
        MoeSgRowsSet<R, NP, D, DS, CACHE, MUT, CBD, true, SgLate, false, KR, KS, kStagedK6>(
            K, rows, j, cb, xw, lt, 0u, wt_w);
      else
        MoeSgRowsSet<R, NP, D, DS, CACHE, MUT, CBD, false, SgLate, false, KR, KS, kStagedK6>(
            K, rows, j, cb, xw, {}, 0u, wt_w);

      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      const int J_cur = DynK ? (get_top_k() + 1) : MoeExpertJobs(R);
      unsigned* const comb_cnt = ctl + 2 + kSgJobWords * J_cur;
      const unsigned comb_target = (unsigned)MoeSgStageCombExpected(nj, CBD) - 1u;
      const int comb_blk = cb >> 3;  // 128-col Hadamard block (8 column blocks)
      unsigned old = 0;
      if (lane == 0) old = __hip_atomic_fetch_add(comb_cnt + comb_blk, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      old = __builtin_amdgcn_readfirstlane(__shfl(old, 0));
      if (old == comb_target) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __builtin_amdgcn_sched_barrier(0);
        MoeSgStageCombineBlock<R, DynK>(a, comb_blk, st);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    c = __builtin_amdgcn_readfirstlane(__shfl(kLate ? cn_late : cn_raw, 0));
  }

  if constexpr (kHoldMid) {
    if (c == total && lane == 0) LookaheadHold(0u);
  }
  unsigned last = 0;
  if (lane == 0) last = atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1;
  if (__builtin_amdgcn_readfirstlane(__shfl(last, 0)) == 1u) {
    // Last wave out: every unit, mid and combine of this launch is done.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int J_end = DynK ? (get_top_k() + 1) : MoeExpertJobs(R);
    const int reset_words = 2 + kSgJobWords * J_end + kSgCombBlocks;
    for (int i = lane; i < reset_words; i += 32) ctl[i] = 0u;
    if constexpr (kHold) {
      if (lane == 0) LookaheadHold(0u);
    }
  }
}

template <int R, int MUT = 0, int D = kSgModeShape12.depth, int WPE = kSgModeShape12.waves,
          int NP = kSgModeShape12.np, int DS = kSgDepthK6, int OPT = kSgModeShape12.opt, int CBD_ = kSgModeShape12.cbd,
          int KR = 4, int KS = 6, bool DynK = false>
int MoeSgStageGrid() {
  static_assert(NP >= 2 && NP <= 5);
  static const int grid = [] {
    const auto kernel = MoeSgStageKernel<R, D, DS, 4, MUT, WPE, 1, CBD_, NP | OPT << 4, KR, KS, DynK>;
    int per = 0, dev = 0;
    HIP_OK(hipGetDevice(&dev));
    hipDeviceProp_t p{};
    HIP_OK(hipGetDeviceProperties(&p, dev));
    HIP_OK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, reinterpret_cast<const void*>(kernel), 256, 0));
    const int blocks = MoeSgGridBlocks(kSgBlocks, per, p.multiProcessorCount);
    if (blocks < 1) {
      std::fputs(MoeSgNoBlockMessage(R, per).c_str(), stderr);
      std::exit(1);
    }
    return blocks;
  }();
  return grid;
}

template <int R, int MUT = 0, int KR = 4, int KS = 6, bool DynK = false>
int MoeSgStageModeGrid() {
  constexpr MoeSgShape s = kSgModeShape12;
  constexpr int kD = MoeSgStageRoutedDepth(R, KR, s.depth);
  constexpr int kDs = MoeSgStageSharedDepth(R, KS);
  constexpr int kW = MoeSgStageWaves(R, KR, s.waves);
  return MoeSgStageGrid<R, MUT, kD, kW, s.np, kDs, s.opt, s.cbd, KR, KS, DynK>();
}

template <int R, int MUT = 0, int KR = 4, int KS = 6, bool DynK = false>
void MoeSgStageModeLaunch(int mode, const MoeSgStageArgs& a, int grid_cap = 0) {
  constexpr MoeSgShape s = kSgModeShape12;
  constexpr int kD = MoeSgStageRoutedDepth(R, KR, s.depth);
  constexpr int kDs = MoeSgStageSharedDepth(R, KS);
  constexpr int kW = MoeSgStageWaves(R, KR, s.waves);
  const auto kernel = MoeSgStageKernel<R, kD, kDs, 4, MUT, kW, 1, s.cbd, s.np | s.opt << 4, KR, KS, DynK>;
  const int grid = MoeSgStageModeGrid<R, MUT, KR, KS, DynK>();
  const int cap = grid_cap > 0 ? grid_cap : MoeSgStageGridCap(mode, R, KR, KS, DynK);
  hipLaunchKernelGGL(kernel, dim3(cap > 0 ? std::min(grid, cap) : grid), dim3(256), 0, 0, a);
}

template <int R, int MUT = 0, bool DynK = false>
void MoeSgStageDispatchWidths(int mode, int kr, int ks, const MoeSgStageArgs& a, int grid_cap = 0) {
  if (kr == 4 && ks == 6) MoeSgStageModeLaunch<R, MUT, 4, 6, DynK>(mode, a, grid_cap);
  else if (kr == 4 && ks == 8) MoeSgStageModeLaunch<R, MUT, 4, 8, DynK>(mode, a, grid_cap);
  else if (kr == 5 && ks == 8) MoeSgStageModeLaunch<R, MUT, 5, 8, DynK>(mode, a, grid_cap);
  else if (kr == 6 && ks == 8) MoeSgStageModeLaunch<R, MUT, 6, 8, DynK>(mode, a, grid_cap);
  else if (kr == 3 && ks == 7) MoeSgStageModeLaunch<R, MUT, 3, 7, DynK>(mode, a, grid_cap);
  else if (kr == 35 && ks == 7) MoeSgStageModeLaunch<R, MUT, 35, 7, DynK>(mode, a, grid_cap);
  else if (kr == 4 && ks == 7) MoeSgStageModeLaunch<R, MUT, 4, 7, DynK>(mode, a, grid_cap);
  else {
    std::fprintf(stderr, "internal error: MoeSgStage unsupported widths kr=%d ks=%d\n", kr, ks);
    std::abort();
  }
}

template <int KR, int KS, int... I>
void MoeSgStageCheckGridsPairOf(std::integer_sequence<int, I...>) {
  (MoeSgStageModeGrid<1 + I, 0, KR, KS, false>(), ...);
  MoeSgStageModeGrid<1, 0, KR, KS, true>();
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_DECODE_MOE_SG_TU) && !defined(MODULAR_DECODE_MOE_SG_K8_TU) && \
    !defined(MODULAR_DECODE_MOE_SG_K7_TU)
void MoeSgStageCheckGrids();
void LaunchMoeSgStageModeModular(int R, int mode, int kr, int ks, const MoeSgStageArgs& a);
#elif !defined(MODULAR_BUILD)
template <int... I>
void MoeSgStageCheckGridsOf(std::integer_sequence<int, I...> seq) {
  MoeSgStageCheckGridsPairOf<4, 6>(seq);
  MoeSgStageCheckGridsPairOf<4, 8>(seq);
  MoeSgStageCheckGridsPairOf<5, 8>(seq);
  MoeSgStageCheckGridsPairOf<6, 8>(seq);
  MoeSgStageCheckGridsPairOf<3, 7>(seq);
  MoeSgStageCheckGridsPairOf<35, 7>(seq);
  MoeSgStageCheckGridsPairOf<4, 7>(seq);
}
inline void MoeSgStageCheckGrids() {
  MoeSgStageCheckGridsOf(std::make_integer_sequence<int, kMoeSgStageMaxR>());
}
#endif  // MODULAR_BUILD && !MODULAR_DECODE_MOE_SG_TU

}  // namespace crucible
