// Device half of the extended abliteration write (format crucible.ablate.2, Qwen4 Heretic). Each kernel matches its CPU reference in ablation.h bit for
// bit: AblateAttnInWriteRef and AblateMoeWriteRef. Every product with b = 0 leaves y unchanged, so the identity
// sidecar reproduces the stock write bit for bit.
//
// Only Qwen4 builds include this header. The single-TU build compiles the kernels in engine.hip; the modular build
// compiles them in layers/ablation_ext_tu.hip (MODULAR_ABLATE_EXT_TU) and engine.hip sees the launchers only.
#pragma once

#include <cstdint>
#include "ablation.h"
#if defined(MODULAR_BUILD) && !defined(MODULAR_ABLATE_EXT_TU)
#include <hip/hip_fp16.h>

namespace crucible {
struct LinJob;
struct PrefillMoe;
void LaunchAblateWriteAttnIn(int R, const float* y, const __half* x, int ldx, const float* ab, const float* post,
                             float* H, int ldh, uint32_t stock);
void LaunchAblateWriteMoe(int R, const float* y, const float* ys, int ldys, const float* ab, bool shexp,
                          const float* wts, const float* post, float* H, int ldh, uint32_t stock);
void LaunchMoeRowsSharedY(const LinJob* dn, float* ys, int R);
void LaunchPrefillMoeSharedY(bool half, const PrefillMoe& a, float* ys, int R);
}  // namespace crucible
#else
#include "moe_rows.h"
#include "prefill_moe.h"

namespace crucible {

// The attention input site reads the QSA and the GDN output projection inputs with one width.
static_assert(kQsaOutWidth == kMixerOutWidth && kGdnValueWidth == kMixerOutWidth);

namespace ablation_ext {

__device__ __forceinline__ float Widen(float v) { return v; }
__device__ __forceinline__ float Widen(__half v) { return __half2float(v); }

// AblationDotRefN<N> on one block of kAblateThreads threads: a strided fma per thread, then a halving tree.
template <int N, typename T>
__device__ __forceinline__ float BlockDot(const T* __restrict__ y, const float* __restrict__ a, float* part) {
  const int t = threadIdx.x;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < N / kAblateThreads; ++k)
    acc = __fmaf_rn(Widen(y[t + kAblateThreads * k]), a[t + kAblateThreads * k], acc);
  part[t] = acc;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c = part[0];
  __syncthreads();  // part is reused by the next dot
  return c;
}

// AblateWriteStockRef: a stock row of a mixed request-mode step.
__device__ __forceinline__ void StockRow(const float* __restrict__ yr, const float* __restrict__ pr,
                                         float* __restrict__ hr) {
  const int t = threadIdx.x;
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = pr[s];
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], yr[d], hr[s * kHidden + d]);
  }
}

}  // namespace ablation_ext

// abl_attn_in. One block per row. y: [R][kHidden]; x: the projection input, F16 rows of stride ldx;
// ab: a [kMixerOutWidth], then b [kHidden]. stock: as AblateWriteKernel.
__global__ void __launch_bounds__(kAblateThreads) AblateWriteAttnInKernel(const float* __restrict__ y,
                                                                          const __half* __restrict__ x, int ldx,
                                                                          const float* __restrict__ ab,
                                                                          const float* __restrict__ post,
                                                                          float* __restrict__ H, int ldh,
                                                                          uint32_t stock) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* yr = y + (size_t)r * kHidden;
  float* hr = H + (size_t)r * ldh;
  if (r < 32 && (stock >> r & 1u)) {
    ablation_ext::StockRow(yr, post + r * kStreams, hr);
    return;
  }
  __shared__ float part[kAblateThreads];
  const float c = ablation_ext::BlockDot<kMixerOutWidth>(x + (size_t)r * ldx, ab, part);
  const float* b = ab + kMixerOutWidth;
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
    const float v = __fmaf_rn(-c, b[d], yr[d]);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], v, hr[s * kHidden + d]);
  }
}

// abl_routed (+ abl_shexp). y: the combined MoE output [R][kHidden]; ys: the shared expert output before its
// gate, rows of stride ldys; wts: [R][kSlots], the gate of the shared expert at kTopK; ab: a_r, b_r, a_s, b_s,
// each [kHidden] (a_s and b_s unused without shexp).
__global__ void __launch_bounds__(kAblateThreads) AblateWriteMoeKernel(const float* __restrict__ y,
                                                                       const float* __restrict__ ys, int ldys,
                                                                       const float* __restrict__ ab, int shexp,
                                                                       const float* __restrict__ wts,
                                                                       const float* __restrict__ post,
                                                                       float* __restrict__ H, int ldh,
                                                                       uint32_t stock) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float* yr = y + (size_t)r * kHidden;
  float* hr = H + (size_t)r * ldh;
  if (r < 32 && (stock >> r & 1u)) {
    ablation_ext::StockRow(yr, post + r * kStreams, hr);
    return;
  }
  __shared__ float part[kAblateThreads];
  const float* ysr = ys + (size_t)r * ldys;
  const float* a_r = ab;
  const float* b_r = ab + kHidden;
  const float* a_s = ab + 2 * kHidden;
  const float* b_s = ab + 3 * kHidden;
  const float g = wts[(size_t)r * kSlots + kTopK];
  const float c = ablation_ext::BlockDot<kHidden>(yr, a_r, part);
  const float gr = __fmul_rn(g, ablation_ext::BlockDot<kHidden>(ysr, a_r, part));
  const float gs = shexp ? __fmul_rn(g, ablation_ext::BlockDot<kHidden>(ysr, a_s, part)) : 0.f;
  float gp[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) gp[s] = post[r * kStreams + s];
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
    float v = __fmaf_rn(-c, b_r[d], yr[d]);
    v = __fmaf_rn(gr, b_r[d], v);
    if (shexp) v = __fmaf_rn(-gs, b_s[d], v);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(gp[s], v, hr[s * kHidden + d]);
  }
}

// The shared slot of MoeRowsCombineKernel, alone: the same loads, Hadamard and scale, so ys holds the exact value
// that the combine weights with wts[r * kSlots + kTopK]. ys: [R][kHidden].
__global__ void __launch_bounds__(256) MoeRowsSharedYKernel(const LinJob* __restrict__ dn, float* __restrict__ ys,
                                                            int R) {
  constexpr int kCombBlocks = kHidden / 128;
  const int wv = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wv >= R * kCombBlocks) return;
  const int r = wv / kCombBlocks, blk = wv % kCombBlocks, lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const LinJob& d = dn[MoeSharedJob(R, r)];
  // The EXL3 output transform stays in engine/exl3/: LinOutLane<true> is 0 + p, Wht128Dpp, then times
  // kHadNorm * svh, the arithmetic of the combine's shared slot.
  __half scale[4];
  LinScaleLane(d.svh, c0, scale);
  const float4 p = *reinterpret_cast<const float4*>(d.partial + (size_t)MoeSharedRow(r) * d.O + c0);
  const float raw[4] = {p.x, p.y, p.z, p.w};
  float v[4];
  LinOutLane<true>(raw, scale, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) ys[(size_t)r * kHidden + c0 + i] = v[i];
}

// The shared slot of PrefillMoeCombineKernel<HALF>, alone (LinOutBlock of expert kExperts, row r).
template <bool HALF>
__global__ void __launch_bounds__(256) PrefillMoeSharedYKernel(PrefillMoe a, float* __restrict__ ys) {
  constexpr int kCombBlocks = kHidden / 128;
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (w >= a.dispatch.rows * kCombBlocks) return;
  const int r = w / kCombBlocks, blk = w % kCombBlocks;
  float v[4];
  if constexpr (HALF) LinOutBlockHalf(a.down[kExperts], r, blk, v);
  else LinOutBlock(a.down[kExperts], r, blk, v);
  const int c = blk * 128 + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) ys[(size_t)r * kHidden + c + i] = v[i];
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchAblateWriteAttnIn(int R, const float* y, const __half* x, int ldx, const float* ab,
                                    const float* post, float* H, int ldh, uint32_t stock) {
  AblateWriteAttnInKernel<<<R, kAblateThreads>>>(y, x, ldx, ab, post, H, ldh, stock);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchAblateWriteMoe(int R, const float* y, const float* ys, int ldys, const float* ab, bool shexp,
                                 const float* wts, const float* post, float* H, int ldh, uint32_t stock) {
  AblateWriteMoeKernel<<<R, kAblateThreads>>>(y, ys, ldys, ab, shexp ? 1 : 0, wts, post, H, ldh, stock);
}


// The decode shared y (MoeRowsSharedYKernel) and the prefill shared y (PrefillMoeSharedYKernel), with the grids of
// the combines that they mirror.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchMoeRowsSharedY(const LinJob* dn, float* ys, int R) {
  MoeRowsSharedYKernel<<<(R * (kHidden / 128) + 7) / 8, 256>>>(dn, ys, R);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchPrefillMoeSharedY(bool half, const PrefillMoe& a, float* ys, int R) {
  if (half) PrefillMoeSharedYKernel<true><<<(R * (kHidden / 128) + 7) / 8, 256>>>(a, ys);
  else PrefillMoeSharedYKernel<false><<<(R * (kHidden / 128) + 7) / 8, 256>>>(a, ys);
}

}  // namespace crucible
#endif  // MODULAR_BUILD && !MODULAR_ABLATE_EXT_TU
