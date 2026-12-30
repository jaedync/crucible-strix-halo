// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rabitq_encode.h"
#include <bit>

namespace crucible::rabitq {
// One wave per vocabulary ID. The binary dot is exact for the rounded
// query, including its negative two's-complement sign plane.
template<int Words = 0>
__device__ __forceinline__ int BinaryDot(const Query* x, const unsigned* words, int count) {
  int dot = 0;
#pragma unroll 3
  for (int j = threadIdx.x % 32; j < (Words ? Words : count); j += 32) {
    const unsigned w = words[j];
#pragma unroll
    for (int b = 0; b < 8; ++b)
      dot += __popc(w & x->plane[b][j]) * (b == 7 ? -128 : (1 << b));
  }
  return 2 * Sum(dot) - x->sum;
}

struct Estimate { float mean, sigma, upper, cs_lo, cs_hi; };
__device__ __forceinline__ Estimate Bound(const Query* x, int dim, Factors w, float sub, float dot, bool refine) {
  const float alpha = refine ? w.alpha2 : w.alpha0;
  const float sigma = (refine ? w.error2 : w.error0) * x->residual;
  const float mean = fmaf(alpha, dot, sub);
  // Keep the deterministic compression errors separate from the random
  // rotation error. Enclose coefficient loss and query rounding by CS.
  const float slack = w.projection_error * x->sub_norm + .00005f * w.norm * x->norm;
  const float radius = w.residual * x->residual + slack;
  const float cs = sub + radius;
  const float err = refine ? w.error2 : w.error0;
  // The code error is perpendicular to w. Its squared length is
  // (D-1)*err², so Pythagoras gives a tighter query-rounding term.
  const float code_norm = sqrtf(w.residual * w.residual + (dim - 1) * err * err);
  const float hi = mean + kZ * sigma + slack + x->error * code_norm;
  return {mean, sigma, fminf(hi, cs), sub - radius, cs};
}

// If the model or input is invalid, fail the whole pass. A NaN must not
// become a losing candidate through an ordered comparison or fminf.
__device__ __forceinline__ void Save(View v, int id, Estimate e, int stage) {
  if (!isfinite(e.mean) || !isfinite(e.sigma) || !isfinite(e.upper) || !isfinite(e.cs_lo) || !isfinite(e.cs_hi))
    atomicExch(&v.packet->bad, 1);
  if (v.audit) {
    auto& a = v.audit[id];
    a.estimate[stage] = e.mean;
    a.sigma[stage] = e.sigma;
    a.upper[stage] = e.upper;
    a.cs_lo[stage] = e.cs_lo;
    a.cs_hi[stage] = e.cs_hi;
  }
}

template<int Words, int Rank>
static __global__ void __launch_bounds__(128) Stage0(View v) {
  const int lane = threadIdx.x % 32, id = blockIdx.x * 4 + threadIdx.x / 32;
  using ProjectionPack = int8_t __attribute__((ext_vector_type(Rank / 32)));
  const auto codes = reinterpret_cast<const ProjectionPack*>(v.projections)[id * 32 + lane];
  const int dot = BinaryDot<Words>(v.x, v.high + id * Words, Words);
  float projection = 0;
#pragma unroll
  for (int j = 0; j < Rank / 32; ++j)
    projection = fmaf(float(codes[j]), v.x->sub[lane * (Rank / 32) + j], projection);
  projection = Sum(projection);
  if (lane) return;
  const auto w = v.factors[id];
  const auto e = Bound(v.x, v.dim, w, projection * w.projection_step, dot * v.x->quantum, false);
  Save(v, id, e, 0);
  v.dots[id] = dot;
  v.rough[id] = e.mean;
  v.upper[id] = e.upper;
  v.chosen[id] = 0;
}

inline void LaunchStage0(View v) {
  auto launch = [&]<int Words>() {
    if (v.rank == 128) Stage0<Words, 128><<<v.rows / 4, 128>>>(v);
    else Stage0<Words, 64><<<v.rows / 4, 128>>>(v);
  };
  switch (v.dim) {
    case kHeadScreenDimQwen4: launch.template operator()<kHeadScreenDimQwen4 / 32>(); break;
    case kHeadScreenDimFlashNext: launch.template operator()<kHeadScreenDimFlashNext / 32>(); break;
    case kMaxDim: launch.template operator()<kMaxDim / 32>(); break;
    default: throw std::invalid_argument("unsupported RaBitQ projection width");
  }
}

// Each shard contributes a distinct real token. The kth exact seed is
// a lower bound on the kth score of the vocabulary, even for a bad proxy.
static __global__ void Seeds(View v) {
  __shared__ int winners[8];
  const int t = threadIdx.x, span = v.rows / gridDim.x;
  int id = blockIdx.x * span + t;
  float best = t < span ? v.rough[id] : -INFINITY;
  for (int i = t + 256; i < span; i += 256) {
    const int j = blockIdx.x * span + i;
    if (v.rough[j] > best) { best = v.rough[j]; id = j; }
  }
#pragma unroll
  for (int s = 16; s; s /= 2) {
    const float other = __shfl_down(best, s, 32);
    const int next = __shfl_down(id, s, 32);
    if (other > best) { best = other; id = next; }
  }
  if (!(t % 32)) winners[t / 32] = t / 32 * 32 < span ? id : blockIdx.x * span;
  __syncthreads();
  if (!t) {
    id = winners[0];
    for (int j : winners) if (v.rough[j] > v.rough[id]) id = j;
    v.x->seeds[blockIdx.x] = id;
  }
}

static __global__ void Cutoff(View v, Plan plan) {
  __shared__ float scores[kSeeds], best, kth;
  const int t = threadIdx.x;
  const float raw = v.exact[v.x->seeds[t]];
  if (!isfinite(raw)) atomicExch(&v.packet->bad, 1);
  const float value = isfinite(raw) ? raw : -INFINITY;
  scores[t] = value;
  if (!t) kth = -INFINITY;
  __syncthreads();
  int rank = 1;
  for (int j = 0; j < int(blockDim.x); ++j) rank += scores[j] > value || (scores[j] == value && j < t);
  if (rank == 1) best = value;
  if (rank == plan.k) kth = value;
  __syncthreads();
  if (!t) {
    v.packet->peak = best;
    v.x->cutoff = plan.Cutoff(best, kth);
  }
}

__device__ __forceinline__ void Refine(View v, int id, bool live) {
  // Equation 14 of 2409.09913, recentered: {−3,−1,1,3} = 2*sign + suffix.
  const int words = v.dim / 32;
  const int extra = BinaryDot(v.x, v.low + id * words, words);
  if (threadIdx.x % 32) return;
  const auto w = v.factors[id];
  const int high = v.dots[id];
  const float sub = fmaf(-w.alpha0, high * v.x->quantum, v.rough[id]);
  const auto e = Bound(v.x, v.dim, w, sub, (2 * high + extra) * v.x->quantum, true);
  Save(v, id, e, 1);
  if (!live) return;
  atomicAdd(&v.packet->stage0, 1);
  v.upper[id] = fminf(e.upper, v.upper[id]);
  if (double(e.upper) >= v.x->cutoff) {
    v.chosen[id] = 1;
    atomicExch(&v.flags[id / 128], 1);
  }
}

static __global__ void __launch_bounds__(128) Stage2(View v) {
  const int id = blockIdx.x * 4 + threadIdx.x / 32;
  const bool live = double(v.upper[id]) >= v.x->cutoff;
  if (live || v.audit) Refine(v, id, live);
}

// When a peak determines the cutoff, most 32-ID spans are empty. Spend
// a lane per ID to find live rows, then the whole wave per suffix dot.
static __global__ void __launch_bounds__(128) SparseStage2(View v) {
  const int id = blockIdx.x * 128 + threadIdx.x;
  unsigned mask = __ballot(double(v.upper[id]) >= v.x->cutoff);
  while (mask) {
    const int next = (id & ~31) + __ffs(mask) - 1;
    Refine(v, next, true);
    mask &= mask - 1;
  }
}

// Use signed atomicMax on a monotone float encoding, including negative logits.
__device__ inline int Ordered(float x) {
  const int bits = __float_as_int(x);
  return bits < 0 ? bits ^ INT_MAX : bits;
}

template<bool Mass>
static __global__ void Gather(View v, double temperature) {
  const int id = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x % 32;
  const bool keep = v.chosen[id];
  if (v.audit) v.audit[id].exact = v.exact[id];
  const unsigned mask = __ballot(keep);
  if (mask) {
    int base = 0;
    if (!lane) base = atomicAdd(&v.packet->count, __popc(mask));
    base = __shfl(base, 0, 32);
    const int slot = base + __popc(mask & ((1u << lane) - 1));
    if (keep && slot < kCap) v.packet->items[slot] = {id, v.exact[id]};
  }
  float upper = keep ? -INFINITY : v.upper[id];
  if constexpr (Mass) {
    // Shift by one exact logit. Round outward, including underflowed terms.
    double m = keep ? 0. : exp((double(upper) - v.packet->peak) / temperature) + 1e-300;
    m = Sum(m);
    if (!lane) atomicAdd(&v.packet->mass, m * (1. + 1e-8));
  }
  upper = Reduce<true>(upper);
  if (!threadIdx.x) atomicMax(&v.x->ordered_max, Ordered(upper));
}

static __global__ void CheckSeeds(View v) {
  const int id = v.x->seeds[threadIdx.x];
  if (v.exact[id] > v.upper[id]) atomicExch(&v.packet->bad, 1);
}

static __global__ void Finish(View v) {
  const int i = v.x->ordered_max;
  v.packet->omitted = __int_as_float(i < 0 ? i ^ INT_MAX : i);
  v.packet->stage2 = v.packet->count;
  if (v.packet->count >= kCap || !isfinite(v.packet->omitted) || !isfinite(v.packet->mass)) v.packet->bad = 1;
}

template<class T, class Rescore>
inline void Evaluate(Index& index, const T* input, Plan plan, bool audit, Rescore exact) {
  if (audit && !index.view.audit) index.view.audit = index.Array<AuditRow>(index.view.rows);
  auto v = index.view;
  if (!audit) v.audit = nullptr;
  Start(v, input);
  LaunchStage0(v);
  // A mixed nucleus still needs k distinct witnesses on flat rows.
  // Powers of two divide every supported vocabulary without a tail.
  constexpr int peak_shards = 16;
  static_assert(std::has_single_bit(unsigned(kSeeds)) && kSeeds <= 256);
  const bool peak = plan.margin < 0 || plan.k == 1;
  const int seeds = peak ? int(std::bit_ceil(unsigned(std::max(peak_shards, plan.k)))) : kSeeds;
  Seeds<<<seeds, 256>>>(v);
  exact(v, seeds);
  Cutoff<<<1, seeds>>>(v, plan);
  if (peak && !audit) SparseStage2<<<v.rows / 128, 128>>>(v);
  else Stage2<<<v.rows / 4, 128>>>(v);
  CheckSeeds<<<1, seeds>>>(v);
  exact(v, 0);
  if (plan.mass) Gather<true><<<v.rows / 256, 256>>>(v, plan.temperature);
  else Gather<false><<<v.rows / 256, 256>>>(v, 0);
  Finish<<<1, 1>>>(v);
  Check(hipGetLastError());
  Check(hipMemcpy(&index.result, v.packet, sizeof(Packet), hipMemcpyDeviceToHost));
  // Count host-side winner rejection as a fallback in the audit as well.
  if (index.Winner() < 0) index.result.bad = 1;
}
}  // namespace crucible::rabitq
