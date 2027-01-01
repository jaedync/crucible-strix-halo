// Post-attention, MoE, final-head, dense-linear, and EXL3 mul1 K=2..8 reuse kernels for inkling2_loop.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/hip_checks.h"
#include "../../layers/keyed_noise.h"
#include "gpu_kernels.h"
#include "gpu_packed_experts.h"
#include "gpu_projections.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace crucible::inkling2 {

// ---------------------------------------------------------------------------
// Kernel 6: InklingPostAttnConvResidualKernel (Post-Attn ShortConv + Boundary Residual)
// ---------------------------------------------------------------------------
// Grid: ((D + 255) / 256, R), Block: 256.
template<class Rows = SerialRows>
__global__ void __launch_bounds__(256) InklingPostAttnConvResidualKernel(
    const float* __restrict__ o_lin, const float* __restrict__ post_attn_conv,
    float* __restrict__ conv_attn_ring, const float* __restrict__ block_residual,
    int n_tokens, int hidden, int sconv_k, bool is_boundary,
    float* __restrict__ residual_out, float* __restrict__ stage_conv_attn = nullptr, Rows rows = {},
    InklingLookaheadMark mark = {}) {
  mark.Publish();
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;

  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_attn_conv + size_t(c) * size_t(sconv_k);
  const float x0 = o_lin[size_t(t) * size_t(hidden) + size_t(c)];
  if (stage_conv_attn && hist_len > 0) stage_conv_attn[size_t(t) * size_t(hidden) + size_t(c)] = x0;
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const int src = rows.History(t, lag);
    const float xl = (src >= 0)
                         ? o_lin[size_t(src) * size_t(hidden) + size_t(c)]
                         : conv_attn_ring[size_t(hist_len + src) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  residual_out[idx] = is_boundary ? y : (block_residual[idx] + y);

  if (n_tokens == 1 && hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_attn_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_attn_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_attn_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

__global__ void __launch_bounds__(256) InklingPostAttnConvResidualSlotsKernel(
    const float* __restrict__ o_lin, const float* __restrict__ post_attn_conv,
    SlotBatchPtrs8 conv_attn_rings, const float* __restrict__ block_residual,
    int n_slots, int hidden, int sconv_k, bool is_boundary,
    float* __restrict__ residual_out) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= hidden || b >= n_slots) return;
  float* conv_attn_ring = conv_attn_rings.ptr[b];
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_attn_conv + size_t(c) * size_t(sconv_k);
  const size_t idx = size_t(b) * size_t(hidden) + size_t(c);
  const float x0 = o_lin[idx];
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = conv_attn_ring[size_t(hist_len - lag) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  residual_out[idx] = is_boundary ? y : (block_residual[idx] + y);
  if (hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_attn_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_attn_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_attn_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

template <class Rows>
__global__ void __launch_bounds__(256) InklingPostAttnConvResidualVerifySlotsKernel(
    const float* __restrict__ o_lin_base, const float* __restrict__ post_attn_conv,
    SlotBatchPtrs8 conv_attn_rings, SlotBatchPtrs8 stage_conv_attn,
    const float* __restrict__ block_residual,
    int n_slots, Rows kv_rows, int hidden, int sconv_k, bool is_boundary,
    float* __restrict__ residual_out) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  const auto layout = VerifyLayout(kv_rows);
  const int b = layout.Slot(row);
  const int t = row - layout.Base(b);
  if (c >= hidden || b >= n_slots) return;
  const float* conv_attn_ring = conv_attn_rings.ptr[b];
  const float* o_lin = o_lin_base + size_t(layout.Base(b)) * size_t(hidden);
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_attn_conv + size_t(c) * size_t(sconv_k);
  const float x0 = o_lin[size_t(t) * size_t(hidden) + size_t(c)];
  if (hist_len > 0 && stage_conv_attn.ptr[b]) {
    stage_conv_attn.ptr[b][size_t(t) * size_t(hidden) + size_t(c)] = x0;
  }
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = (t >= lag)
                         ? o_lin[size_t(t - lag) * size_t(hidden) + size_t(c)]
                         : conv_attn_ring[size_t(hist_len - (lag - t)) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(row) * size_t(hidden) + size_t(c);
  residual_out[idx] = is_boundary ? y : (block_residual[idx] + y);
}

// ---------------------------------------------------------------------------
// Kernel 7: Two waves per workgroup give Mini 64 independent router workgroups.
// Each lane retains the original stride and FP32 accumulation order.
template <int Rows>
__global__ void __launch_bounds__(64) InklingRouterScoresKernel(
    const float* x, DevicePrepMatrix w, int n, int d, int experts, float* scores) {
  const int e = 2 * blockIdx.x + (threadIdx.x >> 5);
  if (e >= experts) return;
  const int lane = threadIdx.x & 31, first = blockIdx.y * Rows;
  const int n_live = (first + Rows <= n) ? Rows : (n - first);
  float acc[Rows] = {};
  if (Rows == 1 && w.type == PrepType::kBf16 && (d & 127) == 0) {
    const uint16_t* w_base = static_cast<const uint16_t*>(w.data) + size_t(e) * d;
    const int src_lane = lane >> 2;
    const int sel_y = (lane >> 1) & 1;
    const int sel_hi = lane & 1;
    const float* x0 = x + size_t(first) * d;
    for (int i0 = 0; i0 < d; i0 += 128) {
      const uint2 w2 = reinterpret_cast<const uint2*>(w_base + i0)[lane];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sl = src_lane + j * 8;
        const uint32_t px = __shfl(w2.x, sl), py = __shfl(w2.y, sl);
        const float weight = UnpackBf16Half(sel_y ? py : px, sel_hi);
        acc[0] += x0[i0 + 32 * j + lane] * weight;
      }
    }
  } else {
    for (int i = lane; i < d; i += 32) {
      const float weight = PrepValue(w, size_t(e) * d + i);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        acc[a] += x[size_t(first + a) * d + i] * weight;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (a >= n_live) break;
    const float logit = crucible::WaveSum(acc[a]);
    if (!lane) scores[size_t(first + a) * experts + e] = DevSigmoid(logit);
  }
}

// Consecutive IDs within each lane let the first set bit break ties across lanes.
__device__ __forceinline__ bool RouteEight(const float* scores, const float* bias, float scale,
                                           int* ids, float* weights) {
  const int lane = threadIdx.x & 31;
  float raw[4], key[4];
  bool ordered = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    raw[i] = scores[4 * lane + i];
    key[i] = raw[i] + bias[4 * lane + i];
    ordered &= isfinite(key[i]);
  }
  if (__ballot(!ordered)) return false;
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float best = fmaxf(fmaxf(key[0], key[1]), fmaxf(key[2], key[3]));
    float peak = best;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) peak = fmaxf(peak, __shfl_xor(peak, step));
    const int winner = __ffs(unsigned(__ballot(best == peak))) - 1;
    const int i = key[0] == best ? 0 : key[1] == best ? 1 : key[2] == best ? 2 : 3;
    const int id = 4 * winner + __shfl(i, winner);
    const float score = __shfl(raw[i], winner);
    if (lane == winner) key[i] = -INFINITY;
    if (lane == 0) {
      ids[k] = id;
      weights[k] = score;
      sum += score;
    }
  }
  if (lane == 0) {
    const float factor = scale / (sum + 1e-20f);
    for (int k = 0; k < 8; ++k) weights[k] *= factor;
  }
  return true;
}

// One wave per token. Compare biased scores but sum unmodified scores in selection order.
__device__ __forceinline__ void RouterSelect(
    const float* scores, const float* bias, int experts, int top_k, float scale, int* ids, float* weights,
    int native_top_k, int alpha_norm, int row) {
  const int lane = threadIdx.x & 31;
  const size_t base = size_t(row) * top_k;
  scores += size_t(row) * experts;
  if (experts == 128 && top_k == 8 && (!alpha_norm || native_top_k == top_k) &&
      RouteEight(scores, bias, scale, ids + base, weights + base)) return;
  const int denom_k = (alpha_norm && native_top_k > 0) ? native_top_k : top_k;
  const int sel_k = top_k > denom_k ? top_k : denom_k;
  constexpr int stripes = kMaxMoeExperts / 32;
  static_assert(kMaxMoeExperts % 32 == 0 && stripes <= 32);
  float raw[stripes], biased[stripes];
  unsigned used = 0;
#pragma unroll
  for (int j = 0; j < stripes; ++j) {
    const int e = lane + 32 * j;
    raw[j] = e < experts ? scores[e] : 0;
    biased[j] = e < experts ? raw[j] + bias[e] : -INFINITY;
  }
  float sum = 0;
  for (int k = 0; k < sel_k; ++k) {
    int best = kMaxMoeExperts;
    float value = -INFINITY, score = 0;
#pragma unroll
    for (int j = 0; j < stripes; ++j) {
      const int e = lane + 32 * j;
      if (e < experts && !(used & (1u << j)) && (best == kMaxMoeExperts || biased[j] > value)) {
        best = e;
        value = biased[j];
        score = raw[j];
      }
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const int other = __shfl_xor(best, step);
      const float v = __shfl_xor(value, step), s = __shfl_xor(score, step);
      // Even an unordered score must outrank an empty lane. Only expert IDs can reach the gather.
      if (best == kMaxMoeExperts || v > value || (v == value && other < best)) {
        best = other;
        value = v;
        score = s;
      }
    }
    best = __shfl(best, 0);
    score = __shfl(score, 0);
    if (lane == (best & 31)) used |= 1u << (best / 32);
    if (!lane) {
      if (k < top_k) {
        ids[base + k] = best;
        weights[base + k] = score;
      }
      if (k < denom_k) sum += score;
    }
  }
  if (!lane) {
    const float factor = scale / (sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) weights[base + k] *= factor;
  }
}

__global__ void __launch_bounds__(32) InklingRouterTopKKernel(
    const float* scores, const float* bias, int experts, int top_k, float scale, int* ids, float* weights,
    int native_top_k = 0, int alpha_norm = 0) {
  RouterSelect(scores, bias, experts, top_k, scale, ids, weights, native_top_k, alpha_norm, blockIdx.x);
}

// Four waves per expert preserve the BF16 split-K reduction.
template <int Rows, bool NT = true, bool Finish = false>
__global__ void __launch_bounds__(128) InklingRouterScoresFastBf16Kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w, int n, int d, int experts, float* __restrict__ scores,
    unsigned* arrived = nullptr, const float* bias = nullptr, int* ids = nullptr, float* weights = nullptr,
    float scale = 0) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int e = blockIdx.x, first = blockIdx.y * Rows;
  if (e >= experts) return;
  const int n_live = (first + Rows <= n) ? Rows : (n - first);
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  const __amdgpu_buffer_rsrc_t w_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(w + size_t(e) * d), short(0), d * 2, 0x31004000);
  const float4* x_ptr[Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) x_ptr[a] = reinterpret_cast<const float4*>(x + size_t(first + (a < n_live ? a : 0)) * d);
  float acc[Rows] = {};
  const int n4 = d >> 2;
  for (int i = tid; i < n4; i += 128) {
    constexpr int kCache = NT ? 6 : 0;
    const U32x2 rw = __builtin_amdgcn_raw_buffer_load_b64(w_rsrc, uint32_t(i) * 8u, 0, kCache);
    const uint2 w2 = make_uint2(rw[0], rw[1]);
    const float w0 = UnpackBf16Half(w2.x, 0), w1 = UnpackBf16Half(w2.x, 1);
    const float w2f = UnpackBf16Half(w2.y, 0), w3 = UnpackBf16Half(w2.y, 1);
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (a >= n_live) break;
      const float4 xv = x_ptr[a][i];
      acc[a] += xv.x * w0 + xv.y * w1 + xv.z * w2f + xv.w * w3;
    }
  }
  __shared__ float s_red[4][Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (a >= n_live) break;
    const float ws = crucible::WaveSum(acc[a]);
    if (lane == 0) s_red[wave][a] = ws;
  }
  __syncthreads();
  if (tid < n_live) {
    const float logit = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
    scores[size_t(first + tid) * experts + e] = DevSigmoid(logit);
  }
  if constexpr (Finish) {
    static_assert(Rows == 1);
    // Only the final workgroup reads peer scores. Release/acquire chains their writes without a spin barrier.
    __shared__ bool last;
    if (tid == 0) {
      last = __hip_atomic_fetch_add(arrived, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == unsigned(experts - 1);
      if (last) __hip_atomic_store(arrived, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (last && wave == 0) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      RouterSelect(scores, bias, 128, 8, scale, ids, weights, 8, 0, 0);
    }
  }
}

inline void LaunchInklingRouter(const InklingAttnPrepParams& p, const DeviceLayerWeights& lw,
                                const Inkling2Geometry& g, int* ids, float* weights, hipStream_t stream,
                                unsigned* arrived = nullptr) {
  if (!crucible::NumericsExact() && lw.router_w.type == PrepType::kBf16 && (p.hidden % 4 == 0)) {
    const auto* w = static_cast<const uint16_t*>(lw.router_w.data);
    if (arrived && p.n_tokens == 1 && g.n_experts == 128 && g.top_k == 8 && g.NativeTopK() == 8) {
      InklingRouterScoresFastBf16Kernel<1, true, true><<<128, 128, 0, stream>>>(
          p.out[0], w, 1, p.hidden, 128, p.scratch, arrived, lw.router_bias, ids, weights, g.route_scale);
      HIP_OK(hipGetLastError());
      return;
    }
    if (p.n_tokens == 1) {
      InklingRouterScoresFastBf16Kernel<1><<<g.n_experts, 128, 0, stream>>>(
          p.out[0], w, 1, p.hidden, g.n_experts, p.scratch);
    } else if (p.n_tokens <= 4) {
      InklingRouterScoresFastBf16Kernel<4><<<dim3(g.n_experts, (p.n_tokens + 3) / 4), 128, 0, stream>>>(
          p.out[0], w, p.n_tokens, p.hidden, g.n_experts, p.scratch);
    } else if (p.n_tokens <= 8) {
      InklingRouterScoresFastBf16Kernel<8, true><<<dim3(g.n_experts, 1), 128, 0, stream>>>(
          p.out[0], w, p.n_tokens, p.hidden, g.n_experts, p.scratch);
    } else {
      InklingRouterScoresFastBf16Kernel<8, false><<<dim3(g.n_experts, (p.n_tokens + 7) / 8), 128, 0, stream>>>(
          p.out[0], w, p.n_tokens, p.hidden, g.n_experts, p.scratch);
    }
  } else {
    const int groups = (g.n_experts + 1) / 2;
    if (p.n_tokens == 1) {
      InklingRouterScoresKernel<1><<<groups, 64, 0, stream>>>(
          p.out[0], lw.router_w, 1, p.hidden, g.n_experts, p.scratch);
    } else {
      InklingRouterScoresKernel<4><<<dim3(groups, (p.n_tokens + 3) / 4), 64, 0, stream>>>(
          p.out[0], lw.router_w, p.n_tokens, p.hidden, g.n_experts, p.scratch);
    }
  }
  HIP_OK(hipGetLastError());
  InklingRouterTopKKernel<<<p.n_tokens, 32, 0, stream>>>(
      p.scratch, lw.router_bias, g.n_experts, g.top_k, g.route_scale, ids, weights,
      g.NativeTopK(), g.moe_alpha_norm ? 1 : 0);
  HIP_OK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Kernel 8a: InklingMoeSoftcapActKernel (Softcapped SwiGLU activation)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMoeSoftcapActKernel(
    const float* __restrict__ expert_gu, int n_tokens, int top_k, int moe_inter,
    float gate_softcap, float up_softcap, bool bf16_act, float* __restrict__ expert_act, bool planar) {
  const size_t total = size_t(n_tokens) * size_t(top_k) * size_t(moe_inter);
  const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (idx >= total) return;
  const size_t slot = idx / size_t(moe_inter);
  const size_t i = idx - slot * size_t(moe_inter);
  const size_t gate = planar ? idx : slot * size_t(2 * moe_inter) + i;
  const float gv = expert_gu[gate];
  const float uv = expert_gu[gate + (planar ? total : size_t(moe_inter))];
  const float act = DevSoftcap(gv, gate_softcap) * DevSigmoid(gv) * DevSoftcap(uv, up_softcap);
  expert_act[idx] = DevMaybeBf16(act, bf16_act);
}

// ---------------------------------------------------------------------------
// Kernel 8b: FP32 Expert Sum + Post-MLP ShortConv + Residual Add
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingMoeWeightedSumKernel(
    const float* __restrict__ expert_out, const float* __restrict__ top_k_w,
    int n_tokens, int top_k, int hidden, bool bf16_act, float* __restrict__ mlp_accum,
    const int* __restrict__ packed_rows) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const size_t slot = size_t(t) * top_k + k;
    const float w = top_k_w[slot];
    const size_t row = packed_rows ? size_t(packed_rows[slot]) : slot;
    const float v = expert_out[row * hidden + c];
    acc += w * v;
  }
  mlp_accum[size_t(t) * size_t(hidden) + size_t(c)] = DevMaybeBf16(acc, bf16_act);
}

template<class Rows = SerialRows, bool AddResidual = true>
__global__ void __launch_bounds__(256) InklingPostMlpConvResidualKernel(
    const float* __restrict__ mlp_accum, const float* __restrict__ post_mlp_conv,
    float* __restrict__ conv_mlp_ring, const float* __restrict__ residual,
    int n_tokens, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out,
    float* __restrict__ tap, int num_taps, float* __restrict__ stage_conv_mlp = nullptr, Rows rows = {}) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) return;
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  const float x0 = mlp_accum[size_t(t) * size_t(hidden) + size_t(c)];
  if (stage_conv_mlp && hist_len > 0) stage_conv_mlp[size_t(t) * size_t(hidden) + size_t(c)] = x0;
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const int src = rows.History(t, lag);
    const float xl = (src >= 0)
                         ? mlp_accum[size_t(src) * size_t(hidden) + size_t(c)]
                         : conv_mlp_ring[size_t(hist_len + src) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(t) * size_t(hidden) + size_t(c);
  if constexpr (AddResidual) {
    const float value = DevMaybeBf16(residual[idx] + y, bf16_act);
    h_out[idx] = value;
    if (tap) tap[size_t(t) * num_taps * hidden + c] = value;
  } else {
    h_out[idx] = y;
  }

  if (n_tokens == 1 && hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_mlp_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_mlp_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_mlp_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

template <bool AddResidual = true, class Rows>
__global__ void __launch_bounds__(256) InklingPostMlpConvResidualVerifySlotsKernel(
    const float* __restrict__ mlp_accum_base, const float* __restrict__ post_mlp_conv,
    SlotBatchPtrs8 conv_mlp_rings, SlotBatchPtrs8 stage_conv_mlp,
    const float* __restrict__ residual,
    int n_slots, Rows kv_rows, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out,
    float* __restrict__ tap, int num_taps) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  const auto layout = VerifyLayout(kv_rows);
  const int b = layout.Slot(row);
  const int t = row - layout.Base(b);
  if (c >= hidden || b >= n_slots) return;
  const float* conv_mlp_ring = conv_mlp_rings.ptr[b];
  const float* mlp_accum = mlp_accum_base + size_t(layout.Base(b)) * size_t(hidden);
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  const float x0 = mlp_accum[size_t(t) * size_t(hidden) + size_t(c)];
  if (hist_len > 0 && stage_conv_mlp.ptr[b]) {
    stage_conv_mlp.ptr[b][size_t(t) * size_t(hidden) + size_t(c)] = x0;
  }
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = (t >= lag)
                         ? mlp_accum[size_t(t - lag) * size_t(hidden) + size_t(c)]
                         : conv_mlp_ring[size_t(hist_len - (lag - t)) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(row) * size_t(hidden) + size_t(c);
  if constexpr (AddResidual) {
    const float value = DevMaybeBf16(residual[idx] + y, bf16_act);
    h_out[idx] = value;
    if (tap) tap[size_t(row) * size_t(num_taps) * size_t(hidden) + size_t(c)] = value;
  } else {
    h_out[idx] = y;
  }
}

// Multi-slot unfused post-MLP ShortConv + residual + optional DFlash tap capture (used only on ablated MLP layers
// so abl_mlp / abl_post_mlp can edit pre- or post-conv outputs cleanly).
template<bool AddResidual = true>
__global__ void __launch_bounds__(256) InklingPostMlpConvResidualSlotsKernel(
    const float* __restrict__ mlp_accum, const float* __restrict__ post_mlp_conv,
    SlotBatchPtrs8 conv_mlp_rings, const float* __restrict__ residual,
    int n_slots, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out,
    float* __restrict__ tap = nullptr, int num_taps = 0) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= hidden || b >= n_slots) return;
  const size_t idx = size_t(b) * size_t(hidden) + size_t(c);
  const float x0 = mlp_accum[idx];
  float* conv_mlp_ring = conv_mlp_rings.ptr[b];
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = conv_mlp_ring[size_t(hist_len - lag) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  if constexpr (AddResidual) {
    const float value = DevMaybeBf16(residual[idx] + y, bf16_act);
    h_out[idx] = value;
    if (tap) tap[size_t(b) * size_t(num_taps) * size_t(hidden) + size_t(c)] = value;
  } else {
    h_out[idx] = y;
  }
  if (hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_mlp_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_mlp_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_mlp_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

// Fused MoE weighted sum + multi-slot post-MLP ShortConv + residual + optional DFlash tap capture
// (eliminates 48 launches/step and the ws.o_lin DRAM round-trip on B=2..8 decode; 100% bit-exact).
__global__ void __launch_bounds__(256) InklingMoeWeightedSumPostConvSlotsKernel(
    const float* __restrict__ expert_out, const float* __restrict__ top_k_w,
    const int* __restrict__ packed_rows, const float* __restrict__ post_mlp_conv,
    SlotBatchPtrs8 conv_mlp_rings, const float* __restrict__ residual,
    int n_slots, int top_k, int hidden, int sconv_k, bool bf16_act, float* __restrict__ h_out,
    float* __restrict__ tap = nullptr, int num_taps = 0) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= hidden || b >= n_slots) return;
  float sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const size_t slot = size_t(b) * top_k + k;
    const float w = top_k_w[slot];
    const size_t row = packed_rows ? size_t(packed_rows[slot]) : slot;
    sum += w * expert_out[row * hidden + c];
  }
  const float x0 = DevMaybeBf16(sum, bf16_act);
  float* conv_mlp_ring = conv_mlp_rings.ptr[b];
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = conv_mlp_ring[size_t(hist_len - lag) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const size_t idx = size_t(b) * size_t(hidden) + size_t(c);
  const float value = DevMaybeBf16(residual[idx] + y, bf16_act);
  h_out[idx] = value;
  if (tap) tap[size_t(b) * size_t(num_taps) * size_t(hidden) + size_t(c)] = value;
  if (hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_mlp_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_mlp_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_mlp_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

// Fused B=1 MoE weighted sum + post-MLP ShortConv + residual + tap + in-place ring update.
// Eliminates 48 launches/token and the ws.o_lin DRAM round-trip on B=1 AR (100% bit-exact).
__global__ void __launch_bounds__(256) InklingMoeWeightedSumPostConv1Kernel(
    const float* __restrict__ expert_out, const float* __restrict__ top_k_w,
    const int* __restrict__ packed_rows, const float* __restrict__ post_mlp_conv,
    float* __restrict__ conv_mlp_ring, const float* __restrict__ residual,
    int top_k, int hidden, int sconv_k, bool bf16_act,
    float* __restrict__ h_out, float* __restrict__ tap) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= hidden) return;
  float sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const float w = top_k_w[k];
    const size_t row = packed_rows ? size_t(packed_rows[k]) : size_t(k);
    sum += w * expert_out[row * hidden + c];
  }
  const float x0 = DevMaybeBf16(sum, bf16_act);
  const int hist_len = sconv_k > 1 ? (sconv_k - 1) : 0;
  const float inv_norm = rsqrtf(float(sconv_k + 1));
  const float* wc = post_mlp_conv + size_t(c) * size_t(sconv_k);
  float acc = x0 * wc[sconv_k - 1];
  for (int lag = 1; lag < sconv_k; ++lag) {
    const float xl = conv_mlp_ring[size_t(hist_len - lag) * size_t(hidden) + size_t(c)];
    acc += xl * wc[sconv_k - 1 - lag];
  }
  const float y = (acc + x0) * inv_norm;
  const float value = DevMaybeBf16(residual[c] + y, bf16_act);
  h_out[c] = value;
  if (tap) tap[c] = value;
  if (hist_len > 0) {
    for (int i = 0; i + 1 < hist_len; ++i) {
      conv_mlp_ring[size_t(i) * size_t(hidden) + size_t(c)] =
          conv_mlp_ring[size_t(i + 1) * size_t(hidden) + size_t(c)];
    }
    conv_mlp_ring[size_t(hist_len - 1) * size_t(hidden) + size_t(c)] = x0;
  }
}

// ---------------------------------------------------------------------------
// Kernel 9: InklingFinalAttnResNormKernel + InklingLogitSoftcapKernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) InklingFinalAttnResNormKernel(
    const float* __restrict__ h_cur, const float* __restrict__ blocks, int n_blocks,
    const float* __restrict__ output_query, const float* __restrict__ final_norm,
    int n_tokens, int hidden, float eps, bool bf16_act, float* __restrict__ out,
    int row_offset = 0, float* final_tap = nullptr, int num_taps = 0) {
  const int local_t = blockIdx.x;
  const int t = row_offset + local_t;
  if (t >= n_tokens) return;
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) float s_h[];  // DevAttnResMixFused stores float4.
  __shared__ float s_red[kMaxAttnResBlocks * 16];
  __shared__ float s_inv[kMaxAttnResBlocks];
  __shared__ float s_p[kMaxAttnResBlocks];

  DevAttnResMixFused(blocks, n_blocks, h_cur, output_query, t, n_tokens, hidden, eps, s_inv, s_p, s_red, s_h);

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float v = s_h[i];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(crucible::BlockSum<256>(sq, s_red) / float(hidden) + eps);
  float* dst = out + size_t(local_t) * size_t(hidden);
  for (int i = tid; i < hidden; i += 256) {
    const float value = DevMaybeBf16(s_h[i] * inv_rms * final_norm[i], bf16_act);
    dst[i] = value;
    if (final_tap) final_tap[size_t(t) * num_taps * hidden + i] = value;
  }
}

__global__ void __launch_bounds__(256) InklingLogitSoftcapKernel(
    float* __restrict__ logits, int n_tokens, int unpadded_vocab, int logit_stride, float softcap) {
  const int v = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (v >= unpadded_vocab || t >= n_tokens) return;
  const size_t idx = size_t(t) * size_t(logit_stride) + size_t(v);
  logits[idx] = DevSoftcap(logits[idx], softcap);
}

// ---------------------------------------------------------------------------
// Dense FP32 linear + MoE kernels (synthetic parity and dense fallback)
// ---------------------------------------------------------------------------
// Share weight loads across independent rows. Retain the R=1 FMA chain
// and WaveSum tree, including when a prefill ends in a partial tile.
template <int R, class Weight>
__global__ void __launch_bounds__(256) InklingDenseLinearKernel(
    const float* __restrict__ x, const Weight* __restrict__ w,
    int in, int out, int stride, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int t = blockIdx.y * R;
  float acc[R]{};
#pragma unroll 4
  for (int i = lane; i < in; i += 32) {
    const Weight raw = w[size_t(o) * in + i];
    float v;
    if constexpr (std::is_same_v<Weight, __half>) v = __half2float(raw);
    else if constexpr (sizeof(Weight) == 2) v = crucible::Bf16(raw);
    else v = raw;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] += x[size_t(t + r) * in + i] * v;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float sum = crucible::WaveSum(acc[r]);
    if (!lane) y[size_t(t + r) * stride + o] = sum;
  }
}

inline void LaunchInklingDense(const Inkling2LinearRef& lin, const float* x, int rows,
                               int stride, float* y, hipStream_t stream) {
  const int cols = (lin.out_dim + 7) / 8;
  const int full = rows - rows % 4;
  const int wide = rows - rows % 8;
  auto launch = [&](const auto* w) {
    if (wide) {
      InklingDenseLinearKernel<8><<<dim3(cols, wide / 8), 256, 0, stream>>>(
          x, w, lin.in_dim, lin.out_dim, stride, y);
      HIP_OK(hipGetLastError());
    }
    if (full != wide) {
      InklingDenseLinearKernel<4><<<cols, 256, 0, stream>>>(
          x + size_t(wide) * lin.in_dim, w, lin.in_dim, lin.out_dim, stride, y + size_t(wide) * stride);
      HIP_OK(hipGetLastError());
    }
    if (rows != full) {
      InklingDenseLinearKernel<1><<<dim3(cols, rows - full), 256, 0, stream>>>(
          x + size_t(full) * lin.in_dim, w, lin.in_dim, lin.out_dim, stride, y + size_t(full) * stride);
      HIP_OK(hipGetLastError());
    }
  };
  if (lin.bf16_w) launch(lin.bf16_w);
  else if (lin.f16_w) launch(lin.f16_w);
  else if (lin.dense_w) launch(lin.dense_w);
  else throw std::invalid_argument("inkling2: missing dense linear weights");
}

__global__ void __launch_bounds__(256) InklingDenseMoeLinearKernel(
    const float* __restrict__ x, const float* __restrict__ w_experts,
    const int* __restrict__ top_k_idx, int n_tokens, int top_k, int in_dim, int out_dim,
    bool input_per_slot, float* __restrict__ y) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const int slot = blockIdx.y;
  if (o >= out_dim || slot >= n_tokens * top_k) return;
  const int t = slot / top_k;
  const int e = top_k_idx[slot];
  const float* xs = x + size_t(input_per_slot ? slot : t) * size_t(in_dim);
  const float* we = w_experts + (size_t(e) * size_t(out_dim) + size_t(o)) * size_t(in_dim);
  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) acc += xs[i] * we[i];
  const float sum = crucible::WaveSum(acc);
  if (lane == 0) y[size_t(slot) * size_t(out_dim) + size_t(o)] = sum;
}

// ---------------------------------------------------------------------------
// Crucible EXL3 mul1 K = 2..8 linear reuse kernels and launcher (engine/exl3/exl3.h)
// ---------------------------------------------------------------------------
// Namespaced wrappers reuse the header-only __device__ helpers (LinScaleLane, LinInLane,
// DispatchLinBaseline, LinWriteBlock) so this header works both standalone and under MODULAR_SKIP_SHARED_GLOBALS.
// The launch grid encodes all items for this one matrix. By-value arguments
// avoid pageable descriptor copies and lifetime barriers between projections.
__global__ void __launch_bounds__(256) InklingExl3InKernel(crucible::LinJob j) {
  const int c0 = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (c0 >= j.I) return;
  const int r = blockIdx.y;
  __half scale_in[4];
  crucible::LinScaleLane(j.suh, c0, scale_in);
  float v[4];
  crucible::LinInLane(j.src + size_t(r) * j.lds + c0, scale_in, v);
  __half* d = j.xh + size_t(r) * j.I + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
}

template <int R, bool Stream = false>
__global__ void __launch_bounds__(256) InklingExl3GemvKernel(crucible::LinJob job) {
  extern __shared__ uint32_t xs[];
  const int blk = blockIdx.x;
  const crucible::GemvItem item{0, 0, blk * 8, 8};
  RoutedDot<R, Stream>(job.K, job, item, xs, false);
  __syncthreads();
  const int wave = threadIdx.x >> 5;
  if (wave < R) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchInkling2Exl3Linear(
    const Inkling2LinearRef& lin, const float* d_src, int n_tokens, int out_stride,
    float* d_dst, Inkling2DeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (!lin.IsExl3() || !crucible::LoadableDecodeK(lin.k) || !lin.suh || !lin.svh) {
    throw std::invalid_argument("inkling2: EXL3 linear requires mul1 K in [2, 8] and non-null tiles/suh/svh");
  }
  if (!d_src || !d_dst || n_tokens <= 0) {
    throw std::invalid_argument("inkling2: invalid EXL3 linear runtime pointers or token count");
  }
  if (lin.in_dim <= 0 || lin.out_dim <= 0 || (lin.in_dim % 128) != 0 || (lin.out_dim % 128) != 0) {
    throw std::invalid_argument("inkling2: EXL3 linear requires positive I and O multiples of 128");
  }
  if (out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2: EXL3 linear out_stride smaller than out_dim");
  }
  if (size_t(lin.in_dim) > ws.max_io || size_t(lin.out_dim) > ws.max_io) {
    throw std::invalid_argument("inkling2: EXL3 linear dimensions exceed workspace max_io");
  }
  if (ws.exl3_r < 1) {
    throw std::invalid_argument("inkling2: workspace exl3_r capacity is zero");
  }

  constexpr int kExl3BatchProjMaxIn = (48 * 1024) / static_cast<int>(sizeof(float));
  // For the vocabulary head, transform once rather than repeating it in thousands of blocks.
  if (lin.out_dim <= 9216 && out_stride == lin.out_dim && lin.in_dim <= kExl3BatchProjMaxIn) {
    Exl3ProjectionBatch batch;
    batch.Add(lin, d_src, d_dst, lin.in_dim, lin.out_dim);
    LaunchExl3Projections(batch, n_tokens, stream);
    return;
  }

  const int a_blocks = lin.in_dim / 16;
  const int b_blocks = lin.out_dim / 16;
  const int n_out_groups = b_blocks / 8;

  for (int r0 = 0; r0 < n_tokens;) {
    const int max_r = (lin.k <= kExl3Row8MaxK) ? ws.exl3_r : std::min(ws.exl3_r, 4);
    const int chunk = Exl3ChunkRows(lin.in_dim, n_tokens - r0, max_r);
    const size_t lds_bytes = CheckedMulBytes(size_t(chunk) * size_t(a_blocks) * 8, sizeof(uint32_t));
    if (lds_bytes > 65536) {
      throw std::invalid_argument("inkling2: EXL3 GEMV input LDS exceeds 64 KiB");
    }

    crucible::LinJob job{};
    job.tiles = lin.tiles;
    job.suh = lin.suh;
    job.svh = lin.svh;
    job.src = d_src + size_t(r0) * size_t(lin.in_dim);
    job.xh = ws.exl3_xh;
    job.partial = ws.exl3_partial;
    job.dst = d_dst + size_t(r0) * size_t(out_stride);
    job.aux = nullptr;
    job.done = nullptr;
    job.cache_policy = 0;
    job.I = lin.in_dim;
    job.O = lin.out_dim;
    job.K = lin.k;
    job.S = 1;
    job.R = chunk;
    job.lds = lin.in_dim;
    job.ldd = out_stride;
    job.epi = crucible::kEpiStore;

    InklingExl3InKernel<<<dim3((lin.in_dim + 1023) / 1024, chunk), 256, 0, stream>>>(job);
    HIP_OK(hipGetLastError());
    if (chunk == 8) {
      InklingExl3GemvKernel<8><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    } else if (chunk == 4) {
      InklingExl3GemvKernel<4><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    } else if (chunk == 2) {
      InklingExl3GemvKernel<2><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    } else if (n_tokens == 1) {
      InklingExl3GemvKernel<1, true><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    } else {
      InklingExl3GemvKernel<1><<<n_out_groups, 256, lds_bytes, stream>>>(job);
    }
    HIP_OK(hipGetLastError());
    r0 += chunk;
  }
}

// ---------------------------------------------------------------------------
// Exact GPU Argmax and Keyed-Noise Sampler (unpenalized T>0, top_k=0, top_p=1, min_p=0)
// ---------------------------------------------------------------------------
// Encodes errors identically to SampleInkling2Token:
//   -1 => NaN or +Inf logit ("nonfinite model logits")
//   -2 => no finite logit   ("model logits have no finite value")
__global__ void __launch_bounds__(256) InklingLogitMaxChunkKernel(
    const float* __restrict__ logits, int stride, int vocab,
    int* __restrict__ chunk_ids, float* __restrict__ chunk_vals) {
  constexpr int kChunks = Inkling2DeviceWorkspace::kSampleChunks;
  const int ch = int(blockIdx.x);
  const int r = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int chunk = (vocab + kChunks - 1) / kChunks;
  const int begin = ch * chunk;
  const int end = min(vocab, begin + chunk);
  const float* row = logits + size_t(r) * size_t(stride);

  bool nonfinite = false;
  bool found = false;
  float best_v = -INFINITY;
  int best_id = -2;
  for (int i = begin + tid; i < end; i += 256) {
    const float v = row[i];
    if (isnan(v) || v == INFINITY) {
      nonfinite = true;
      break;
    }
    if (!isfinite(v)) continue;
    if (!found || v > best_v || (v == best_v && i < best_id)) {
      found = true;
      best_v = v;
      best_id = i;
    }
  }
  if (nonfinite) best_id = -1;

  // Wave reduction: -1 (nonfinite) strictly dominates; otherwise higher value, lower id.
  auto better = [](int id_a, float v_a, int id_b, float v_b) -> bool {
    if (id_a == -1) return id_b != -1;
    if (id_b == -1) return false;
    if (id_a < 0) return false;
    if (id_b < 0) return true;
    return v_a > v_b || (v_a == v_b && id_a < id_b);
  };
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const int oid = __shfl_xor(best_id, m);
    const float ov = __shfl_xor(best_v, m);
    if (better(oid, ov, best_id, best_v)) {
      best_id = oid;
      best_v = ov;
    }
  }
  __shared__ int s_id[8];
  __shared__ float s_val[8];
  const int lane = tid & 31, wave = tid >> 5;
  if (lane == 0) {
    s_id[wave] = best_id;
    s_val[wave] = best_v;
  }
  __syncthreads();
  if (tid == 0) {
    int rid = s_id[0];
    float rv = s_val[0];
    for (int w = 1; w < 8; ++w) {
      if (better(s_id[w], s_val[w], rid, rv)) {
        rid = s_id[w];
        rv = s_val[w];
      }
    }
    chunk_ids[r * kChunks + ch] = rid;
    chunk_vals[r * kChunks + ch] = rv;
  }
}

__global__ void __launch_bounds__(32) InklingLogitMaxMergeKernel(
    int* __restrict__ chunk_ids, float* __restrict__ chunk_vals, int* __restrict__ out_ids) {
  constexpr int kChunks = Inkling2DeviceWorkspace::kSampleChunks;
  const int r = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  int best_id = chunk_ids[r * kChunks + lane];
  float best_v = chunk_vals[r * kChunks + lane];
  auto better = [](int id_a, float v_a, int id_b, float v_b) -> bool {
    if (id_a == -1) return id_b != -1;
    if (id_b == -1) return false;
    if (id_a < 0) return false;
    if (id_b < 0) return true;
    return v_a > v_b || (v_a == v_b && id_a < id_b);
  };
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const int oid = __shfl_xor(best_id, m);
    const float ov = __shfl_xor(best_v, m);
    if (better(oid, ov, best_id, best_v)) {
      best_id = oid;
      best_v = ov;
    }
  }
  if (lane == 0) {
    out_ids[r] = best_id;
    chunk_vals[r * kChunks] = best_v;
  }
}

__global__ void __launch_bounds__(256) InklingLogitKeyedChunkKernel(
    const float* __restrict__ logits, int stride, int vocab,
    const int* __restrict__ max_ids, const float* __restrict__ chunk_vals,
    const uint64_t* __restrict__ seeds, const uint64_t* __restrict__ positions,
    const float* __restrict__ temps,
    int* __restrict__ chunk_ids, double* __restrict__ chunk_rates) {
  constexpr int kChunks = Inkling2DeviceWorkspace::kSampleChunks;
  const int ch = int(blockIdx.x);
  const int r = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int top_id = max_ids[r];
  const float temp = temps[r];
  if (top_id < 0 || !(temp > 0.0f)) {
    if (tid == 0) {
      chunk_ids[r * kChunks + ch] = top_id;
      chunk_rates[r * kChunks + ch] = -1.0;
    }
    return;
  }
  const float max_v = chunk_vals[r * kChunks];
  const uint64_t seed = seeds[r];
  const uint64_t pos = positions[r];
  const double top_u = crucible::sampling::KeyedUniform(seed, pos, top_id);
  const double top_rate = 1.0 / -log(top_u);
  // kMinExponential = -log((2^52 - 0.5) * 2^-52) ~= 1.110223e-16; factor 0.25 gives safe margin.
  constexpr double kMinExp = 1.1102230246251565e-16;
  const double w_floor = top_rate * kMinExp * 0.25;
  const float v_cut = (w_floor > 0.0) ? float(double(max_v) + double(temp) * log(w_floor)) - 1e-3f : -INFINITY;

  const int chunk = (vocab + kChunks - 1) / kChunks;
  const int begin = ch * chunk;
  const int end = min(vocab, begin + chunk);
  const float* row = logits + size_t(r) * size_t(stride);

  double best_rate = -1.0;
  int best_id = -2;
  const double inv_t = 1.0 / double(temp);
  for (int i = begin + tid; i < end; i += 256) {
    const float v = row[i];
    if (v < v_cut || !isfinite(v)) continue;
    const double w = exp((double(v) - double(max_v)) * inv_t);
    if (!(w > 0.0)) continue;
    const double rate = w / -log(crucible::sampling::KeyedUniform(seed, pos, i));
    if (rate > best_rate || (rate == best_rate && (best_id < 0 || i < best_id))) {
      best_rate = rate;
      best_id = i;
    }
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const double orate = __shfl_xor(best_rate, m);
    const int oid = __shfl_xor(best_id, m);
    if (oid >= 0 && (best_id < 0 || orate > best_rate || (orate == best_rate && oid < best_id))) {
      best_rate = orate;
      best_id = oid;
    }
  }
  __shared__ int s_id[8];
  __shared__ double s_rate[8];
  const int lane = tid & 31, wave = tid >> 5;
  if (lane == 0) {
    s_id[wave] = best_id;
    s_rate[wave] = best_rate;
  }
  __syncthreads();
  if (tid == 0) {
    int rid = s_id[0];
    double rr = s_rate[0];
    for (int w = 1; w < 8; ++w) {
      if (s_id[w] >= 0 && (rid < 0 || s_rate[w] > rr || (s_rate[w] == rr && s_id[w] < rid))) {
        rr = s_rate[w];
        rid = s_id[w];
      }
    }
    chunk_ids[r * kChunks + ch] = rid;
    chunk_rates[r * kChunks + ch] = rr;
  }
}

__global__ void __launch_bounds__(32) InklingLogitKeyedMergeKernel(
    const int* __restrict__ chunk_ids, const double* __restrict__ chunk_rates,
    const float* __restrict__ temps, int* __restrict__ out_ids) {
  constexpr int kChunks = Inkling2DeviceWorkspace::kSampleChunks;
  const int r = int(blockIdx.x);
  if (out_ids[r] < 0 || !(temps[r] > 0.0f)) return;
  const int lane = int(threadIdx.x);
  int best_id = chunk_ids[r * kChunks + lane];
  double best_rate = chunk_rates[r * kChunks + lane];
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const double orate = __shfl_xor(best_rate, m);
    const int oid = __shfl_xor(best_id, m);
    if (oid >= 0 && (best_id < 0 || orate > best_rate || (orate == best_rate && oid < best_id))) {
      best_rate = orate;
      best_id = oid;
    }
  }
  if (lane == 0 && best_id >= 0) out_ids[r] = best_id;
}

inline std::vector<int> SampleLogitsOnGpu(
    Inkling2DeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream) {
  if (n_rows <= 0 || n_rows > Inkling2DeviceWorkspace::kSampleMaxRows || vocab <= 0 || stride < vocab) {
    throw std::invalid_argument("inkling2: invalid GPU sampling dimensions");
  }
  std::vector<int> out;
  HipStreamSyncGuard guard{stream};
  out.resize(static_cast<size_t>(n_rows));
  InklingLogitMaxChunkKernel<<<dim3(Inkling2DeviceWorkspace::kSampleChunks, n_rows), 256, 0, stream>>>(
      ws.logits, stride, vocab, ws.sample_chunk_ids, ws.sample_chunk_vals);
  InklingLogitMaxMergeKernel<<<n_rows, 32, 0, stream>>>(
      ws.sample_chunk_ids, ws.sample_chunk_vals, ws.sample_out_ids);
  if (any_sampled) {
    HIP_OK(hipMemcpyAsync(ws.sample_seeds, seeds, size_t(n_rows) * sizeof(uint64_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.sample_positions, positions, size_t(n_rows) * sizeof(uint64_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.sample_temps, temps, size_t(n_rows) * sizeof(float), hipMemcpyHostToDevice, stream));
    InklingLogitKeyedChunkKernel<<<dim3(Inkling2DeviceWorkspace::kSampleChunks, n_rows), 256, 0, stream>>>(
        ws.logits, stride, vocab, ws.sample_out_ids, ws.sample_chunk_vals,
        ws.sample_seeds, ws.sample_positions, ws.sample_temps,
        ws.sample_chunk_ids, ws.sample_chunk_rates);
    InklingLogitKeyedMergeKernel<<<n_rows, 32, 0, stream>>>(
        ws.sample_chunk_ids, ws.sample_chunk_rates, ws.sample_temps, ws.sample_out_ids);
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpyAsync(out.data(), ws.sample_out_ids, size_t(n_rows) * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  guard.Dismiss();
  return out;
}

}  // namespace crucible::inkling2
