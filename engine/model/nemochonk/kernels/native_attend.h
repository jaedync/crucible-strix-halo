// SPDX-License-Identifier: Apache-2.0
// Native prefill DSA attend kernels: compact prefill partials (D),
// direct BF16 K=4096 MX-prepared heads panel merge (F), larger launches (E),
// and optional power-of-two Q scaling (H).
#pragma once

#include "decode.h"
#include "dsa.h"

namespace crucible::nemochonk::kernels::native_attend {

// Half the size of dsa_detail::Partial (1040 vs 2064 bytes): omits constant-zero residual and denom_error.
struct alignas(16) CompactPartial {
  float numerator[256];
  float maximum, denominator;
  float pad[2];
};
static_assert(sizeof(CompactPartial) == 1040);

inline constexpr size_t CompactWorkspaceBytes(int queries, int splits = 2) {
  return queries > 0 && queries <= 65535 && splits > 1 && splits <= 128
             ? size_t(queries) * 16u * size_t(splits) * sizeof(CompactPartial)
             : 0;
}

namespace detail {

using dsa_detail::add_product;
using dsa_detail::DsaU32x4;
using dsa_detail::F16x16;
using dsa_detail::F8;
using dsa_detail::inf;
using dsa_detail::panel_barrier;
using dsa_detail::panel_peer;
using dsa_detail::Partial;
using dsa_detail::selected_row;
using dsa_detail::unpack_e4m3_16;
using dsa_detail::wave_max;
using dsa_detail::wave_sum;

template <bool Pow2Scale>
__device__ __forceinline__ void NormalizeQueryHead(const float* __restrict__ query, int r, int t,
                                                   F16x16 (&qs)[16][16], float (&q_scale)[16]) {
  const int head = t >> 4, chunk = t & 15;
  float q_vals[16];
  float peak = 0.0f;
  const float* q_src = query + size_t(r) * 4096u + size_t(head) * 256u + size_t(chunk) * 16u;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    q_vals[d] = q_src[d];
    peak = fmaxf(peak, fabsf(q_vals[d]));
  }
  peak = fmaxf(peak, panel_peer<8>(peak));
  peak = fmaxf(peak, panel_peer<4>(peak));
  peak = fmaxf(peak, panel_peer<2>(peak));
  peak = fmaxf(peak, panel_peer<1>(peak));
  const float q_up = (peak > 0.0f && peak < 0x1p-120f) ? 0x1p64f : (peak > 0x1p120f ? 0x1p-64f : 1.0f);
  float qs_h, inv_q;
  if constexpr (Pow2Scale) {
    if (peak > 0.0f) {
      // Exact power-of-two floor(log2(peak)): scaling by inv_q shifts only the exponent,
      // preserving all 8 BF16 significand bits exactly in binary16.
      const uint32_t exp_bits = __float_as_uint(peak * q_up) & 0x7f800000u;
      const float qs_up = __uint_as_float(exp_bits);
      inv_q = __uint_as_float((254u << 23) - exp_bits);
      qs_h = (peak < 0x1p-120f) ? (qs_up * 0x1p-64f) : (peak > 0x1p120f ? (qs_up * 0x1p64f) : qs_up);
    } else {
      qs_h = 1.0f;
      inv_q = 0.0f;
    }
  } else {
    qs_h = peak > 0.0f ? peak : 1.0f;
    inv_q = peak > 0.0f ? 1.0f / (qs_h * q_up) : 0.0f;
  }
  if (!chunk) q_scale[head] = qs_h;
  F16x16 qf;
#pragma unroll
  for (int d = 0; d < 16; ++d) qf[d] = _Float16((q_vals[d] * q_up) * inv_q);
  qs[chunk][head] = qf;
}

__device__ __forceinline__ void ScoreKeysBlock(const F16x16 (&qs)[16][16], const float (&q_scale)[16],
                                               const DsaKvRow* const (&row_ptrs)[128], int w, int l16, int half,
                                               float (&score)[128][20]) {
  const int key_i = w * 16 + l16;
  const DsaKvRow* k_ptr = row_ptrs[key_i];
  const bool valid = k_ptr != nullptr;
  const float ks0 = valid ? k_ptr->scale[0] : 0.0f;
  const float ks1 = valid ? k_ptr->scale[1] : 0.0f;
  F8 acc0 = {}, acc1 = {};
#pragma unroll 4
  for (int j = 0; j < 8; ++j) {
    DsaU32x4 raw = {};
    if (valid) __builtin_memcpy(&raw, k_ptr->k + j * 16, 16);
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qs[j][l16], unpack_e4m3_16(raw), acc0);
  }
#pragma unroll 4
  for (int j = 8; j < 16; ++j) {
    DsaU32x4 raw = {};
    if (valid) __builtin_memcpy(&raw, k_ptr->k + j * 16, 16);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qs[j][l16], unpack_e4m3_16(raw), acc1);
  }
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const int head = 2 * h + half;
    const float qs_h = q_scale[head];
    const float d0 = (acc0[h] == 0.0f || ks0 == 0.0f) ? 0.0f : (acc0[h] * 0.0625f) * (ks0 * qs_h);
    const float d1 = (acc1[h] == 0.0f || ks1 == 0.0f) ? 0.0f : (acc1[h] * 0.0625f) * (ks1 * qs_h);
    score[key_i][head] = valid ? (d0 + d1) : -inf;
  }
}

__device__ __forceinline__ void OnlineSoftmaxBlock(int t, float (&score)[128][20], float (&rescale)[16],
                                                   float& maximum, float& denominator) {
  const int sm_head = t >> 4, sm_lane = t & 15;
  float peak = maximum;
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s[j] = score[sm_lane + 16 * j][sm_head];
    peak = fmaxf(peak, s[j]);
  }
  peak = fmaxf(peak, panel_peer<8>(peak));
  peak = fmaxf(peak, panel_peer<4>(peak));
  peak = fmaxf(peak, panel_peer<2>(peak));
  peak = fmaxf(peak, panel_peer<1>(peak));
  float local = 0.0f;
  const float origin = peak == -inf ? 0.0f : peak;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float p = expf(s[j] - origin);
    local += p;
    score[sm_lane + 16 * j][sm_head] = p;
  }
  local += panel_peer<8>(local);
  local += panel_peer<4>(local);
  local += panel_peer<2>(local);
  local += panel_peer<1>(local);
  const float sc = expf(maximum - origin);
  denominator = fmaf(denominator, sc, local);
  maximum = peak;
  if (!sm_lane) rescale[sm_head] = sc;
}

__device__ __forceinline__ void AccumulatePvSubtile(const DsaKvRow* const (&row_ptrs)[128],
                                                    const float (&score)[128][20], const float (&v_scale)[2][128],
                                                    uint8_t (&v_stage)[8][16][36], float (&max_w_lds)[8][16],
                                                    int w, int l16, int half, int v_grp, int bk, F8 (&acc_v)[2]) {
  const DsaKvRow* vp = row_ptrs[bk + l16];
  DsaU32x4 v_raw = {};
  if (vp) __builtin_memcpy(&v_raw, vp->v + w * 32 + half * 16, 16);
  __builtin_memcpy(&v_stage[w][l16][half * 16], &v_raw, 16);

  float vs_max = 0.0f;
#pragma unroll
  for (int kk = 0; kk < 16; ++kk) vs_max = fmaxf(vs_max, v_scale[v_grp][bk + kk]);
  const bool tiny_vs = vs_max > 0.0f && vs_max < 0x1p-64f;
  const float vs_up = tiny_vs ? 0x1p64f : 1.0f;
  const float vs_down = tiny_vs ? 0x1p-64f : 1.0f;
  float w_val[16];
  float max_w = 0.0f;
#pragma unroll
  for (int kk = 0; kk < 16; ++kk) {
    const float wv = score[bk + kk][l16] * (v_scale[v_grp][bk + kk] * vs_up);
    w_val[kk] = wv;
    max_w = fmaxf(max_w, wv);
  }
  if (!half) max_w_lds[w][l16] = max_w;
  const float w_up = (max_w > 0.0f && max_w < 0x1p-120f) ? 0x1p64f : (max_w > 0x1p120f ? 0x1p-64f : 1.0f);
  const float inv_w = max_w > 0.0f ? 1.0f / (max_w * w_up) : 0.0f;
  F16x16 a_frag;
#pragma unroll
  for (int kk = 0; kk < 16; ++kk) a_frag[kk] = _Float16((w_val[kk] * w_up) * inv_w);
  panel_barrier();

  DsaU32x4 raw0, raw1;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    raw0[g] = uint32_t(v_stage[w][4 * g][l16]) | (uint32_t(v_stage[w][4 * g + 1][l16]) << 8) |
              (uint32_t(v_stage[w][4 * g + 2][l16]) << 16) | (uint32_t(v_stage[w][4 * g + 3][l16]) << 24);
    raw1[g] = uint32_t(v_stage[w][4 * g][16 + l16]) | (uint32_t(v_stage[w][4 * g + 1][16 + l16]) << 8) |
              (uint32_t(v_stage[w][4 * g + 2][16 + l16]) << 16) | (uint32_t(v_stage[w][4 * g + 3][16 + l16]) << 24);
  }
  F8 t0 = {}, t1 = {};
  t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, unpack_e4m3_16(raw0), t0);
  t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, unpack_e4m3_16(raw1), t1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float mw = max_w_lds[w][2 * i + half];
    acc_v[0][i] += (t0[i] * mw) * vs_down;
    acc_v[1][i] += (t1[i] * mw) * vs_down;
  }
  panel_barrier();
}

template <bool Pow2Scale = false>
static __global__ void __launch_bounds__(256)
    GatherAttentionFp8Compact(const float* __restrict__ query, const DsaKvRow* __restrict__ cache,
                              const int* __restrict__ ids, DsaBatch batch, int k,
                              CompactPartial* __restrict__ partials) {
  constexpr int Splits = 2;
  __shared__ F16x16 qs[16][16];
  __shared__ float q_scale[16];
  __shared__ const DsaKvRow* row_ptrs[128];
  __shared__ float score[128][20];
  __shared__ float v_scale[2][128];
  __shared__ float rescale[16];
  __shared__ uint8_t v_stage[8][16][36];
  __shared__ float max_w_lds[8][16];

  const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, half = l >> 4;
  const int r = blockIdx.y, split = blockIdx.x;
  const int visible = batch.visible(r), span = min(k, visible);

  NormalizeQueryHead<Pow2Scale>(query, r, t, qs, q_scale);

  float maximum = -inf, denominator = 0.0f;
  F8 acc_v[2] = {};
  const int* row_ids = ids ? ids + size_t(r) * k : nullptr;
  const int v_grp = w >> 2;

  for (int base = split * 128; base < span; base += 128 * Splits) {
    panel_barrier();
    if (t < 128) {
      const DsaKvRow* ptr =
          selected_row<false>(cache, batch.kv_segs, batch.page_ids, row_ids, base + t, span, visible);
      row_ptrs[t] = ptr;
      v_scale[0][t] = ptr ? ptr->scale[2] : 0.0f;
      v_scale[1][t] = ptr ? ptr->scale[3] : 0.0f;
    }
    panel_barrier();
    ScoreKeysBlock(qs, q_scale, row_ptrs, w, l16, half, score);
    panel_barrier();
    OnlineSoftmaxBlock(t, score, rescale, maximum, denominator);
    panel_barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float rs = rescale[2 * i + half];
      acc_v[0][i] *= rs;
      acc_v[1][i] *= rs;
    }
    for (int sub = 0; sub < 8; ++sub) {
      const int bk = sub * 16;
      if (base + bk >= span) break;
      AccumulatePvSubtile(row_ptrs, score, v_scale, v_stage, max_w_lds, w, l16, half, v_grp, bk, acc_v);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto& partial = partials[(size_t(r) * 16u + size_t(2 * i + half)) * Splits + split];
    partial.numerator[w * 32 + l16] = acc_v[0][i];
    partial.numerator[w * 32 + 16 + l16] = acc_v[1][i];
  }
  if (!(t & 15)) {
    auto& partial = partials[(size_t(r) * 16u + size_t(t >> 4)) * Splits + split];
    partial.denominator = denominator;
    partial.maximum = maximum;
  }
}

// Compute exact merge weights and divisor for 2 splits on one Wave32, matching dsa_detail::merge bit-for-bit.
template <bool HasResidual, class P>
__device__ __forceinline__ void ComputeSplit2Weights(const P* __restrict__ src, int lane,
                                                     float (&w_out)[2], float& div_out) {
  float maximum = -inf;
  if (lane < 2) maximum = src[lane].maximum;
  maximum = wave_max(maximum);
  const float origin = maximum == -inf ? 0.0f : maximum;
  float sum = 0.0f, error = 0.0f;
  if (lane < 2) {
    const float w = expf(src[lane].maximum - origin);
    w_out[lane] = w;
    add_product(src[lane].denominator, w, sum, error);
    if constexpr (HasResidual) error = fmaf(src[lane].denom_error, w, error);
  }
  sum = wave_sum<32>(sum, error);
  if (!lane) div_out = sum ? sum : 1.0f;
}

template <bool HasResidual, class P>
__device__ __forceinline__ float MergeSplit2Value(const P* __restrict__ src, float w0, float w1,
                                                  float divisor, int d) {
  float numerator = 0.0f, error = 0.0f;
  add_product(w0, src[0].numerator[d], numerator, error);
  if constexpr (HasResidual) add_product(w0, src[0].residual[d], numerator, error);
  add_product(w1, src[1].numerator[d], numerator, error);
  if constexpr (HasResidual) add_product(w1, src[1].residual[d], numerator, error);
  float s = numerator + error;
  // Adding residual=0.0f in stock merge canonicalizes (-0.0f + -0.0f) to +0.0f without touching nonzero underflow.
  if constexpr (!HasResidual) {
    if (s == 0.0f) s = 0.0f;
  }
  return s / divisor;
}

// Design D standalone merge (FP32 output) matching dsa_detail::merge<> bit-for-bit.
static __global__ void __launch_bounds__(256)
    MergeCompactFp32(const CompactPartial* __restrict__ partials, float* __restrict__ out) {
  __shared__ float w_sh[2], div_sh;
  const int h = blockIdx.x, d = threadIdx.x;
  const CompactPartial* src = partials + size_t(h) * 2u;
  if (d < 32) ComputeSplit2Weights<false>(src, d, w_sh, div_sh);
  __syncthreads();
  out[size_t(h) * 256u + size_t(d)] = MergeSplit2Value<false>(src, w_sh[0], w_sh[1], div_sh, d);
}

// Design F (and D+F): merge 8 consecutive queries per head, MX-prepare each 32-col wave,
// transpose through 4.2 KiB bank-conflict-free LDS, and emit coalesced 128B BF16 K=4096 panel stores.
template <bool HasResidual, class P>
static __global__ void __launch_bounds__(256)
    MergeToPanel(const P* __restrict__ partials, uint16_t* __restrict__ panel_out, int queries, int row_base) {
  __shared__ float w_sh[8][2], div_sh[8];
  alignas(16) __shared__ U32x4 stage[8][33];

  const int h_local = blockIdx.x;
  const int q_base = blockIdx.y * 8;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;

  if (q_base + wave < queries) {
    const P* src = partials + size_t((q_base + wave) * 16 + h_local) * 2u;
    ComputeSplit2Weights<HasResidual>(src, lane, w_sh[wave], div_sh[wave]);
  }
  __syncthreads();

#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (q_base + q >= queries) break;
    const P* src = partials + size_t((q_base + q) * 16 + h_local) * 2u;
    const float value = MergeSplit2Value<HasResidual>(src, w_sh[q][0], w_sh[q][1], div_sh[q], tid);
    uint16_t raw = format::Bfloat(value);
    int peak = raw & 0x7fff;
#pragma unroll
    for (int d = 16; d; d /= 2) peak = max(peak, __shfl_xor(peak, d, 32));
    raw = linear::PrepareAtPeak(raw, peak);
    reinterpret_cast<uint16_t*>(stage[q])[tid] = raw;
  }
  __syncthreads();

  const int col_local = tid >> 3;  // 0..31 (8-col vector within 256-col head)
  const int q = tid & 7;           // 0..7 (query within 8-query tile)
  if (q_base + q < queries) {
    const int row = row_base + q_base + q;
    const size_t dst_idx = (size_t(row >> 7) * 512u + size_t(h_local * 32 + col_local)) * 128u + size_t(row & 127);
    reinterpret_cast<U32x4*>(panel_out)[dst_idx] = stage[q][col_local];
  }
}

static __global__ void __launch_bounds__(256)
    ZeroAttendPanelTailKernel(uint16_t* __restrict__ panel_out, int total_rows) {
  const int tail_start = total_rows & 127;
  if (!tail_start) return;
  const int h_local = blockIdx.x;
  const size_t panel_base = size_t(total_rows >> 7) * 512u;
  const int span = 128 - tail_start;
  const int count = span * 32;
  for (int i = int(threadIdx.x); i < count; i += 256) {
    const int col_local = i / span;
    const int r_in = tail_start + i % span;
    const size_t dst_idx = (panel_base + size_t(h_local * 32 + col_local)) * 128u + size_t(r_in);
    reinterpret_cast<U32x4*>(panel_out)[dst_idx] = U32x4{};
  }
}

}  // namespace detail

inline hipError_t LaunchZeroAttendPanelTail(uint16_t* panel_out, int total_rows, hipStream_t stream) {
  if (!panel_out || total_rows < 0) return hipErrorInvalidValue;
  if ((total_rows & 127) == 0) return hipSuccess;
  detail::ZeroAttendPanelTailKernel<<<16, 256, 0, stream>>>(panel_out, total_rows);
  return hipGetLastError();
}

inline hipError_t LaunchMergeCompactFp32(const CompactPartial* partials, float* out, int queries, hipStream_t stream) {
  if (!partials || !out || queries < 0) return hipErrorInvalidValue;
  if (!queries) return hipSuccess;
  detail::MergeCompactFp32<<<queries * 16, 256, 0, stream>>>(partials, out);
  return hipGetLastError();
}

inline hipError_t LaunchMergeCompactPanel(const CompactPartial* partials, uint16_t* panel_out, int queries,
                                          int row_base, hipStream_t stream) {
  if (!partials || !panel_out || queries < 0 || row_base < 0) return hipErrorInvalidValue;
  if (!queries) return hipSuccess;
  detail::MergeToPanel<false><<<dim3(16, (queries + 7) / 8), 256, 0, stream>>>(partials, panel_out, queries, row_base);
  return hipGetLastError();
}

template <bool Pow2Scale = false>
inline hipError_t LaunchGatherFp8Compact(const float* q, const DsaKvRow* cache, const int* ids, float* out,
                                         DsaBatch batch, int count, CompactPartial* scratch, hipStream_t stream) {
  if (!batch.valid() || count < 0 || count > kDsaTopK) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!q || !out || !scratch || (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) || (count && !ids))
    return hipErrorInvalidValue;
  detail::GatherAttentionFp8Compact<Pow2Scale><<<dim3(2, batch.queries), 256, 0, stream>>>(
      q, cache, ids, batch, count, scratch);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  return LaunchMergeCompactFp32(scratch, out, batch.queries, stream);
}

template <bool Pow2Scale = false>
inline hipError_t LaunchGatherFp8Panel(const float* q, const DsaKvRow* cache, const int* ids, uint16_t* panel_out,
                                       int row_base, DsaBatch batch, int count, CompactPartial* scratch,
                                       hipStream_t stream) {
  if (!batch.valid() || count < 0 || count > kDsaTopK || row_base < 0) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!q || !panel_out || !scratch || (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) ||
      (count && !ids))
    return hipErrorInvalidValue;
  detail::GatherAttentionFp8Compact<Pow2Scale><<<dim3(2, batch.queries), 256, 0, stream>>>(
      q, cache, ids, batch, count, scratch);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  return LaunchMergeCompactPanel(scratch, panel_out, batch.queries, row_base, stream);
}

// Launch stock mqa<DsaKvRow, true> (for prefill rows < kPanelStart) and write directly to BF16 K=4096 panel.
inline hipError_t LaunchMqaPanel(const float* q, const DsaKvRow* cache, const int* ids, uint16_t* panel_out,
                                 int row_base, DsaBatch batch, int count, dsa_detail::Partial* partials,
                                 hipStream_t stream) {
  if (!batch.valid() || count < 0 || count > kDsaTopK || row_base < 0) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!q || !panel_out || !partials || (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) ||
      (count && !ids))
    return hipErrorInvalidValue;
  dsa_detail::mqa<DsaKvRow, true><<<dim3(2, batch.queries), 512, 0, stream>>>(
      q, cache, ids, nullptr, nullptr, batch, count, 2, partials);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  detail::MergeToPanel<true><<<dim3(16, (batch.queries + 7) / 8), 256, 0, stream>>>(
      partials, panel_out, batch.queries, row_base);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_attend
