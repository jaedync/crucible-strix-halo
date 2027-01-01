// Prefill gfx1151 Wave32 WMMA kernels for Inkling 2 (off under CRUCIBLE_EXACT=1):
// 1. InklingAttnPrefillWmmaKernel: BQ=16 x BK=32 Flash-style tiled FP16 WMMA attention (head_dim=128).
// 2. EXL3 WMMA (K=2..8): 32-row kernels with an inline input transform, and 32 to 128-row kernels on packed inputs.
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/prefill_wmma.h"
#include "../../layers/numerics.h"
#include "gpu_kernels.h"
#include "gpu_packed_experts.h"
#include "gpu_projections.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace crucible::inkling2 {

__device__ __forceinline__ float WaveMax32(float v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

// ---------------------------------------------------------------------------
// 1. BQ=16 x BK=32 Wave32 FP16 WMMA Prefill Attention (head_dim == 128, !NumericsExact)
// ---------------------------------------------------------------------------
// Grid: (q_heads, ceil(n_tokens / 16)), Block: 128 (4 waves). LDS: 27,840 B (2 WGs/CU).
template <class Kv = float>
__global__ void __launch_bounds__(128) InklingAttnPrefillWmmaKernel(
    const float* __restrict__ q, const Kv* __restrict__ kv_k, const Kv* __restrict__ kv_v,
    const std::type_identity_t<Kv>* __restrict__ k_chunk, const std::type_identity_t<Kv>* __restrict__ v_chunk,
    const float* __restrict__ bias_table, const float* __restrict__ sinks,
    const float* __restrict__ gate_lin,
    int n_tokens, int pos0, int q_heads, int kv_heads, int rel_ext,
    int sliding_window, int kv_cap, bool is_full, bool bf16_act,
    float* __restrict__ attn_gated_out, int chunk_pitch = 0, KvPages pages = {}) {
  constexpr int HD = 128;
  constexpr int BQ = 16;
  constexpr int BK = 32;
  const int h = blockIdx.x;
  const int q_row0 = blockIdx.y * BQ;
  if (h >= q_heads || q_row0 >= n_tokens) return;

  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * HD;
  const int n_q = min(BQ, n_tokens - q_row0);
  const float inv_sqrt_hd = rsqrtf(float(HD));

  __shared__ __align__(16) _Float16 s_q[BQ][HD];        // 4,096 B (XOR-swizzled c ^ (r & 7))
  __shared__ __align__(16) _Float16 s_k[BK][HD];        // 8,192 B (XOR-swizzled c ^ (r & 7))
  __shared__ __align__(16) _Float16 s_v[HD][BK + 8];    // 10,240 B (transposed [128][40], 16B aligned)
  __shared__ float s_s[2][BQ][BK];                      // 4,096 B
  __shared__ __align__(16) _Float16 s_p[BQ][BK];        // 1,024 B
  __shared__ float s_m[BQ], s_l[BQ], s_alpha[BQ];       // 192 B

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  // Stage Q[0..n_q-1][128] scaled by 1/sqrt(128) into XOR-swizzled FP16 LDS.
  {
    const int r_step = tid >> 5;  // 0..3 (4 rows at a time, 32 lanes * 4 floats = 128)
    const int chunk = lane >> 1;  // 0..15 (8 halves = 16 B)
    const int sub = lane & 1;     // 0..1 (4 halves = 8 B)
    for (int r = r_step; r < BQ; r += 4) {
      H4 h4 = {};
      if (r < n_q) {
        const float* qp = q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4;
        const float4 qv = *reinterpret_cast<const float4*>(qp);
        h4 = {(_Float16)(qv.x * inv_sqrt_hd), (_Float16)(qv.y * inv_sqrt_hd),
              (_Float16)(qv.z * inv_sqrt_hd), (_Float16)(qv.w * inv_sqrt_hd)};
      }
      const int sc_c = chunk ^ (r & 7);
      *reinterpret_cast<H4*>(&s_q[r][sc_c * 8 + sub * 4]) = h4;
    }
  }
  if (tid < BQ) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  const int pos_min = pos0 + q_row0;
  const int pos_max = pos0 + q_row0 + n_q - 1;
  const int k_min = is_full ? 0 : max(0, pos_min - sliding_window + 1);
  const int k_max = pos_max;

  const int k_half = w & 1;   // 0: keys 0..15, 1: keys 16..31
  const int d_half = w >> 1;  // 0: dims 0..63, 1: dims 64..127
  const int r16_sw = row16 & 7;

  crucible::GemmF8 o_acc[2] = {};  // wave w owns d_tiles [w*2, w*2 + 1] (32 output dims)

  static_assert(KvPages::kRows % BK == 0);
  for (int k0 = k_min; k0 <= k_max; k0 += BK) {
    const auto base = pages.Row(kv_k, kv_v, is_full ? k0 : 0, kv_dim);
    // Stage K[32][128] (XOR-swizzled) and V[128][32] (transposed).
    {
      const int chunk = lane >> 1;
      const int sub = lane & 1;
      for (int kk = w; kk < BK; kk += 4) {
        const int pk = k0 + kk;
        H4 kh4 = {}, vh4 = {};
        if (pk <= k_max) {
          const bool from_chunk = (k_chunk != nullptr) && (pk >= pos0);
          const size_t k_idx = from_chunk ? size_t(pk - pos0) : size_t(is_full ? kk : (pk % kv_cap));
          const size_t base_off = k_idx * (from_chunk && chunk_pitch ? chunk_pitch : kv_dim) + size_t(kvh) * HD + lane * 4;
          const float4 kv = LoadKv4((from_chunk ? k_chunk : base.k) + base_off);
          const float4 vv = LoadKv4((from_chunk ? v_chunk : base.v) + base_off);
          kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
          vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
        }
        const int sc_c = chunk ^ (kk & 7);
        *reinterpret_cast<H4*>(&s_k[kk][sc_c * 8 + sub * 4]) = kh4;
        s_v[lane * 4 + 0][kk] = vh4[0];
        s_v[lane * 4 + 1][kk] = vh4[1];
        s_v[lane * 4 + 2][kk] = vh4[2];
        s_v[lane * 4 + 3][kk] = vh4[3];
      }
    }
    __syncthreads();

    // S = Q @ K^T: wave (d_half, k_half) computes [16][16] over 64 head dims (4 WMMA steps).
    crucible::GemmF8 sc_acc = {};
    const int k_row = k_half * 16 + row16;
    const int kr_sw = k_row & 7;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int c0 = d_half * 8 + st * 2;
      const int c1 = c0 + 1;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[row16][(c0 ^ r16_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[row16][(c1 ^ r16_sw) * 8]);
      bp[0] = *reinterpret_cast<const U4*>(&s_k[k_row][(c0 ^ kr_sw) * 8]);
      bp[1] = *reinterpret_cast<const U4*>(&s_k[k_row][(c1 ^ kr_sw) * 8]);
      sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      s_s[d_half][crucible::prefill::FragmentRow(z)][k_row] = sc_acc[z];
    }
    __syncthreads();

    // Online FP32 softmax across the 32 keys (4 rows per wave, 1 lane per key).
    for (int r = w * 4; r < w * 4 + 4; ++r) {
      const int qt = q_row0 + r;
      const int pos_q = pos0 + qt;
      const int pk = k0 + lane;
      const bool valid = (r < n_q) && (pk <= pos_q) && (is_full || pk >= pos_q - sliding_window + 1);
      float sc = valid ? (s_s[0][r][lane] + s_s[1][r][lane]) : -INFINITY;
      if (valid) {
        const int dist = pos_q - pk;
        if (dist >= 0 && dist < rel_ext) {
          sc += bias_table[(size_t(qt) * q_heads + h) * rel_ext + dist];
        }
      }
      const float rmax = WaveMax32(sc);
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, rmax);
      const float l_old = s_l[r];
      const float alpha = (l_old > 0.0f && m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
      const float pval = (valid && m_new > -INFINITY) ? expf(sc - m_new) : 0.0f;
      const float psum = crucible::WaveSum(pval);
      s_p[r][lane] = (_Float16)pval;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = l_old * alpha + psum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

    // Rescale running O accumulators and accumulate P @ V (2 K-steps of 16, 2 N-tiles per wave).
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float a = s_alpha[crucible::prefill::FragmentRow(z)];
      o_acc[0][z] *= a;
      o_acc[1][z] *= a;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int d_col = (w * 2 + u) * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  // Final sink fold + gate sigmoid + output store.
  if (tid < n_q) {
    const float sink = sinks[size_t(q_row0 + tid) * q_heads + h];
    const float m_old = s_m[tid];
    const float l_old = s_l[tid];
    const float m_fin = fmaxf(m_old, sink);
    const float ws_o = (l_old > 0.0f) ? expf(m_old - m_fin) : 0.0f;
    const float l_fin = l_old * ws_o + expf(sink - m_fin);
    s_alpha[tid] = ws_o / l_fin;
  }
  __syncthreads();

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int d_col = (w * 2 + u) * 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = crucible::prefill::FragmentRow(z);
      if (r < n_q) {
        const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
        const float gated = (o_acc[u][z] * s_alpha[r]) * DevSigmoid(gate_lin[oidx]);
        attn_gated_out[oidx] = DevMaybeBf16(gated, bf16_act);
      }
    }
  }
}

// Multi-slot batched verification WMMA attention (BQ=16 x BK=32, 1 WG per (q_head, slot), kv_rows <= 16).
// Reads each slot's KV cache ONCE across all kv_rows (8x fewer KV reads and 8x fewer WGs than per-row GatedVerifySlots).
template <class Kv = float, class Rows>
__global__ void __launch_bounds__(128) InklingAttnVerifySlotsWmmaKernel(
    const float* __restrict__ q, SlotPointers<Kv> kv_ks, SlotPointers<Kv> kv_vs,
    SlotPointers<Kv> stage_ks, SlotPointers<Kv> stage_vs,
    const float* __restrict__ bias_table, const float* __restrict__ sinks,
    const float* __restrict__ gate_lin,
    SlotBatchMeta8 meta, int n_slots, Rows kv_rows,
    int q_heads, int kv_heads, int rel_ext, int sliding_window,
    bool is_full, bool bf16_act, float* __restrict__ attn_gated_out) {
  constexpr int HD = 128;
  constexpr int BQ = 16;
  constexpr int BK = 32;
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= q_heads || b >= n_slots) return;

  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int gqa = q_heads / kv_heads;
  const int kvh = h / gqa;
  const int kv_dim = kv_heads * HD;
  const auto layout = VerifyLayout(kv_rows);
  const int q_row0 = layout.Base(b);
  const int n_q = layout.Width(b);
  const int pos0 = meta.pos[b];
  const int kv_cap = meta.kv_cap[b];
  const KvPages pages = meta.pages[b];
  const Kv* kv_k = kv_ks.ptr[b];
  const Kv* kv_v = kv_vs.ptr[b];
  const Kv* k_chunk = is_full ? nullptr : stage_ks.ptr[b];
  const Kv* v_chunk = is_full ? nullptr : stage_vs.ptr[b];
  const float inv_sqrt_hd = rsqrtf(float(HD));

  __shared__ __align__(16) _Float16 s_q[BQ][HD];
  __shared__ __align__(16) _Float16 s_k[BK][HD];
  __shared__ __align__(16) _Float16 s_v[HD][BK + 8];
  __shared__ float s_s[2][BQ][BK];
  __shared__ __align__(16) _Float16 s_p[BQ][BK];
  __shared__ float s_m[BQ], s_l[BQ], s_alpha[BQ];

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  {
    const int r_step = tid >> 5;
    const int chunk = lane >> 1;
    const int sub = lane & 1;
    for (int r = r_step; r < BQ; r += 4) {
      H4 h4 = {};
      if (r < n_q) {
        const float* qp = q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4;
        const float4 qv = *reinterpret_cast<const float4*>(qp);
        h4 = {(_Float16)(qv.x * inv_sqrt_hd), (_Float16)(qv.y * inv_sqrt_hd),
              (_Float16)(qv.z * inv_sqrt_hd), (_Float16)(qv.w * inv_sqrt_hd)};
      }
      const int sc_c = chunk ^ (r & 7);
      *reinterpret_cast<H4*>(&s_q[r][sc_c * 8 + sub * 4]) = h4;
    }
  }
  if (tid < BQ) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  const int pos_min = pos0;
  const int pos_max = pos0 + n_q - 1;
  const int k_min = is_full ? 0 : max(0, pos_min - sliding_window + 1);
  const int k_max = pos_max;

  const int k_half = w & 1;
  const int d_half = w >> 1;
  const int r16_sw = row16 & 7;

  crucible::GemmF8 o_acc[2] = {};

  static_assert(KvPages::kRows % BK == 0);
  for (int k0 = k_min; k0 <= k_max; k0 += BK) {
    const auto base = pages.Row(kv_k, kv_v, is_full ? k0 : 0, kv_dim);
    {
      const int chunk = lane >> 1;
      const int sub = lane & 1;
      for (int kk = w; kk < BK; kk += 4) {
        const int pk = k0 + kk;
        H4 kh4 = {}, vh4 = {};
        if (pk <= k_max) {
          const bool from_chunk = (k_chunk != nullptr) && (pk >= pos0);
          const size_t k_idx = from_chunk ? size_t(pk - pos0) : size_t(is_full ? kk : (pk % kv_cap));
          const size_t base_off = k_idx * kv_dim + size_t(kvh) * HD + lane * 4;
          const float4 kv = LoadKv4((from_chunk ? k_chunk : base.k) + base_off);
          const float4 vv = LoadKv4((from_chunk ? v_chunk : base.v) + base_off);
          kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
          vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
        }
        const int sc_c = chunk ^ (kk & 7);
        *reinterpret_cast<H4*>(&s_k[kk][sc_c * 8 + sub * 4]) = kh4;
        s_v[lane * 4 + 0][kk] = vh4[0];
        s_v[lane * 4 + 1][kk] = vh4[1];
        s_v[lane * 4 + 2][kk] = vh4[2];
        s_v[lane * 4 + 3][kk] = vh4[3];
      }
    }
    __syncthreads();

    crucible::GemmF8 sc_acc = {};
    const int k_row = k_half * 16 + row16;
    const int kr_sw = k_row & 7;
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int c0 = d_half * 8 + st * 2;
      const int c1 = c0 + 1;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[row16][(c0 ^ r16_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[row16][(c1 ^ r16_sw) * 8]);
      bp[0] = *reinterpret_cast<const U4*>(&s_k[k_row][(c0 ^ kr_sw) * 8]);
      bp[1] = *reinterpret_cast<const U4*>(&s_k[k_row][(c1 ^ kr_sw) * 8]);
      sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      s_s[d_half][crucible::prefill::FragmentRow(z)][k_row] = sc_acc[z];
    }
    __syncthreads();

    for (int r = w * 4; r < w * 4 + 4; ++r) {
      const int qt = q_row0 + r;
      const int pos_q = pos0 + r;
      const int pk = k0 + lane;
      const bool valid = (r < n_q) && (pk <= pos_q) && (is_full || pk >= pos_q - sliding_window + 1);
      float sc = valid ? (s_s[0][r][lane] + s_s[1][r][lane]) : -INFINITY;
      if (valid) {
        const int dist = pos_q - pk;
        if (dist >= 0 && dist < rel_ext) {
          sc += bias_table[(size_t(qt) * q_heads + h) * rel_ext + dist];
        }
      }
      const float rmax = WaveMax32(sc);
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, rmax);
      const float l_old = s_l[r];
      const float alpha = (l_old > 0.0f && m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
      const float pval = (valid && m_new > -INFINITY) ? expf(sc - m_new) : 0.0f;
      const float psum = crucible::WaveSum(pval);
      s_p[r][lane] = (_Float16)pval;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = l_old * alpha + psum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float a = s_alpha[crucible::prefill::FragmentRow(z)];
      o_acc[0][z] *= a;
      o_acc[1][z] *= a;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int d_col = (w * 2 + u) * 16 + row16;
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  if (tid < n_q) {
    const float sink = sinks[size_t(q_row0 + tid) * q_heads + h];
    const float m_old = s_m[tid];
    const float l_old = s_l[tid];
    const float m_fin = fmaxf(m_old, sink);
    const float ws_o = (l_old > 0.0f) ? expf(m_old - m_fin) : 0.0f;
    const float l_fin = l_old * ws_o + expf(sink - m_fin);
    s_alpha[tid] = ws_o / l_fin;
  }
  __syncthreads();

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int d_col = (w * 2 + u) * 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = crucible::prefill::FragmentRow(z);
      if (r < n_q) {
        const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
        const float gated = (o_acc[u][z] * s_alpha[r]) * DevSigmoid(gate_lin[oidx]);
        attn_gated_out[oidx] = DevMaybeBf16(gated, bf16_act);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Inline & Pre-Transformed Fused-WHT128 EXL3 Wave32 WMMA (K = 2..8, !NumericsExact)
// ---------------------------------------------------------------------------
// Projections from 16 rows and prefill experts from 64 rows pack FP16 WHT-128 inputs once per group. Only the weight
// exchange and output tile use LDS. The single-launch 32-row kernel with 8 KiB of LDS serves smaller expert batches,
// the unembed up to 32 rows, and workspaces that cannot hold the packed inputs.
// Adjacent WMMA rows share a wave. Flip bit 4 on odd rows so their stores hit
// different banks. The four adjacent floats for LinOutLane stay together.
__device__ __forceinline__ int WmmaOutColumn(int row, int col) {
  return col ^ ((row & 1) << 4);
}

template <int RM>
union Exl3WmmaSmem {
  _Float16 xs[RM * 16][128];
  float out_tile[16][128];
};

// Stream keeps two weight tiles in flight, also across the barriers between the 128-column chunks. This is the staged
// software pipeline of the persistent matmul in triton-lang/triton (MIT).
template <int K, bool Stream>
__device__ __forceinline__ void Exl3Wmma32Body(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ suh, const __half* __restrict__ svh,
    const float* __restrict__ src, float* __restrict__ dst, int I, int O, int rows, int blk,
    Exl3WmmaSmem<2>& smem) {
  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int A = I >> 4;
  const int b_tile = blk * 8 + w;
  constexpr int T = 8 * K;
  const crucible::LaneWindow<K> win(lane);
  const int o0 = win.d0;
  const int o1 = (o0 + 1 < T) ? (o0 + 1) : (o0 + 1 - T);
  const int o2 = (o0 + 2 < T) ? (o0 + 2) : (o0 + 2 - T);
  const uint32_t* tile_base = tiles + size_t(b_tile) * size_t(A) * size_t(T);
  const __amdgpu_buffer_rsrc_t rs = crucible::StreamRsrc(tile_base, uint32_t(A) * uint32_t(T) * 4u);
  const int bo0 = o0 * 4, bo1 = o1 * 4, bo2 = o2 * 4;
  auto load_tile = [&](int a_idx, uint32_t& lw0, uint32_t& lw1, uint32_t& lw2) {
    const int so = a_idx * (T * 4);
    lw0 = __builtin_amdgcn_raw_buffer_load_b32(rs, bo0, so, 0);
    lw1 = __builtin_amdgcn_raw_buffer_load_b32(rs, bo1, so, 0);
    if constexpr (K >= 5) lw2 = __builtin_amdgcn_raw_buffer_load_b32(rs, bo2, so, 0);
    else lw2 = 0u;
  };

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));
  const int chunk = lane >> 1;
  const int sub = lane & 1;
  const int r_sw = row16 & 7;
  const bool live0 = row16 < rows;
  const bool live1 = (16 + row16) < rows;

  crucible::GemmF8 acc0 = {}, acc1 = {};
  constexpr int kAhead = Stream ? 2 : 1;
  uint32_t ring[kAhead][3];
  if constexpr (Stream) {
    load_tile(0, ring[0][0], ring[0][1], ring[0][2]);
    load_tile(1, ring[1][0], ring[1][1], ring[1][2]);
    __builtin_amdgcn_sched_barrier(0);
  }
  for (int c0 = 0; c0 < I; c0 += 128) {
    __half s_in[4];
    crucible::LinScaleLane(suh, c0 + lane * 4, s_in);
    for (int r = w; r < rows; r += 8) {
      float v[4];
      crucible::LinInLaneAt(src + size_t(r) * I + c0 + lane * 4, s_in, v, lane);
      const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                     (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
      const int sc_c = chunk ^ (r & 7);
      *reinterpret_cast<H4*>(&smem.xs[r][sc_c * 8 + sub * 4]) = h4;
    }
    __syncthreads();

    const int a_base = c0 >> 4;
    if constexpr (!Stream) load_tile(a_base, ring[0][0], ring[0][1], ring[0][2]);
#pragma unroll
    for (int sub_a = 0; sub_a < 8; ++sub_a) {
      uint32_t* slot = ring[sub_a % kAhead];
      const uint32_t w0 = slot[0], w1 = slot[1], w2 = slot[2];
      if constexpr (Stream) {
        load_tile(min(a_base + sub_a + kAhead, A - 1), slot[0], slot[1], slot[2]);
        __builtin_amdgcn_sched_barrier(0);
      } else if (sub_a + 1 < 8) {
        load_tile(a_base + sub_a + 1, slot[0], slot[1], slot[2]);
      }
      __half2 p[4];
      crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, p);
      const crucible::GemmH16 bw = crucible::GemmBFragment<false>(p, nullptr, lane);
      const int off0 = ((sub_a * 2) ^ r_sw) * 8;
      const int off1 = ((sub_a * 2 + 1) ^ r_sw) * 8;
      crucible::GemmH16 af0 = {};
      if (live0) {
        U4* ap = reinterpret_cast<U4*>(&af0);
        ap[0] = *reinterpret_cast<const U4*>(&smem.xs[row16][off0]);
        ap[1] = *reinterpret_cast<const U4*>(&smem.xs[row16][off1]);
      }
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
      if (rows > 16) {
        crucible::GemmH16 af1 = {};
        if (live1) {
          U4* ap = reinterpret_cast<U4*>(&af1);
          ap[0] = *reinterpret_cast<const U4*>(&smem.xs[16 + row16][off0]);
          ap[1] = *reinterpret_cast<const U4*>(&smem.xs[16 + row16][off1]);
        }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
      }
    }
    __syncthreads();
  }

  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(svh, oc0, sv_h);

  const int halves = (rows > 16) ? 2 : 1;
  for (int h = 0; h < halves; ++h) {
    if (h == 1) __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = crucible::prefill::FragmentRow(z);
      smem.out_tile[row][WmmaOutColumn(row, w * 16 + row16)] = (h == 0) ? acc0[z] : acc1[z];
    }
    __syncthreads();
    const int r_base = h * 16;
    const int n_h = min(16, rows - r_base);
    for (int r = w; r < n_h; r += 8) {
      float v[4];
      crucible::LinOutLaneAt(&smem.out_tile[r][WmmaOutColumn(r, lane * 4)], sv_h, v, lane);
      float* d = dst + size_t(r_base + r) * O + oc0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = v[i];
    }
  }
}

template <bool Stream, int K = 2>
__device__ __forceinline__ void DispatchExl3Wmma32(
    int k, const uint32_t* tiles, const __half* suh, const __half* svh,
    const float* src, float* dst, int I, int O, int rows, int blk, Exl3WmmaSmem<2>& smem) {
  if (k == K) Exl3Wmma32Body<K, Stream>(tiles, suh, svh, src, dst, I, O, rows, blk, smem);
  else if constexpr (K < crucible::kMaxWideDecodeK) {
    DispatchExl3Wmma32<Stream, K + 1>(k, tiles, suh, svh, src, dst, I, O, rows, blk, smem);
  }
}

__global__ void __launch_bounds__(256) InklingExl3Wmma32ProjKernel(
    const Exl3ProjectionBatch batch, int rows_total) {
  __shared__ __align__(16) Exl3WmmaSmem<2> smem;
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first;
  const int r0 = int(blockIdx.y) * 32;
  const int rows = min(32, rows_total - r0);
  if (rows <= 0) return;
  DispatchExl3Wmma32<false>(p.k, p.tiles, p.suh, p.svh,
                            p.input + size_t(r0) * batch.in,
                            p.output + size_t(r0) * p.width,
                            batch.in, p.width, rows, blk, smem);
}

__global__ void __launch_bounds__(256) InklingExl3Wmma32RoutedKernel(
    const DeviceExl3Expert* __restrict__ experts, const float* __restrict__ x,
    float* __restrict__ y, int in, int out, bool down, const ExpertGroup* __restrict__ tasks, int slots) {
  __shared__ __align__(16) Exl3WmmaSmem<2> smem;
  const auto task = tasks[blockIdx.y];
  const int rows = task.rows;
  if (rows <= 0) return;
  const auto& expert = experts[task.expert];
  const auto& lin = down ? expert.down : (blockIdx.z ? expert.up : expert.gate);
  const int k = __builtin_amdgcn_readfirstlane(lin.k);
  const size_t row = size_t(blockIdx.z) * slots + size_t(task.first);
  DispatchExl3Wmma32<true>(k, lin.tiles, lin.suh, lin.svh,
                           x + size_t(task.first) * in,
                           y + row * out,
                           in, out, rows, int(blockIdx.x), smem);
}

// The eight waves use separate LDS regions for the weight transpose. All
// waves finish the last transpose before the output transform reuses them.
union PackedWmmaSmem {
  uint32_t weights[8 * crucible::kGemmWaveWords];
  float out_tile[16][128];
};
static_assert(sizeof(PackedWmmaSmem) == 8192);

template <int RM, int K = 2>
__device__ __forceinline__ void PackedWmmaAccumulate(
    const crucible::Exl3GemmJob& job, int blk, PackedWmmaSmem& smem, crucible::GemmF8* acc) {
  if (job.K == K) {
    // Packed A reads return zero past the group. Keep the K order and FP32
    // accumulators of the original prefill kernel, including the last tile.
    const crucible::Exl3GemmItem item{0, 0, 0, blk * 8};
    crucible::Exl3GemmBody<K, RM, true, false, 4, true, true, true, true, true>(
        job, item, smem.weights, acc);
  } else if constexpr (K < crucible::kMaxWideDecodeK) {
    PackedWmmaAccumulate<RM, K + 1>(job, blk, smem, acc);
  }
}

template <int RM>
__device__ __forceinline__ void DispatchExl3Wmma(
    int k, const uint32_t* tiles, const __half* svh, const __half* src_xh, float* dst,
    int I, int O, int rows, int blk, PackedWmmaSmem& smem) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const crucible::Exl3GemmJob job{tiles, src_xh, nullptr, nullptr, I, O, rows, 1, k, rows, 0};
  crucible::GemmF8 acc[RM] = {};
  PackedWmmaAccumulate<RM>(job, blk, smem, acc);
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(svh, oc0, sv_h);
#pragma unroll
  for (int h = 0; h < RM; ++h) {
    const int r_base = h * 16;
    if (r_base >= rows) break;
    crucible::GemmGroupSync();
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = crucible::prefill::FragmentRow(z);
      smem.out_tile[row][WmmaOutColumn(row, w * 16 + (lane & 15))] = acc[h][z];
    }
    crucible::GemmGroupSync();
    const int n_h = min(16, rows - r_base);
    for (int r = w; r < n_h; r += 8) {
      float v[4];
      crucible::LinOutLaneAt(&smem.out_tile[r][WmmaOutColumn(r, lane * 4)], sv_h, v, lane);
      float* d = dst + size_t(r_base + r) * O + oc0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = v[i];
    }
  }
}

// Pre-transform projection inputs ONCE per matrix (instead of repeating WHT-128 across all O/128 output blocks).
template <int TileRows>
__global__ void __launch_bounds__(256) InklingExl3WhtInProjKernel(
    const Exl3ProjectionBatch batch, int rows_total, __half* __restrict__ xh_base) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c0 = int(blockIdx.x) * 128;
  const int r = int(blockIdx.y) * 8 + w;
  const int j = int(blockIdx.z);
  if (r >= rows_total || j >= batch.count) return;
  const auto& p = batch.jobs[j];
  __half s_in[4];
  crucible::LinScaleLane(p.suh, c0 + lane * 4, s_in);
  float v[4];
  crucible::LinInLaneAt(p.input + size_t(r) * batch.in + c0 + lane * 4, s_in, v, lane);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                 (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
  const int first = r / TileRows * TileRows;
  const int rows = min(TileRows, rows_total - first);
  __half* group = xh_base + (size_t(j) * rows_total + first) * batch.in;
  *reinterpret_cast<H4*>(group + WmmaPackedOffset(r - first, c0 + lane * 4, rows)) = h4;
}

template <int TileRows>
__global__ void __launch_bounds__(256) InklingExl3WmmaPackedProjKernel(
    const Exl3ProjectionBatch batch, int rows_total, const __half* __restrict__ xh_base) {
  __shared__ __align__(16) PackedWmmaSmem smem;
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first;
  const int r0 = int(blockIdx.y) * TileRows;
  const int rows = min(TileRows, rows_total - r0);
  if (rows <= 0) return;
  DispatchExl3Wmma<TileRows / 16>(p.k, p.tiles, p.svh,
                                  xh_base + (size_t(index) * rows_total + size_t(r0)) * batch.in,
                                  p.output + size_t(r0) * p.width,
                                  batch.in, p.width, rows, blk, smem);
}

// Group equal experts into chunks of up to max_rows (32 or 128) for prefill WMMA (0 dynamic LDS; reuses inverse).
__global__ void __launch_bounds__(128) InklingMoeGroupWmmaKernel(
    const int* ids, int slots, int bound, int max_rows, ExpertGroup* tasks, int* perm, int* inverse) {
  const int tid = threadIdx.x;
  __shared__ int count[128], start[128], next_row, next_group;
  count[tid] = 0;
  if (!tid) next_row = next_group = 0;
  __syncthreads();
  for (int i = tid; i < slots; i += 128) inverse[i] = atomicAdd(count + ids[i], 1);
  __syncthreads();
  int left = count[tid];
  if (left) {
    int row = start[tid] = atomicAdd(&next_row, left);
    const int ng = (left + max_rows - 1) / max_rows;
    int group = atomicAdd(&next_group, ng);
    while (left > 0) {
      const int n = min(left, max_rows);
      tasks[group++] = {tid, row, n};
      left -= n;
      row += n;
    }
  }
  __syncthreads();
  for (int i = next_group + tid; i < bound; i += 128) tasks[i] = {};
  for (int i = tid; i < slots; i += 128) {
    const int row = start[ids[i]] + inverse[i];
    perm[row] = i;
    inverse[i] = row;
  }
}

// Pre-transform routed expert inputs ONCE per expert group (instead of 9-18x across output blocks).
__global__ void __launch_bounds__(256) InklingExl3WhtInRoutedKernel(
    const DeviceExl3Expert* __restrict__ experts, const float* __restrict__ x,
    __half* __restrict__ xh, int in, bool down, const ExpertGroup* __restrict__ tasks, int slots,
    const int* __restrict__ sorted_slots, int top_k) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, z = int(blockIdx.z);
  const auto task = tasks[blockIdx.y];
  const int rows = task.rows;
  if (rows <= 0) return;
  const int c0 = int(blockIdx.x) * 128;
  const auto& expert = experts[task.expert];
  const auto& lin = down ? expert.down : (z ? expert.up : expert.gate);
  __half s_in[4];
  crucible::LinScaleLane(lin.suh, c0 + lane * 4, s_in);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  for (int r = w; r < rows; r += 8) {
    float v[4];
    const int row = task.first + r;
    const int source = sorted_slots ? sorted_slots[row] / top_k : row;
    crucible::LinInLaneAt(x + size_t(source) * in + c0 + lane * 4, s_in, v, lane);
    const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                   (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
    __half* group = xh + (size_t(z) * slots + task.first) * in;
    *reinterpret_cast<H4*>(group + WmmaPackedOffset(r, c0 + lane * 4, rows)) = h4;
  }
}

__global__ void __launch_bounds__(256) InklingExl3Wmma128RoutedKernel(
    const DeviceExl3Expert* __restrict__ experts, const __half* __restrict__ xh,
    float* __restrict__ y, int in, int out, bool down, const ExpertGroup* __restrict__ tasks, int slots) {
  __shared__ __align__(16) PackedWmmaSmem smem;
  const auto task = tasks[blockIdx.y];
  const int rows = task.rows;
  if (rows <= 0) return;
  const auto& expert = experts[task.expert];
  const auto& lin = down ? expert.down : (blockIdx.z ? expert.up : expert.gate);
  const int k = __builtin_amdgcn_readfirstlane(lin.k);
  const size_t row = size_t(blockIdx.z) * slots + size_t(task.first);
  auto run = [&]<int RM>() {
    DispatchExl3Wmma<RM>(k, lin.tiles, lin.svh, xh + row * in,
                         y + row * out, in, out, rows, int(blockIdx.x), smem);
  };
  const int height = WmmaGroupRows(rows);
  if (height == 32) run.template operator()<2>();
  else if (height == 64) run.template operator()<4>();
  else run.template operator()<8>();
}

inline int GroupExpertInputsWmma(Inkling2DeviceWorkspace& ws, const Inkling2Geometry& g, int slots,
                                 int max_group_rows, hipStream_t stream) {
  const int bound = std::min(slots, (slots + (max_group_rows - 1) * g.n_experts) / max_group_rows + 1);
  InklingMoeGroupWmmaKernel<<<1, 128, 0, stream>>>(
      ws.top_k_idx, slots, bound, max_group_rows, ws.groups, ws.sorted_slots, ws.packed_rows);
  HIP_OK(hipGetLastError());
  // Packed passes gather inside the input transform. Avoid writing and rereading a full FP32 row per route.
  if (max_group_rows == 128) return bound;
  InklingGatherExpertInputsKernel<<<dim3((g.hidden + 255) / 256, slots), 256, 0, stream>>>(
      ws.mlp_in, ws.sorted_slots, g.top_k, g.hidden, ws.expert_out);
  HIP_OK(hipGetLastError());
  return bound;
}

inline void LaunchExl3Wmma32Projections(const Exl3ProjectionBatch& batch, int rows, hipStream_t stream) {
  const dim3 grid(batch.blocks, (rows + 31) / 32);
  InklingExl3Wmma32ProjKernel<<<grid, 256, 0, stream>>>(batch, rows);
  HIP_OK(hipGetLastError());
}

template <int TileRows>
inline void LaunchExl3WmmaPacked(const Exl3ProjectionBatch& batch, int rows, __half* xh_scratch, hipStream_t stream) {
  if (!xh_scratch || rows <= 0 || batch.count <= 0 || batch.blocks <= 0 || batch.in <= 0 || (batch.in % 128) != 0) {
    throw std::invalid_argument("inkling2: invalid LaunchExl3WmmaPacked arguments");
  }
  const dim3 in_grid(batch.in / 128, (rows + 7) / 8, batch.count);
  InklingExl3WhtInProjKernel<TileRows><<<in_grid, 256, 0, stream>>>(batch, rows, xh_scratch);
  HIP_OK(hipGetLastError());
  const dim3 grid(batch.blocks, (rows + TileRows - 1) / TileRows);
  InklingExl3WmmaPackedProjKernel<TileRows><<<grid, 256, 0, stream>>>(batch, rows, xh_scratch);
  HIP_OK(hipGetLastError());
}

// Transforms each input once when the scratch holds every job. Otherwise each output block transforms its own copy.
// A smaller max_tile gives more, shorter groups for matrices with few output blocks.
inline void LaunchExl3WmmaProjections(const Exl3ProjectionBatch& batch, int rows, float* scratch, size_t scratch_bytes,
                                      hipStream_t stream, int max_tile = 128) {
  if (CheckedMul4(size_t(batch.count), size_t(rows), size_t(batch.in), sizeof(__half)) > scratch_bytes) {
    return LaunchExl3Wmma32Projections(batch, rows, stream);
  }
  auto* xh = reinterpret_cast<__half*>(scratch);
  const int tile = std::min(max_tile, WmmaGroupRows(rows));
  if (tile == 32) LaunchExl3WmmaPacked<32>(batch, rows, xh, stream);
  else if (tile == 64) LaunchExl3WmmaPacked<64>(batch, rows, xh, stream);
  else LaunchExl3WmmaPacked<128>(batch, rows, xh, stream);
}

// The unembed has enough output blocks to fill the GPU. Up to 32 rows, the inline transform costs less than the
// global write and read of packed inputs.
inline void LaunchExl3WmmaUnembed(const Exl3ProjectionBatch& batch, int rows, float* scratch, size_t scratch_bytes,
                                  hipStream_t stream) {
  if (rows <= 32) LaunchExl3Wmma32Projections(batch, rows, stream);
  else LaunchExl3WmmaProjections(batch, rows, scratch, scratch_bytes, stream);
}

// Size of expert_gu. The packed inputs may use it where no other pass keeps data there: the sliding-window K/V chunk
// (KV write to commit), the split-attention partials (attention to combine), and the gate/up output (gate/up to its
// last reader, the activation or the fused K=4 down projection).
inline size_t ExpertGuBytes(const Inkling2DeviceWorkspace& ws) {
  return CheckedMul3(ws.expert_slots, size_t(2 * ws.geom.moe_inter), sizeof(float));
}

inline void LaunchExl3Wmma32Routed(const DeviceExl3Expert* experts, const float* x, float* y,
                                   int slots, int in, int out, bool down, const ExpertGroup* tasks,
                                   int bound, hipStream_t stream) {
  const dim3 grid(out / 128, bound, down ? 1 : 2);
  InklingExl3Wmma32RoutedKernel<<<grid, 256, 0, stream>>>(experts, x, y, in, out, down, tasks, slots);
  HIP_OK(hipGetLastError());
}

// Gate and up run in one launch. xh_scratch holds slots * in halves for down and twice that for gate and up.
inline void LaunchExl3Wmma128Routed(const DeviceExl3Expert* experts, const float* x, float* y, __half* xh_scratch,
                                    int slots, int in, int out, bool down, const ExpertGroup* tasks,
                                    int bound, hipStream_t stream, const int* sorted_slots = nullptr, int top_k = 1) {
  if (!experts || !x || !y || !xh_scratch || !tasks || slots <= 0 || bound <= 0 ||
      (sorted_slots && (down || top_k <= 0)) ||
      in <= 0 || out <= 0 || (in % 128) != 0 || (out % 128) != 0) {
    throw std::invalid_argument("inkling2: invalid LaunchExl3Wmma128Routed arguments");
  }
  const int matrices = down ? 1 : 2;
  InklingExl3WhtInRoutedKernel<<<dim3(in / 128, bound, matrices), 256, 0, stream>>>(
      experts, x, xh_scratch, in, down, tasks, slots, sorted_slots, top_k);
  HIP_OK(hipGetLastError());
  InklingExl3Wmma128RoutedKernel<<<dim3(out / 128, bound, matrices), 256, 0, stream>>>(
      experts, xh_scratch, y, in, out, down, tasks, slots);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
