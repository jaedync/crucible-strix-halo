// SPDX-License-Identifier: Apache-2.0
// Fast GQA-8 BQ=16 x BK=32 Wave32 FP16 WMMA Prefill Flash-Attention (head_dim == 128, gqa % 8 == 0, !NumericsExact).
// 8 waves (256 threads) own 8 Q-heads sharing ONE KV head:
//   - 2x fewer KV DRAM loads vs GQA-4 (128 Q-vectors/KV token -> 128 FLOP/B; halves long-context KV traffic!)
//   - 53,248 B LDS (< 64 KiB, 1 WG/CU = 8 waves/CU, matching GQA-4 wave occupancy with 0 VGPR/LDS spills)
//   - 0-ULP bit-exact with MuseAttnPrefillGqa4Kernel.
#pragma once

#include "gpu_kernels.h"

namespace crucible::muse_glimmer {

// Grid: (ceil(n_tokens / 16), q_heads / 8), Block: 256 (8 waves).
// x = query row tile so adjacent CUs share the same KV head in the 32 MiB MALL (informed by scientist42-lab/strix-halo-silicon-atlas, MIT, and lxe/inference-optimization, CC0-1.0).
template <class Kv>
__global__ void __launch_bounds__(256) MuseAttnPrefillGqa8Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    MuseKvView<Kv> cache,
    const float* __restrict__ ws_k, const float* __restrict__ ws_v,
    int n_tokens, int pos0, int q_heads, int kv_heads, float attn_scale,
    int sliding_window, int swa_cap, bool is_full, bool bf16_act, float* __restrict__ out) {
  constexpr int HD = 128, BQ = 16, BK = 32;
  const int tid = int(threadIdx.x);
  const int w = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, row16 = lane & 15;
  const int h = int(blockIdx.y) * 8 + w;
  const int q_row0 = int(blockIdx.x) * BQ;
  if (h >= q_heads || q_row0 >= n_tokens) return;

  const int kvh = (int(blockIdx.y) * 8) / (q_heads / kv_heads);
  const int kv_dim = kv_heads * HD;
  const int n_q = min(BQ, n_tokens - q_row0);

  union KvShared {
    _Float16 k[BK][HD];
    _Float16 v[HD][BK + 8];
  };
  __shared__ __align__(16) _Float16 s_q[8][BQ][HD];
  __shared__ __align__(16) KvShared s_kv;
  __shared__ __align__(16) _Float16 s_p[8][BQ][BK + 8];

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef uint32_t U4 __attribute__((ext_vector_type(4)));

  const int chunk = lane >> 1, sub = lane & 1;
  const float scale_log2 = attn_scale * 1.4426950408889634f;
  for (int r = 0; r < BQ; ++r) {
    H4 h4 = {};
    if (r < n_q) {
      const float4 qv = *reinterpret_cast<const float4*>(q + (size_t(q_row0 + r) * q_heads + h) * HD + lane * 4);
      h4 = {(_Float16)(qv.x * scale_log2), (_Float16)(qv.y * scale_log2),
            (_Float16)(qv.z * scale_log2), (_Float16)(qv.w * scale_log2)};
    }
    *reinterpret_cast<H4*>(&s_q[w][r][(chunk ^ (r & 7)) * 8 + sub * 4]) = h4;
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

  crucible::GemmF8 o_acc[8] = {};
  float m_row[8], l_row[8];
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    m_row[z] = -INFINITY;
    l_row[z] = 0.0f;
  }

  const int pos_min = pos0 + q_row0;
  const int pos_max = pos0 + q_row0 + n_q - 1;
  const int k_min = is_full ? 0 : max(0, pos_min - sliding_window + 1);
  const int k_max = pos_max;
  const int r16_sw = row16 & 7;

  for (int k0 = k_min; k0 <= k_max; k0 += BK) {
    // Stage 1: Cooperative K load shared across all 8 Q-heads (only 4 K-rows per warp!).
    for (int kk = w; kk < BK; kk += 8) {
      const int pk = k0 + kk;
      H4 kh4 = {};
      if (pk <= k_max) {
        float4 kv;
        if (!is_full && ws_k && pk >= pos0) {
          const size_t off = size_t(pk - pos0) * kv_dim + size_t(kvh) * HD + lane * 4;
          kv = *reinterpret_cast<const float4*>(ws_k + off);
        } else {
          const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
          const auto row = cache.At(slot, kv_dim);
          const size_t off = size_t(kvh) * HD + lane * 4;
          kv = LoadKv4(row.k + off);
        }
        kh4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
      }
      *reinterpret_cast<H4*>(&s_kv.k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = kh4;
    }
    __syncthreads();

    // Stage 2: Per-wave Q_w * K^T (16x128 @ 128x32 -> sc_acc[0..1]).
    crucible::GemmF8 sc_acc[2] = {};
#pragma unroll 2
    for (int st = 0; st < 8; ++st) {
      const int c0 = st * 2, c1 = c0 + 1;
      const int off0 = (c0 ^ r16_sw) * 8;
      const int off1 = (c1 ^ r16_sw) * 8;
      crucible::GemmH16 af, bf;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bp = reinterpret_cast<U4*>(&bf);
      ap[0] = *reinterpret_cast<const U4*>(&s_q[w][row16][off0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_q[w][row16][off1]);
      bp[0] = *reinterpret_cast<const U4*>(&s_kv.k[row16][off0]);
      bp[1] = *reinterpret_cast<const U4*>(&s_kv.k[row16][off1]);
      sc_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc[0]);
      bp[0] = *reinterpret_cast<const U4*>(&s_kv.k[16 + row16][off0]);
      bp[1] = *reinterpret_cast<const U4*>(&s_kv.k[16 + row16][off1]);
      sc_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, sc_acc[1]);
    }
    __syncthreads();

    // Stage 3: Cooperative V load across all 8 Q-heads (MuseVtRow LDS row swizzle) + online softmax.
    for (int kk = w; kk < BK; kk += 8) {
      const int pk = k0 + kk;
      H4 vh4 = {};
      if (pk <= k_max) {
        float4 vv;
        if (!is_full && ws_v && pk >= pos0) {
          const size_t off = size_t(pk - pos0) * kv_dim + size_t(kvh) * HD + lane * 4;
          vv = *reinterpret_cast<const float4*>(ws_v + off);
        } else {
          const size_t slot = is_full ? size_t(pk) : size_t(pk % swa_cap);
          const auto row = cache.At(slot, kv_dim);
          const size_t off = size_t(kvh) * HD + lane * 4;
          vv = LoadKv4(row.v + off);
        }
        vh4 = {(_Float16)vv.x, (_Float16)vv.y, (_Float16)vv.z, (_Float16)vv.w};
      }
      s_kv.v[MuseVtRow(lane * 4 + 0)][kk] = vh4[0];
      s_kv.v[MuseVtRow(lane * 4 + 1)][kk] = vh4[1];
      s_kv.v[MuseVtRow(lane * 4 + 2)][kk] = vh4[2];
      s_kv.v[MuseVtRow(lane * 4 + 3)][kk] = vh4[3];
    }

    const int pk0 = k0 + row16;
    const int pk1 = k0 + 16 + row16;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = 2 * z + half;
      const int pos_q = pos0 + q_row0 + r;
      const bool v0 = (r < n_q) && (pk0 <= pos_q) && (is_full || pk0 >= pos_q - sliding_window + 1);
      const bool v1 = (r < n_q) && (pk1 <= pos_q) && (is_full || pk1 >= pos_q - sliding_window + 1);
      const float s0 = v0 ? sc_acc[0][z] : -INFINITY;
      const float s1 = v1 ? sc_acc[1][z] : -INFINITY;
      float rmax = fmaxf(s0, s1);
      rmax = fmaxf(rmax, __shfl_xor(rmax, 8));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 4));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
      const float m_old = m_row[z];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (l_row[z] > 0.0f && m_new > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
      const float p0 = (v0 && m_new > -INFINITY) ? exp2f(s0 - m_new) : 0.0f;
      const float p1 = (v1 && m_new > -INFINITY) ? exp2f(s1 - m_new) : 0.0f;
      float psum = p0 + p1;
      psum += __shfl_xor(psum, 8);
      psum += __shfl_xor(psum, 4);
      psum += __shfl_xor(psum, 2);
      psum += __shfl_xor(psum, 1);
      m_row[z] = m_new;
      l_row[z] = l_row[z] * alpha + psum;
#pragma unroll
      for (int u = 0; u < 8; ++u) o_acc[u][z] *= alpha;
      s_p[w][r][row16] = (_Float16)p0;
      s_p[w][r][16 + row16] = (_Float16)p1;
    }
    __syncthreads();

    // Stage 4: Per-wave P_w * V (16x32 @ 32x128 -> o_acc[0..7]).
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      crucible::GemmH16 af;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&s_p[w][row16][kh * 16 + 0]);
      ap[1] = *reinterpret_cast<const U4*>(&s_p[w][row16][kh * 16 + 8]);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int d_col = MuseVtRow(u * 16 + row16);
        crucible::GemmH16 bf;
        U4* bp = reinterpret_cast<U4*>(&bf);
        bp[0] = *reinterpret_cast<const U4*>(&s_kv.v[d_col][kh * 16 + 0]);
        bp[1] = *reinterpret_cast<const U4*>(&s_kv.v[d_col][kh * 16 + 8]);
        o_acc[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[u]);
      }
    }
    __syncthreads();
  }

  // Final output scaling + sigmoid gate directly from registers.
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = 2 * z + half;
    if (r >= n_q) continue;
    const float inv_l = 1.0f / l_row[z];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d_col = u * 16 + row16;
      const size_t oidx = (size_t(q_row0 + r) * q_heads + h) * HD + d_col;
      const float val = MuseMaybeBf16(o_acc[u][z] * inv_l, bf16_act);
      out[oidx] = MuseMaybeBf16(val * MuseSigmoid(gate[oidx]), bf16_act);
    }
  }
}

}  // namespace crucible::muse_glimmer
