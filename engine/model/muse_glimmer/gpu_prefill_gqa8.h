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

  // Rows of the ring hold BF16 or FP32 bits, rows of the current chunk FP32. Keep the bits until the rows are
  // staged, so that no use of a load waits for it before the barrier. Both sources share the registers.
  const size_t kv_off = size_t(kvh) * HD + lane * 4;
  // The keys of 16 query rows can wrap the ring more than once, so each tile has its own first slot.
  const bool wide_ring = swa_cap >= BK;
  const int slot0 = is_full ? 0 : k_min % swa_cap;
  using Bits = typename MuseKvRows<Kv, 1>::Bits;
  union Rows {
    float4 chunk[4];
    Bits ring[4][sizeof(float4) / sizeof(Bits)];
    __device__ Rows() {}
  };
  auto fetch = [&](const MuseKvPage<Kv>& page, int k0, int slot, const float* chunk_rows, bool values, Rows& rows) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int pk = k0 + i * 8 + w;
      if (pk > k_max) continue;
      if (!is_full && chunk_rows && pk >= pos0) {
        rows.chunk[i] = *reinterpret_cast<const float4*>(chunk_rows + size_t(pk - pos0) * kv_dim + kv_off);
      } else {
        const int ring_slot = wide_ring ? MuseRingSlot(slot, i * 8 + w, swa_cap) : pk % swa_cap;
        const auto row = page.At(is_full ? pk : ring_slot, kv_dim);
        rows.ring[i][0] = *reinterpret_cast<const Bits*>((values ? row.v : row.k) + kv_off);
      }
    }
  };
  auto half4 = [&](int pk, const float* chunk_rows, const Rows& rows, int i) -> H4 {
    if (pk > k_max) return {};
    const float4 x = !is_full && chunk_rows && pk >= pos0 ? rows.chunk[i]
                                                          : LoadKv4(reinterpret_cast<const Kv*>(&rows.ring[i][0]));
    return {(_Float16)x.x, (_Float16)x.y, (_Float16)x.z, (_Float16)x.w};
  };
  Rows keys, values;
  // A tile of a full layer is inside one page. The table entry of the next tile loads one tile early.
  auto page = cache.Page(0, kv_dim);
  fetch(page, k_min, slot0, ws_k, false, keys);

  for (int k0 = k_min, slot = slot0; k0 <= k_max; k0 += BK) {
    const int next_slot = MuseRingSlot(slot, BK, swa_cap);
    const auto next_page = is_full && k0 + BK <= k_max ? cache.Page(k0 + BK, kv_dim) : page;
    // Stage 1: Cooperative K stage shared across all 8 Q-heads (only 4 K-rows per warp!). The V loads of the
    // tile overlap the scores, and the K loads of the next tile overlap the softmax.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kk = i * 8 + w;
      *reinterpret_cast<H4*>(&s_kv.k[kk][(chunk ^ (kk & 7)) * 8 + sub * 4]) = half4(k0 + kk, ws_k, keys, i);
    }
    fetch(page, k0, slot, ws_v, true, values);
    MuseLocalSync();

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
    MuseLocalSync();

    // Stage 3: Cooperative V stage across all 8 Q-heads (MuseVtRow LDS row swizzle) + online softmax.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kk = i * 8 + w;
      const H4 vh4 = half4(k0 + kk, ws_v, values, i);
#pragma unroll
      for (int j = 0; j < 4; ++j) s_kv.v[MuseVtRow(lane * 4 + j)][kk] = vh4[j];
    }
    if (k0 + BK <= k_max) fetch(next_page, k0 + BK, next_slot, ws_k, false, keys);
    page = next_page;
    slot = next_slot;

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
      rmax = fmaxf(rmax, LaneXor<8>(rmax));
      rmax = fmaxf(rmax, LaneXor<4>(rmax));
      rmax = fmaxf(rmax, LaneXor<2>(rmax));
      rmax = fmaxf(rmax, LaneXor<1>(rmax));
      const float m_old = m_row[z];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (l_row[z] > 0.0f && m_new > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
      const float p0 = (v0 && m_new > -INFINITY) ? exp2f(s0 - m_new) : 0.0f;
      const float p1 = (v1 && m_new > -INFINITY) ? exp2f(s1 - m_new) : 0.0f;
      float psum = p0 + p1;
      psum += LaneXor<8>(psum);
      psum += LaneXor<4>(psum);
      psum += LaneXor<2>(psum);
      psum += LaneXor<1>(psum);
      m_row[z] = m_new;
      l_row[z] = l_row[z] * alpha + psum;
#pragma unroll
      for (int u = 0; u < 8; ++u) o_acc[u][z] *= alpha;
      s_p[w][r][row16] = (_Float16)p0;
      s_p[w][r][16 + row16] = (_Float16)p1;
    }
    MuseLocalSync();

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
    MuseLocalSync();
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
