// SPDX-License-Identifier: Apache-2.0
// Candidate-block mask expansion and Level-1/Level-2 candidate-only radix top-K kernels for deepseek_v41.
#pragma once

#include "gpu_kernels.h"

namespace crucible::deepseekv41 {

// Expands persistent device candidate block IDs into per-chunk uint8 cand_mask[rc, mask_stride] on GPU.
__global__ void __launch_bounds__(256)
Dsv41ExpandCandMaskKernel(const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
                          int cand_stride, int r0, int rc, int end_comp, int block_size,
                          uint8_t* __restrict__ out_mask, int mask_stride = 0) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= rc) return;
  const size_t stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : end_comp);
  uint8_t* row_m = out_mask + static_cast<size_t>(i) * stride;
  for (int p = static_cast<int>(threadIdx.x); p < end_comp; p += 256) row_m[p] = 0u;
  __syncthreads();
  const int cnt = cand_counts[r0 + i];
  const int* blks = cand_blocks + static_cast<size_t>(r0 + i) * static_cast<size_t>(cand_stride);
  for (int j = static_cast<int>(threadIdx.x); j < cnt; j += 256) {
    const int b = blks[j];
    const int p0 = b * block_size;
    const int p1 = (p0 + block_size < end_comp) ? (p0 + block_size) : end_comp;
    for (int p = p0; p < p1; ++p) row_m[p] = 1u;
  }
}

// Exact radix top-K over Level-1 candidate blocks (either compact candidate-only scores for
// consumer layers 24/28/32/36, or gather_from_full=1 over full scores for candidate-source layer 20).
// Candidate block IDs are strictly ascending, so compact rank order equals full context index order (0-ULP exact).
// Grid: rc blocks, Block: 256 threads. 1 KiB LDS, SCRATCH=0.
__global__ void __launch_bounds__(256)
Dsv41RadixTopKSelectCandKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens,
                               const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
                               int cand_stride, int block_size, int r0, int rc, int end_comp, int K, int out_stride,
                               int* __restrict__ out_ids, int score_stride, int gather_from_full) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= rc || end_comp <= 0 || K <= 0 || block_size <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* sc = scores + static_cast<size_t>(i) * static_cast<size_t>(score_stride);
  const int clen = (comp_lens != nullptr) ? comp_lens[i] : end_comp;
  int* dst = out_ids + static_cast<size_t>(r0 + i) * static_cast<size_t>(out_stride);
  const int cnt = cand_counts[r0 + i];
  const int* cblks = cand_blocks + static_cast<size_t>(r0 + i) * static_cast<size_t>(cand_stride);
  const int N_cand = cnt * block_size;
  constexpr uint32_t kNegInfKey = 0x007FFFFFu;

  __shared__ unsigned s_hist[256];
  __shared__ int s_warp[8];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;

  auto load_key_pos = [&](int u, int& pos_out) -> uint32_t {
    const int bi = u / block_size;
    const int off = u - bi * block_size;
    const int pos = cblks[bi] * block_size + off;
    pos_out = pos;
    if (pos >= end_comp) return kNegInfKey;
    return Dsv41FloatOrderKey(gather_from_full ? sc[pos] : sc[u]);
  };

  // In gather_from_full mode, fall back to full end_comp scan if fewer than K+1 candidate blocks exist.
  bool fallback_full = (gather_from_full && (cnt <= K || N_cand < K));
  if (!fallback_full && N_cand >= K) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_k = K;
    }
    __syncthreads();
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int u = tid; u < N_cand; u += 256) {
        int pos = 0;
        const uint32_t key = load_key_pos(u, pos);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      const int rem = s_rem_k;
      const int bin = 255 - tid, count = s_hist[bin];
      int sum = 0;
      const int end = Dsv41BlockPrefixSum256(count, s_warp, sum);
      if (end - count < rem && rem <= end) {
        s_prefix = pfx | (static_cast<unsigned>(bin) << shift);
        s_rem_k = rem - (end - count);
      }
      __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k;
    if (thresh > kNegInfKey) {
      int eq_seen = 0;
      int written = 0;
      for (int base = 0; base < N_cand; base += 256) {
        const int u = base + tid;
        int pos = 0;
        const uint32_t key = (u < N_cand) ? load_key_pos(u, pos) : 0u;
        const bool valid = (u < N_cand);
        const int is_gt = valid && key > thresh;
        const int is_eq = valid && key == thresh;
        int both_tot = 0;
        const int prefix = Dsv41BlockPrefixSum256(is_gt + (is_eq << 16), s_warp, both_tot);
        const int eq_inc = prefix >> 16, eq_tot = both_tot >> 16;
        const int left = max(0, rem_eq - eq_seen);
        const bool emit = is_gt || (is_eq && eq_inc <= left);
        const int emit_inc = (prefix & 65535) + min(eq_inc, left);
        const int emit_tot = (both_tot & 65535) + min(eq_tot, left);
        if (emit) dst[written + emit_inc - 1] = (pos < clen && key > kNegInfKey) ? pos : -1;
        eq_seen += eq_tot;
        written += emit_tot;
      }
      return;
    }
    if (gather_from_full) {
      fallback_full = true;
    }
  }

  if (fallback_full) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_k = K;
    }
    __syncthreads();
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int idx = tid; idx < end_comp; idx += 256) {
        const uint32_t key = Dsv41FloatOrderKey(sc[idx]);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      const int rem = s_rem_k;
      const int bin = 255 - tid, count = s_hist[bin];
      int sum = 0;
      const int end = Dsv41BlockPrefixSum256(count, s_warp, sum);
      if (end - count < rem && rem <= end) {
        s_prefix = pfx | (static_cast<unsigned>(bin) << shift);
        s_rem_k = rem - (end - count);
      }
      __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < end_comp; base += 256) {
      const int idx = base + tid;
      const uint32_t key = (idx < end_comp) ? Dsv41FloatOrderKey(sc[idx]) : 0u;
      const bool valid = idx < end_comp;
      const int is_gt = valid && key > thresh;
      const int is_eq = valid && key == thresh;
      int both_tot = 0;
      const int prefix = Dsv41BlockPrefixSum256(is_gt + (is_eq << 16), s_warp, both_tot);
      const int eq_inc = prefix >> 16, eq_tot = both_tot >> 16;
      const int left = max(0, rem_eq - eq_seen);
      const bool emit = is_gt || (is_eq && eq_inc <= left);
      const int emit_inc = (prefix & 65535) + min(eq_inc, left);
      const int emit_tot = (both_tot & 65535) + min(eq_tot, left);
      if (emit) dst[written + emit_inc - 1] = (idx < clen && key > kNegInfKey) ? idx : -1;
      eq_seen += eq_tot;
      written += emit_tot;
    }
    return;
  }

  // Edge case (compact candidate mode with < K finite keys > -inf):
  // Exact ascending merge of valid candidate positions (> -inf) and the first (K - gt_cnt) -inf/-1 positions.
  if (tid == 0) {
    int gt_cnt = 0;
    for (int u = 0; u < N_cand; ++u) {
      int pos = 0;
      const uint32_t key = load_key_pos(u, pos);
      if (key > kNegInfKey) ++gt_cnt;
    }
    int rem_eq = K - gt_cnt;
    if (rem_eq < 0) rem_eq = 0;
    int written = 0;
    int bi = 0;
    int eq_used = 0;
    for (int pos = 0; pos < end_comp && written < K; ++pos) {
      while (bi < cnt && (cblks[bi] + 1) * block_size <= pos) ++bi;
      uint32_t key = kNegInfKey;
      if (bi < cnt) {
        const int p0 = cblks[bi] * block_size;
        if (pos >= p0 && pos < p0 + block_size) {
          const int u = bi * block_size + (pos - p0);
          key = Dsv41FloatOrderKey(sc[u]);
        }
      }
      if (key > kNegInfKey) {
        dst[written++] = (pos < clen) ? pos : -1;
      } else if (key == kNegInfKey && eq_used < rem_eq) {
        ++eq_used;
        dst[written++] = -1;
      }
    }
    while (written < K) dst[written++] = -1;
  }
}

}  // namespace crucible::deepseekv41
