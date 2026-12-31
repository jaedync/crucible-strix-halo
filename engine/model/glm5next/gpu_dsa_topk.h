// SPDX-License-Identifier: Apache-2.0
// Exact DSA top-k of complete pools: 256-thread radix cut, tie expansion, and one launch for the rows of a batch.
#pragma once

#include "scratch_plan.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kDsaMaxSelectedBlocks = 512;  // 512 * kpool=4 => index_topk up to 2048
inline constexpr int kGlm5NextDsaSelectRows = 16;   // rows of one FlashMLA decode batch

// Moves the cut to the histogram bin that holds the key of the requested rank (largest first). Wave 0 gives each
// lane eight bins and scans the lane sums, so no lane walks all 256 bins. All 256 threads must call it.
__device__ __forceinline__ void DsaAdvanceCut(const unsigned* hist, int shift, DsaRadixCut& cut) {
  __syncthreads();
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 32) {
    const int top = 255 - tid * 8;
    unsigned count[8], sum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += count[i] = hist[top - i];
    unsigned inclusive = sum;
#pragma unroll
    for (int half = 1; half < 32; half <<= 1) {
      const unsigned below = __shfl(inclusive, (tid & ~(2 * half - 1)) + half - 1);
      if (tid & half) inclusive += below;
    }
    inclusive -= sum;
    DsaRadixCut next = cut;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      inclusive += count[i];
      if (next.Advance(static_cast<unsigned>(top - i), shift, inclusive, count[i])) {
        cut = next;
        break;
      }
    }
  }
  __syncthreads();
}

// The single-query and batched selectors both rank complete pools only. Resolve
// ties by pool ID, sort the winners and append the mandatory suffix in position order.
__device__ __forceinline__ void DsaExpandTopK(const float* scores, int n_blocks, int k_blocks, int kpool,
                                              int tail, uint32_t thresh, int gt_count, int* blocks,
                                              int* dst, int* count) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ uint32_t hits[8];
  __shared__ int selected;
  if (tid == 0) selected = gt_count;
  __syncthreads();
  for (int base = 0; base < n_blocks && selected < k_blocks; base += 256) {
    const int b = base + tid;
    const uint32_t ties = __builtin_amdgcn_ballot_w32(b < n_blocks && DsaFloatToOrderKey(scores[b]) == thresh);
    if ((tid & 31) == 0) hits[tid >> 5] = ties;
    __syncthreads();
    if (tid == 0) {
      for (int w = 0; w < 8; ++w) {
        for (uint32_t m = hits[w]; m != 0u && selected < k_blocks; m &= m - 1u) {
          blocks[selected++] = base + w * 32 + __builtin_ctz(m);
        }
      }
    }
    __syncthreads();
  }

  // Bitonic sort. Each selected pool contributes exactly kpool consecutive IDs.
  for (int i = selected + tid; i < kDsaMaxSelectedBlocks; i += 256) blocks[i] = 0x7fffffff;
  __syncthreads();
  for (int k = 2; k <= kDsaMaxSelectedBlocks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kDsaMaxSelectedBlocks; i += 256) {
        const int other = i ^ j;
        if (other > i) {
          const int a = blocks[i], b = blocks[other];
          if ((i & k) == 0 ? a > b : a < b) {
            blocks[i] = b;
            blocks[other] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < selected; i += 256) {
    const int first = blocks[i] * kpool;
    int* out = dst + i * kpool;
    if (kpool == 4 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
      *reinterpret_cast<int4*>(out) = make_int4(first, first + 1, first + 2, first + 3);
    } else {
      for (int p = 0; p < kpool; ++p) out[p] = first + p;
    }
  }
  for (int p = tid; p < tail; p += 256) dst[selected * kpool + p] = n_blocks * kpool + p;
  if (tid == 0 && count) *count = selected * kpool + tail;
}

// Exact top-k of one row of scores. Up to 4,096 pools stay in registers, so the five passes read memory once.
__device__ __forceinline__ void DsaTopKRow(const float* scores, int seq_len, int kpool, int index_topk,
                                           int always_select_tail, int* dst_sel, int* out_n_sel) {
  constexpr int kHeld = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int n_blocks = seq_len / kpool;
  const int tail = always_select_tail ? seq_len % kpool : 0;
  const int k_blocks = min(index_topk / kpool, kDsaMaxSelectedBlocks);
  if (n_blocks <= k_blocks || k_blocks == 0) {
    const int start = k_blocks == 0 ? n_blocks * kpool : 0;
    const int count = n_blocks * kpool + tail - start;
    for (int i = tid; i < count; i += 256) dst_sel[i] = start + i;
    if (tid == 0) *out_n_sel = count;
    return;
  }

  __shared__ unsigned s_hist[256];
  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ DsaRadixCut s_cut;
  __shared__ int s_gt_count;
  uint32_t held[kHeld];
  const bool in_registers = n_blocks <= kHeld * 256;
  if (in_registers) {
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      const int b = i * 256 + tid;
      held[i] = b < n_blocks ? DsaFloatToOrderKey(scores[b]) : 0u;
    }
  }
  auto each_key = [&](auto&& visit) {
    if (in_registers) {
#pragma unroll
      for (int i = 0; i < kHeld; ++i) {
        if (i * 256 + tid < n_blocks) visit(i * 256 + tid, held[i]);
      }
    } else {
      for (int b = tid; b < n_blocks; b += 256) visit(b, DsaFloatToOrderKey(scores[b]));
    }
  };
  if (tid == 0) {
    s_cut = {0u, static_cast<unsigned>(k_blocks)};
    s_gt_count = 0;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t mask = shift == 24 ? 0u : ~0u << (shift + 8), prefix = s_cut.key;
    each_key([&](int, uint32_t key) {
      if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    });
    DsaAdvanceCut(s_hist, shift, s_cut);
  }
  const uint32_t thresh = s_cut.key;
  each_key([&](int b, uint32_t key) {
    if (key > thresh) {
      const int pos = atomicAdd(&s_gt_count, 1);
      if (pos < k_blocks) s_blocks[pos] = b;
    }
  });
  __syncthreads();
  DsaExpandTopK(scores, n_blocks, k_blocks, kpool, tail, thresh, min(s_gt_count, k_blocks), s_blocks, dst_sel,
                out_n_sel);
}

// Selection for qb queries at consecutive positions. Grid: qb blocks, Block: 256 threads. SCRATCH=0.
// 100% bit-exact with DsaIndexerSelectTopK for all seq_len, kpool, index_topk, partial tail, and ties!
__global__ void __launch_bounds__(256) Glm5NextDsaTopKSelectBatchKernel(
    const float* __restrict__ block_scores_qxb, size_t score_stride, int qb, int pos0, int kpool,
    int index_topk, int always_select_tail, int sel_stride,
    int* __restrict__ out_sel_qxtk, int* __restrict__ out_n_sel_q, const int* __restrict__ pos0_dev = nullptr) {
  const int q = static_cast<int>(blockIdx.x);
  if (q >= qb || kpool <= 0 || index_topk <= 0) return;
  DsaTopKRow(block_scores_qxb + static_cast<size_t>(q) * score_stride, (pos0_dev ? *pos0_dev : pos0) + q + 1, kpool,
             index_topk, always_select_tail, out_sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(sel_stride),
             out_n_sel_q + q);
}

// Visible keys of each row of a decode or verify batch. Zero leaves the row alone. With pos_dev, a row with a
// nonzero entry sees pos_dev[row] + 1 keys.
struct Glm5NextDsaRowLens {
  int seq_len[kGlm5NextDsaSelectRows] = {};
};

// Selection for rows of several slots, each at its own position. Grid: rows, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextDsaTopKSelectRowsKernel(
    const float* __restrict__ block_scores_qxb, size_t score_stride, Glm5NextDsaRowLens lens, int kpool,
    int index_topk, int always_select_tail, int sel_stride,
    int* __restrict__ out_sel_qxtk, int* __restrict__ out_n_sel_q, const int* __restrict__ pos_dev = nullptr) {
  const int q = static_cast<int>(blockIdx.x);
  if (q >= kGlm5NextDsaSelectRows || lens.seq_len[q] <= 0 || kpool <= 0 || index_topk <= 0) return;
  DsaTopKRow(block_scores_qxb + static_cast<size_t>(q) * score_stride, pos_dev ? pos_dev[q] + 1 : lens.seq_len[q],
             kpool, index_topk, always_select_tail,
             out_sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(sel_stride), out_n_sel_q + q);
}

}  // namespace crucible::glm5next
