// SPDX-License-Identifier: Apache-2.0
// Persistent batched, register-cached verify, and exact sampled-threshold DSA dispatch helpers for glm5_next.
#pragma once

#include "gpu_dsa_fast_kernels.h"
#include "gpu_state.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next::detail {

// Persistent batched DSA scorer with query register caching for qb <= 8.
inline void LaunchDsaScoreBatchPersistent(const float* q_idx, const float* weights, const uint16_t* kpool_ptr,
                                          int qb, int pos0, int kpool, int max_n_blocks, size_t score_stride,
                                          int idx_h, int idx_d, float* out_scores, const int* pos0_dev,
                                          uint16_t* const* kpool_segs, const int32_t* page_ids, int blk_shift,
                                          hipStream_t stream) {
  const unsigned grid_x = pos0_dev ? 80u : static_cast<unsigned>(std::max(1, std::min(max_n_blocks, 80)));
  if (idx_h == 32 && idx_d == 128 && qb >= 1 && qb <= 8) {
    if (qb == 1) {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<1>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    } else if (qb <= 4) {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<4>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    } else {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<8>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    }
    return;
  }
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(grid_x), dim3(256), 0, stream, q_idx, weights,
                     kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, idx_h, idx_d, out_scores, pos0_dev,
                     kpool_segs, page_ids, blk_shift);
}

// Compute 4 KiB bank-cliff-free score pitch inside ws.dsa_block_scores capacity.
inline size_t PaddedDsaBatchScoreStride(size_t base_blocks, int qb, size_t ws_stride) {
  const size_t cap = static_cast<size_t>(kGlm5NextDsaScoreBatch) * ws_stride;
  const size_t pitch = DsaScorePitch(base_blocks);
  if (qb > 0 && pitch > 0u && static_cast<size_t>(qb) * pitch <= cap) return pitch;
  return ws_stride;
}

// Exact sampled-threshold persistent decode scorer + filter.
// Uses rows 1+ of ws.dsa_block_scores for scratch (disjoint from row 0 dense fallback scores).
inline void LaunchDsaSampledDecodeRow(const float* q_idx, const float* weights, const uint16_t* kpool_ptr,
                                      uint16_t* const* kpool_segs, const int32_t* page_ids, int blk_shift,
                                      int n_blocks, int kpool, int k_blocks, int tail, bool always_select_tail,
                                      Glm5NextDeviceWorkspace& ws, int* ids, int* count, const int* pos0_dev,
                                      hipStream_t stream) {
  float* sample_scores = ws.dsa_block_scores + ws.dsa_score_stride;
  auto* cand_keys = reinterpret_cast<uint32_t*>(sample_scores + kDsaSampleBlocks);
  auto* cand_ids = reinterpret_cast<int*>(cand_keys + kDsaFilterMaxSurvivors);
  hipLaunchKernelGGL(Glm5NextDsaSampleScoreBf16Kernel, dim3(64u), dim3(256), 0, stream, q_idx, weights, kpool_ptr,
                     n_blocks, kpool, sample_scores, kpool_segs, page_ids, blk_shift, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaSampleThreshKernel, dim3(1u), dim3(256), 0, stream, sample_scores, n_blocks, kpool,
                     k_blocks, ws.dsa_radix, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaScoreFilterPersistentBf16Kernel, dim3(80u), dim3(256), 0, stream, q_idx, weights,
                     kpool_ptr, n_blocks, kpool, ws.dsa_radix, cand_keys, cand_ids, kpool_segs, page_ids, blk_shift,
                     pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaFilteredTopKKernel, dim3(1u), dim3(256), 0, stream, cand_keys, cand_ids, n_blocks,
                     kpool, k_blocks, tail, always_select_tail ? 1 : 0, ws.dsa_radix, ids, count, pos0_dev);
  // Zero-sync gated dense fallback: returns immediately when scratch->sample_overflow == 0.
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(80u), dim3(256), 0, stream, q_idx, weights, kpool_ptr,
                     nullptr, -1, n_blocks, 32, 128, ws.dsa_block_scores, kpool_segs, page_ids, kpool, blk_shift,
                     &ws.dsa_radix->sample_overflow, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaTopKOverflowFallbackKernel, dim3(1u), dim3(256), 0, stream, ws.dsa_block_scores,
                     n_blocks, kpool, k_blocks, tail, always_select_tail ? 1 : 0, ws.dsa_radix, ids, count, pos0_dev);
}

// Decode uses one score row at a time. Uses sampled-threshold filtering at >= 4096 blocks
// and persistent 80-block register-cached scoring everywhere else.
inline void SelectDsaDecodeRow(const Glm5NextGeometry& g, const Glm5NextMlaSlotState& idx, int visible, int indexed,
                               int row, Glm5NextDeviceWorkspace& ws, int* ids, int* count, hipStream_t stream) {
  const auto plan = PlanDsaPools(visible, indexed, g.index_kpool, g.index_topk, g.index_kpool_always_select_tail);
  if (!plan.Fits()) throw std::invalid_argument("glm5next: mandatory draft pools exceed the selection budget");
  const int k_blocks = std::min(plan.ranked, kDsaMaxSelectedBlocks);
  const float* q_ptr = ws.dsa_q_idx + size_t(row) * g.IndexerQWidth();
  const float* w_ptr = ws.dsa_weights + size_t(row) * g.index_n_heads;
  const size_t scratch_tail_cap =
      (kGlm5NextDsaScoreBatch > 1) ? (static_cast<size_t>(kGlm5NextDsaScoreBatch - 1) * ws.dsa_score_stride) : 0u;
  constexpr size_t kSampleScratchFloats =
      static_cast<size_t>(kDsaSampleBlocks) + 2u * static_cast<size_t>(kDsaFilterMaxSurvivors);
  if (plan.complete >= kDsaSampleMinBlocks && k_blocks > 0 && plan.complete > k_blocks &&
      g.index_n_heads == 32 && g.index_head_dim == 128 &&
      ws.dsa_score_stride >= static_cast<size_t>(plan.complete) && scratch_tail_cap >= kSampleScratchFloats) {
    LaunchDsaSampledDecodeRow(q_ptr, w_ptr, idx.idx_kpool_bf16, idx.idx_kpool_bf16_segs, idx.page_ids, idx.pos_shift,
                              plan.complete, g.index_kpool, k_blocks, plan.tail, g.index_kpool_always_select_tail,
                              ws, ids, count, nullptr, stream);
    return;
  }
  if (plan.ranked > 0 && plan.complete > k_blocks) {
    const unsigned grid_x = static_cast<unsigned>(std::min(plan.complete, 80));
    hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(grid_x), dim3(256), 0, stream,
                       q_ptr, w_ptr, idx.idx_kpool_bf16, nullptr, -1, plan.complete, g.index_n_heads, g.index_head_dim,
                       ws.dsa_block_scores, idx.idx_kpool_bf16_segs, idx.page_ids, g.index_kpool, idx.pos_shift);
  }
  LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, plan, g.index_kpool, ws.dsa_radix, ids, count, stream);
}

// Consecutive positions pos0 .. pos0 + rows - 1 of one slot, in rows first .. of a decode or verify chunk.
struct DsaRowRun {
  const Glm5NextMlaSlotState* idx;
  int first, rows, pos0;
};

// Selects the pools of all sparse rows of a chunk with one score launch for each run and one select launch.
// The queries of chunk row 0 are at q_row0. Returns false, with no launch, when a row needs the sampled filter
// (it uses the rows of the score buffer as scratch).
inline bool SelectDsaRowRuns(const Glm5NextGeometry& g, const std::vector<DsaRowRun>& runs, int q_row0,
                             Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  Glm5NextDsaRowLens lens{};
  int rows = 0, max_blocks = 0;
  for (const auto& run : runs) {
    rows = std::max(rows, run.first + run.rows);
    max_blocks = std::max(max_blocks, (run.pos0 + run.rows + g.index_kpool - 1) / g.index_kpool);
  }
  if (rows == 0 || rows > kGlm5NextDsaSelectRows || max_blocks >= kDsaSampleMinBlocks ||
      static_cast<size_t>(max_blocks) > ws.dsa_score_stride) {
    return false;
  }
  const size_t stride = PaddedDsaBatchScoreStride(static_cast<size_t>(max_blocks), rows, ws.dsa_score_stride);
  for (const auto& run : runs) {
    const size_t q = static_cast<size_t>(q_row0 + run.first);
    LaunchDsaScoreBatchPersistent(
        ws.dsa_q_idx + q * g.IndexerQWidth(), ws.dsa_weights + q * g.index_n_heads, run.idx->idx_kpool_bf16, run.rows,
        run.pos0, g.index_kpool, (run.pos0 + run.rows + g.index_kpool - 1) / g.index_kpool, stride, g.index_n_heads,
        g.index_head_dim, ws.dsa_block_scores + static_cast<size_t>(run.first) * stride, nullptr,
        run.idx->idx_kpool_bf16_segs, run.idx->page_ids, run.idx->pos_shift, stream);
    for (int i = 0; i < run.rows; ++i) lens.seq_len[run.first + i] = run.pos0 + i + 1;
  }
  hipLaunchKernelGGL(Glm5NextDsaTopKSelectRowsKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     ws.dsa_block_scores, stride, lens, g.index_kpool, g.index_topk,
                     g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_stride, ws.dsa_sel_indices_batch,
                     ws.dsa_n_sel_batch);
  return true;
}

}  // namespace crucible::glm5next::detail
