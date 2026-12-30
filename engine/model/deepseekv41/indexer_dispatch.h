// SPDX-License-Identifier: Apache-2.0
// Shared byte-index and Level-1/Level-2 candidate-only indexer dispatch helpers for deepseek_v41.
#pragma once

#include "indexer_cand_topk.h"
#include "indexer_iu4.h"
#include "tiled_index.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace crucible::deepseekv41::gpu_detail {

inline void CheckIndexLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 gpu launch failed (") + op + "): " + hipGetErrorString(err));
  }
}

inline size_t ByteIndexFloats(int rows, int keys) {
  // 128 signed bytes and one FP32 scale per vector, plus one fallback flag
  // per group of eight keys and one per group of 32 query heads.
  return (static_cast<size_t>(rows) * 32 + keys) * 33 + (keys + 7) / 8 + rows;
}

inline bool UseByteIndex(int batch, int rows, int keys, size_t capacity) {
  // The 32 MiB score cap leaves only eight queries at 1M. Do not
  // fall back to the FP32 dot product for the entire long prefill.
  return batch >= 16 && rows >= 8 && keys >= 128 && ByteIndexFloats(rows, keys) <= capacity;
}

inline void RunByteIndex(const float* q, const float* weights, Dsv41KvBank keys, const int* lengths,
                         const uint8_t* mask, int rows, int cols, float scale, float* scratch, float* scores,
                         hipStream_t stream, int score_stride = 0, int mask_stride = 0, size_t scratch_cap = 0,
                         bool pack_keys = true, int max_rows_layout = 0) {
  const int layout_rows = (max_rows_layout >= rows) ? max_rows_layout : rows;
  const size_t vectors = static_cast<size_t>(layout_rows) * 32u + static_cast<size_t>(cols);
  const int blocks = (cols + 7) / 8;
  auto* codes = reinterpret_cast<signed char*>(scratch);
  auto* scales = scratch + vectors * 32u;
  auto* fallback = reinterpret_cast<int*>(scales + vectors);
  const bool has_any_flags = (scratch_cap >= ByteIndexFloats(layout_rows, cols) + 2u);
  int* key_any = has_any_flags ? (fallback + blocks + layout_rows) : nullptr;
  int* query_any = has_any_flags ? (key_any + 1) : nullptr;
  if (pack_keys) {
    if (has_any_flags) {
      if (hipMemsetAsync(key_any, 0, 2u * sizeof(int), stream) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 byte indexer hipMemsetAsync failed");
      }
      hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, 0, key_any);
      CheckIndexLaunch("PackIndexKeys");
      hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, blocks, query_any);
      CheckIndexLaunch("PackIndexQueries");
    } else {
      hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(blocks + rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, 0, nullptr);
      CheckIndexLaunch("PackIndex");
    }
  } else {
    if (has_any_flags) {
      if (hipMemsetAsync(query_any, 0, sizeof(int), stream) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 byte indexer hipMemsetAsync failed");
      }
    }
    hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       q, keys, cols, codes, scales, fallback, blocks, query_any);
    CheckIndexLaunch("PackIndexQueriesReuse");
  }
  const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(cols) + 127u) / 128u);
  hipLaunchKernelGGL(Dsv41ByteIndexReuseKernel, dim3(static_cast<unsigned>(rows), y_tiles), dim3(256), 0, stream,
                     codes, weights, scales, lengths, mask, rows, cols, scale, scores, score_stride, mask_stride);
  CheckIndexLaunch("ByteIndexReuse");
  hipLaunchKernelGGL(Dsv41TiledIndexFallbackPersistentKernel, dim3(static_cast<unsigned>(std::min(blocks, 160))),
                     dim3(256), 0, stream, q, weights, keys, lengths, mask, rows, cols, scale, scores, fallback,
                     score_stride, mask_stride, key_any, query_any);
  CheckIndexLaunch("IndexFallbackPersistent");
}

struct IndexerChunkArgs {
  const float* queries;
  const float* weights;
  Dsv41KvBank keys;
  const int* comp_lens;
  const uint8_t* cand_mask_buf;
  uint8_t* cand_mask_mut;
  const int* shared_cand_blocks;
  const int* shared_cand_counts;
  int* shared_cand_blocks_mut;
  int* shared_cand_counts_mut;
  int* shared_topk_raw;
  float* idx_scores;
  float* cand_bscores;
  float* scratch;
  size_t scratch_cap;
  int r0;
  int rc;
  int batch_rows;
  int max_rc_layout;
  int end_comp;
  int topk;
  int index_topk_stride;
  int inh;
  int ihd;
  int cand_block_size;
  int cand_stride;
  int max_cand_blocks;
  int num_blocks;
  int kb;
  int chunk_rows;
  int score_stride;
  int mask_stride;
  int bscore_stride;
  float w_scale;
  bool exact_mode;
  bool simulate_act_quant;
  bool uses_cand;
  bool is_cand_src;
  bool use_cand_only;
};

inline void RunIndexerChunk(const IndexerChunkArgs& a, bool& iu4_keys_packed, bool& byte_keys_packed,
                            hipStream_t stream) {
  if (a.use_cand_only) {
    const int max_cand_keys = a.max_cand_blocks * 8;
    int c_stride = Dsv41PadRowStrideElems(max_cand_keys, sizeof(float));
    const size_t scores_cap = static_cast<size_t>(a.chunk_rows) * static_cast<size_t>(a.score_stride);
    if (c_stride <= 0 || static_cast<size_t>(a.rc) * static_cast<size_t>(c_stride) > scores_cap) {
      c_stride = max_cand_keys;
    }
    const bool want_iu4_cand =
        !a.exact_mode && a.simulate_act_quant && a.batch_rows >= 16 && a.rc >= 8 && a.end_comp >= 128 &&
        Iu4CandIndexFloats(a.rc, a.end_comp, a.max_cand_blocks) <= a.scratch_cap;
    if (want_iu4_cand) {
      RunIu4CandIndex(a.queries, a.weights, a.keys, a.comp_lens, a.shared_cand_blocks, a.shared_cand_counts,
                      a.cand_stride, a.r0, a.rc, a.max_cand_blocks, a.end_comp, a.w_scale, a.scratch, a.idx_scores,
                      c_stride, stream);
    } else {
      const unsigned y_blks = ClampGridDimY(static_cast<size_t>(a.max_cand_blocks));
      hipLaunchKernelGGL(Dsv41CandTiledIndexKernel, dim3(static_cast<unsigned>(a.rc), y_blks), dim3(256), 0, stream,
                         a.queries, a.weights, a.keys, a.comp_lens, a.shared_cand_blocks, a.shared_cand_counts,
                         a.cand_stride, a.r0, a.rc, a.max_cand_blocks, a.end_comp, a.w_scale, a.idx_scores, c_stride);
      CheckIndexLaunch("CandTiledIndex");
    }
    hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                       a.idx_scores, a.comp_lens, a.shared_cand_blocks, a.shared_cand_counts, a.cand_stride,
                       a.cand_block_size, a.r0, a.rc, a.end_comp, a.topk, a.index_topk_stride, a.shared_topk_raw,
                       c_stride, /*gather_from_full=*/0);
    CheckIndexLaunch("RadixCandOnlyTopK");
    return;
  }

  const bool use_iu4_path =
      !a.exact_mode && a.simulate_act_quant && a.inh == 32 && a.ihd == 128 &&
      UseIu4Index(a.batch_rows, a.rc, a.end_comp, a.scratch_cap);
  const bool use_byte_path =
      !use_iu4_path && !a.exact_mode && a.simulate_act_quant && a.inh == 32 && a.ihd == 128 &&
      UseByteIndex(a.batch_rows, a.rc, a.end_comp, a.scratch_cap);

  const uint8_t* d_cand_ptr = nullptr;
  if (a.uses_cand) {
    hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                       a.shared_cand_blocks, a.shared_cand_counts, a.cand_stride, a.r0, a.rc, a.end_comp,
                       a.cand_block_size, a.cand_mask_mut, a.mask_stride);
    CheckIndexLaunch("ExpandCandMask");
    d_cand_ptr = a.cand_mask_buf;
  }

  if (use_iu4_path) {
    const bool can_reuse_keys = Iu4IndexFloats(a.max_rc_layout, a.end_comp) <= a.scratch_cap;
    RunIu4Index(a.queries, a.weights, a.keys, a.comp_lens, d_cand_ptr, a.rc, a.end_comp, a.w_scale, a.scratch,
                a.idx_scores, stream, a.score_stride, a.mask_stride, a.scratch_cap,
                !(can_reuse_keys && iu4_keys_packed), can_reuse_keys ? a.max_rc_layout : a.rc);
    if (can_reuse_keys) iu4_keys_packed = true;
  } else if (use_byte_path) {
    const bool can_reuse_keys = ByteIndexFloats(a.max_rc_layout, a.end_comp) <= a.scratch_cap;
    RunByteIndex(a.queries, a.weights, a.keys, a.comp_lens, d_cand_ptr, a.rc, a.end_comp, a.w_scale, a.scratch,
                 a.idx_scores, stream, a.score_stride, a.mask_stride, a.scratch_cap,
                 !(can_reuse_keys && byte_keys_packed), can_reuse_keys ? a.max_rc_layout : a.rc);
    if (can_reuse_keys) byte_keys_packed = true;
  } else if (a.inh == 32 && a.ihd == 128 && (a.rc > 1 || a.end_comp >= 2048)) {
    const unsigned x_grps = static_cast<unsigned>((a.rc + 7) / 8);
    const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(a.end_comp) + 7u) / 8u);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3(x_grps, y_tiles), dim3(256), 0, stream, a.queries, a.weights,
                       a.keys, a.comp_lens, d_cand_ptr, a.rc, a.end_comp, a.w_scale, a.idx_scores, a.score_stride,
                       a.mask_stride);
  } else {
    hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(a.end_comp, a.rc), dim3(256), 0, stream, a.queries, a.weights,
                       a.keys, a.comp_lens, d_cand_ptr, a.rc, a.end_comp, a.inh, a.ihd, a.w_scale, a.idx_scores,
                       a.score_stride, a.mask_stride);
  }
  CheckIndexLaunch("IndexerScore");

  if (a.is_cand_src) {
    const unsigned gx = static_cast<unsigned>((a.num_blocks + 255) / 256);
    hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                       a.idx_scores, a.comp_lens, a.rc, a.end_comp, a.cand_block_size, a.cand_bscores, a.score_stride,
                       a.bscore_stride);
    CheckIndexLaunch("CandidateBlockMax");
    hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                       a.cand_bscores, nullptr, a.r0, a.rc, a.num_blocks, a.kb, a.cand_stride,
                       /*is_cand_blocks=*/1, a.shared_cand_blocks_mut, a.shared_cand_counts_mut, a.bscore_stride);
    CheckIndexLaunch("RadixCandTopK");
    if (a.kb > a.topk && a.cand_block_size > 0 && (a.kb * a.cand_block_size) < a.end_comp) {
      hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                         a.idx_scores, a.comp_lens, a.shared_cand_blocks, a.shared_cand_counts, a.cand_stride,
                         a.cand_block_size, a.r0, a.rc, a.end_comp, a.topk, a.index_topk_stride, a.shared_topk_raw,
                         a.score_stride, /*gather_from_full=*/1);
      CheckIndexLaunch("RadixIdxCandGatherTopK");
      return;
    }
  }

  hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(a.rc)), dim3(256), 0, stream,
                     a.idx_scores, a.comp_lens, a.r0, a.rc, a.end_comp, a.topk, a.index_topk_stride,
                     /*is_cand_blocks=*/0, a.shared_topk_raw, nullptr, a.score_stride);
  CheckIndexLaunch("RadixIdxTopK");
}

}  // namespace crucible::deepseekv41::gpu_detail
