// Full 40-layer GPU forward, chunked prefill, overlapped NVMe Engram prefetch, channel-staggered K=1..3 MoE,
// grouped WMMA prefill, DSpark 3-layer speculative drafter, and zero-replay rollback orchestrator for deepseek_v41.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "../../runtime/pass_wait.h"
#include "../../switches.h"
#include "cpu_ref.h"
#include "dspark.h"
#include "decode_graph.h"
#include "gpu_kernels.h"
#include "fp8_linear.h"
#include "gpu_state.h"
#include "gpu_weights.h"
#include "hc_decode.h"
#include "hc_fused.h"
#include "indexer_iu4.h"
#include "prefill_wmma.h"
#include "router_wmma.h"
#include "split_attention.h"
#include "tiled_index.h"
#include "head_screen.h"
#include "../../exl3/head_support_gpu.h"
#include "markov_prefix.h"
#include "phase_profiler.h"
#include "decode_fused.h"
#include "prefill_f16.h"
#include "verify_rows.h"
#include "vision_gpu.h"
#include "wide_decode.h"
#include "../../layers/numerics.h"

namespace crucible::deepseekv41 {

namespace gpu_detail {

inline void CheckLaunch(const char* op) {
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

inline Dsv41KvBank StagePrefillKeys(Dsv41KvBank bank, int rows, float* scratch, size_t words, hipStream_t stream) {
  if (!scratch || !bank.CanStage(rows, words)) return bank;
  hipLaunchKernelGGL(Dsv41ExpandPrefillKeysKernel, dim3((rows + 3) / 4), dim3(256), 0, stream,
                     bank, rows, reinterpret_cast<uint4*>(scratch));
  CheckLaunch("ExpandPrefillKeys");
  return reinterpret_cast<const uint16_t*>(scratch);
}

// Direct reads require flat BF16 storage, either original or gathered into scratch.
inline bool UseExpandedPrefillKeys(Dsv41KvBank bank) {
  return bank.data && !bank.native && !bank.pg.Paged();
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
      CheckLaunch("PackIndexKeys");
      hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, blocks, query_any);
      CheckLaunch("PackIndexQueries");
    } else {
      hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(blocks + rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, 0, nullptr);
      CheckLaunch("PackIndex");
    }
  } else {
    if (has_any_flags) {
      if (hipMemsetAsync(query_any, 0, sizeof(int), stream) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 byte indexer hipMemsetAsync failed");
      }
    }
    hipLaunchKernelGGL(Dsv41PackIndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       q, keys, cols, codes, scales, fallback, blocks, query_any);
    CheckLaunch("PackIndexQueriesReuse");
  }
  const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(cols) + 127u) / 128u);
  hipLaunchKernelGGL(Dsv41ByteIndexReuseKernel, dim3(static_cast<unsigned>(rows), y_tiles), dim3(256), 0, stream,
                     codes, weights, scales, lengths, mask, rows, cols, scale, scores, score_stride, mask_stride);
  CheckLaunch("ByteIndexReuse");
  hipLaunchKernelGGL(Dsv41TiledIndexFallbackPersistentKernel, dim3(static_cast<unsigned>(std::min(blocks, 160))),
                     dim3(256), 0, stream, q, weights, keys, lengths, mask, rows, cols, scale, scores, fallback,
                     score_stride, mask_stride, key_any, query_any);
  CheckLaunch("IndexFallbackPersistent");
}

inline void RunRouterPrefill(const float* x, const __half* weights, int rows, int width, int cols,
                             float* logits, hipStream_t stream) {
  hipLaunchKernelGGL(Dsv41RouterTileKernel, dim3(cols / 16, (rows + 5) / 6), dim3(128), 0, stream,
                     x, weights, rows, width, cols, logits);
  CheckLaunch("RouterTile");
}

inline size_t SplitAttentionFloats(int rows, int heads, int key_count) {
  const size_t tiles = (static_cast<size_t>(key_count) + 31) / 32;
  // Per tile: 32 x 512 BF16 values, 32 FP32 scores and 32 BF16 probabilities per head.
  return rows * (tiles * (32 * 512 / 2 + heads * (32 + 16 + 1)) + heads);
}

inline void RunSplitAttention(const float* q, const float* win, int win_len, Dsv41KvBank comp,
                              const float* sink, const int* ids, int rows, int heads, int count, float scale,
                              float* scratch, float* dst, hipStream_t stream, const int* live_count = nullptr) {
  const int tiles = (count + 31) / 32;
  const int entries = rows * heads * tiles * 32;
  auto* values = reinterpret_cast<uint16_t*>(scratch);
  float* scores = scratch + rows * tiles * (32 * 512 / 2);
  auto* prob = reinterpret_cast<uint16_t*>(scores + entries);
  float* factors = scores + entries + entries / 2;
  hipLaunchKernelGGL(Dsv41SplitScoreKernel, dim3(tiles, heads / 16, rows), dim3(256), 0, stream,
                     q, win, win_len, comp, ids, heads, count, scale, scores, values, live_count);
  CheckLaunch("SplitScores");
  hipLaunchKernelGGL(Dsv41SplitSoftmaxKernel, dim3(rows * heads / 8), dim3(128), 0, stream,
                     scores, sink, heads, tiles, prob, factors);
  CheckLaunch("SplitSoftmax");
  hipLaunchKernelGGL(Dsv41SplitValueKernel, dim3(32, heads / 16, rows), dim3(32), 0, stream,
                     prob, values, factors, heads, tiles, dst);
  CheckLaunch("SplitValues");
}

inline void RunBatchedSplitAttention(const float* q, const float* win_base, const Dsv41BatchedAttnArgs& args,
                                     bool native, const float* sink, const int* ids, int rows, int heads,
                                     int idx_stride, float scale, float* scratch, float* dst, hipStream_t stream) {
  const int tiles = (idx_stride + 31) / 32;
  const int entries = rows * heads * tiles * 32;
  auto* values = reinterpret_cast<uint16_t*>(scratch);
  float* scores = scratch + static_cast<size_t>(rows) * static_cast<size_t>(tiles) * (32u * 512u / 2u);
  auto* prob = reinterpret_cast<uint16_t*>(scores + entries);
  float* factors = scores + entries + entries / 2;
  hipLaunchKernelGGL(Dsv41BatchedSplitScoreKernel, dim3(tiles, heads / 16, rows), dim3(256), 0, stream,
                     q, win_base, args, native, ids, heads, idx_stride, scale, scores, values);
  CheckLaunch("BatchedSplitScores");
  hipLaunchKernelGGL(Dsv41SplitSoftmaxKernel, dim3(rows * heads / 8), dim3(128), 0, stream,
                     scores, sink, heads, tiles, prob, factors);
  CheckLaunch("BatchedSplitSoftmax");
  hipLaunchKernelGGL(Dsv41SplitValueKernel, dim3(32, heads / 16, rows), dim3(32), 0, stream,
                     prob, values, factors, heads, tiles, dst);
  CheckLaunch("BatchedSplitValues");
}

inline void RunPackedDense(const Dsv41DeviceLinear& lin, const Dsv41DeviceLinear* groups, int count,
                           const float* src, int rows, bool round, __half* x, float* dst, hipStream_t stream,
                           bool quantize = false) {
  const dim3 pack((rows * (lin.in_dim / 128) + 7) / 8, count);
  const unsigned tile_rows = (rows + kDsv41DenseRows - 1) / kDsv41DenseRows;
  const unsigned tile_cols = lin.out_dim / 128;
  if (lin.IsDenseF16()) {
    hipLaunchKernelGGL(Dsv41PackDenseKernel<false>, pack, dim3(256), 0, stream, lin, groups, count, src, rows, x);
    CheckLaunch("PackDenseF16");
    hipLaunchKernelGGL(Dsv41F16ProjectKernel, dim3(tile_rows, tile_cols), dim3(128), 0, stream,
                       x, lin.weight_f16, rows, lin.in_dim, lin.out_dim, round, dst);
    CheckLaunch("DenseF16Project");
  } else {
    if (quantize) {
      hipLaunchKernelGGL((Dsv41PackDenseKernel<true, true>), pack, dim3(256), 0, stream, lin, groups, count, src, rows, x);
    } else {
      hipLaunchKernelGGL(Dsv41PackDenseKernel<true>, pack, dim3(256), 0, stream, lin, groups, count, src, rows, x);
    }
    CheckLaunch("PackDenseExl3");
    // Dsv41UsePackedDense and Dsv41UsePackedWoA admit only K=5 and K=6 here.
    const dim3 grid(tile_cols, tile_rows, count);
    if (lin.exl3_k == 6) {
      hipLaunchKernelGGL(Dsv41DenseProjectKernel<6>, grid, dim3(128), 0, stream, lin, groups, count, x, rows, round,
                         dst);
    } else if (lin.exl3_k == 5) {
      hipLaunchKernelGGL(Dsv41DenseProjectKernel<5>, grid, dim3(128), 0, stream, lin, groups, count, x, rows, round,
                         dst);
    } else {
      throw std::invalid_argument("deepseek_v41 gpu: packed dense prefill needs EXL3 K=5 or K=6");
    }
    CheckLaunch("DenseExl3Project");
  }
}

inline void RunBlockFp8(const Dsv41DeviceLinear& lin, const Dsv41DeviceLinear* groups, int count,
                        const float* x, int rows, bool round, bool exact, float* y, hipStream_t stream) {
  if (!exact && rows >= 16) {
    const dim3 grid((lin.out_dim + 63) / 64, (rows + 31) / 32, count);
    hipLaunchKernelGGL(Dsv41Fp8WmmaKernel, grid, dim3(128), 0, stream, lin, groups, x, rows, round, y);
  } else {
    const dim3 grid(lin.out_dim / 4, (rows + 7) / 8, count);
    if (rows == 1) {
      hipLaunchKernelGGL((Dsv41Fp8GemvKernel<1, true>), grid, dim3(128), 0, stream, lin, groups, x, rows, round, y);
    } else if (rows <= 8) {
      hipLaunchKernelGGL((Dsv41Fp8GemvKernel<8, true>), grid, dim3(128), 0, stream, lin, groups, x, rows, round, y);
    } else {
      hipLaunchKernelGGL((Dsv41Fp8GemvKernel<8, false>), grid, dim3(128), 0, stream, lin, groups, x, rows, round, y);
    }
  }
  CheckLaunch("BlockFp8");
}

inline void RunExactRows(const Dsv41DeviceLinear& lin, const Dsv41DeviceLinear* groups, int group_count,
                         const __half* xh, int rows, int tiles, bool round_bf16, float* dst, hipStream_t stream) {
  const dim3 grid(lin.out_dim / 128, tiles, group_count);
  auto launch = [&]<int K>() {
    hipLaunchKernelGGL(Dsv41ExactRowsKernel<K>, grid, dim3(256), 0, stream, lin, groups, xh, rows,
                       round_bf16 ? 1 : 0, dst);
  };
  if (lin.exl3_k == 5) launch.template operator()<5>();
  else launch.template operator()<6>();
  CheckLaunch("ExactRows");
}

// One EXL3 projection of 7 to 32 rows (wide_decode.h).
inline void RunWideExl3(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, __half* xh,
                        float* part, float* dst, hipStream_t stream, size_t part_cap) {
  const int in_blks = rows * (lin.in_dim >> 7), n_blocks = lin.out_dim >> 7;
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3((in_blks + 7) / 8), dim3(256), 0, stream, src, lin.in_scale,
                     rows, lin.in_dim, xh);
  CheckLaunch("WideInTransform");
  const int S = DecodeSplits(lin.in_dim, lin.out_dim, rows, part_cap);
  auto launch = [&]<int K, int RM>() {
    if (S == 1) {
      hipLaunchKernelGGL((Dsv41WideGemvKernel<K, RM, true>), dim3(n_blocks), dim3(256), 0, stream, lin.tiles,
                         lin.out_scale, xh, lin.in_dim, lin.out_dim, rows, 1, round_bf16, dst);
    } else {
      hipLaunchKernelGGL((Dsv41WideGemvKernel<K, RM, false>), dim3(n_blocks, S), dim3(256), 0, stream, lin.tiles,
                         lin.out_scale, xh, lin.in_dim, lin.out_dim, rows, S, round_bf16, part);
    }
  };
  auto launch_k = [&]<int K>() {
    if (rows <= 16) launch.template operator()<K, 1>();
    else launch.template operator()<K, 2>();
  };
  if (lin.exl3_k == 4) launch_k.template operator()<4>();
  else if (lin.exl3_k == 5) launch_k.template operator()<5>();
  else launch_k.template operator()<6>();
  CheckLaunch("WideGemv");
  if (S == 1) return;
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3((rows * n_blocks + 7) / 8), dim3(256), 0, stream, part,
                     lin.out_scale, rows, lin.out_dim, S, round_bf16, dst);
  CheckLaunch("WideOutTransform");
}

// One dense F16 projection of up to 32 rows (wide_decode.h).
inline void RunWideF16(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, __half* xh,
                       float* dst, hipStream_t stream) {
  const size_t elements = static_cast<size_t>(rows) * static_cast<size_t>(lin.in_dim);
  hipLaunchKernelGGL(Dsv41WideInputKernel, dim3(static_cast<unsigned>((elements + 1023) / 1024)), dim3(256), 0, stream,
                     src, elements, xh);
  CheckLaunch("WideInput");
  const dim3 grid(lin.out_dim / 128);
  if (rows <= 16) {
    hipLaunchKernelGGL(Dsv41WideF16Kernel<1>, grid, dim3(256), 0, stream, xh, lin.weight_f16, rows, lin.in_dim,
                       lin.out_dim, round_bf16, dst);
  } else {
    hipLaunchKernelGGL(Dsv41WideF16Kernel<2>, grid, dim3(256), 0, stream, xh, lin.weight_f16, rows, lin.in_dim,
                       lin.out_dim, round_bf16, dst);
  }
  CheckLaunch("WideF16");
}

// Dispatches native FP8/F16/FP32 dense linear or EXL3 mul1 K in {1, 15, 2, 25, 3, 35, 4..8} linear projection on GPU.
// Uses coalesced double-buffered staggered K=4/5/6 GEMV (R=1..6) with K-split and fused WHT128+svh on decode/verify,
// row-invariant exact order under exact_mode (0-ULP AR == verify), and FP16 WMMA for prefill.
inline void RunDeviceLinear(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream,
                            size_t part_cap = 0, bool fp16_input = false) {
  if (rows <= 0) return;
  if (lin.IsBlockFp8()) {
    RunBlockFp8(lin, nullptr, 1, src, rows, round_bf16, exact_mode, dst, stream);
    return;
  }
  const bool packed_f16 = lin.IsDenseF16() && lin.out_dim >= 1024 &&
                          static_cast<size_t>(lin.out_dim) * lin.in_dim * sizeof(__half) <= (1ull << 31);
  if (Dsv41UsePackedDense(exact_mode, rows, xh_scratch != nullptr, lin.IsExl3() ? lin.exl3_k : -1, packed_f16,
                          lin.in_dim, lin.out_dim)) {
    RunPackedDense(lin, nullptr, 1, src, rows, round_bf16, xh_scratch, dst, stream);
    return;
  }
  const bool wide = lin.IsExl3() ? Dsv41UseWideExl3(exact_mode, rows, lin.exl3_k, lin.in_dim, lin.out_dim)
                                 : lin.IsDenseF16() && Dsv41UseWideF16(exact_mode, rows, xh_scratch != nullptr,
                                                                       fp16_input, lin.in_dim, lin.out_dim);
  if (wide) {
    if (const int strip = Dsv41WideStripRows(rows); strip < rows) {
      for (int r0 = 0; r0 < rows; r0 += strip) {
        RunDeviceLinear(lin, src + static_cast<size_t>(r0) * lin.in_dim, std::min(strip, rows - r0),
                        round_bf16, exact_mode, xh_scratch, part_scratch,
                        dst + static_cast<size_t>(r0) * lin.out_dim, stream, part_cap, fp16_input);
      }
    } else if (lin.IsExl3()) {
      RunWideExl3(lin, src, rows, round_bf16, xh_scratch, part_scratch, dst, stream, part_cap);
    } else {
      RunWideF16(lin, src, rows, round_bf16, xh_scratch, dst, stream);
    }
    return;
  }
  if (!lin.IsExl3()) {
    if (lin.IsDenseF16()) {
      if (!exact_mode && rows >= 16 && lin.out_dim >= 1024 && (lin.in_dim & 15) == 0 && (lin.out_dim & 15) == 0) {
        const dim3 grid(static_cast<unsigned>((lin.out_dim + 63) / 64), static_cast<unsigned>((rows + 31) / 32));
        hipLaunchKernelGGL(Dsv41DenseLinearF16WmmaKernel, grid, dim3(128), 0, stream, src, lin.weight_f16, rows,
                           lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
        CheckLaunch("DenseLinearF16Wmma");
        return;
      }
      if (rows == 1) {
        const unsigned gx = static_cast<unsigned>((lin.out_dim + 1) / 2);
        hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<1>, dim3(gx, 1), dim3(64), 0, stream, src, lin.weight_f16,
                           rows, lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
      } else if (rows <= 6) {
        const unsigned gx = static_cast<unsigned>((lin.out_dim + 7) / 8);
        hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<6>, dim3(gx, 1), dim3(256), 0, stream, src, lin.weight_f16,
                           rows, lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
      } else {
        const unsigned gx = static_cast<unsigned>((lin.out_dim + 7) / 8);
        hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<8>, dim3(gx, static_cast<unsigned>((rows + 7) / 8)), dim3(256),
                           0, stream, src, lin.weight_f16, rows, lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
      }
      CheckLaunch("DenseLinearF16");
      return;
    }
    const unsigned gx = static_cast<unsigned>((lin.out_dim + 7) / 8);
    if (rows == 1) {
      hipLaunchKernelGGL(Dsv41DenseLinearF32TiledKernel<1>, dim3(gx, 1), dim3(256), 0, stream, src, lin.weight_f32, rows,
                         lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
    } else if (rows <= 6) {
      hipLaunchKernelGGL(Dsv41DenseLinearF32TiledKernel<6>, dim3(gx, 1), dim3(256), 0, stream, src, lin.weight_f32, rows,
                         lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
    } else {
      hipLaunchKernelGGL(Dsv41DenseLinearF32TiledKernel<8>, dim3(gx, static_cast<unsigned>((rows + 7) / 8)), dim3(256), 0,
                         stream, src, lin.weight_f32, rows, lin.in_dim, lin.out_dim, round_bf16 ? 1 : 0, dst);
    }
    CheckLaunch("DenseLinearF32");
    return;
  }

  const bool is_fast_k = (lin.exl3_k == 4 || lin.exl3_k == 5 || lin.exl3_k == 6);
  const bool can_fast = is_fast_k && (rows <= 6) && ((lin.in_dim & 127) == 0) && ((lin.out_dim & 127) == 0);
  if (!can_fast && part_cap > 0 && static_cast<size_t>(rows) * static_cast<size_t>(lin.out_dim) > part_cap) {
    int max_rows = static_cast<int>(part_cap / static_cast<size_t>(lin.out_dim));
    if (max_rows <= 0) {
      throw std::invalid_argument("deepseek_v41 gpu: exl3 part_scratch smaller than one output row");
    }
    if (max_rows >= 32) max_rows &= ~31;
    for (int r0 = 0; r0 < rows; r0 += max_rows) {
      const int rc = std::min(max_rows, rows - r0);
      RunDeviceLinear(lin, src + static_cast<size_t>(r0) * static_cast<size_t>(lin.in_dim), rc, round_bf16, exact_mode,
                      xh_scratch, part_scratch, dst + static_cast<size_t>(r0) * static_cast<size_t>(lin.out_dim),
                      stream, part_cap);
    }
    return;
  }

  if (!exact_mode && RunFusedProjection(lin, src, rows, round_bf16, part_scratch, part_cap, dst, stream)) return;
  const int in_blks = rows * (lin.in_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(static_cast<unsigned>((in_blks + 7) / 8)), dim3(256), 0, stream,
                     src, lin.in_scale, rows, lin.in_dim, xh_scratch);
  CheckLaunch("Exl3InTransform");
  if (const int tiles = Dsv41ExactRowTiles(exact_mode, rows, lin.exl3_k, lin.in_dim, lin.out_dim)) {
    RunExactRows(lin, nullptr, 1, xh_scratch, rows, tiles, round_bf16, dst, stream);
    return;
  }
  if (can_fast) {
    const int n_blocks = lin.out_dim >> 7;
    const int S = exact_mode || lin.exl3_k != 4 ? 1 : DecodeSplits(lin.in_dim, lin.out_dim, rows, part_cap);
    const int stagger = exact_mode ? 0 : 1;
    const int r_bf16 = round_bf16 ? 1 : 0;
    // The measured verify and draft shapes benefit from shared input rows. Keep
    // split and staggered projections on their native per-wave accumulation order.
    const bool query_up = lin.in_dim == 1280 && lin.out_dim == 32768;
    const bool output_proj = lin.in_dim == 8192 && lin.out_dim == 5120;
    const bool draft = (lin.in_dim == 2304 && lin.out_dim == 5120) ||
                       (lin.in_dim == 5120 && (lin.out_dim == 1280 || lin.out_dim == 512 || lin.out_dim == 2304));
    if (exact_mode && ((lin.exl3_k == 5 && rows == 6 && (query_up || output_proj)) ||
                       (lin.exl3_k == 6 && rows == 5 && (query_up || output_proj || draft)))) {
      auto launch = [&]<int K>() {
        hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<K, 6, true, true>), dim3(n_blocks), dim3(256), 0, stream,
                           lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, rows, 1, 0, r_bf16, dst);
      };
      if (lin.exl3_k == 5) launch.template operator()<5>();
      else launch.template operator()<6>();
      CheckLaunch("SharedXGemv");
      return;
    }
    if (S == 1) {
      const dim3 grid(static_cast<unsigned>(n_blocks));
      if (rows == 1) {
        switch (lin.exl3_k) {
          case 4: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<4, 1, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, 1, 1, stagger, r_bf16, dst); break;
          case 5: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<5, 1, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, 1, 1, stagger, r_bf16, dst); break;
          case 6: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<6, 1, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, 1, 1, stagger, r_bf16, dst); break;
        }
      } else {
        switch (lin.exl3_k) {
          case 4: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<4, 6, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, rows, 1, stagger, r_bf16, dst); break;
          case 5: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<5, 6, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, rows, 1, stagger, r_bf16, dst); break;
          case 6: hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<6, 6, true>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale, xh_scratch, lin.in_dim, lin.out_dim, rows, 1, stagger, r_bf16, dst); break;
        }
      }
      CheckLaunch("Exl3FastGemvFused");
      return;
    }
    const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(S));
    if (rows == 1) {
      hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<4, 1, false>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale,
                         xh_scratch, lin.in_dim, lin.out_dim, 1, S, stagger, r_bf16, part_scratch);
    } else {
      hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<4, 6, false>), grid, dim3(256), 0, stream, lin.tiles, lin.out_scale,
                         xh_scratch, lin.in_dim, lin.out_dim, rows, S, stagger, r_bf16, part_scratch);
    }
    CheckLaunch("Exl3FastGemvSplit");
    const int out_blks = rows * (lin.out_dim >> 7);
    hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(static_cast<unsigned>((out_blks + 7) / 8)), dim3(256), 0, stream,
                       part_scratch, lin.out_scale, rows, lin.out_dim, S, r_bf16, dst);
    CheckLaunch("Exl3OutTransformSplit");
    return;
  }

  // Under exact_mode, always use row-invariant Dsv41Exl3GemvKernel so prefill, chunked prefill, verify, and
  // single-token AR decode share identical accumulation order (0-ULP contract).
  const bool use_gemv = (rows == 1) || exact_mode;
  if (use_gemv) {
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 127) / 128), static_cast<unsigned>(rows));
    switch (lin.exl3_k) {
      case 1: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<1>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 15: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<15>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<2>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<25>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<3>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<35>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<4>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<5>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<6>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<7>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<8>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckLaunch("Exl3Gemv");
  } else {
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 63) / 64), static_cast<unsigned>((rows + 31) / 32));
    switch (lin.exl3_k) {
      case 1: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<1>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 15: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<15>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<2>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<25>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<3>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<35>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<4>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<5>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<6>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<7>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<8>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckLaunch("Exl3PrefillGemm");
  }

  const int out_blks = rows * (lin.out_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(static_cast<unsigned>((out_blks + 7) / 8)), dim3(256), 0, stream,
                     part_scratch, lin.out_scale, rows, lin.out_dim, 1, round_bf16 ? 1 : 0, dst);
  CheckLaunch("Exl3OutTransform");
}

template <class F, class... Args>
inline void DispatchFastMoe(int k, F&& launch, Args... args) {
  switch (k) {
    case 1: return launch.template operator()<1>(args...);
    case 15: return launch.template operator()<15>(args...);
    case 2: return launch.template operator()<2>(args...);
    case 25: return launch.template operator()<25>(args...);
    case 3: return launch.template operator()<3>(args...);
    case 35: return launch.template operator()<35>(args...);
    case 4: return launch.template operator()<4>(args...);
    default: throw std::invalid_argument("deepseek_v41 gpu: unsupported fused MoE width");
  }
}

inline void LaunchMoeExactForK(int k, const Dsv41DeviceExpert* d_experts, const int* d_ids, int total_slots,
                               const __half* xh_a, const __half* xh_b, int in_dim, int out_dim, int is_down,
                               float* part_a, float* part_b, hipStream_t stream) {
  if (total_slots <= 0 || out_dim <= 0) return;
  if (Dsv41MoeWidths::CoalescedExact(k, total_slots, in_dim, out_dim)) {
    const dim3 packets(out_dim / 128, is_down ? 1 : 2, total_slots);
    DispatchFastMoe(k, [&]<int K>() {
      hipLaunchKernelGGL((Dsv41MoeFastGemvR1Kernel<K, true>), packets, dim3(256), 0, stream, d_experts,
                         d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, 1, is_down, part_a, part_b);
    });
    CheckLaunch("MoeExactPackets");
    return;
  }
  const size_t total_y = static_cast<size_t>(total_slots) * (is_down ? 1u : 2u);
  const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128), ClampGridDimY(total_y));
  switch (k) {
    case 1: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<1>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 15: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<15>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 2: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<2>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 25: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<25>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 3: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<3>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 35: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<35>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 4: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<4>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 5: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<5>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 6: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<6>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 7: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<7>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 8: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<8>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    default: throw std::invalid_argument("deepseek_v41 gpu: unsupported MoE EXL3 K");
  }
  CheckLaunch("MoeExactGemv");
}

// The GEMVs already partition their writes by the slot's actual projection width.
// Dispatch only widths present in this layer. Never copy active routes to the CPU.
template <class F>
inline void DispatchFastMoe(Dsv41MoeWidths widths, bool down, F&& launch) {
  widths.Each(down, [&](int k) { DispatchFastMoe(k, launch); });
}

inline void RunGroupedMoe(Dsv41MoeWidths widths, const Dsv41DeviceExpert* experts, int n_experts, int slots, int topk,
                          int H, int I, float limit, const float* src, Dsv41DeviceWorkspace& ws, hipStream_t stream) {
  const int height = widths.Fast() ? Dsv41RouteHeight(widths.gate_up, slots, n_experts) : kDsv41RouteRows;
  const int capacity = Dsv41RouteTileCapacity(slots, n_experts, height);
  hipLaunchKernelGGL(Dsv41GroupRoutesKernel, dim3(1), dim3(256), 0, stream, ws.moe_topk_ids, slots, n_experts,
                     ws.moe_wmma_order, ws.moe_wmma_buckets, capacity, height);
  CheckLaunch("GroupRoutes");
  auto project = [&](int kind, const __half* x, int cols, float* dst) {
    const dim3 grid(cols / 128, capacity);
    auto launch = [&]<int K>() {
      if constexpr (K == 0 || Dsv41MoeWidths::FastWidth(K)) {
        // Most experts have short lists even at 2K. Keep those waves on the
        // low-register kernel and reuse weights across 128 rows for busy lists.
        if (height == 128) {
          hipLaunchKernelGGL((Dsv41RouteProjectKernel<K, 128>), grid, dim3(128), 0, stream, experts,
                             ws.moe_wmma_buckets, ws.moe_wmma_order, x, slots, kind, dst);
          CheckLaunch("RouteProjectWide");
        }
      }
      hipLaunchKernelGGL(Dsv41RouteProjectKernel<K>, grid, dim3(128), 0, stream, experts, ws.moe_wmma_buckets,
                         ws.moe_wmma_order, x, slots, kind, dst);
    };
    if (widths.Mixed()) {
      launch.template operator()<0>();
      CheckLaunch("MixedRouteProject");
      return;
    }
    switch (kind == 2 ? widths.down : widths.gate_up) {
      case 1: launch.template operator()<1>(); break;
      case 15: launch.template operator()<15>(); break;
      case 2: launch.template operator()<2>(); break;
      case 25: launch.template operator()<25>(); break;
      case 3: launch.template operator()<3>(); break;
      case 35: launch.template operator()<35>(); break;
      case 4: launch.template operator()<4>(); break;
      case 5: launch.template operator()<5>(); break;
      case 6: launch.template operator()<6>(); break;
      case 7: launch.template operator()<7>(); break;
      case 8: launch.template operator()<8>(); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported MoE WMMA K");
    }
    CheckLaunch("RouteProject");
  };
  auto grid = [slots](int width) { return dim3((slots * (width / 128) + 7) / 8); };
  hipLaunchKernelGGL(Dsv41PackRoutesKernel<false>, grid(H), dim3(256), 0, stream, experts, ws.moe_topk_ids,
                     ws.moe_wmma_order, src, nullptr, nullptr, slots, topk, H, limit, ws.exl3_xh_a, ws.exl3_xh_b,
                     ws.moe_exp_out);
  CheckLaunch("PackGateUp");
  project(0, ws.exl3_xh_a, I, ws.moe_gate);
  project(1, ws.exl3_xh_b, I, ws.moe_up);
  hipLaunchKernelGGL(Dsv41PackRoutesKernel<true>, grid(I), dim3(256), 0, stream, experts, ws.moe_topk_ids,
                     ws.moe_wmma_order, ws.moe_gate, ws.moe_up, ws.moe_topk_w, slots, topk, I, limit,
                     ws.exl3_xh_a, nullptr, nullptr);
  CheckLaunch("PackDown");
  project(2, ws.exl3_xh_a, H, ws.moe_exp_out);
}

inline void RunHcMixesAndPreNormGpu(const float* streams, const float* hc_fn, const float* hc_scale,
                                    const float* hc_base, const float* pre_mix_in, const float* norm_w, int rows,
                                    int hc, int dim, int sinkhorn_iters, float hc_eps, float norm_eps, bool exact_mode,
                                    float* hc_part, float* hc_inv_rms, float* out_pre, float* out_post, float* out_comb,
                                    float* sub_in, hipStream_t stream) {
  const int mix_hc = (2 + hc) * hc;
  const int flat = hc * dim;
  // Under exact_mode, keep S invariant across all row counts (1, 2..6, 9..256) so prefill == chunked == AR 0-ULP!
  const int S = ((flat & 15) == 0 && (exact_mode || rows <= 8)) ? 4 : 1;
  if (S == 1 && hc == 4 && rows >= 64) {
    hipLaunchKernelGGL(Dsv41HcTileKernel, dim3(4, (rows + 3) / 4), dim3(256), 0, stream,
                       streams, hc_fn, rows, dim, norm_eps, hc_part, hc_inv_rms);
  } else {
    const dim3 g_dot(static_cast<unsigned>(mix_hc + 1), static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>(S));
    hipLaunchKernelGGL(Dsv41HcProjectDotF32Kernel, g_dot, dim3(256), 0, stream, streams, hc_fn, rows, hc, dim, S,
                       norm_eps, hc_part, hc_inv_rms);
  }
  CheckLaunch("HcProjectDot");
  hipLaunchKernelGGL(Dsv41HcSinkhornFinalizeKernel, dim3(static_cast<unsigned>(rows)), dim3(32), 0, stream, hc_part,
                     hc_inv_rms, hc_scale, hc_base, rows, hc, S, sinkhorn_iters, hc_eps, out_pre, out_post, out_comb);
  CheckLaunch("HcSinkhornFinalize");
  if (Dsv41HcPreMixAheadFits(hc, dim)) {
    hipLaunchKernelGGL(Dsv41HcPreMixNormAheadKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, streams,
                       pre_mix_in, norm_w, rows, norm_eps, 1, sub_in);
  } else {
    hipLaunchKernelGGL(Dsv41HcPreMixRmsNormKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, streams,
                       pre_mix_in, norm_w, rows, hc, dim, norm_eps, 1, sub_in);
  }
  CheckLaunch("HcPreMixRmsNorm");
}

inline bool BlockFp8Groups(const std::vector<Dsv41DeviceLinear>& groups) {
  return !groups.empty() && groups.front().IsBlockFp8() &&
         std::all_of(groups.begin(), groups.end(), [](const auto& lin) { return lin.IsBlockFp8(); });
}

// Flash32 only runs outside exact mode. A short final strip can switch either projection back to
// EXL3 partials, which overwrite the staged keys. All full strips have the same dispatch.
inline bool CanHoistPrefillKeys(const Dsv41DeviceLayerWeights& dl, const DeepseekV41Geometry& g,
                                int rows, int strip_cap, bool has_xh) {
  const bool grouped = dl.wo_a_exl3_k > 0 && dl.d_wo_a_groups && (g.OGroupInDim() & 127) == 0 &&
                       (g.o_lora_rank & 127) == 0;
  const bool fp8 = dl.d_wo_a_groups && BlockFp8Groups(dl.wo_a_groups);
  auto safe = [&](int count) {
    const auto& q = dl.wq_b;
    const bool q_safe = !q.IsExl3() || Dsv41UsePackedDense(false, count, has_xh, q.exl3_k, false, q.in_dim, q.out_dim);
    return q_safe && (fp8 || Dsv41UsePackedWoA(false, grouped, count, dl.wo_a_exl3_k, g.OGroupInDim()));
  };
  if (rows <= 0 || strip_cap <= 0) return false;
  const int tail = rows % strip_cap;
  return (rows < strip_cap || safe(strip_cap)) && (!tail || safe(tail));
}

// The grouped wo_a projection of 7 to 32 rows (wide_decode.h). The input transform is complete.
inline void RunWideWoA(const Dsv41DeviceLinear* groups, int exl3_k, const __half* xh, int rows, int o_groups,
                       int grp_in, int o_rank, int S, float* part, float* o_mid, hipStream_t stream) {
  const int n_blocks = o_rank >> 7;
  auto launch = [&]<int K, int RM>() {
    if (S == 1) {
      hipLaunchKernelGGL((Dsv41WideWoAKernel<K, RM, true>), dim3(n_blocks, o_groups), dim3(256), 0, stream, groups, xh,
                         rows, o_groups, grp_in, o_rank, 1, o_mid);
    } else {
      hipLaunchKernelGGL((Dsv41WideWoAKernel<K, RM, false>), dim3(n_blocks, o_groups, S), dim3(256), 0, stream, groups,
                         xh, rows, o_groups, grp_in, o_rank, S, part);
    }
  };
  auto launch_k = [&]<int K>() {
    if (rows <= 16) launch.template operator()<K, 1>();
    else launch.template operator()<K, 2>();
  };
  if (exl3_k == 4) launch_k.template operator()<4>();
  else if (exl3_k == 5) launch_k.template operator()<5>();
  else launch_k.template operator()<6>();
  CheckLaunch("WideWoA");
  if (S == 1) return;
  hipLaunchKernelGGL(Dsv41WoABatchedOutTransformKernel, dim3((o_groups * rows * n_blocks + 7) / 8), dim3(256), 0,
                     stream, groups, part, rows, o_groups, o_rank, S, 1, o_mid);
  CheckLaunch("WideWoAOut");
}

inline void RunWoAGroupsGpu(const std::vector<Dsv41DeviceLinear>& wo_a_groups, const Dsv41DeviceLinear* d_wo_a_groups,
                            int wo_a_exl3_k, const DeepseekV41Geometry& g, int rows, bool exact_mode,
                            float* attn_o, float* dead_q_alias, float* part_scratch, size_t part_cap,
                            float* o_mid, hipStream_t stream, bool quantize = false) {
  const int grp_in = g.OGroupInDim();
  const int o_groups = g.o_groups;
  const int o_rank = g.o_lora_rank;
  const bool grouped = wo_a_exl3_k > 0 && d_wo_a_groups && (grp_in & 127) == 0 && (o_rank & 127) == 0;
  // The query buffer is dead after attention. It holds twice the packed input size.
  __half* xh_packed = reinterpret_cast<__half*>(dead_q_alias);
  if (Dsv41UsePackedWoA(exact_mode, grouped, rows, wo_a_exl3_k, grp_in)) {
    RunPackedDense(wo_a_groups.front(), d_wo_a_groups, o_groups, attn_o, rows, true, xh_packed, o_mid, stream, quantize);
    return;
  }
  if (grouped && !exact_mode && RunFusedWoA(wo_a_groups, attn_o, rows, quantize, part_scratch, part_cap, o_mid, stream)) return;
  if (quantize) {
    const int blocks = rows * (g.num_attention_heads * g.head_dim / 32);
    hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3((blocks + 7) / 8), dim3(256), 0, stream, attn_o, blocks);
    CheckLaunch("AttnOutFp8");
  }
  if (d_wo_a_groups && BlockFp8Groups(wo_a_groups)) {
    RunBlockFp8(wo_a_groups.front(), d_wo_a_groups, o_groups, attn_o, rows, true, exact_mode, o_mid, stream);
    return;
  }
  if (grouped) {
    const int total_in_blks = o_groups * rows * (grp_in >> 7);
    const int tiles = Dsv41ExactRowTiles(exact_mode, rows, wo_a_exl3_k, grp_in, o_rank);
    const bool wide = Dsv41UseWideExl3(exact_mode, rows, wo_a_exl3_k, grp_in, o_rank);
    if (const int strip = Dsv41WideStripRows(rows); wide && strip < rows) {
      for (int r0 = 0; r0 < rows; r0 += strip) {
        RunWoAGroupsGpu(wo_a_groups, d_wo_a_groups, wo_a_exl3_k, g, std::min(strip, rows - r0), exact_mode,
                        attn_o + static_cast<size_t>(r0) * o_groups * grp_in, dead_q_alias, part_scratch, part_cap,
                        o_mid + static_cast<size_t>(r0) * o_groups * o_rank, stream);
      }
      return;
    }
    if (wide || (Dsv41PackedDenseWidth(wo_a_exl3_k) && (rows <= 6 || tiles))) {
      hipLaunchKernelGGL(Dsv41WoABatchedInTransformKernel, dim3(static_cast<unsigned>((total_in_blks + 7) / 8)),
                         dim3(256), 0, stream, d_wo_a_groups, attn_o, rows, o_groups, grp_in, xh_packed);
      CheckLaunch("WoABatchedIn");
      if (tiles) {
        RunExactRows(wo_a_groups.front(), d_wo_a_groups, o_groups, xh_packed, rows, tiles, true, o_mid, stream);
        return;
      }
      const int n_blocks = o_rank >> 7;
      const int n_chunks = grp_in >> 7;
      int S = 1;
      if (wide && part_cap > 0) {
        for (int cand : {4, 2}) {
          if ((n_chunks % cand) == 0 && (n_chunks / cand) >= 2 &&
              static_cast<size_t>(cand) * static_cast<size_t>(o_groups) * static_cast<size_t>(rows) *
                      static_cast<size_t>(o_rank) <=
                  part_cap) {
            S = cand;
            break;
          }
        }
      }
      const int stagger = exact_mode ? 0 : 1;
      if (wide) {
        RunWideWoA(d_wo_a_groups, wo_a_exl3_k, xh_packed, rows, o_groups, grp_in, o_rank, S, part_scratch, o_mid,
                   stream);
        return;
      }
      const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(o_groups));
      if (rows == 1) {
        if (wo_a_exl3_k == 5) {
          hipLaunchKernelGGL((Dsv41WoABatchedFastGemvKernel<5, 1, true>), grid, dim3(256), 0, stream, d_wo_a_groups,
                             xh_packed, 1, o_groups, grp_in, o_rank, 1, stagger, 1, o_mid);
        } else {
          hipLaunchKernelGGL((Dsv41WoABatchedFastGemvKernel<6, 1, true>), grid, dim3(256), 0, stream, d_wo_a_groups,
                             xh_packed, 1, o_groups, grp_in, o_rank, 1, stagger, 1, o_mid);
        }
      } else {
        if (wo_a_exl3_k == 5) {
          hipLaunchKernelGGL((Dsv41WoABatchedFastGemvKernel<5, 6, true>), grid, dim3(256), 0, stream, d_wo_a_groups,
                             xh_packed, rows, o_groups, grp_in, o_rank, 1, stagger, 1, o_mid);
        } else {
          hipLaunchKernelGGL((Dsv41WoABatchedFastGemvKernel<6, 6, true>), grid, dim3(256), 0, stream, d_wo_a_groups,
                             xh_packed, rows, o_groups, grp_in, o_rank, 1, stagger, 1, o_mid);
        }
      }
      CheckLaunch("WoABatchedFastGemv");
      return;
    }
    if (!exact_mode && rows > 6 &&
        static_cast<size_t>(o_groups) * static_cast<size_t>(rows) * static_cast<size_t>(o_rank) <= part_cap) {
      hipLaunchKernelGGL(Dsv41WoABatchedInTransformKernel, dim3(static_cast<unsigned>((total_in_blks + 7) / 8)),
                         dim3(256), 0, stream, d_wo_a_groups, attn_o, rows, o_groups, grp_in, xh_packed);
      CheckLaunch("WoABatchedInPrefill");
      const dim3 g_wmma(static_cast<unsigned>((o_rank + 63) / 64), static_cast<unsigned>((rows + 31) / 32),
                        static_cast<unsigned>(o_groups));
      switch (wo_a_exl3_k) {
        case 1: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<1>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 15: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<15>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 2: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<2>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 25: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<25>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 3: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<3>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 35: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<35>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 4: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<4>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 5: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<5>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 6: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<6>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 7: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<7>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        case 8: hipLaunchKernelGGL(Dsv41WoABatchedPrefillGemmKernel<8>, g_wmma, dim3(128), 0, stream, d_wo_a_groups, xh_packed, rows, o_groups, grp_in, o_rank, part_scratch); break;
        default: throw std::invalid_argument("deepseek_v41 gpu: unsupported wo_a EXL3 K");
      }
      CheckLaunch("WoABatchedPrefillGemm");
      const int total_out_blks = o_groups * rows * (o_rank >> 7);
      hipLaunchKernelGGL(Dsv41WoABatchedOutTransformKernel, dim3(static_cast<unsigned>((total_out_blks + 7) / 8)),
                         dim3(256), 0, stream, d_wo_a_groups, part_scratch, rows, o_groups, o_rank, 1, 1, o_mid);
      CheckLaunch("WoABatchedOutPrefill");
      return;
    }
  }

  for (int t = 0; t < rows; ++t) {
    const float* o_row = attn_o + static_cast<size_t>(t) * static_cast<size_t>(g.num_attention_heads) * static_cast<size_t>(g.head_dim);
    float* mid_row = o_mid + static_cast<size_t>(t) * static_cast<size_t>(g.OTotalRank());
    for (int grp = 0; grp < o_groups; ++grp) {
      RunDeviceLinear(wo_a_groups[static_cast<size_t>(grp)], o_row + static_cast<size_t>(grp) * static_cast<size_t>(grp_in),
                      1, true, exact_mode, reinterpret_cast<__half*>(dead_q_alias), part_scratch,
                      mid_row + static_cast<size_t>(grp) * static_cast<size_t>(o_rank), stream, part_cap);
    }
  }
}

inline int ScoringModeFromConfig(const std::string& sf) {
  if (sf == "sigmoid") return 1;
  if (sf == "softmax") return 2;
  return 0;
}

// split: the K-split order of one-row decode. It has no expert buckets, so the slots are one row.
inline void RunVerifyMoe(Dsv41MoeWidths widths, const Dsv41DeviceExpert* experts, int slots, int topk,
                        int H, int I, float limit, const float* src, Dsv41DeviceWorkspace& ws, hipStream_t stream,
                        bool split) {
  auto* routes = reinterpret_cast<Dsv41MoeSmallBucket*>(ws.moe_wmma_buckets);
  if (!split) {
    hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, ws.moe_topk_ids, slots,
                       routes, ws.moe_wmma_order, 6);
    CheckLaunch("PrepareRoutes");
    // Missing ranks have no expert task, but the final reduction still reads their slots.
    HIP_OK(hipMemsetAsync(ws.moe_exp_out, 0, static_cast<size_t>(slots) * H * sizeof(float), stream));
  }
  auto project = [&]<int K>(bool down) {
    const int in = down ? I : H, out = down ? H : I;
    const auto* xb = down ? nullptr : ws.exl3_xh_b;
    auto* a = down ? ws.moe_exp_out : ws.moe_gate;
    auto* b = down ? nullptr : ws.moe_up;
    if (split) {
      hipLaunchKernelGGL((Dsv41VerifyExpertKernel<K, true>), dim3(160), dim3(256), 0, stream, experts, routes,
                         ws.moe_wmma_order, ws.moe_topk_ids, slots, ws.exl3_xh_a, xb, in, out, down,
                         ws.exl3_part_a, down ? nullptr : ws.exl3_part_b);
      CheckLaunch("MoeDecodeSplit");
    } else {
      hipLaunchKernelGGL(Dsv41VerifyRowsKernel<K>, dim3(std::min(512, slots * (down ? 1 : 2) * (out / 128))), dim3(256), 0,
                         stream, experts, routes, ws.moe_wmma_order, slots, ws.exl3_xh_a, xb, in, out, down, a, b);
    }
    CheckLaunch("MoeProjection");
  };
  hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3((slots * (H / 128) + 7) / 8), dim3(256), 0, stream,
                     experts, ws.moe_topk_ids, src, slots, topk, H, 0, ws.exl3_xh_a, ws.exl3_xh_b);
  CheckLaunch("MoeInput");
  // Split partials from every bucket must be ready before the single output transform.
  auto project_all = [&](bool down) {
    widths.Each(down, [&](int k) { DispatchFastMoe(k, project, down); });
    if (split) {
      const int out = down ? H : I;
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3((slots * (out / 128) + 7) / 8), dim3(256), 0, stream,
                         experts, ws.moe_topk_ids, ws.exl3_part_a, down ? nullptr : ws.exl3_part_b, slots, out,
                         down ? 2 : 4, down, 1, down ? ws.moe_exp_out : ws.moe_gate, down ? nullptr : ws.moe_up);
      CheckLaunch("MoeSplitOutput");
    }
  };
  project_all(false);
  hipLaunchKernelGGL(Dsv41VerifySwiGluKernel, dim3((slots * (I / 128) + 7) / 8), dim3(256), 0, stream,
                     experts, ws.moe_topk_ids, ws.moe_gate, ws.moe_up, ws.moe_topk_w, slots, I, limit, 1, ws.exl3_xh_a);
  CheckLaunch("MoeSwiGluInput");
  project_all(true);
}

// Executes routed + shared MoE sublayer on GPU.
// Uses channel-staggered K=1..3 fused GEMV on default decode, exact ascending GEMV in exact mode,
// grouped WMMA GEMM on default multi-token prefill, batched dense GEMV for all-dense, and per-slot fallback for mixed.
inline void RunDeviceMoeSublayer(const Dsv41DeviceLinear& gate_proj, const float* gate_bias, const float* gate_bias_vl,
                                 const Dsv41DeviceExpert* d_experts, const std::vector<Dsv41DeviceExpert>& host_experts,
                                 bool all_exl3, bool all_dense, Dsv41MoeWidths widths,
                                 const Dsv41DeviceExpert& shared_expert, int n_experts, int topk, bool has_shared,
                                 const DeepseekV41Geometry& g, int scoring_mode, const float* sub_in,
                                 const uint8_t* d_image_mask, int rows, bool exact_mode, Dsv41DeviceWorkspace& ws,
                                 float* sub_out, hipStream_t stream, Dsv41PhaseProfiler* prof = nullptr,
                                 int route_skip = 0, int denom_k = 0, int native_k = 0,
                                 const Dsv41RowMoeRouteArgs* mixed_routes = nullptr,
                                 Dsv41ExpertStore* expert_store = nullptr, int expert_layer = -1,
                                 crucible::runtime::PassWait<crucible::runtime::StreamEvent>* pass_wait = nullptr) {
  const int H = g.hidden_size;
  const int I = g.moe_intermediate_size;
  if (rows <= route_skip || topk <= 0) return;
  const int eff_denom_k = (denom_k > 0) ? denom_k : topk;
  const int eff_native_k = (native_k > 0) ? native_k : topk;
  const int do_norm = (g.norm_topk_prob && (eff_native_k > 1 || eff_denom_k > 1)) ? 1 : 0;
  // Keep the original batch for router and shared projections, expert dispatch and K splits.
  // Compact only the routed suffix into slot zero. A one-row decode would change the arithmetic.
  const int routed_rows = rows - route_skip;
  const size_t total_slots_sz = static_cast<size_t>(routed_rows) * static_cast<size_t>(topk);
  const size_t offset = static_cast<size_t>(route_skip) * H;
  const float* routed_in = sub_in + offset;
  // Grouped BF16 prefill uses up to ws.moe_slot_cap and never touches moe_act or exl3_part_a/b.
  // Non-grouped paths (exact_mode, dense, mixed, or non-grouped EXL3) write FP32 and cap at ws.moe_exact_slot_cap.
  // The full row count selects the path, so the short last pass of a long prefill stays on the grouped path.
  const bool wide_moe = all_exl3 && Dsv41UseWideMoe(exact_mode, widths.Fast(), rows, n_experts);
  const bool can_group_all =
      all_exl3 && !exact_mode && !wide_moe && widths.UseGrouped(rows) &&
      n_experts <= kDsv41RouteExperts &&
      (H % 128 == 0) && (I % 128 == 0) &&
      Dsv41RouteTileCapacity(static_cast<int>(std::min<size_t>(total_slots_sz, static_cast<size_t>(INT_MAX))),
                             n_experts) <= 65535 &&
      total_slots_sz * static_cast<size_t>(std::max(H, I)) * sizeof(__half) <= (1ull << 31);
  size_t effective_slot_cap = ws.moe_slot_cap;
  if (!can_group_all && ws.moe_exact_slot_cap > 0u) {
    effective_slot_cap = ws.moe_exact_slot_cap;
    if (ws.exl3_part_a_cap > 0u) {
      effective_slot_cap = std::min(effective_slot_cap, ws.exl3_part_a_cap / static_cast<size_t>(std::max(H, I)));
    }
    if (ws.exl3_part_b_cap > 0u) {
      effective_slot_cap = std::min(effective_slot_cap, ws.exl3_part_b_cap / static_cast<size_t>(I));
    }
    effective_slot_cap = std::max<size_t>(static_cast<size_t>(topk), effective_slot_cap);
  }
  const bool need_chunk = (effective_slot_cap > 0u) && (total_slots_sz > effective_slot_cap);

  // 1. Router gate projection across all rows.
  if (prof) prof->StartGpu(stream);
  const bool router_aligned =
      ((reinterpret_cast<uintptr_t>(sub_in) | reinterpret_cast<uintptr_t>(gate_proj.weight_f16)) & 15u) == 0;
  if (!exact_mode && rows >= 64 && gate_proj.IsDenseF16() && router_aligned &&
      RouterWmmaShapeError(rows, H, n_experts) == nullptr) {
    RunRouterPrefillWmma(sub_in, gate_proj.weight_f16, rows, H, n_experts, ws.moe_logits, stream);
  } else if (!exact_mode && rows >= 64 && gate_proj.IsDenseF16() && H % 256 == 0 && n_experts % 16 == 0) {
    RunRouterPrefill(sub_in, gate_proj.weight_f16, rows, H, n_experts, ws.moe_logits, stream);
  } else {
    RunDeviceLinear(gate_proj, sub_in, rows, /*round_bf16=*/false, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                    ws.moe_logits, stream, ws.exl3_part_a_cap);
  }

  auto run_routed = [&](int pass_batch_rows, int pass_rows, const float* pass_logits, const uint8_t* pass_img_mask,
                        const float* pass_in, int route_row_off) -> bool {
    const int batch_slots = pass_batch_rows * topk;
    const int total_slots = pass_rows * topk;
    const unsigned slot_grid_y = ClampGridDimY(static_cast<size_t>(total_slots));

    if (mixed_routes != nullptr) {
      hipLaunchKernelGGL(Dsv41MoeGateMixedKernel, dim3(static_cast<unsigned>(pass_rows)), dim3(256), 0, stream,
                         pass_logits, gate_bias, gate_bias_vl, pass_img_mask, pass_rows, n_experts, topk,
                         *mixed_routes, route_row_off, g.gate_temp, g.routed_scaling_factor, scoring_mode,
                         ws.moe_topk_ids, ws.moe_topk_w);
    } else {
      hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(static_cast<unsigned>(pass_rows)), dim3(256), 0, stream,
                         pass_logits, gate_bias, gate_bias_vl, pass_img_mask, pass_rows, n_experts, topk, eff_denom_k,
                         g.gate_temp, g.routed_scaling_factor, do_norm, scoring_mode, ws.moe_topk_ids, ws.moe_topk_w);
    }
    CheckLaunch("MoeGate");
    if (prof) prof->StopGpu(stream, prof->moe_gate_ms);

    if (expert_store != nullptr) {
      const size_t n_ids = static_cast<size_t>(total_slots);
      std::vector<int> host_ids(n_ids);
      if (pass_wait) {
        const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(*pass_wait, stream);
        HIP_OK(hipMemcpyAsync(host_ids.data(), ws.moe_topk_ids, n_ids * sizeof(int), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
      } else {
        HIP_OK(hipMemcpyAsync(host_ids.data(), ws.moe_topk_ids, n_ids * sizeof(int), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
      }
      expert_store->PrepareLayer(expert_layer, host_ids, stream);
    }

    // Use the channel-staggered fused GEMV for decode, verify and draft passes of up to 63 rows.
    const bool use_staggered = all_exl3 && !exact_mode && widths.Fast() && (pass_batch_rows <= 8 || wide_moe);
    // A packed tile uses one 32-bit raw buffer descriptor for all transformed input rows.
    const bool packable = all_exl3 && !exact_mode && n_experts <= kDsv41RouteExperts &&
                          Dsv41RouteTileCapacity(batch_slots, n_experts) <= 65535 &&
                          (H % 128 == 0) && (I % 128 == 0) &&
                          static_cast<size_t>(batch_slots) * std::max(H, I) * sizeof(__half) <= (1ull << 31);
    const bool grouped = packable && !wide_moe && widths.UseGrouped(pass_batch_rows);
    const bool is_mixed = !all_exl3 && !all_dense;
    std::vector<int> h_mixed_ids;
    if (is_mixed) {
      h_mixed_ids.resize(static_cast<size_t>(total_slots), -1);
      if (pass_wait) {
        const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(*pass_wait, stream);
        HIP_OK(hipMemcpyAsync(h_mixed_ids.data(), ws.moe_topk_ids, static_cast<size_t>(total_slots) * sizeof(int),
                              hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
      } else {
        HIP_OK(hipMemcpyAsync(h_mixed_ids.data(), ws.moe_topk_ids, static_cast<size_t>(total_slots) * sizeof(int),
                              hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
      }
    }
    // 2. Routed experts w1, w3 -> SwiGLU -> w2.
    if (prof) prof->StartGpu(stream);
    Dsv41MoeSmallBucket* d_small_buckets = nullptr;
    int* d_small_n_unique = nullptr;
    const bool can_dedup = batch_slots <= kDsv41GroupSlots && n_experts <= kDsv41GroupExperts;
    const bool use_small_multi = use_staggered && pass_batch_rows > 1 && can_dedup;
    // For Flash, the two down partials are larger than the four up partials.
    const bool split_decode = pass_batch_rows == 1 && !exact_mode && !crucible::NumericsExact() &&
                              ws.exl3_part_a_cap >= 2u * batch_slots * H && ws.exl3_part_b_cap >= 4u * batch_slots * I;
    // A batch reads each active expert once and transforms the output in the same kernel, with no partial sums.
    const bool verify_rows = exact_mode ? pass_batch_rows == 6
                                        : pass_batch_rows >= 2 && (pass_batch_rows <= 8 || wide_moe);
    const bool verify_moe = (mixed_routes == nullptr) && all_exl3 && widths.Fast() && H == 5120 && I == 2304 &&
                            topk == 6 && ((verify_rows && can_dedup) || split_decode);
    if (verify_moe) {
      // The compact last route of a batch keeps the order of its full batch.
      RunVerifyMoe(widths, d_experts, total_slots, topk, H, I, g.swiglu_limit, pass_in, ws, stream,
                   exact_mode ? total_slots == topk : split_decode);
    } else if (grouped) {
      RunGroupedMoe(widths, d_experts, n_experts, total_slots, topk, H, I, g.swiglu_limit, pass_in, ws, stream);
    } else if (all_exl3) {
      // Transform input rows into xh_a (w1.in_scale) and xh_b (w3.in_scale).
      const size_t in_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(H >> 7);
      hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(static_cast<unsigned>((in_blks + 7u) / 8u)), dim3(256), 0,
                         stream, d_experts, ws.moe_topk_ids, pass_in, total_slots, topk, H, /*is_down=*/0, ws.exl3_xh_a,
                         ws.exl3_xh_b);
      CheckLaunch("MoeExl3InUp");

      int s_up = 1;
      if (use_staggered) {
        const int n_groups = I >> 7;
        const int n_chunks = H >> 7;
        const size_t part_cap = std::min(ws.exl3_part_a_cap, ws.exl3_part_b_cap);
        if (use_small_multi) {
          d_small_buckets = reinterpret_cast<Dsv41MoeSmallBucket*>(ws.moe_wmma_buckets);
          d_small_n_unique = ws.moe_wmma_order;
          hipLaunchKernelGGL(Dsv41MoeGroupSmallRowsKernel, dim3(1), dim3(32), 0, stream, ws.moe_topk_ids, total_slots,
                             d_small_buckets, d_small_n_unique);
          CheckLaunch("MoeGroupSmallRows");
          for (int cand : {2, 1}) {
            if ((n_chunks % cand) == 0 &&
                static_cast<size_t>(cand) * static_cast<size_t>(batch_slots) * static_cast<size_t>(I) <= part_cap) {
              s_up = cand;
              break;
            }
          }
          const dim3 g_up(static_cast<unsigned>(n_groups), static_cast<unsigned>(2 * s_up),
                          static_cast<unsigned>(total_slots));
          DispatchFastMoe(widths, false, [&]<int K>() {
            hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<K>, g_up, dim3(256), 0, stream, d_experts, d_small_buckets,
                               d_small_n_unique, total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, s_up, /*is_down=*/0,
                               ws.exl3_part_a, ws.exl3_part_b);
          });
          CheckLaunch("MoeFastUpMulti");
        } else {
          for (int cand : {4, 2, 1}) {
            if ((n_chunks % cand) == 0 && (n_chunks / cand) >= 2 &&
                static_cast<size_t>(cand) * static_cast<size_t>(batch_slots) * static_cast<size_t>(I) <= part_cap) {
              s_up = cand;
              break;
            }
          }
          const dim3 g_up(static_cast<unsigned>(n_groups), static_cast<unsigned>(2 * s_up),
                          static_cast<unsigned>(total_slots));
          DispatchFastMoe(widths, false, [&]<int K>() {
            hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<K>, g_up, dim3(256), 0, stream, d_experts, ws.moe_topk_ids,
                               total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, s_up, /*is_down=*/0, ws.exl3_part_a,
                               ws.exl3_part_b);
          });
          CheckLaunch("MoeFastUpR1");
        }
      } else {
        // Exact ascending GEMV across all present K-widths (covers exact mode & heterogeneous K experts).
        std::vector<int> k_present;
        for (const auto& ex : host_experts) {
          if (ex.w1.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w1.exl3_k) == k_present.end())
            k_present.push_back(ex.w1.exl3_k);
          if (ex.w3.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w3.exl3_k) == k_present.end())
            k_present.push_back(ex.w3.exl3_k);
        }
        for (int kc : k_present) {
          LaunchMoeExactForK(kc, d_experts, ws.moe_topk_ids, total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, 0,
                             ws.exl3_part_a, ws.exl3_part_b, stream);
        }
      }

      const size_t out_up_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(I >> 7);
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(static_cast<unsigned>((out_up_blks + 7u) / 8u)), dim3(256),
                         0, stream, d_experts, ws.moe_topk_ids, ws.exl3_part_a, ws.exl3_part_b, total_slots, I, s_up, 0,
                         /*round_bf16=*/1, ws.moe_gate, ws.moe_up);
      CheckLaunch("MoeExl3OutUp");
    } else if (all_dense) {
      const dim3 g_up(static_cast<unsigned>((I + 7) / 8), slot_grid_y);
      hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_up, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, pass_in,
                         total_slots, topk, H, I, 0, 1, ws.moe_gate);
      hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_up, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, pass_in,
                         total_slots, topk, H, I, 1, 1, ws.moe_up);
      CheckLaunch("MoeDenseUp");
    } else {
      for (int s = 0; s < total_slots; ++s) {
        const int e = h_mixed_ids[static_cast<size_t>(s)];
        float* dst_g = ws.moe_gate + static_cast<size_t>(s) * static_cast<size_t>(I);
        float* dst_u = ws.moe_up + static_cast<size_t>(s) * static_cast<size_t>(I);
        if (e < 0 || e >= n_experts) {
          HIP_OK(hipMemsetAsync(dst_g, 0, static_cast<size_t>(I) * sizeof(float), stream));
          HIP_OK(hipMemsetAsync(dst_u, 0, static_cast<size_t>(I) * sizeof(float), stream));
          continue;
        }
        const float* xr = pass_in + static_cast<size_t>(s / topk) * static_cast<size_t>(H);
        RunDeviceLinear(host_experts[static_cast<size_t>(e)].w1, xr, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                        dst_g, stream);
        RunDeviceLinear(host_experts[static_cast<size_t>(e)].w3, xr, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                        dst_u, stream);
      }
    }

    if (!grouped && !verify_moe) {
      hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(static_cast<unsigned>((I + 255) / 256), slot_grid_y),
                         dim3(256), 0, stream, ws.moe_gate, ws.moe_up, ws.moe_topk_w, total_slots, I,
                         g.swiglu_limit, 1, ws.moe_act);
      CheckLaunch("MoeSwiglu");
    }

    // The grouped path already wrote the down projection in rank order.
    if (all_exl3 && !grouped && !verify_moe) {
      const size_t in_dn_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(I >> 7);
      hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(static_cast<unsigned>((in_dn_blks + 7u) / 8u)), dim3(256), 0,
                         stream, d_experts, ws.moe_topk_ids, ws.moe_act, total_slots, topk, I, /*is_down=*/1,
                         ws.exl3_xh_a, nullptr);
      CheckLaunch("MoeExl3InDown");

      int s_dn = 1;
      if (use_staggered) {
        const int n_groups = H >> 7;
        const int n_chunks = I >> 7;
        if (use_small_multi) {
          const dim3 g_dn(static_cast<unsigned>(n_groups), 1u, static_cast<unsigned>(total_slots));
          DispatchFastMoe(widths, true, [&]<int K>() {
            hipLaunchKernelGGL(Dsv41MoeFastGemvMultiKernel<K>, g_dn, dim3(256), 0, stream, d_experts, d_small_buckets,
                               d_small_n_unique, total_slots, ws.exl3_xh_a, nullptr, I, H, 1, /*is_down=*/1,
                               ws.exl3_part_a, nullptr);
          });
          CheckLaunch("MoeFastDownMulti");
        } else {
          for (int cand : {2, 1}) {
            if ((n_chunks % cand) == 0 && (n_chunks / cand) >= 2 &&
                static_cast<size_t>(cand) * static_cast<size_t>(batch_slots) * static_cast<size_t>(H) <=
                    ws.exl3_part_a_cap) {
              s_dn = cand;
              break;
            }
          }
          const dim3 g_dn(static_cast<unsigned>(n_groups), static_cast<unsigned>(s_dn),
                          static_cast<unsigned>(total_slots));
          DispatchFastMoe(widths, true, [&]<int K>() {
            hipLaunchKernelGGL(Dsv41MoeFastGemvR1Kernel<K>, g_dn, dim3(256), 0, stream, d_experts, ws.moe_topk_ids,
                               total_slots, ws.exl3_xh_a, nullptr, I, H, s_dn, /*is_down=*/1, ws.exl3_part_a, nullptr);
          });
          CheckLaunch("MoeFastDownR1");
        }
      } else {
        std::vector<int> k_present;
        for (const auto& ex : host_experts) {
          if (ex.w2.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w2.exl3_k) == k_present.end())
            k_present.push_back(ex.w2.exl3_k);
        }
        for (int kc : k_present) {
          LaunchMoeExactForK(kc, d_experts, ws.moe_topk_ids, total_slots, ws.exl3_xh_a, nullptr, I, H, 1, ws.exl3_part_a,
                             nullptr, stream);
        }
      }

      const size_t out_dn_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(H >> 7);
      hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(static_cast<unsigned>((out_dn_blks + 7u) / 8u)), dim3(256),
                         0, stream, d_experts, ws.moe_topk_ids, ws.exl3_part_a, nullptr, total_slots, H, s_dn, 1,
                         /*round_bf16=*/1, ws.moe_exp_out, nullptr);
      CheckLaunch("MoeExl3OutDown");
    } else if (all_dense) {
      const dim3 g_dn(static_cast<unsigned>((H + 7) / 8), slot_grid_y);
      hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_dn, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, ws.moe_act,
                         total_slots, topk, I, H, 2, 1, ws.moe_exp_out);
      CheckLaunch("MoeDenseDown");
    } else if (is_mixed) {
      for (int s = 0; s < total_slots; ++s) {
        const int e = h_mixed_ids[static_cast<size_t>(s)];
        float* dst_o = ws.moe_exp_out + static_cast<size_t>(s) * static_cast<size_t>(H);
        if (e < 0 || e >= n_experts) {
          HIP_OK(hipMemsetAsync(dst_o, 0, static_cast<size_t>(H) * sizeof(float), stream));
          continue;
        }
        const float* ar = ws.moe_act + static_cast<size_t>(s) * static_cast<size_t>(I);
        RunDeviceLinear(host_experts[static_cast<size_t>(e)].w2, ar, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                        dst_o, stream);
      }
    }
    if (prof) prof->StopGpu(stream, prof->moe_routed_ms);
    return grouped;
  };

  auto run_shared = [&]() {
    if (!has_shared) return;
    const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
    const bool pair_fast = shared_expert.w1.IsExl3() && shared_expert.w3.IsExl3() &&
                           shared_expert.w1.exl3_k == shared_expert.w3.exl3_k &&
                           (shared_expert.w1.exl3_k == 5 || shared_expert.w1.exl3_k == 6) &&
                           rows <= 6 && (H & 127) == 0 && (shared_inter & 127) == 0;
    if (pair_fast && !exact_mode && RunFusedSwiGlu(shared_expert, sub_in, rows, g.swiglu_limit, ws.exl3_part_a,
                                                   ws.exl3_part_a_cap, ws.shared_gate, ws.shared_up, ws.shared_out, stream)) {
      return;
    }
    const bool shared_draft = exact_mode && rows == 5 && shared_expert.w1.exl3_k == 6 &&
                              H == 5120 && shared_inter == 2304;
    if (pair_fast && !shared_draft) {
      const int in_blks = rows * (H >> 7);
      hipLaunchKernelGGL(Dsv41Exl3PairInTransformKernel, dim3(static_cast<unsigned>((in_blks + 7) / 8)), dim3(256), 0,
                         stream, sub_in, shared_expert.w1.in_scale, shared_expert.w3.in_scale, rows, H, ws.exl3_xh_a,
                         ws.exl3_xh_b);
      CheckLaunch("SharedPairIn");
      const int n_blocks = shared_inter >> 7;
      const int stagger = exact_mode ? 0 : 1;
      const dim3 g_pair(static_cast<unsigned>(n_blocks), 2u);
      if (rows == 1) {
        if (shared_expert.w1.exl3_k == 5) {
          hipLaunchKernelGGL((Dsv41Exl3PairFastGemvKernel<5, 1, true>), g_pair, dim3(256), 0, stream,
                             shared_expert.w1.tiles, shared_expert.w1.out_scale, ws.exl3_xh_a,
                             shared_expert.w3.tiles, shared_expert.w3.out_scale, ws.exl3_xh_b, H, shared_inter, 1, 1,
                             stagger, 1, ws.shared_gate, ws.shared_up);
        } else {
          hipLaunchKernelGGL((Dsv41Exl3PairFastGemvKernel<6, 1, true>), g_pair, dim3(256), 0, stream,
                             shared_expert.w1.tiles, shared_expert.w1.out_scale, ws.exl3_xh_a,
                             shared_expert.w3.tiles, shared_expert.w3.out_scale, ws.exl3_xh_b, H, shared_inter, 1, 1,
                             stagger, 1, ws.shared_gate, ws.shared_up);
        }
      } else {
        if (shared_expert.w1.exl3_k == 5) {
          hipLaunchKernelGGL((Dsv41Exl3PairFastGemvKernel<5, 6, true>), g_pair, dim3(256), 0, stream,
                             shared_expert.w1.tiles, shared_expert.w1.out_scale, ws.exl3_xh_a,
                             shared_expert.w3.tiles, shared_expert.w3.out_scale, ws.exl3_xh_b, H, shared_inter, rows,
                             1, stagger, 1, ws.shared_gate, ws.shared_up);
        } else {
          hipLaunchKernelGGL((Dsv41Exl3PairFastGemvKernel<6, 6, true>), g_pair, dim3(256), 0, stream,
                             shared_expert.w1.tiles, shared_expert.w1.out_scale, ws.exl3_xh_a,
                             shared_expert.w3.tiles, shared_expert.w3.out_scale, ws.exl3_xh_b, H, shared_inter, rows,
                             1, stagger, 1, ws.shared_gate, ws.shared_up);
        }
      }
      CheckLaunch("SharedPairGemv");
    } else {
      RunDeviceLinear(shared_expert.w1, sub_in, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a, ws.shared_gate,
                      stream, ws.exl3_part_a_cap);
      RunDeviceLinear(shared_expert.w3, sub_in, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a, ws.shared_up,
                      stream, ws.exl3_part_a_cap);
    }
    hipLaunchKernelGGL(Dsv41SwigluClampedKernel,
                       dim3(static_cast<unsigned>((shared_inter + 255) / 256), ClampGridDimY(rows)), dim3(256),
                       0, stream, ws.shared_gate, ws.shared_up, nullptr, rows, shared_inter, g.swiglu_limit, 1,
                       ws.shared_act);
    CheckLaunch("SharedSwiglu");
    RunDeviceLinear(shared_expert.w2, ws.shared_act, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                    ws.shared_out, stream, ws.exl3_part_a_cap);
  };

  auto run_reduce = [&](int pass_rows, bool grouped_pass, const float* shared_ptr, float* out_ptr,
                        int route_row_off) {
    const unsigned row_grid_y = ClampGridDimY(static_cast<size_t>(pass_rows));
    if (mixed_routes != nullptr) {
      if (grouped_pass) {
        hipLaunchKernelGGL(Dsv41PackedReduceMixedKernel, dim3((H + 1023) / 1024, row_grid_y), dim3(256), 0, stream,
                           reinterpret_cast<const uint16_t*>(ws.moe_exp_out), shared_ptr, pass_rows, topk,
                           *mixed_routes, route_row_off, H, out_ptr);
      } else {
        hipLaunchKernelGGL(Dsv41MoeReduceAddMixedKernel,
                           dim3(static_cast<unsigned>((H + 255) / 256), row_grid_y), dim3(256), 0, stream,
                           ws.moe_exp_out, shared_ptr, pass_rows, topk, *mixed_routes, route_row_off, H, 1, out_ptr);
      }
    } else if (grouped_pass) {
      hipLaunchKernelGGL(Dsv41PackedReduceKernel, dim3((H + 1023) / 1024, row_grid_y), dim3(256), 0, stream,
                         reinterpret_cast<const uint16_t*>(ws.moe_exp_out), shared_ptr, pass_rows, topk, H, out_ptr);
    } else {
      hipLaunchKernelGGL(Dsv41MoeReduceAddKernel,
                         dim3(static_cast<unsigned>((H + 255) / 256), row_grid_y), dim3(256), 0, stream,
                         ws.moe_exp_out, shared_ptr, pass_rows, topk, H, 1, out_ptr);
    }
    CheckLaunch("MoeReduceAdd");
  };

  if (!need_chunk) {
    const bool grouped = run_routed(rows, routed_rows, ws.moe_logits + static_cast<size_t>(route_skip) * n_experts,
                                    d_image_mask ? d_image_mask + route_skip : nullptr, routed_in, route_skip);
    if (prof) prof->StartGpu(stream);
    run_shared();
    run_reduce(routed_rows, grouped, has_shared ? ws.shared_out + offset : nullptr, sub_out, route_skip);
    if (prof) prof->StopGpu(stream, prof->moe_shared_ms);
    return;
  }

  // Wider thinking prefill (routed_rows * topk > moe_slot_cap): run shared expert once across all rows, then
  // chunk routed rows cleanly inside moe_slot_cap so zero extra UMA workspace is required.
  if (prof) prof->StopGpu(stream, prof->moe_gate_ms);
  if (prof) prof->StartGpu(stream);
  run_shared();
  if (prof) prof->StopGpu(stream, prof->moe_shared_ms);
  const int chunk_rows = std::max(1, static_cast<int>(effective_slot_cap / static_cast<size_t>(topk)));
  for (int r0 = 0; r0 < routed_rows; r0 += chunk_rows) {
    const int rc = std::min(chunk_rows, routed_rows - r0);
    if (prof) prof->StartGpu(stream);
    const bool grouped = run_routed(rc, rc, ws.moe_logits + static_cast<size_t>(route_skip + r0) * n_experts,
                                    d_image_mask ? d_image_mask + route_skip + r0 : nullptr,
                                    routed_in + static_cast<size_t>(r0) * H, route_skip + r0);
    if (prof) prof->StartGpu(stream);
    run_reduce(rc, grouped, has_shared ? ws.shared_out + static_cast<size_t>(route_skip + r0) * H : nullptr,
               sub_out + static_cast<size_t>(r0) * H, route_skip + r0);
    if (prof) prof->StopGpu(stream, prof->moe_shared_ms);
  }
}

}  // namespace gpu_detail

// Full 40-layer (or tiny synthetic) GPU forward, chunked prefill, overlapped NVMe Engram prefetch,
// DSpark 3-layer speculative drafter, and zero-replay rollback orchestrator.
class DeepseekV41GpuModel {
 public:
  DeepseekV41GpuModel(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                      bool simulate_act_quant = true, size_t idx_score_budget_bytes = (size_t(32) << 20))
      : w_(weights), simulate_act_quant_(simulate_act_quant) {
    if (!w_) throw std::invalid_argument("deepseek_v41 gpu_model: null weights");
    const DeepseekV41Geometry& g = w_->cfg.geom;
    if (g.head_dim <= 0 || g.head_dim > 512 || g.hc_mult <= 0 || g.hc_mult > 4 || g.n_routed_experts <= 0 ||
        g.n_routed_experts > 512 || g.dspark_n_routed_experts > 512 || g.index_head_dim > 512) {
      throw std::invalid_argument(
          "deepseek_v41 gpu_model: geometry exceeds GPU kernel shared-memory caps (head_dim<=512, hc<=4, experts<=512)");
    }
    ws_.Init(w_->cfg, max_batch_rows, max_seq_len, idx_score_budget_bytes);
    prof_.Init();
    static_assert(Dsv41HeadScreen::Bytes() == 186250496, "Update the DeepSeek UMA admission budget");
    if (crucible::HeadScreenFromEnv()) screen_.Init(w_->head);
    // Only layers that mix dense and EXL3 experts copy routes to the host.
    // Different EXL3 widths in the same layer keep the route IDs on the GPU.
    const auto homogeneous = [](const auto& layer) { return layer.all_experts_dense || layer.all_experts_exl3; };
    graphs_.target_safe = w_->expert_store == nullptr &&
                          std::all_of(w_->layers.begin(), w_->layers.end(), [&](const auto& layer) {
                            return homogeneous(layer) && layer.compress_ratio <= 2;
                          });
    graphs_.draft_safe = g.dspark_block_size <= gpu_detail::Dsv41GraphCache::kRows &&
                         std::all_of(w_->dspark.layers.begin(), w_->dspark.layers.end(), homogeneous);
    if (!w_->cfg.engram_layer_ids.empty() && w_->engram_table.IsOpen()) {
      engram_worker_.Start(&w_->engram_table, static_cast<int>(w_->cfg.engram_layer_ids.size()),
                           w_->cfg.geom.EngramHashCols(), w_->cfg.geom.engram_head_dim);
    }
  }
  ~DeepseekV41GpuModel() { engram_worker_.Stop(); }

  DeepseekV41GpuModel(const DeepseekV41GpuModel&) = delete;
  DeepseekV41GpuModel& operator=(const DeepseekV41GpuModel&) = delete;

  const DeepseekV41Config& Config() const noexcept { return w_->cfg; }
  const Dsv41DeviceWeights& Weights() const noexcept { return *w_; }
  Dsv41DeviceWorkspace& Workspace() noexcept { return ws_; }
  void SetGraphsEnabled(bool enabled) noexcept { graphs_.enabled = enabled; }
  size_t GraphHits(int rows) const { return graphs_.TargetHits(rows); }
  size_t DraftGraphHits() const noexcept { return graphs_.DraftHits(); }

  Dsv41DeviceState CreateState(int ctx_len, bool include_mtp) const {
    Dsv41DeviceState st;
    st.Init(w_->cfg, ctx_len, include_mtp && w_->dspark.loaded, w_->engram_token_map, simulate_act_quant_);
    return st;
  }

  // Forward pass for prefill (seqlen >= 1), chunked prefill, decode (seqlen == 1), or speculative verify.
  // Returns host FP32 logits: [vocab_size] if !full_logits, else [seqlen * vocab_size].
  // If `rb != nullptr`, snapshots pre-verify sliding-window and compressor states and records per-step writes
  // so `RestoreVerifyStep(st, *rb, keep_steps, stream)` restores exact state with 0-ULP parity and zero replay!
  // Bounded prefill packs only the decoder rows into tap storage, starting at zero.
  // Advance mtp_pos by plan.Skip(start_pos, seqlen) before consuming these rows.
  std::vector<float> Forward(const std::vector<int>& input_ids, Dsv41DeviceState& st, bool full_logits, bool exact_mode,
                             hipStream_t stream, const std::vector<uint8_t>* image_mask = nullptr,
                             bool capture_dspark_taps = false, Dsv41VerifyRollback* rb = nullptr,
                             bool compute_logits = true, HeadScreenHint hint = HeadScreenHint::kExact,
                             int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                             Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                             const std::vector<int>* override_rows = nullptr,
                             const std::vector<float>* override_embeds = nullptr, Dsv41VerifyReadout* readout = nullptr) {
    const DeepseekV41Config& cfg = w_->cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    const int seqlen = static_cast<int>(input_ids.size());
    if (seqlen <= 0) throw std::invalid_argument("deepseek_v41 gpu_model: empty input_ids");
    if (seqlen > ws_.max_rows) throw std::invalid_argument("deepseek_v41 gpu_model: seqlen exceeds workspace max_rows");
    if (moe_route.top_k < 0 || moe_route.top_k > g.MaxRouteK()) {
      throw std::invalid_argument("deepseek_v41 gpu_model: moe_route top_k out of range");
    }
    const Dsv41MoeRoute eff_route = g.ResolveMoeRoute(moe_route);
    if (image_mask != nullptr && image_mask->size() < input_ids.size()) {
      throw std::invalid_argument("deepseek_v41 gpu_model: image_mask shorter than input_ids");
    }
    if ((override_rows == nullptr) != (override_embeds == nullptr)) {
      throw std::invalid_argument("deepseek_v41 gpu_model: override_rows and override_embeds must both be set or null");
    }
    const bool has_overrides = (override_rows != nullptr && !override_rows->empty());
    if (has_overrides) {
      if (vision_ws == nullptr || vision_ws->max_tokens <= 0) {
        throw std::invalid_argument("deepseek_v41 gpu_model: override_rows requires an initialized vision workspace");
      }
      if (override_embeds->size() != override_rows->size() * static_cast<size_t>(g.hidden_size)) {
        throw std::invalid_argument("deepseek_v41 gpu_model: override_embeds size mismatch");
      }
      for (int r : *override_rows) {
        if (r < 0 || r >= seqlen) {
          throw std::out_of_range("deepseek_v41 gpu_model: override row index out of sequence range");
        }
      }
    }
    const int start_pos = st.pos;
    const int end_pos = start_pos + seqlen;
    const auto plan = ResolveDsv41PrefillPlan(cfg, prompt_tokens, exact_mode, full_logits || rb, compute_logits,
                                              start_pos, st.pending_decoder_begin, st.decoder_window_valid);
    if (!plan.CanAppend(start_pos, st.pending_decoder_begin) ||
        (!st.decoder_window_valid && start_pos > 0 && plan.begin == 0) ||
        (plan.begin && (end_pos > prompt_tokens || (compute_logits && end_pos != prompt_tokens)))) {
      throw std::invalid_argument("deepseek_v41 gpu_model: inconsistent prefill boundary");
    }
    if (end_pos > st.max_seq_len || end_pos > ws_.max_seq_len) {
      throw std::out_of_range("deepseek_v41 gpu_model: sequence exceeds max_seq_len");
    }
    if (st.native != simulate_act_quant_ || (rb && rb->window_row_bytes != st.row_bytes.window_pos_bytes)) {
      throw std::invalid_argument("deepseek_v41 gpu_model: inconsistent KV storage");
    }
    if (rb != nullptr && seqlen > rb->max_steps) {
      throw std::invalid_argument("deepseek_v41 gpu_model: seqlen exceeds rollback buffer capacity");
    }
    if (capture_dspark_taps && !cfg.dspark_target_layer_ids.empty()) {
      bool has_encoder_tap = false;
      for (int tl : cfg.dspark_target_layer_ids) {
        if (tl <= Dsv41PrefillPlan::kDecoder) has_encoder_tap = true;
      }
      const int live_tap_rows =
          (has_encoder_tap || plan.begin == 0) ? seqlen : (seqlen - plan.Skip(start_pos, seqlen));
      if (live_tap_rows > ws_.dspark_tap_max_rows) {
        throw std::invalid_argument(
            "deepseek_v41 gpu_model: DSpark tap capture rows exceed workspace dspark_tap_max_rows");
      }
    }

    const double wall_t0 = prof_.enabled ? gpu_detail::Dsv41PhaseProfiler::NowMs() : 0.0;
    if (prof_.enabled) prof_.ResetPass();
    gpu_detail::Dsv41PhaseProfiler* prof_ptr = prof_.enabled ? &prof_ : nullptr;

    // Validate input token IDs before mutating rollback snapshots or Engram cache.
    for (int t = 0; t < seqlen; ++t) {
      if (input_ids[static_cast<size_t>(t)] < 0 || input_ids[static_cast<size_t>(t)] >= g.vocab_size) {
        throw std::out_of_range("deepseek_v41 gpu_model: token id out of vocab range");
      }
    }
    pass_wait_.Begin(seqlen >= crucible::runtime::kLongPassMinRows);

    // 0. Capture pre-verify rollback snapshots before mutating any state.
    if (rb != nullptr) {
      rb->saved_pos = start_pos;
      rb->steps = seqlen;
      rb->max_restorable_steps = seqlen;
      rb->saved_engram_size = st.engram_hash.Cache().size();
    }

    // 1. Compute Engram hashes on host and kick off overlapped background NVMe pread BEFORE L0 launches!
    std::vector<uint8_t> engram_mask;
    const std::vector<uint8_t>* engram_mask_ptr = nullptr;
    if (image_mask != nullptr) {
      engram_mask.resize(static_cast<size_t>(seqlen));
      for (int t = 0; t < seqlen; ++t) engram_mask[static_cast<size_t>(t)] = (*image_mask)[static_cast<size_t>(t)] ? 0 : 1;
      engram_mask_ptr = &engram_mask;
      HIP_OK(hipMemcpyWithStream(ws_.d_image_mask, image_mask->data(), static_cast<size_t>(seqlen),
                                 hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(ws_.d_engram_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                 hipMemcpyHostToDevice, stream));
    }
    const uint8_t* d_img_ptr = (image_mask != nullptr) ? ws_.d_image_mask : nullptr;
    const uint8_t* d_eng_ptr = (image_mask != nullptr) ? ws_.d_engram_mask : nullptr;

    std::vector<int64_t> engram_hashes;
    const bool has_engram_tbl = !cfg.engram_layer_ids.empty() && engram_worker_.Active();
    if (!cfg.engram_layer_ids.empty()) {
      engram_hashes = st.engram_hash.ComputeHashes(input_ids, start_pos, engram_mask_ptr);
      if (has_engram_tbl) engram_worker_.EnqueuePass(std::move(engram_hashes), seqlen);
    }

    // A failed launch must not let the next producer overwrite an in-flight
    // upload. On success the final logit download is the completion fence.
    struct PrefetchDrainGuard {
      EngramPrefetchWorker* w;
      hipStream_t stream;
      bool pending = false;
      ~PrefetchDrainGuard() {
        if (pending) HIP_OK_CLEANUP(hipStreamSynchronize(stream));
        if (w) w->DrainAll();
      }
    } drain_guard{has_engram_tbl ? &engram_worker_ : nullptr, stream};

    // 2. Upload token IDs & build positions on device and run Embed + 4-stream HC expand.
    HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, input_ids.data(), static_cast<size_t>(seqlen) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((seqlen + 255) / 256)), dim3(256), 0, stream,
                       ws_.d_positions, seqlen, start_pos, 1, 0);
    gpu_detail::CheckLaunch("SetPositions");

    const int out_rows = full_logits ? seqlen : 1;
    const int screen_blocks = ScreenBlocks(hint, exact_mode || image_mask || has_overrides, out_rows);
    const bool capture = graphs_.enabled && graphs_.target_safe && stream && !prof_ptr && !image_mask &&
                         !has_overrides && compute_logits && !plan.begin && seqlen <= gpu_detail::Dsv41GraphCache::kRows;
    const int bucket = gpu_detail::Dsv41GraphCache::kIndexBucket;
    const int limit = capture ? std::min(ws_.max_seq_len, ((end_pos + bucket - 1) / bucket) * bucket) : 0;
    const gpu_detail::Dsv41GraphKey key{st.allocation_id, ws_.allocation_id, rb ? rb->allocation_id : 0,
                                       limit, screen_blocks, seqlen, start_pos & 1, eff_route.top_k, exact_mode,
                                       full_logits, capture_dspark_taps, eff_route.alpha_norm};
    auto* graph = capture ? &graphs_.Target(key) : nullptr;
    auto upload = [&](int slot) {
      const double wt0 = prof_ptr ? gpu_detail::Dsv41PhaseProfiler::NowMs() : 0.0;
      const float* host_emb = engram_worker_.WaitSlot(slot);
      if (prof_ptr) {
        prof_.engram_wait_ms += gpu_detail::Dsv41PhaseProfiler::NowMs() - wt0;
        prof_ptr->StartGpu(stream);
      }
      const size_t bytes = static_cast<size_t>(seqlen) * g.EngramConcatDim() * sizeof(float);
      if (compute_logits && engram_worker_.Pinned(slot)) {
        drain_guard.pending = true;
        HIP_OK(hipMemcpyAsync(ws_.engram_emb, host_emb, bytes, hipMemcpyHostToDevice, stream));
      } else {
        const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_, stream);
        HIP_OK(hipMemcpyWithStream(ws_.engram_emb, host_emb, bytes, hipMemcpyHostToDevice, stream));
      }
    };
    auto run = [&] {
      if (rb) SaveVerify(st, rb, seqlen, capture, stream);
      RunTargetLayers(st, rb, seqlen, exact_mode, capture_dspark_taps, d_img_ptr, d_eng_ptr,
                      has_engram_tbl, graph, limit, upload, stream, plan, eff_route, vision_ws, override_rows,
                      override_embeds);
      if (!compute_logits) return;
      CollapseHead(seqlen, out_rows, stream);
      if (capture) ProjectHead(0, out_rows, exact_mode, stream, screen_blocks);
    };
    if (graph) {
      graph->Run(key, stream, run, upload);
    } else {
      run();
    }

    st.pos = end_pos;
    st.pending_decoder_begin = end_pos == prompt_tokens ? 0 : plan.begin;
    st.decoder_window_valid = (plan.begin == 0) ? true : plan.HasWindow(end_pos);

    if (!compute_logits) {
      // Without a logits copy, the last layer can still use the shared workspace
      // after the session releases its lock and reports the completed cursor.
      pass_wait_.Sleep(stream);
      HIP_OK(hipStreamSynchronize(stream));
      if (prof_ptr) {
        const double wall_ms = gpu_detail::Dsv41PhaseProfiler::NowMs() - wall_t0;
        const double gpu_sum = prof_.engram_gpu_ms + prof_.hc_ms + prof_.attn_qkv_ms + prof_.comp_ms +
                               prof_.idx_gpu_ms + prof_.attn_core_ms + prof_.attn_out_ms + prof_.moe_gate_ms +
                               prof_.moe_routed_ms + prof_.moe_shared_ms;
        std::fprintf(
            stderr,
            "[DSV41_PROF] op=fwd_nolm rows=%d pos=%d exact=%d wall=%.2f gpu=%.2f | eng_w=%.2f eng_g=%.2f hc=%.2f "
            "qkv=%.2f comp=%.2f idx_g=%.2f idx_h=%.2f core=%.2f out=%.2f mgate=%.2f mrout=%.2f mshr=%.2f head=0.00\n",
            seqlen, start_pos, exact_mode ? 1 : 0, wall_ms, gpu_sum, prof_.engram_wait_ms, prof_.engram_gpu_ms,
            prof_.hc_ms, prof_.attn_qkv_ms, prof_.comp_ms, prof_.idx_gpu_ms, prof_.idx_host_ms, prof_.attn_core_ms,
            prof_.attn_out_ms, prof_.moe_gate_ms, prof_.moe_routed_ms, prof_.moe_shared_ms);
      }
      return {};
    }

    // Native projection partials are dead. Collect outside capture so graph replays
    // can serve different temperatures without retaining a host pointer.
    if (readout && readout->temperature > 0 && !exact_mode && !screen_blocks && !prof_ptr && screen_.Ready() &&
        out_rows <= ws_.lm_head_max_rows && out_rows <= head_screen::kRows &&
        ws_.exl3_part_a_cap * sizeof(float) >= size_t(out_rows) * sizeof(sampling::HeadSupport)) {
      if (!capture) ProjectHead(0, out_rows, false, stream, 0);
      pass_wait_.Sleep(stream);
      auto* scratch = reinterpret_cast<sampling::HeadSupport*>(ws_.exl3_part_a);
      readout->packets = sampling::CollectHeadSupport(ws_.logits, out_rows, g.vocab_size, readout->temperature,
                                                       scratch, stream);
      readout->device = ws_.logits;
      drain_guard.pending = false;
      return {};
    }
    std::vector<float> host_logits(static_cast<size_t>(out_rows) * static_cast<size_t>(g.vocab_size), 0.0f);
    const int lm_chunk = std::max(1, ws_.lm_head_max_rows);
    for (int r0 = 0; r0 < out_rows; r0 += lm_chunk) {
      const int rc = std::min(lm_chunk, out_rows - r0);
      if (!capture) ProjectHead(r0, rc, exact_mode, stream, screen_blocks);
      pass_wait_.Sleep(stream);
      const size_t n_elems = static_cast<size_t>(rc) * static_cast<size_t>(g.vocab_size);
      HIP_OK(hipMemcpyWithStream(host_logits.data() + static_cast<size_t>(r0) * static_cast<size_t>(g.vocab_size),
                                 ws_.logits, n_elems * sizeof(float), hipMemcpyDeviceToHost, stream));
    }
    drain_guard.pending = false;
    if (prof_ptr) {
      prof_ptr->StopGpu(stream, prof_.head_ms);
      const double wall_ms = gpu_detail::Dsv41PhaseProfiler::NowMs() - wall_t0;
      const double gpu_sum = prof_.engram_gpu_ms + prof_.hc_ms + prof_.attn_qkv_ms + prof_.comp_ms + prof_.idx_gpu_ms +
                             prof_.attn_core_ms + prof_.attn_out_ms + prof_.moe_gate_ms + prof_.moe_routed_ms +
                             prof_.moe_shared_ms + prof_.head_ms;
      std::fprintf(
          stderr,
          "[DSV41_PROF] op=fwd rows=%d pos=%d exact=%d wall=%.2f gpu=%.2f | eng_w=%.2f eng_g=%.2f hc=%.2f "
          "qkv=%.2f comp=%.2f idx_g=%.2f idx_h=%.2f core=%.2f out=%.2f mgate=%.2f mrout=%.2f mshr=%.2f head=%.2f\n",
          seqlen, start_pos, exact_mode ? 1 : 0, wall_ms, gpu_sum, prof_.engram_wait_ms, prof_.engram_gpu_ms,
          prof_.hc_ms, prof_.attn_qkv_ms, prof_.comp_ms, prof_.idx_gpu_ms, prof_.idx_host_ms, prof_.attn_core_ms,
          prof_.attn_out_ms, prof_.moe_gate_ms, prof_.moe_routed_ms, prof_.moe_shared_ms, prof_.head_ms);
    }
    return host_logits;
  }

  // Zero-replay lossless rollback to exact post-(keep_steps) trunk state (`0 <= keep_steps <= rb.max_restorable_steps`).
  void RestoreVerifyStep(Dsv41DeviceState& st, const Dsv41VerifyRollback& rb, int keep_steps, hipStream_t stream) const {
    const double t0 = prof_.enabled ? gpu_detail::Dsv41PhaseProfiler::NowMs() : 0.0;
    if (rb.steps <= 0) {
      throw std::invalid_argument("deepseek_v41 gpu_model: RestoreVerifyStep called with unpopulated rollback");
    }
    if (keep_steps < 0 || keep_steps > rb.max_restorable_steps) {
      throw std::out_of_range("deepseek_v41 gpu_model: RestoreVerifyStep keep_steps out of range");
    }
    // Fast path: when all verified tokens were accepted (and state is still at rb.steps), state is already exact!
    if (keep_steps == rb.steps && st.pos == rb.saved_pos + rb.steps) {
      rb.max_restorable_steps = keep_steps;
      if (prof_.enabled) {
        std::fprintf(stderr, "[DSV41_PROF] op=rollback keep=%d noop=1 wall=%.2f\n", keep_steps,
                     gpu_detail::Dsv41PhaseProfiler::NowMs() - t0);
      }
      return;
    }
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int W = g.sliding_window;
    const int HD = g.head_dim;
    st.pos = rb.saved_pos + keep_steps;
    const int stride = static_cast<int>(st.row_bytes.window_pos_bytes);
    if (rb.steps <= W && g.num_hidden_layers > 0) {
      const int rejected = rb.steps - keep_steps;
      if (rejected > 0) {
        hipLaunchKernelGGL(Dsv41RingDeltaKernel<false>, dim3(rejected, g.num_hidden_layers), dim3(256), 0, stream,
                           st.window_kv[0], AlignUp256(size_t(W) * stride), rb.init_window_kv[0],
                           AlignUp256(size_t(std::min(rb.max_steps, W)) * stride), rb.saved_pos, keep_steps, W, stride);
        gpu_detail::CheckLaunch("WindowRingDeltaRestore");
      }
    } else {
      for (int layer = 0; layer < g.num_hidden_layers; ++layer) {
        auto* ring = st.window_kv[layer];
        HIP_OK(hipMemcpyAsync(ring, rb.init_window_kv[layer], size_t(W) * stride, hipMemcpyDeviceToDevice, stream));
        if (keep_steps > 0) {
          const int rows = std::min(keep_steps, W);
          hipLaunchKernelGGL(Dsv41RingDeltaKernel<false>, dim3(rows), dim3(256), 0, stream,
                             ring, 0, rb.step_win_write[layer], 0, rb.saved_pos, keep_steps - rows, W, stride);
          gpu_detail::CheckLaunch("RestoreWindowWrite");
        }
      }
    }

    for (int s = 0; s < st.n_kv_sources; ++s) {
      const int r = st.kv_src_ratios[static_cast<size_t>(s)];
      if (r > 1) {
        const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(HD) * sizeof(float);
        const float* src_kv = (keep_steps == 0)
                                  ? rb.init_comp_kv[static_cast<size_t>(s)]
                                  : (rb.step_comp_kv[static_cast<size_t>(s)] +
                                     static_cast<size_t>(keep_steps - 1) * static_cast<size_t>(r * HD));
        const float* src_sc = (keep_steps == 0)
                                  ? rb.init_comp_sc[static_cast<size_t>(s)]
                                  : (rb.step_comp_sc[static_cast<size_t>(s)] +
                                     static_cast<size_t>(keep_steps - 1) * static_cast<size_t>(r * HD));
        HIP_OK(hipMemcpyAsync(st.comp_kv_state[static_cast<size_t>(s)], src_kv, st_b, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(st.comp_score_state[static_cast<size_t>(s)], src_sc, st_b, hipMemcpyDeviceToDevice,
                              stream));
      }
      const int keep_comp = st.pos / std::max(1, r);
      const int end_comp = (rb.saved_pos + rb.steps) / std::max(1, r);
      if (end_comp > keep_comp) {
        const size_t n_clear = static_cast<size_t>(end_comp - keep_comp);
        const auto clear = [&](uint8_t* data, Dsv41KvPaging pg, size_t bytes) {
          if (pg.Paged()) {
            hipLaunchKernelGGL(Dsv41ClearPagedRowsKernel, dim3(static_cast<unsigned>(n_clear)), dim3(256), 0, stream,
                               data, pg, keep_comp, static_cast<int>(bytes));
            gpu_detail::CheckLaunch("ClearPagedRows");
          } else {
            HIP_OK(hipMemsetAsync(data + size_t(keep_comp) * bytes, 0, n_clear * bytes, stream));
          }
        };
        clear(st.compress_kv[s], st.CompPaging(s), st.row_bytes.compress_pos_bytes);
        clear(st.index_k[s], st.IndexPaging(s), st.row_bytes.indexer_pos_bytes);
      }
    }

    // Verify appends IDs and each successive restore can only shorten the
    // accepted prefix. Truncate the history in place.
    st.engram_hash.Truncate(keep_steps ? static_cast<size_t>(st.pos) : rb.saved_engram_size);
    rb.max_restorable_steps = keep_steps;
    if (prof_.enabled) {
      HIP_OK(hipStreamSynchronize(stream));
      std::fprintf(stderr, "[DSV41_PROF] op=rollback keep=%d wall=%.2f\n", keep_steps,
                   gpu_detail::Dsv41PhaseProfiler::NowMs() - t0);
    }
  }

  // Updates DSpark MTP sliding-window rings from the first `n_rows` captured taps in ws_.dspark_taps.
  void UpdateDsparkKvFromTaps(Dsv41DeviceState& st, int n_rows, bool exact_mode, hipStream_t stream) {
    if (!w_->dspark.loaded || n_rows <= 0) return;
    const double t0 = prof_.enabled ? gpu_detail::Dsv41PhaseProfiler::NowMs() : 0.0;
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int H = g.hidden_size;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int W = g.sliding_window;
    if (n_rows > ws_.dspark_tap_max_rows) {
      throw std::invalid_argument("deepseek_v41 gpu_model: DSpark UpdateKv n_rows exceeds workspace dspark_tap_max_rows");
    }
    if (st.mtp_pos + n_rows > st.max_seq_len || st.mtp_pos + n_rows > ws_.max_seq_len) {
      throw std::out_of_range("deepseek_v41 gpu_model: DSpark UpdateKv exceeds max_seq_len");
    }
    pass_wait_.Begin(n_rows >= crucible::runtime::kLongPassMinRows);

    hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((n_rows + 255) / 256)), dim3(256), 0, stream,
                       ws_.d_positions, n_rows, st.mtp_pos, 1, 0);
    gpu_detail::CheckLaunch("DsparkSetPos");

    gpu_detail::RunDeviceLinear(w_->dspark.main_proj, ws_.dspark_taps, n_rows, true, exact_mode, ws_.exl3_xh_post,
                                ws_.exl3_part_a, ws_.dspark_main_x, stream, ws_.exl3_part_a_cap);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, stream, ws_.dspark_main_x,
                       w_->dspark.main_norm, n_rows, H, g.rms_norm_eps, 1, ws_.dspark_main_x);
    gpu_detail::CheckLaunch("DsparkMainNorm");

    for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
      const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];
      gpu_detail::RunDeviceLinear(ml.wkv, ws_.dspark_main_x, n_rows, true, exact_mode, ws_.exl3_xh_post,
                                  ws_.exl3_part_a, ws_.cur_win_kv_post, stream, ws_.exl3_part_a_cap);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, stream,
                         ws_.cur_win_kv_post, ml.kv_norm, n_rows, HD, g.rms_norm_eps, 1, ws_.cur_win_kv_post);
      gpu_detail::CheckLaunch("DsparkKvNorm");
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_rows)), dim3(128), 0, stream,
                         ws_.cur_win_kv_post, ws_.rope_slide_freqs, ws_.d_positions, n_rows, 1, HD, RD, 0, 1);
      gpu_detail::CheckLaunch("DsparkKvRope");
      hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(n_rows), dim3(256), 0, stream,
                         ws_.cur_win_kv_post, st.mtp_pos, n_rows, W, HD, st.mtp_window_kv[m], st.native, nullptr,
                         nullptr);
      gpu_detail::CheckLaunch("DsparkRingWrite");
    }
    st.mtp_pos += n_rows;
    pass_wait_.Sleep(stream);
    if (prof_.enabled) {
      HIP_OK(hipStreamSynchronize(stream));
      std::fprintf(stderr, "[DSV41_PROF] op=dspark_kv rows=%d wall=%.2f\n", n_rows,
                   gpu_detail::Dsv41PhaseProfiler::NowMs() - t0);
    }
  }

  // Runs DSpark 3-layer block-parallel non-causal draft forward + sequential Markov bigram head + confidence head.
  DsparkProposal ProposeDsparkBlock(int seed_token, const Dsv41DeviceState& st, int max_drafts, float conf_threshold,
                                    bool exact_mode, hipStream_t stream, HeadScreenHint hint = HeadScreenHint::kExact) {
    DsparkProposal prop;
    if (!w_->dspark.loaded) return prop;
    const double t0 = prof_.enabled ? gpu_detail::Dsv41PhaseProfiler::NowMs() : 0.0;
    const DeepseekV41Geometry& g = w_->cfg.geom;
    pass_wait_.Begin(false);
    const int B_blk = std::max(1, g.dspark_block_size);
    const int k_cap = (max_drafts > 0) ? std::min(max_drafts, B_blk) : B_blk;
    const int p0 = st.mtp_pos;
    if (seed_token < 0 || seed_token >= g.vocab_size) {
      throw std::out_of_range("deepseek_v41 gpu_model: DSpark seed_token out of vocab range");
    }
    if (B_blk > 1 && (g.dspark_noise_token_id < 0 || g.dspark_noise_token_id >= g.vocab_size)) {
      throw std::out_of_range("deepseek_v41 gpu_model: dspark_noise_token_id out of vocab range");
    }
    if (p0 + B_blk > st.max_seq_len || p0 + B_blk > ws_.max_seq_len || B_blk > ws_.max_rows) return prop;

    std::vector<int> blk_ids(static_cast<size_t>(B_blk), g.dspark_noise_token_id);
    blk_ids[0] = seed_token;
    HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, blk_ids.data(), static_cast<size_t>(B_blk) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((B_blk + 255) / 256)), dim3(256), 0, stream,
                       ws_.d_positions, B_blk, p0, 1, 0);

    const bool capture = graphs_.enabled && graphs_.draft_safe && stream && !prof_.enabled;
    const int screen_blocks = Dsv41DraftBlocks(ScreenBlocks(hint, exact_mode, B_blk), k_cap);
    const auto& d = w_->dspark;
    const bool prefix = !exact_mode && hint == HeadScreenHint::kExact && screen_.Ready() &&
                        conf_threshold == kDsv41DraftConfidence && d.has_confidence &&
                        (d.confidence_proj.IsDenseF16() || d.confidence_proj.weight_f32) &&
                        g.dspark_markov_rank == markov_detail::kRank && d.markov_w2.IsDenseF16() &&
                        (d.markov_w1_f32 || d.markov_w1_bf16);
    auto run = [&] { RunDraftLayers(st, k_cap, exact_mode, capture, stream, screen_blocks, prefix); };
    if (capture) {
      const gpu_detail::Dsv41GraphKey key{st.allocation_id, ws_.allocation_id, 0, 0, screen_blocks, k_cap, 0,
                                         w_->dspark.topk, exact_mode, false, false, false, prefix};
      graphs_.Draft(key).Run(key, stream, run, [](int) {});
    } else {
      run();
    }

    std::vector<int> h_ids(static_cast<size_t>(k_cap + 1), 0);
    std::vector<float> h_conf(static_cast<size_t>(k_cap), 1.0f);
    HIP_OK(hipMemcpyWithStream(h_ids.data(), ws_.dspark_draft_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost,
                               stream));
    if (w_->dspark.has_confidence) {
      HIP_OK(hipMemcpyWithStream(h_conf.data(), ws_.dspark_conf_out, h_conf.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    }

    prop.draft_tokens.assign(h_ids.begin() + 1, h_ids.begin() + 1 + k_cap);
    prop.confidences.assign(h_conf.begin(), h_conf.begin() + k_cap);
    int keep_len = 0;
    for (int t = 0; t < k_cap; ++t) {
      if (prop.confidences[static_cast<size_t>(t)] >= conf_threshold) ++keep_len;
      else break;
    }
    prop.confidence_keep_len = exact_mode ? k_cap : keep_len;
    if (prof_.enabled) {
      std::fprintf(stderr, "[DSV41_PROF] op=dspark_draft blk=%d pos=%d exact=%d wall=%.2f\n", B_blk, p0,
                   exact_mode ? 1 : 0, gpu_detail::Dsv41PhaseProfiler::NowMs() - t0);
    }
    return prop;
  }

  // Cross-slot batched forward across C >= 1 independent slots (AR decode, DSpark verify, or mixed).
  // Shares all backbone dense/EXL3/MoE/head weight reads across all C slots with 0 extra GPU bytes.
  // Delegates C == 1 directly to untouched Forward() so solo HIP Graph replay has 0.0% overhead.
  std::vector<std::vector<float>> BatchedForward(const std::vector<Dsv41GpuBatchSlot>& slots, bool full_logits,
                                                 bool exact_mode, hipStream_t stream,
                                                 HeadScreenHint hint = HeadScreenHint::kExact) {
    const DeepseekV41Config& cfg = w_->cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    if (slots.empty()) throw std::invalid_argument("deepseek_v41 gpu_model: empty BatchedForward slots");
    if (slots.size() == 1u) {
      const auto& s = slots[0];
      if (!s.state) throw std::invalid_argument("deepseek_v41 gpu_model: null slot state");
      return {Forward(s.input_ids, *s.state, full_logits, exact_mode, stream, nullptr, s.capture_dspark_taps, s.rb,
                      /*compute_logits=*/true, hint, 0, s.moe_route)};
    }
    const int C = static_cast<int>(slots.size());
    if (C > kDsv41MaxBatchSlots) {
      throw std::invalid_argument("deepseek_v41 gpu_model: BatchedForward slot count exceeds kDsv41MaxBatchSlots");
    }

    // Validate all slots fail-closed before mutating any device or host state.
    int row_off[kDsv41MaxBatchSlots] = {};
    int row_cnt[kDsv41MaxBatchSlots] = {};
    int start_pos[kDsv41MaxBatchSlots] = {};
    Dsv41MoeRoute eff_routes[kDsv41MaxBatchSlots] = {};
    int total_rows = 0;
    bool any_taps = false;
    for (int b = 0; b < C; ++b) {
      const auto& s = slots[static_cast<size_t>(b)];
      if (!s.state) throw std::invalid_argument("deepseek_v41 gpu_model: null slot state");
      for (int prev = 0; prev < b; ++prev) {
        if (slots[static_cast<size_t>(prev)].state == s.state) {
          throw std::invalid_argument("deepseek_v41 gpu_model: duplicate device state pointer in BatchedForward");
        }
      }
      if (s.input_ids.empty()) {
        throw std::invalid_argument("deepseek_v41 gpu_model: empty slot input_ids in BatchedForward");
      }
      const int max_rows_cap = std::min(ws_.max_rows, kDsv41MaxBatchRows);
      if (s.input_ids.size() > static_cast<size_t>(max_rows_cap - total_rows)) {
        throw std::invalid_argument("deepseek_v41 gpu_model: BatchedForward total_rows exceeds workspace capacity");
      }
      const int n = static_cast<int>(s.input_ids.size());
      if (s.moe_route.top_k < 0 || s.moe_route.top_k > g.MaxRouteK()) {
        throw std::invalid_argument("deepseek_v41 gpu_model: moe_route top_k out of range");
      }
      const Dsv41DeviceState& st = *s.state;
      if (st.native != simulate_act_quant_ || (s.rb && s.rb->window_row_bytes != st.row_bytes.window_pos_bytes)) {
        throw std::invalid_argument("deepseek_v41 gpu_model: inconsistent KV storage");
      }
      if (!st.decoder_window_valid || st.pending_decoder_begin != 0) {
        throw std::invalid_argument("deepseek_v41 gpu_model: BatchedForward requires completed prefill state");
      }
      if (s.rb != nullptr && n > s.rb->max_steps) {
        throw std::invalid_argument("deepseek_v41 gpu_model: slot seqlen exceeds rollback buffer capacity");
      }
      const int sp = st.pos;
      if (sp < 0 || sp > st.max_seq_len || sp > ws_.max_seq_len || n > st.max_seq_len - sp ||
          n > ws_.max_seq_len - sp) {
        throw std::out_of_range("deepseek_v41 gpu_model: slot sequence exceeds max_seq_len");
      }
      for (int tok : s.input_ids) {
        if (tok < 0 || tok >= g.vocab_size) {
          throw std::out_of_range("deepseek_v41 gpu_model: token id out of vocab range");
        }
      }
      row_off[b] = total_rows;
      row_cnt[b] = n;
      start_pos[b] = sp;
      eff_routes[b] = g.ResolveMoeRoute(s.moe_route);
      any_taps = any_taps || s.capture_dspark_taps;
      total_rows += n;
    }
    if (total_rows > ws_.max_rows || total_rows > kDsv41MaxBatchRows) {
      throw std::invalid_argument("deepseek_v41 gpu_model: BatchedForward total_rows exceeds workspace capacity");
    }
    if (any_taps && total_rows > ws_.dspark_tap_max_rows) {
      throw std::invalid_argument("deepseek_v41 gpu_model: BatchedForward tap capture exceeds dspark_tap_max_rows");
    }

    // Check whether all slots share identical MoE route; build Dsv41RowMoeRouteArgs if heterogeneous.
    bool uniform_route = true;
    int batch_max_topk = eff_routes[0].top_k;
    Dsv41RowMoeRouteArgs mixed_route_args = {};
    for (int b = 0; b < C; ++b) {
      if (eff_routes[b].top_k != eff_routes[0].top_k || eff_routes[b].alpha_norm != eff_routes[0].alpha_norm) {
        uniform_route = false;
      }
      batch_max_topk = std::max(batch_max_topk, eff_routes[b].top_k);
      const int denom_k = eff_routes[b].alpha_norm ? g.num_experts_per_tok : eff_routes[b].top_k;
      const uint8_t do_norm = (g.norm_topk_prob && (g.num_experts_per_tok > 1 || denom_k > 1)) ? 1u : 0u;
      for (int t = 0; t < row_cnt[b]; ++t) {
        const int r = row_off[b] + t;
        mixed_route_args.topk[r] = static_cast<uint8_t>(eff_routes[b].top_k);
        mixed_route_args.denom_k[r] = static_cast<uint8_t>(denom_k);
        mixed_route_args.do_norm[r] = do_norm;
      }
    }

    // 0. Capture rollback snapshots and compute per-slot Engram hashes into one packed prefetch batch.
    pass_wait_.Begin(total_rows >= crucible::runtime::kLongPassMinRows);
    const bool has_engram_tbl = !cfg.engram_layer_ids.empty() && engram_worker_.Active();
    std::vector<int64_t> all_engram_hashes;
    if (!cfg.engram_layer_ids.empty()) {
      all_engram_hashes.reserve(static_cast<size_t>(total_rows) * cfg.engram_layer_ids.size() *
                                static_cast<size_t>(g.EngramHashCols()));
    }
    for (int b = 0; b < C; ++b) {
      const auto& s = slots[static_cast<size_t>(b)];
      if (s.rb != nullptr) {
        s.rb->saved_pos = start_pos[b];
        s.rb->steps = row_cnt[b];
        s.rb->max_restorable_steps = row_cnt[b];
        s.rb->saved_engram_size = s.state->engram_hash.Cache().size();
        SaveVerify(*s.state, s.rb, row_cnt[b], /*capture=*/false, stream);
      }
      if (!cfg.engram_layer_ids.empty()) {
        const auto h_b = s.state->engram_hash.ComputeHashes(s.input_ids, start_pos[b], nullptr);
        all_engram_hashes.insert(all_engram_hashes.end(), h_b.begin(), h_b.end());
      }
    }
    if (has_engram_tbl) engram_worker_.EnqueuePass(std::move(all_engram_hashes), total_rows);

    struct PrefetchDrainGuard {
      EngramPrefetchWorker* w;
      hipStream_t stream;
      bool pending = false;
      ~PrefetchDrainGuard() {
        if (pending) HIP_OK_CLEANUP(hipStreamSynchronize(stream));
        if (w) w->DrainAll();
      }
    } drain_guard{has_engram_tbl ? &engram_worker_ : nullptr, stream};

    // 1. Pack token IDs & positions for all C slots and upload in two coalesced H2D copies.
    std::vector<int> packed_ids(static_cast<size_t>(total_rows));
    std::vector<int> packed_pos(static_cast<size_t>(total_rows));
    for (int b = 0; b < C; ++b) {
      const auto& s = slots[static_cast<size_t>(b)];
      for (int t = 0; t < row_cnt[b]; ++t) {
        const int r = row_off[b] + t;
        packed_ids[static_cast<size_t>(r)] = s.input_ids[static_cast<size_t>(t)];
        packed_pos[static_cast<size_t>(r)] = start_pos[b] + t;
      }
    }
    HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, packed_ids.data(), static_cast<size_t>(total_rows) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyWithStream(ws_.d_positions, packed_pos.data(), static_cast<size_t>(total_rows) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    float* h_cur = ws_.h_a;
    float* h_nxt = ws_.h_b;
    float* pm_cur = ws_.pre_mix;
    float* pm_nxt = ws_.ffn_pre;
    hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                       w_->embed_bf16, ws_.d_token_ids, total_rows, HC, H, h_cur, pm_cur);
    gpu_detail::CheckLaunch("BatchedEmbedExpand");

    int shared_kv_src_slot = -1;
    int shared_comp_k[kDsv41MaxBatchSlots] = {};
    const int n_dspark_taps = static_cast<int>(cfg.dspark_target_layer_ids.size());

    // 2. Run all backbone layers across the packed cross-slot batch.
    for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
      const Dsv41DeviceLayerWeights& dl = w_->layers[static_cast<size_t>(layer_idx)];

      if (dl.has_engram && has_engram_tbl) {
        const float* host_emb = engram_worker_.WaitSlot(dl.engram.slot_idx);
        const size_t bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(g.EngramConcatDim()) * sizeof(float);
        if (engram_worker_.Pinned(dl.engram.slot_idx)) {
          drain_guard.pending = true;
          HIP_OK(hipMemcpyAsync(ws_.engram_emb, host_emb, bytes, hipMemcpyHostToDevice, stream));
        } else {
          const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_, stream);
          HIP_OK(hipMemcpyWithStream(ws_.engram_emb, host_emb, bytes, hipMemcpyHostToDevice, stream));
        }
        gpu_detail::RunDeviceLinear(dl.engram.wkv, ws_.engram_emb, total_rows, /*round_bf16=*/true, exact_mode,
                                    ws_.exl3_xh_engram, ws_.exl3_part_a, ws_.engram_kv, stream, ws_.exl3_part_a_cap,
                                    /*fp16_input=*/true);
        hipLaunchKernelGGL(Dsv41EngramGatePackedKernel, dim3(static_cast<unsigned>(total_rows * HC)), dim3(256), 0,
                           stream, h_cur, ws_.engram_kv, dl.engram.q_weight, dl.engram.k_weight, nullptr, total_rows,
                           HC, H, g.rms_norm_eps, /*round_bf16=*/1);
        gpu_detail::CheckLaunch("BatchedEngramGate");
      }

      if (any_taps && n_dspark_taps > 0) {
        for (int ti = 0; ti < n_dspark_taps; ++ti) {
          if (cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == layer_idx) {
            hipLaunchKernelGGL(Dsv41CaptureStreamMeanKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0,
                               stream, h_cur, total_rows, HC, H, n_dspark_taps, ti, ws_.dspark_taps);
            gpu_detail::CheckLaunch("BatchedCaptureTaps");
          }
        }
      }

      // Attention sub-block: packed HC -> batched QKV/Window/Comp/Indexer/Attn/O -> packed HC post.
      gpu_detail::RunHcMixesAndPreNormGpu(h_cur, dl.hc_attn_fn, dl.hc_attn_scale, dl.hc_attn_base, pm_cur, dl.attn_norm,
                                          total_rows, HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, exact_mode,
                                          ws_.hc_part, ws_.hc_inv_rms, ws_.attn_pre, ws_.attn_post, ws_.attn_comb,
                                          ws_.sub_in, stream);

      RunBatchedAttentionLayerGpu(dl, slots, C, row_off, row_cnt, start_pos, total_rows, exact_mode, h_nxt,
                                  shared_kv_src_slot, shared_comp_k, stream);

      if (Dsv41HcFusedEligible(exact_mode, total_rows, HC, H)) {
        RunHcPostResMixPreNormFused(ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, dl.hc_ffn_fn, dl.hc_ffn_scale,
                                    dl.hc_ffn_base, ws_.attn_pre, dl.ffn_norm, total_rows, HC, H, g.hc_sinkhorn_iters,
                                    g.hc_eps, g.rms_norm_eps, exact_mode, h_nxt, ws_.hc_part, ws_.hc_inv_rms, pm_nxt,
                                    ws_.ffn_post, ws_.ffn_comb, ws_.sub_in, stream);
        std::swap(h_cur, h_nxt);
      } else {
        hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(total_rows * HC)), dim3(256), 0, stream,
                           ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, total_rows, HC, H, 1, h_nxt);
        gpu_detail::CheckLaunch("BatchedHcPostAttn");
        std::swap(h_cur, h_nxt);

        // MoE FFN sub-block: packed HC -> uniform or mixed-route MoE -> packed HC post.
        gpu_detail::RunHcMixesAndPreNormGpu(h_cur, dl.hc_ffn_fn, dl.hc_ffn_scale, dl.hc_ffn_base, ws_.attn_pre,
                                            dl.ffn_norm, total_rows, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                                            g.rms_norm_eps, exact_mode, ws_.hc_part, ws_.hc_inv_rms, pm_nxt,
                                            ws_.ffn_post, ws_.ffn_comb, ws_.sub_in, stream);
      }

      const int moe_denom_k = eff_routes[0].alpha_norm ? g.num_experts_per_tok : eff_routes[0].top_k;
      gpu_detail::RunDeviceMoeSublayer(dl.gate_proj, dl.gate_bias, dl.gate_bias_vl, dl.d_experts, dl.experts,
                                       dl.all_experts_exl3, dl.all_experts_dense, dl.moe_widths, dl.shared_expert,
                                       g.n_routed_experts, uniform_route ? eff_routes[0].top_k : batch_max_topk,
                                       g.n_shared_experts > 0, g, gpu_detail::ScoringModeFromConfig(cfg.scoring_func),
                                       ws_.sub_in, nullptr, total_rows, exact_mode, ws_, ws_.sub_out, stream, nullptr,
                                       0, moe_denom_k, g.num_experts_per_tok,
                                       uniform_route ? nullptr : &mixed_route_args, w_->expert_store.get(), layer_idx,
                                       &pass_wait_);

      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(total_rows * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, total_rows, HC, H, 1, h_nxt);
      gpu_detail::CheckLaunch("BatchedHcPostFfn");
      std::swap(h_cur, h_nxt);
      std::swap(pm_cur, pm_nxt);
    }

    for (int b = 0; b < C; ++b) {
      slots[static_cast<size_t>(b)].state->pos = start_pos[b] + row_cnt[b];
    }

    // 3. Final collapse -> norm -> shared lm_head projection (single-pass via phase_union when it fits!).
    hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, h_cur,
                       pm_cur, total_rows, HC, H, 1, ws_.collapsed);
    gpu_detail::CheckLaunch("BatchedHcPreFinal");
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, ws_.collapsed,
                       w_->norm_weight, total_rows, H, g.rms_norm_eps, 1, ws_.normed);
    gpu_detail::CheckLaunch("BatchedRmsNormFinal");

    const float* head_in = ws_.normed;
    const int out_rows = full_logits ? total_rows : C;
    if (!full_logits && total_rows != C) {
      Dsv41GatherRowsArgs gargs = {};
      for (int b = 0; b < C; ++b) gargs.src_row[b] = static_cast<uint8_t>(row_off[b] + row_cnt[b] - 1);
      hipLaunchKernelGGL(Dsv41GatherRowsF32Kernel, dim3(static_cast<unsigned>(C)), dim3(256), 0, stream, ws_.normed,
                         gargs, C, H, ws_.collapsed);
      gpu_detail::CheckLaunch("BatchedGatherLastNormed");
      head_in = ws_.collapsed;
    }

    const int V = g.vocab_size;
    const int screen_blocks = ScreenBlocks(hint, exact_mode, out_rows);
    std::vector<float> flat_logits(static_cast<size_t>(out_rows) * static_cast<size_t>(V), 0.0f);
    const bool single_pass_union =
        (screen_blocks == 0) && (out_rows > ws_.lm_head_max_rows) &&
        (static_cast<size_t>(out_rows) * static_cast<size_t>(V) * sizeof(float) <= ws_.post_tail_bytes) &&
        (static_cast<size_t>(out_rows) * static_cast<size_t>(V) <= ws_.exl3_part_a_cap);

    if (single_pass_union) {
      auto* dst_union = reinterpret_cast<float*>(ws_.post_tail_base);
      gpu_detail::RunDeviceLinear(w_->head, head_in, out_rows, /*round_bf16=*/false, exact_mode, ws_.exl3_xh_post,
                                  ws_.exl3_part_a, dst_union, stream, ws_.exl3_part_a_cap);
      pass_wait_.Sleep(stream);
      HIP_OK(hipMemcpyWithStream(flat_logits.data(), dst_union, flat_logits.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    } else {
      const int max_by_part = std::max(1, static_cast<int>(ws_.exl3_part_a_cap / static_cast<size_t>(V)));
      const int lm_chunk = std::max(1, std::min(ws_.lm_head_max_rows, screen_blocks ? ws_.lm_head_max_rows : max_by_part));
      for (int r0 = 0; r0 < out_rows; r0 += lm_chunk) {
        const int rc = std::min(lm_chunk, out_rows - r0);
        if (screen_blocks) {
          screen_.Score(head_in + static_cast<size_t>(r0) * static_cast<size_t>(H), rc, screen_blocks, ws_.logits,
                        stream);
        } else {
          gpu_detail::RunDeviceLinear(w_->head, head_in + static_cast<size_t>(r0) * static_cast<size_t>(H), rc,
                                      /*round_bf16=*/false, exact_mode, ws_.exl3_xh_post, ws_.exl3_part_a, ws_.logits,
                                      stream, ws_.exl3_part_a_cap);
        }
        pass_wait_.Sleep(stream);
        const size_t n_elems = static_cast<size_t>(rc) * static_cast<size_t>(V);
        HIP_OK(hipMemcpyWithStream(flat_logits.data() + static_cast<size_t>(r0) * static_cast<size_t>(V), ws_.logits,
                                   n_elems * sizeof(float), hipMemcpyDeviceToHost, stream));
      }
    }
    drain_guard.pending = false;

    std::vector<std::vector<float>> out_per_slot(static_cast<size_t>(C));
    for (int b = 0; b < C; ++b) {
      const int rows_b = full_logits ? row_cnt[b] : 1;
      const int src_off = full_logits ? row_off[b] : b;
      const size_t begin_el = static_cast<size_t>(src_off) * static_cast<size_t>(V);
      const size_t cnt_el = static_cast<size_t>(rows_b) * static_cast<size_t>(V);
      out_per_slot[static_cast<size_t>(b)].assign(flat_logits.begin() + static_cast<ptrdiff_t>(begin_el),
                                                  flat_logits.begin() + static_cast<ptrdiff_t>(begin_el + cnt_el));
    }
    return out_per_slot;
  }

  // Batched DSpark MTP sliding-window KV update across multiple slots from packed ws_.dspark_taps.
  // Reads main_proj and all 3 MTP wkv matrices ONCE across all kept rows with 0 extra GPU bytes.
  void UpdateDsparkKvBatched(const std::vector<Dsv41GpuDsparkUpdateSlot>& slots, bool exact_mode, hipStream_t stream) {
    if (!w_->dspark.loaded || slots.empty()) return;
    if (slots.size() == 1u && slots[0].tap_row_offset == 0) {
      if (slots[0].state && slots[0].n_rows > 0) {
        UpdateDsparkKvFromTaps(*slots[0].state, slots[0].n_rows, exact_mode, stream);
      }
      return;
    }
    pass_wait_.Begin(false);
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int W = g.sliding_window;
    const int n_taps = std::max(1, static_cast<int>(w_->cfg.dspark_target_layer_ids.size()));

    std::vector<Dsv41GpuDsparkUpdateSlot> active;
    active.reserve(slots.size());
    int total_keep = 0;
    const int max_tap_rows = std::min(ws_.dspark_tap_max_rows, kDsv41MaxBatchRows);
    for (const auto& s : slots) {
      if (!s.state || s.n_rows <= 0) continue;
      if (s.tap_row_offset < 0 || s.tap_row_offset > max_tap_rows || s.n_rows > max_tap_rows - s.tap_row_offset) {
        throw std::out_of_range("deepseek_v41 gpu_model: UpdateDsparkKvBatched tap offset out of range");
      }
      if (s.state->mtp_pos < 0 || s.state->mtp_pos > s.state->max_seq_len || s.state->mtp_pos > ws_.max_seq_len ||
          s.n_rows > s.state->max_seq_len - s.state->mtp_pos || s.n_rows > ws_.max_seq_len - s.state->mtp_pos) {
        throw std::out_of_range("deepseek_v41 gpu_model: UpdateDsparkKvBatched exceeds max_seq_len");
      }
      if (s.state->native != simulate_act_quant_) {
        throw std::invalid_argument("deepseek_v41 gpu_model: UpdateDsparkKvBatched inconsistent KV storage");
      }
      for (const auto& prev : active) {
        if (prev.state == s.state) {
          throw std::invalid_argument("deepseek_v41 gpu_model: duplicate state in UpdateDsparkKvBatched");
        }
      }
      if (s.n_rows > max_tap_rows - total_keep) {
        throw std::invalid_argument("deepseek_v41 gpu_model: UpdateDsparkKvBatched exceeds batch limits");
      }
      active.push_back(s);
      total_keep += s.n_rows;
    }
    if (active.empty()) return;
    const int U = static_cast<int>(active.size());
    if (U > kDsv41MaxBatchSlots) {
      throw std::invalid_argument("deepseek_v41 gpu_model: UpdateDsparkKvBatched exceeds batch limits");
    }
    const size_t h_a_elems = static_cast<size_t>(ws_.max_rows) * static_cast<size_t>(HC) * static_cast<size_t>(H);
    if (static_cast<size_t>(total_keep) * static_cast<size_t>(n_taps) * static_cast<size_t>(H) > h_a_elems) {
      // Fallback for non-Flash geometries where hc_mult < n_taps: read each slot's slice directly from ws_.dspark_taps.
      for (const auto& s : active) {
        const float* slot_taps =
            ws_.dspark_taps + static_cast<size_t>(s.tap_row_offset) * static_cast<size_t>(n_taps) * static_cast<size_t>(H);
        hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((s.n_rows + 255) / 256)), dim3(256), 0,
                           stream, ws_.d_positions, s.n_rows, s.state->mtp_pos, 1, 0);
        gpu_detail::RunDeviceLinear(w_->dspark.main_proj, slot_taps, s.n_rows, true, exact_mode, ws_.exl3_xh_post,
                                    ws_.exl3_part_a, ws_.dspark_main_x, stream, ws_.exl3_part_a_cap);
        hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(s.n_rows)), dim3(256), 0, stream,
                           ws_.dspark_main_x, w_->dspark.main_norm, s.n_rows, H, g.rms_norm_eps, 1, ws_.dspark_main_x);
        for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
          const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];
          gpu_detail::RunDeviceLinear(ml.wkv, ws_.dspark_main_x, s.n_rows, true, exact_mode, ws_.exl3_xh_post,
                                      ws_.exl3_part_a, ws_.cur_win_kv_post, stream, ws_.exl3_part_a_cap);
          hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(s.n_rows)), dim3(256), 0, stream,
                             ws_.cur_win_kv_post, ml.kv_norm, s.n_rows, HD, g.rms_norm_eps, 1, ws_.cur_win_kv_post);
          hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(s.n_rows)), dim3(128), 0, stream,
                             ws_.cur_win_kv_post, ws_.rope_slide_freqs, ws_.d_positions, s.n_rows, 1, HD, RD, 0, 1);
          hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(static_cast<unsigned>(s.n_rows)), dim3(256), 0, stream,
                             ws_.cur_win_kv_post, s.state->mtp_pos, s.n_rows, W, HD, s.state->mtp_window_kv[m],
                             simulate_act_quant_, nullptr, nullptr);
        }
        s.state->mtp_pos += s.n_rows;
      }
      gpu_detail::CheckLaunch("DsparkBatchedDirectFallback");
      return;
    }

    // 1. Compact kept tap rows from ws_.dspark_taps into dead ws_.h_a and upload positions.
    Dsv41GatherRowsArgs gargs = {};
    Dsv41BatchedWindowArgs wargs = {};
    std::vector<int> positions(static_cast<size_t>(total_keep));
    int cur_row = 0;
    for (int u = 0; u < U; ++u) {
      const auto& s = active[static_cast<size_t>(u)];
      wargs.start_pos[u] = s.state->mtp_pos;
      wargs.row_off[u] = cur_row;
      wargs.row_cnt[u] = s.n_rows;
      wargs.win_mode[u] = 0u;
      for (int t = 0; t < s.n_rows; ++t) {
        gargs.src_row[cur_row] = static_cast<uint8_t>(s.tap_row_offset + t);
        wargs.row_slot[cur_row] = static_cast<uint8_t>(u);
        positions[static_cast<size_t>(cur_row)] = s.state->mtp_pos + t;
        ++cur_row;
      }
    }
    hipLaunchKernelGGL(Dsv41GatherRowsF32Kernel, dim3(static_cast<unsigned>(total_keep)), dim3(256), 0, stream,
                       ws_.dspark_taps, gargs, total_keep, n_taps * H, ws_.h_a);
    gpu_detail::CheckLaunch("DsparkGatherTaps");
    HIP_OK(hipMemcpyWithStream(ws_.d_positions, positions.data(), static_cast<size_t>(total_keep) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    // 2. Shared main_proj + main_norm + per-layer wkv -> kv_norm -> RoPE -> per-slot ring write.
    gpu_detail::RunDeviceLinear(w_->dspark.main_proj, ws_.h_a, total_keep, true, exact_mode, ws_.exl3_xh_post,
                                ws_.exl3_part_a, ws_.dspark_main_x, stream, ws_.exl3_part_a_cap);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_keep)), dim3(256), 0, stream,
                       ws_.dspark_main_x, w_->dspark.main_norm, total_keep, H, g.rms_norm_eps, 1, ws_.dspark_main_x);
    gpu_detail::CheckLaunch("DsparkBatchedMainNorm");

    for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
      const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];
      for (int u = 0; u < U; ++u) {
        wargs.ring[u] = active[static_cast<size_t>(u)].state->mtp_window_kv[m];
        wargs.steps[u] = nullptr;
      }
      gpu_detail::RunDeviceLinear(ml.wkv, ws_.dspark_main_x, total_keep, true, exact_mode, ws_.exl3_xh_post,
                                  ws_.exl3_part_a, ws_.cur_win_kv_post, stream, ws_.exl3_part_a_cap);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_keep)), dim3(256), 0, stream,
                         ws_.cur_win_kv_post, ml.kv_norm, total_keep, HD, g.rms_norm_eps, 1, ws_.cur_win_kv_post);
      gpu_detail::CheckLaunch("DsparkBatchedKvNorm");
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_keep)), dim3(128), 0, stream,
                         ws_.cur_win_kv_post, ws_.rope_slide_freqs, ws_.d_positions, total_keep, 1, HD, RD, 0, 1);
      gpu_detail::CheckLaunch("DsparkBatchedKvRope");
      hipLaunchKernelGGL(Dsv41BatchedWindowRingWriteKernel, dim3(static_cast<unsigned>(total_keep)), dim3(256), 0,
                         stream, ws_.cur_win_kv_post, wargs, total_keep, W, HD, simulate_act_quant_, nullptr);
      gpu_detail::CheckLaunch("DsparkBatchedRingWrite");
    }
    for (int u = 0; u < U; ++u) {
      active[static_cast<size_t>(u)].state->mtp_pos += active[static_cast<size_t>(u)].n_rows;
    }
  }

  // Batched DSpark 3-layer block-parallel draft proposal across C_d >= 1 concurrent slots.
  // Shares all 3 MTP layers, lm_head, Markov bigram projections, and confidence head across all slots.
  // Delegates C_d == 1 directly to untouched ProposeDsparkBlock() (preserves solo draft HIP Graph replay).
  std::vector<DsparkProposal> ProposeDsparkBatch(const std::vector<int>& seed_tokens,
                                                 const std::vector<const Dsv41DeviceState*>& states,
                                                 const std::vector<int>& max_drafts, float conf_threshold,
                                                 bool exact_mode, hipStream_t stream,
                                                 HeadScreenHint hint = HeadScreenHint::kExact) {
    const size_t N = seed_tokens.size();
    if (states.size() != N || max_drafts.size() != N) {
      throw std::invalid_argument("deepseek_v41 gpu_model: ProposeDsparkBatch size mismatch");
    }
    std::vector<DsparkProposal> out(N);
    if (!w_->dspark.loaded || N == 0u) return out;
    if (N == 1u) {
      if (!states[0]) throw std::invalid_argument("deepseek_v41 gpu_model: null state in ProposeDsparkBatch");
      out[0] = ProposeDsparkBlock(seed_tokens[0], *states[0], max_drafts[0], conf_threshold, exact_mode, stream, hint);
      return out;
    }

    const DeepseekV41Geometry& g = w_->cfg.geom;
    pass_wait_.Begin(false);
    const int B_blk = std::max(1, g.dspark_block_size);
    const int V = g.vocab_size;
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int m_rank = g.dspark_markov_rank;

    if (B_blk > 1 && (g.dspark_noise_token_id < 0 || g.dspark_noise_token_id >= V)) {
      throw std::out_of_range("deepseek_v41 gpu_model: dspark_noise_token_id out of vocab range");
    }
    std::vector<size_t> valid;
    valid.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      if (!states[i]) throw std::invalid_argument("deepseek_v41 gpu_model: null state in ProposeDsparkBatch");
      if (seed_tokens[i] < 0 || seed_tokens[i] >= V) {
        throw std::out_of_range("deepseek_v41 gpu_model: DSpark seed_token out of vocab range");
      }
      if (states[i]->native != simulate_act_quant_) {
        throw std::invalid_argument("deepseek_v41 gpu_model: ProposeDsparkBatch inconsistent KV storage");
      }
      const int p0 = states[i]->mtp_pos;
      if (p0 + B_blk <= states[i]->max_seq_len && p0 + B_blk <= ws_.max_seq_len && B_blk <= ws_.max_rows) {
        valid.push_back(i);
      }
    }
    if (valid.empty()) return out;

    const size_t h_a_elems = static_cast<size_t>(ws_.max_rows) * static_cast<size_t>(HC) * static_cast<size_t>(H);
    const size_t h_b_elems = h_a_elems;
    const size_t per_slot_conf = static_cast<size_t>(B_blk) * static_cast<size_t>(H + m_rank);
    int max_sub = std::min(kDsv41MaxBatchSlots, std::min(ws_.max_rows, kDsv41MaxBatchRows) / B_blk);
    if (per_slot_conf > 0u) max_sub = std::min(max_sub, static_cast<int>(h_a_elems / per_slot_conf));
    // Account for the exact 256-byte alignments inserted between draft_ids, conf_out, and markov_x inside ws_.h_b.
    while (max_sub >= 2) {
      const size_t ids_f = AlignUp256(static_cast<size_t>(max_sub * (B_blk + 1)) * sizeof(int)) / sizeof(float);
      const size_t conf_f = AlignUp256(static_cast<size_t>(max_sub * B_blk) * sizeof(float)) / sizeof(float);
      const size_t need_hb = ids_f + conf_f + static_cast<size_t>(max_sub) * static_cast<size_t>(m_rank);
      if (need_hb <= h_b_elems) break;
      --max_sub;
    }
    // Require enough scratch to hold at least C_sub * B_blk draft logits or fallback cleanly.
    if (max_sub < 2 || valid.size() == 1u) {
      for (size_t idx : valid) {
        out[idx] =
            ProposeDsparkBlock(seed_tokens[idx], *states[idx], max_drafts[idx], conf_threshold, exact_mode, stream, hint);
      }
      return out;
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const size_t h_nxt_rows = (static_cast<size_t>(ws_.max_rows) * static_cast<size_t>(HC) * static_cast<size_t>(H)) /
                              static_cast<size_t>(HD);

    for (size_t v0 = 0; v0 < valid.size(); v0 += static_cast<size_t>(max_sub)) {
      const int C_sub = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_sub), valid.size() - v0));
      if (C_sub == 1) {
        const size_t idx = valid[v0];
        out[idx] =
            ProposeDsparkBlock(seed_tokens[idx], *states[idx], max_drafts[idx], conf_threshold, exact_mode, stream, hint);
        continue;
      }

      const int total_rows = C_sub * B_blk;
      int k_cap[kDsv41MaxBatchSlots] = {};
      int max_k_cap = 1;
      int total_win_rows = 0;
      int max_hist = 0;
      int max_win_k = 0;
      Dsv41BatchedWindowArgs wargs = {};
      Dsv41BatchedAttnArgs aargs = {};
      std::vector<int> blk_ids(static_cast<size_t>(total_rows), g.dspark_noise_token_id);
      std::vector<int> positions(static_cast<size_t>(total_rows), 0);

      for (int b = 0; b < C_sub; ++b) {
        const size_t idx = valid[v0 + static_cast<size_t>(b)];
        const int p0 = states[idx]->mtp_pos;
        const int hist = std::min(W, p0);
        const int bank_len = hist + B_blk;
        k_cap[b] = (max_drafts[idx] > 0) ? std::min(max_drafts[idx], B_blk) : B_blk;
        max_k_cap = std::max(max_k_cap, k_cap[b]);

        wargs.start_pos[b] = p0;
        wargs.row_off[b] = b * B_blk;
        wargs.row_cnt[b] = B_blk;
        wargs.prev_len[b] = hist;
        wargs.win_bank_off[b] = total_win_rows;
        wargs.win_mode[b] = 3u;

        aargs.comp_data[b] = nullptr;
        aargs.win_bank_off[b] = total_win_rows;
        aargs.win_bank_len[b] = bank_len;
        aargs.win_k[b] = bank_len;
        aargs.comp_k[b] = 0;
        aargs.start_pos[b] = p0;
        aargs.row_off[b] = b * B_blk;
        aargs.win_mode[b] = 3u;

        blk_ids[static_cast<size_t>(b * B_blk)] = seed_tokens[idx];
        for (int t = 0; t < B_blk; ++t) {
          const int r = b * B_blk + t;
          wargs.row_slot[r] = static_cast<uint8_t>(b);
          aargs.row_slot[r] = static_cast<uint8_t>(b);
          positions[static_cast<size_t>(r)] = p0 + t;
        }
        total_win_rows += bank_len;
        max_hist = std::max(max_hist, hist);
        max_win_k = std::max(max_win_k, bank_len);
      }

      HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, blk_ids.data(), static_cast<size_t>(total_rows) * sizeof(int),
                                 hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(ws_.d_positions, positions.data(), static_cast<size_t>(total_rows) * sizeof(int),
                                 hipMemcpyHostToDevice, stream));

      float* h_cur = ws_.h_a;
      float* h_nxt = ws_.h_b;
      float* pm_cur = ws_.pre_mix;
      float* pm_nxt = ws_.ffn_pre;
      hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                         w_->embed_bf16, ws_.d_token_ids, total_rows, HC, H, h_cur, pm_cur);
      gpu_detail::CheckLaunch("DsparkBatchedEmbed");

      const bool use_coalesced_bank = (static_cast<size_t>(total_win_rows) <= h_nxt_rows);
      if (use_coalesced_bank) {
        hipLaunchKernelGGL(Dsv41BatchedBuildAttnIdxsKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0,
                           stream, nullptr, 0, aargs, total_rows, W, max_win_k, ws_.attn_idxs);
        gpu_detail::CheckLaunch("DsparkBatchedBuildIdxs");
      }

      for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
        const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];
        for (int b = 0; b < C_sub; ++b) {
          wargs.ring[b] = states[valid[v0 + static_cast<size_t>(b)]]->mtp_window_kv[m];
          wargs.steps[b] = nullptr;
        }

        gpu_detail::RunHcMixesAndPreNormGpu(h_cur, ml.hc_attn_fn, ml.hc_attn_scale, ml.hc_attn_base, pm_cur,
                                            ml.attn_norm, total_rows, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                                            g.rms_norm_eps, exact_mode, ws_.hc_part, ws_.hc_inv_rms, ws_.attn_pre,
                                            ws_.attn_post, ws_.attn_comb, ws_.sub_in, stream);

        RunQueryAndWindow(ml, total_rows, exact_mode, ws_.cur_win_kv, stream);
        gpu_detail::RunDeviceLinear(ml.wq_b, ws_.qr, total_rows, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                    ws_.q, stream, ws_.exl3_part_attn_cap);
        hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows * NH)), dim3(128), 0, stream,
                           ws_.q, ws_.rope_slide_freqs, ws_.d_positions, total_rows, NH, HD, RD, 0, 1);

        hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows)), dim3(128), 0, stream,
                           ws_.cur_win_kv, ws_.rope_slide_freqs, ws_.d_positions, total_rows, 1, HD, RD, 0, 1);
        if (simulate_act_quant_) {
          const int n_blks = total_rows * (HD / 32);
          hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                             stream, ws_.cur_win_kv, n_blks);
        }

        if (use_coalesced_bank) {
          if (max_hist > 0) {
            hipLaunchKernelGGL(Dsv41BatchedWindowRingCopyKernel,
                               dim3(static_cast<unsigned>(max_hist), static_cast<unsigned>(C_sub)), dim3(256), 0,
                               stream, wargs, C_sub, W, HD, h_nxt, simulate_act_quant_, /*phase=*/0);
          }
          hipLaunchKernelGGL(Dsv41BatchedCopyRowsToBankKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0,
                             stream, ws_.cur_win_kv, wargs, total_rows, HD, h_nxt);
          if (!exact_mode && HD == 512 && (NH % 16) == 0) {
            hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitWmmaKernel<16>,
                               dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(total_rows)), dim3(256), 0,
                               stream, ws_.q, h_nxt, aargs, simulate_act_quant_, ml.attn_sink, ws_.attn_idxs, max_win_k,
                               total_rows, NH, HD, attn_scale, 1, ws_.attn_o);
          } else {
            hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitKernel, dim3(static_cast<unsigned>(total_rows * NH)),
                               dim3(256), 0, stream, ws_.q, h_nxt, aargs, simulate_act_quant_, ml.attn_sink,
                               ws_.attn_idxs, max_win_k, total_rows, NH, HD, attn_scale, 1, ws_.attn_o);
          }
        } else {
          for (int b = 0; b < C_sub; ++b) {
            const int p0 = wargs.start_pos[b];
            const int hist = wargs.prev_len[b];
            const int bank_len = hist + B_blk;
            if (hist > 0) {
              hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(hist)), dim3(256), 0, stream,
                                 wargs.ring[b], p0, hist, W, HD, ws_.kv_bank, simulate_act_quant_, nullptr);
            }
            HIP_OK(hipMemcpyAsync(ws_.kv_bank + static_cast<size_t>(hist) * static_cast<size_t>(HD),
                                  ws_.cur_win_kv + static_cast<size_t>(b * B_blk) * static_cast<size_t>(HD),
                                  static_cast<size_t>(B_blk) * static_cast<size_t>(HD) * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream));
            hipLaunchKernelGGL(Dsv41BuildAttnIdxsKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream,
                               nullptr, 0, B_blk, p0, W, /*win_mode=*/3, bank_len, bank_len, 0, ws_.attn_idxs, nullptr,
                               0, nullptr);
            const float* q_b = ws_.q + static_cast<size_t>(b * B_blk) * static_cast<size_t>(NH * HD);
            float* o_b = ws_.attn_o + static_cast<size_t>(b * B_blk) * static_cast<size_t>(NH * HD);
            if (!exact_mode && HD == 512 && (NH % 16) == 0) {
              hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>,
                                 dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(B_blk)), dim3(256), 0,
                                 stream, q_b, ws_.kv_bank, bank_len, Dsv41KvBank(nullptr, simulate_act_quant_),
                                 ml.attn_sink, ws_.attn_idxs, B_blk, NH, HD, bank_len, attn_scale, 1, o_b, nullptr);
            } else {
              hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(256), 0,
                                 stream, q_b, ws_.kv_bank, bank_len, Dsv41KvBank(nullptr, simulate_act_quant_),
                                 ml.attn_sink, ws_.attn_idxs, B_blk, NH, HD, bank_len, attn_scale, 1, o_b, nullptr);
            }
          }
        }
        gpu_detail::CheckLaunch("DsparkBatchedAttn");

        hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows * NH)), dim3(128), 0, stream,
                           ws_.attn_o, ws_.rope_slide_freqs, ws_.d_positions, total_rows, NH, HD, RD, 1, 1);
        if (simulate_act_quant_) {
          const int n_blks = total_rows * (NH * HD / 32);
          hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                             stream, ws_.attn_o, n_blks);
        }
        gpu_detail::RunWoAGroupsGpu(ml.wo_a_groups, ml.d_wo_a_groups, ml.wo_a_exl3_k, g, total_rows, exact_mode,
                                    ws_.attn_o, ws_.q, ws_.exl3_part_attn, ws_.exl3_part_attn_cap, ws_.o_mid, stream);
        gpu_detail::RunDeviceLinear(ml.wo_b, ws_.o_mid, total_rows, true, exact_mode, ws_.exl3_xh_attn,
                                    ws_.exl3_part_attn, ws_.sub_out, stream, ws_.exl3_part_attn_cap);

        hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(total_rows * HC)), dim3(256), 0, stream,
                           ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, total_rows, HC, H, 1, h_nxt);
        std::swap(h_cur, h_nxt);

        gpu_detail::RunHcMixesAndPreNormGpu(h_cur, ml.hc_ffn_fn, ml.hc_ffn_scale, ml.hc_ffn_base, ws_.attn_pre,
                                            ml.ffn_norm, total_rows, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                                            g.rms_norm_eps, exact_mode, ws_.hc_part, ws_.hc_inv_rms, pm_nxt,
                                            ws_.ffn_post, ws_.ffn_comb, ws_.sub_in, stream);
        gpu_detail::RunDeviceMoeSublayer(ml.gate_proj, ml.gate_bias, nullptr, ml.d_experts, ml.experts,
                                         ml.all_experts_exl3, ml.all_experts_dense, ml.moe_widths, ml.shared_expert,
                                         w_->dspark.n_routed_experts, w_->dspark.topk, g.n_shared_experts > 0, g,
                                         gpu_detail::ScoringModeFromConfig(w_->cfg.scoring_func), ws_.sub_in, nullptr,
                                         total_rows, exact_mode, ws_, ws_.sub_out, stream);
        hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(total_rows * HC)), dim3(256), 0, stream,
                           ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, total_rows, HC, H, 1, h_nxt);
        gpu_detail::CheckLaunch("DsparkBatchedHcPostFfn");
        std::swap(h_cur, h_nxt);
        std::swap(pm_cur, pm_nxt);
      }

      // Final collapse (ws_.collapsed holds pre_norm for confidence_head) -> final_norm.
      hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, h_cur,
                         pm_cur, total_rows, HC, H, 1, ws_.collapsed);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                         ws_.collapsed, w_->dspark.final_norm, total_rows, H, g.rms_norm_eps, 1, ws_.normed);
      gpu_detail::CheckLaunch("DsparkBatchedFinalNorm");

      // Alias dead h_a (conf_in) and dead h_b (draft_ids, conf_out, markov_x) with 0 extra GPU bytes!
      const int id_stride = B_blk + 1;
      auto* d_draft_ids = reinterpret_cast<int*>(ws_.h_b);
      const size_t ids_floats = AlignUp256(static_cast<size_t>(C_sub * id_stride) * sizeof(int)) / sizeof(float);
      float* d_conf_out = ws_.h_b + ids_floats;
      const size_t conf_floats = AlignUp256(static_cast<size_t>(C_sub * max_k_cap) * sizeof(float)) / sizeof(float);
      float* d_markov_x = d_conf_out + conf_floats;
      float* d_conf_in = ws_.h_a;

      std::vector<int> h_init_ids(static_cast<size_t>(C_sub * id_stride), 0);
      for (int b = 0; b < C_sub; ++b) {
        h_init_ids[static_cast<size_t>(b * id_stride)] = seed_tokens[valid[v0 + static_cast<size_t>(b)]];
      }
      HIP_OK(hipMemcpyWithStream(d_draft_ids, h_init_ids.data(), h_init_ids.size() * sizeof(int), hipMemcpyHostToDevice,
                                 stream));

      // Project shared lm_head across all C_sub * B_blk rows in ONE pass (ws_.logits or post_tail_base after PHASE_POST),
      // falling back to slot sub-chunks only if a tiny workspace cannot hold all rows simultaneously.
      const size_t total_logits_elems = static_cast<size_t>(total_rows) * static_cast<size_t>(V);
      const bool fit_ws_logits =
          (total_rows <= ws_.lm_head_max_rows) && (total_logits_elems <= ws_.exl3_part_a_cap);
      const bool fit_phase_union =
          !fit_ws_logits && (total_logits_elems * sizeof(float) <= ws_.post_tail_bytes) &&
          (total_logits_elems <= ws_.exl3_part_a_cap);
      const bool has_markov =
          (m_rank > 0) && (w_->dspark.markov_w1_f32 != nullptr || w_->dspark.markov_w1_bf16 != nullptr);

      auto run_markov_and_conf = [&](int s_off, int s_cnt, float* logits_buf, float* bias_buf, bool batched_bias) {
        const int s_rows = s_cnt * B_blk;
        gpu_detail::RunDeviceLinear(w_->head, ws_.normed + static_cast<size_t>(s_off * B_blk) * static_cast<size_t>(H),
                                    s_rows, /*round_bf16=*/false, exact_mode, ws_.exl3_xh_post, ws_.exl3_part_a,
                                    logits_buf, stream, ws_.exl3_part_a_cap);
        int* sub_ids = d_draft_ids + static_cast<size_t>(s_off * id_stride);
        const float* sub_collapsed = ws_.collapsed + static_cast<size_t>(s_off * B_blk) * static_cast<size_t>(H);
        float* sub_conf_in = d_conf_in + static_cast<size_t>(s_off * max_k_cap) * static_cast<size_t>(H + m_rank);

        for (int t = 0; t < max_k_cap; ++t) {
          const float* step_bias = nullptr;
          if (has_markov) {
            hipLaunchKernelGGL(Dsv41BatchedGatherRowsF32Kernel, dim3(static_cast<unsigned>(s_cnt)), dim3(256), 0,
                               stream, w_->dspark.markov_w1_f32, w_->dspark.markov_w1_bf16, sub_ids, s_cnt, id_stride,
                               t, V, m_rank, d_markov_x);
            gpu_detail::CheckLaunch("DsparkBatchedMarkovGather");
            if (batched_bias) {
              gpu_detail::RunDeviceLinear(w_->dspark.markov_w2, d_markov_x, s_cnt, false, exact_mode, ws_.exl3_xh_post,
                                          ws_.exl3_part_a, bias_buf, stream, ws_.exl3_part_a_cap);
              step_bias = bias_buf;
            } else {
              for (int sb = 0; sb < s_cnt; ++sb) {
                gpu_detail::RunDeviceLinear(w_->dspark.markov_w2,
                                            d_markov_x + static_cast<size_t>(sb) * static_cast<size_t>(m_rank), 1,
                                            false, exact_mode, ws_.exl3_xh_post, ws_.exl3_part_a,
                                            ws_.dspark_markov_bias, stream, ws_.exl3_part_a_cap);
                hipLaunchKernelGGL(Dsv41AddBiasArgmaxKernel, dim3(1), dim3(256), 0, stream,
                                   logits_buf + static_cast<size_t>(sb * B_blk + t) * static_cast<size_t>(V),
                                   ws_.dspark_markov_bias, V, sub_ids + sb * id_stride + t + 1, nullptr, 0);
                gpu_detail::CheckLaunch("DsparkMarkovArgmaxFallback");
              }
            }
          }
          if (!has_markov || batched_bias) {
            hipLaunchKernelGGL(Dsv41BatchedAddBiasArgmaxKernel, dim3(static_cast<unsigned>(s_cnt)), dim3(256), 0,
                               stream, logits_buf, step_bias, s_cnt, B_blk, t, V, id_stride, sub_ids);
            gpu_detail::CheckLaunch("DsparkBatchedArgmax");
          }
          if (w_->dspark.has_confidence) {
            hipLaunchKernelGGL(Dsv41BatchedConcatMarkovConfKernel, dim3(static_cast<unsigned>(s_cnt)), dim3(256), 0,
                               stream, sub_collapsed, w_->dspark.markov_w1_f32, w_->dspark.markov_w1_bf16, sub_ids,
                               s_cnt, B_blk, max_k_cap, t, id_stride, V, H, m_rank, sub_conf_in);
            gpu_detail::CheckLaunch("DsparkBatchedConfConcat");
          }
        }
      };

      if (fit_ws_logits || fit_phase_union) {
        float* logits_buf = fit_ws_logits ? ws_.logits : reinterpret_cast<float*>(ws_.post_tail_base);
        float* bias_buf = nullptr;
        const size_t bias_elems = static_cast<size_t>(C_sub) * static_cast<size_t>(V);
        if (bias_elems <= ws_.exl3_part_a_cap) {
          if (fit_phase_union && C_sub <= ws_.lm_head_max_rows) {
            bias_buf = ws_.logits;
          } else if (fit_ws_logits && bias_elems * sizeof(float) <= ws_.post_tail_bytes) {
            bias_buf = reinterpret_cast<float*>(ws_.post_tail_base);
          }
        }
        run_markov_and_conf(0, C_sub, logits_buf, bias_buf, bias_buf != nullptr);
      } else {
        const int max_by_part = std::max(1, static_cast<int>(ws_.exl3_part_a_cap / static_cast<size_t>(V)));
        const int lm_slots = std::max(1, std::min(ws_.lm_head_max_rows, max_by_part) / B_blk);
        for (int s0 = 0; s0 < C_sub; s0 += lm_slots) {
          const int sc = std::min(lm_slots, C_sub - s0);
          float* bias_buf = nullptr;
          const size_t bias_elems = static_cast<size_t>(sc) * static_cast<size_t>(V);
          if (bias_elems <= ws_.exl3_part_a_cap && bias_elems * sizeof(float) <= ws_.post_tail_bytes) {
            bias_buf = reinterpret_cast<float*>(ws_.post_tail_base);
          }
          run_markov_and_conf(s0, sc, ws_.logits, bias_buf, bias_buf != nullptr);
        }
      }

      const int conf_total = C_sub * max_k_cap;
      if (w_->dspark.has_confidence) {
        gpu_detail::RunDeviceLinear(w_->dspark.confidence_proj, d_conf_in, conf_total, false, exact_mode,
                                    ws_.exl3_xh_post, ws_.exl3_part_a, d_conf_out, stream, ws_.exl3_part_a_cap);
        hipLaunchKernelGGL(Dsv41SigmoidInplaceKernel, dim3(static_cast<unsigned>((conf_total + 63) / 64)), dim3(64), 0,
                           stream, d_conf_out, conf_total);
        gpu_detail::CheckLaunch("DsparkBatchedConfSigmoid");
      }

      std::vector<int> h_ids(static_cast<size_t>(C_sub * id_stride), 0);
      std::vector<float> h_conf(static_cast<size_t>(conf_total), 1.0f);
      HIP_OK(hipMemcpyWithStream(h_ids.data(), d_draft_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      if (w_->dspark.has_confidence) {
        HIP_OK(hipMemcpyWithStream(h_conf.data(), d_conf_out, h_conf.size() * sizeof(float), hipMemcpyDeviceToHost,
                                   stream));
      }

      for (int b = 0; b < C_sub; ++b) {
        const size_t idx = valid[v0 + static_cast<size_t>(b)];
        const int kc = k_cap[b];
        DsparkProposal& p = out[idx];
        const size_t id_off = static_cast<size_t>(b * id_stride + 1);
        const size_t c_off = static_cast<size_t>(b * max_k_cap);
        p.draft_tokens.assign(h_ids.begin() + static_cast<ptrdiff_t>(id_off),
                              h_ids.begin() + static_cast<ptrdiff_t>(id_off + static_cast<size_t>(kc)));
        p.confidences.assign(h_conf.begin() + static_cast<ptrdiff_t>(c_off),
                             h_conf.begin() + static_cast<ptrdiff_t>(c_off + static_cast<size_t>(kc)));
        int keep_len = 0;
        for (int t = 0; t < kc; ++t) {
          if (p.confidences[static_cast<size_t>(t)] >= conf_threshold) ++keep_len;
          else break;
        }
        p.confidence_keep_len = exact_mode ? kc : keep_len;
      }
    }
    return out;
  }

 private:
  void SaveVerify(const Dsv41DeviceState& st, Dsv41VerifyRollback* rb, int seqlen, bool capture, hipStream_t stream) {
    const auto& g = w_->cfg.geom;
    const int W = g.sliding_window, HD = g.head_dim, start_pos = st.pos;
    if (seqlen <= W && g.num_hidden_layers > 0) {
      const int stride = static_cast<int>(st.row_bytes.window_pos_bytes);
      hipLaunchKernelGGL(Dsv41RingDeltaKernel<true>, dim3(seqlen, g.num_hidden_layers), dim3(256), 0, stream,
                         st.window_kv[0], AlignUp256(size_t(W) * stride), rb->init_window_kv[0],
                         AlignUp256(size_t(std::min(rb->max_steps, W)) * stride), start_pos, 0, W, stride,
                         capture ? ws_.d_positions : nullptr);
      gpu_detail::CheckLaunch("WindowRingDeltaSave");
    } else {
      const size_t win_b = size_t(W) * st.row_bytes.window_pos_bytes;
      for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
        HIP_OK(hipMemcpyAsync(rb->init_window_kv[static_cast<size_t>(layer_idx)],
                              st.window_kv[static_cast<size_t>(layer_idx)], win_b, hipMemcpyDeviceToDevice, stream));
      }
    }
    for (int s = 0; s < st.n_kv_sources; ++s) {
      const int r = st.kv_src_ratios[static_cast<size_t>(s)];
      if (r > 1) {
        const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(HD) * sizeof(float);
        HIP_OK(hipMemcpyAsync(rb->init_comp_kv[static_cast<size_t>(s)], st.comp_kv_state[static_cast<size_t>(s)],
                              st_b, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(rb->init_comp_sc[static_cast<size_t>(s)], st.comp_score_state[static_cast<size_t>(s)],
                              st_b, hipMemcpyDeviceToDevice, stream));
      }
    }
  }

  template <class Upload>
  void RunTargetLayers(Dsv41DeviceState& st, Dsv41VerifyRollback* rb, int seqlen, bool exact_mode,
                       bool capture_dspark_taps, const uint8_t* d_img_ptr, const uint8_t* d_eng_ptr,
                       bool has_engram_tbl, gpu_detail::Dsv41Graph* graph, int limit, Upload upload,
                       hipStream_t stream, Dsv41PrefillPlan plan, Dsv41MoeRoute eff_route,
                       Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                       const std::vector<int>* override_rows = nullptr,
                       const std::vector<float>* override_embeds = nullptr) {
    const auto& cfg = w_->cfg;
    const auto& g = cfg.geom;
    const int H = g.hidden_size, HC = g.hc_mult;
    int start_pos = st.pos;
    auto* prof_ptr = prof_.enabled ? &prof_ : nullptr;
    float* h_cur = ws_.h_a;
    float* h_nxt = ws_.h_b;
    float* pm_cur = ws_.pre_mix;
    float* pm_nxt = ws_.ffn_pre;
    hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                       w_->embed_bf16, ws_.d_token_ids, seqlen, HC, H, h_cur, pm_cur);
    gpu_detail::CheckLaunch("EmbedExpand");
    if (override_rows != nullptr && !override_rows->empty()) {
      const int n_ov = static_cast<int>(override_rows->size());
      const int chunk_cap = std::max(1, vision_ws->max_tokens);
      for (int off = 0; off < n_ov; off += chunk_cap) {
        const int cnt = std::min(chunk_cap, n_ov - off);
        HIP_OK(hipMemcpyWithStream(vision_ws->d_override_rows, override_rows->data() + off,
                                   static_cast<size_t>(cnt) * sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_OK(hipMemcpyWithStream(vision_ws->span,
                                   override_embeds->data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   static_cast<size_t>(cnt) * static_cast<size_t>(H) * sizeof(float),
                                   hipMemcpyHostToDevice, stream));
        LaunchDsv41ScatterImageEmbedsTu(vision_ws->d_override_rows, vision_ws->span, cnt, HC, H, /*round_bf16=*/true,
                                        h_cur, stream);
      }
    }

    // Shared cross-layer attention/indexer state (strictly device-resident in ws_.shared_topk_raw & ws_.shared_cand_blocks!).
    int shared_kv_src_slot = -1;
    int shared_comp_k = 0;
    const int n_dspark_taps = static_cast<int>(cfg.dspark_target_layer_ids.size());

    auto is_dspark_tap_layer = [&](int layer) {
      if (!capture_dspark_taps || n_dspark_taps <= 0) return false;
      for (int ti = 0; ti < n_dspark_taps; ++ti) {
        if (cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == layer) return true;
      }
      return false;
    };
    bool attn_prepared = false;

    // Keep the original row offsets for the residuals and the final head.
    for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
      const Dsv41DeviceLayerWeights& dl = w_->layers[static_cast<size_t>(layer_idx)];

      // 3a. Overlapped NVMe Engram injection (wait for background pread of L1/L14 right before injection!).
      if (dl.has_engram && has_engram_tbl) {
        if (graph) graph->SplitBefore(dl.engram.slot_idx);
        else upload(dl.engram.slot_idx);
        const auto& wkv = dl.engram.wkv;
        if (seqlen == 6 && wkv.IsDenseF16() && wkv.in_dim % 8 == 0 && wkv.out_dim % 8 == 0) {
          // The next attention layer overwrites the compressed positions before reading them.
          int* counter = ws_.d_comp_positions;
          HIP_OK(hipMemsetAsync(counter, 0, sizeof(int), stream));
          hipLaunchKernelGGL(Dsv41EngramVerifyKernel, dim3(wkv.out_dim / 8), dim3(256), 0, stream,
                             ws_.engram_emb, wkv.weight_f16, wkv.in_dim, HC, H, ws_.engram_kv, h_cur,
                             dl.engram.q_weight, dl.engram.k_weight, d_eng_ptr, g.rms_norm_eps, counter);
          gpu_detail::CheckLaunch("EngramVerify");
        } else {
          gpu_detail::RunDeviceLinear(dl.engram.wkv, ws_.engram_emb, seqlen, /*round_bf16=*/true, exact_mode,
                                      ws_.exl3_xh_engram, ws_.exl3_part_a, ws_.engram_kv, stream, ws_.exl3_part_a_cap,
                                      /*fp16_input=*/true);
          hipLaunchKernelGGL(Dsv41EngramGatePackedKernel, dim3(static_cast<unsigned>(seqlen * HC)), dim3(256), 0, stream,
                             h_cur, ws_.engram_kv, dl.engram.q_weight, dl.engram.k_weight, d_eng_ptr, seqlen, HC, H,
                             g.rms_norm_eps, /*round_bf16=*/1);
          gpu_detail::CheckLaunch("EngramGatePacked");
        }
        if (prof_ptr) prof_ptr->StopGpu(stream, prof_.engram_gpu_ms);
      }

      // 3a-bis. Capture stream-mean taps for DSpark before target layers (e.g. L37, L38, L39).
      if (capture_dspark_taps && n_dspark_taps > 0) {
        for (int ti = 0; ti < n_dspark_taps; ++ti) {
          if (cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == layer_idx) {
            hipLaunchKernelGGL(Dsv41CaptureStreamMeanKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                               h_cur, seqlen, HC, H, n_dspark_taps, ti, ws_.dspark_taps);
            gpu_detail::CheckLaunch("CaptureStreamMean");
          }
        }
      }

      auto prepare = [&](int rows) {
        if (prof_ptr) prof_ptr->StartGpu(stream);
        gpu_detail::RunHcMixesAndPreNormGpu(h_cur, dl.hc_attn_fn, dl.hc_attn_scale, dl.hc_attn_base, pm_cur, dl.attn_norm,
                                            rows, HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, exact_mode,
                                            ws_.hc_part, ws_.hc_inv_rms, ws_.attn_pre, ws_.attn_post, ws_.attn_comb,
                                            ws_.sub_in, stream);
        if (prof_ptr) prof_ptr->StopGpu(stream, prof_.hc_ms);
      };
      if (layer_idx == Dsv41PrefillPlan::kDecoder) {
        const int skip = plan.Skip(start_pos, seqlen);
        if (skip) {
          prepare(skip);
          RunCompressedGpu(dl, start_pos, skip, exact_mode, st, shared_kv_src_slot, shared_comp_k,
                           nullptr, stream, 0, /*keys_only=*/true);
          if (skip == seqlen) return;
          start_pos += skip;
          seqlen -= skip;
          h_cur += static_cast<size_t>(skip) * HC * H;
          h_nxt += static_cast<size_t>(skip) * HC * H;
          pm_cur += skip * HC;
          pm_nxt += skip * HC;
          if (d_img_ptr) d_img_ptr += skip;
          if (d_eng_ptr) d_eng_ptr += skip;
          hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3((seqlen + 255) / 256), dim3(256), 0, stream,
                             ws_.d_positions, seqlen, start_pos, 1, 0);
          gpu_detail::CheckLaunch("DecoderPositions");
        }
      }
      if (!attn_prepared) prepare(seqlen);
      attn_prepared = false;
      const int history = layer_idx < Dsv41PrefillPlan::kDecoder ? start_pos : plan.WindowPosition(start_pos, seqlen);
      RunAttentionLayerGpu(dl, start_pos, seqlen, exact_mode, st, shared_kv_src_slot, shared_comp_k, rb, stream,
                           limit, history);

      // The taps and window writes are complete. No later layer consumes the L39 residual.
      const int routed_rows = plan.RoutedRows(layer_idx, seqlen);
      if (!routed_rows) return;
      const int route_skip = seqlen - routed_rows;
      if (prof_ptr) prof_ptr->StartGpu(stream);
      if (Dsv41HcFusedEligible(exact_mode, seqlen, HC, H)) {
        RunHcPostResMixPreNormFused(ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, dl.hc_ffn_fn, dl.hc_ffn_scale,
                                    dl.hc_ffn_base, ws_.attn_pre, dl.ffn_norm, seqlen, HC, H, g.hc_sinkhorn_iters,
                                    g.hc_eps, g.rms_norm_eps, exact_mode, h_nxt, ws_.hc_part, ws_.hc_inv_rms, pm_nxt,
                                    ws_.ffn_post, ws_.ffn_comb, ws_.sub_in, stream);
        std::swap(h_cur, h_nxt);
      } else {
        hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(seqlen * HC)), dim3(256), 0, stream,
                           ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, seqlen, HC, H, 1, h_nxt);
        gpu_detail::CheckLaunch("HcPostAttn");
        std::swap(h_cur, h_nxt);

        // 3c. MoE FFN sub-block: multi-CU HC mixes/Sinkhorn -> fused HC pre+RMSNorm -> MoE -> HC post.
        gpu_detail::RunHcMixesAndPreNormGpu(h_cur, dl.hc_ffn_fn, dl.hc_ffn_scale, dl.hc_ffn_base, ws_.attn_pre,
                                            dl.ffn_norm, seqlen, HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                                            exact_mode, ws_.hc_part, ws_.hc_inv_rms, pm_nxt, ws_.ffn_post, ws_.ffn_comb,
                                            ws_.sub_in, stream);
      }
      if (prof_ptr) prof_ptr->StopGpu(stream, prof_.hc_ms);

      const int moe_denom_k = eff_route.alpha_norm ? g.num_experts_per_tok : eff_route.top_k;
      gpu_detail::RunDeviceMoeSublayer(dl.gate_proj, dl.gate_bias, dl.gate_bias_vl, dl.d_experts, dl.experts,
                                       dl.all_experts_exl3, dl.all_experts_dense, dl.moe_widths,
                                       dl.shared_expert, g.n_routed_experts, eff_route.top_k,
                                       g.n_shared_experts > 0, g, gpu_detail::ScoringModeFromConfig(cfg.scoring_func),
                                       ws_.sub_in, d_img_ptr, seqlen, exact_mode, ws_, ws_.sub_out, stream, prof_ptr,
                                       route_skip, moe_denom_k, g.num_experts_per_tok, nullptr,
                                       w_->expert_store.get(), layer_idx, &pass_wait_);

      if (prof_ptr) prof_ptr->StartGpu(stream);
      const int next_layer = layer_idx + 1;
      const bool can_fuse_next =
          route_skip == 0 && next_layer < g.num_hidden_layers && Dsv41HcFusedEligible(exact_mode, seqlen, HC, H) &&
          !(w_->layers[static_cast<size_t>(next_layer)].has_engram && has_engram_tbl) &&
          !is_dspark_tap_layer(next_layer) &&
          !(next_layer == Dsv41PrefillPlan::kDecoder && plan.Skip(start_pos, seqlen) != 0);
      if (can_fuse_next) {
        const Dsv41DeviceLayerWeights& dl_next = w_->layers[static_cast<size_t>(next_layer)];
        RunHcPostResMixPreNormFused(ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, dl_next.hc_attn_fn,
                                    dl_next.hc_attn_scale, dl_next.hc_attn_base, pm_nxt, dl_next.attn_norm, seqlen,
                                    HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, exact_mode, h_nxt,
                                    ws_.hc_part, ws_.hc_inv_rms, ws_.attn_pre, ws_.attn_post, ws_.attn_comb,
                                    ws_.sub_in, stream);
        attn_prepared = true;
      } else {
        const size_t first = static_cast<size_t>(route_skip) * HC;
        hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(routed_rows * HC)), dim3(256), 0, stream,
                           ws_.sub_out, h_cur + first * H, ws_.ffn_post + first, ws_.ffn_comb + first * HC,
                           routed_rows, HC, H, 1, h_nxt + first * H);
        gpu_detail::CheckLaunch("HcPostFfn");
      }
      if (prof_ptr) prof_ptr->StopGpu(stream, prof_.hc_ms);
      std::swap(h_cur, h_nxt);
      std::swap(pm_cur, pm_nxt);
    }
  }

  void CollapseHead(int seqlen, int out_rows, hipStream_t stream) {
    const auto& g = w_->cfg.geom;
    const int H = g.hidden_size, HC = g.hc_mult;
    // Two residual swaps and one mix swap per layer.
    const float* h_cur = ws_.h_a;
    const float* pm_cur = (g.num_hidden_layers & 1) ? ws_.ffn_pre : ws_.pre_mix;
    if (prof_.enabled) prof_.StartGpu(stream);
    const int t0 = seqlen - out_rows;
    const float* h_out = h_cur + static_cast<size_t>(t0) * static_cast<size_t>(HC * H);
    const float* pm_out = pm_cur + static_cast<size_t>(t0) * static_cast<size_t>(HC);
    hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(out_rows)), dim3(256), 0, stream, h_out, pm_out,
                       out_rows, HC, H, 1, ws_.collapsed);
    gpu_detail::CheckLaunch("HcPreFinal");
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(out_rows)), dim3(256), 0, stream, ws_.collapsed,
                       w_->norm_weight, out_rows, H, g.rms_norm_eps, 1, ws_.normed);
    gpu_detail::CheckLaunch("RmsNormFinal");
  }

  int ScreenBlocks(HeadScreenHint hint, bool exact, int rows) const noexcept {
    if (exact || hint == HeadScreenHint::kExact || !screen_.Ready() || rows > head_screen::kRows) return 0;
    return HeadScreenTopBForHint(hint);
  }

  void ProjectHead(int r0, int rc, bool exact_mode, hipStream_t stream, int screen_blocks) {
    const int H = w_->cfg.geom.hidden_size;
    if (screen_blocks) {
      screen_.Score(ws_.normed + static_cast<size_t>(r0) * H, rc, screen_blocks, ws_.logits, stream);
      return;
    }
    gpu_detail::RunDeviceLinear(w_->head, ws_.normed + static_cast<size_t>(r0) * static_cast<size_t>(H), rc,
                                /*round_bf16=*/false, exact_mode, ws_.exl3_xh_post, ws_.exl3_part_a, ws_.logits,
                                stream, ws_.exl3_part_a_cap);
  }

  void RunDraftLayers(const Dsv41DeviceState& st, int k_cap, bool exact_mode, bool capture, hipStream_t stream,
                      int screen_blocks, bool prefix) {
    const auto& g = w_->cfg.geom;
    const int B_blk = std::max(1, g.dspark_block_size), p0 = st.mtp_pos;
    const int* positions = capture ? ws_.d_positions : nullptr;
    int* live_count = capture ? ws_.d_comp_positions : nullptr;
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    float* h_cur = ws_.h_a;
    float* h_nxt = ws_.h_b;
    float* pm_cur = ws_.pre_mix;
    float* pm_nxt = ws_.ffn_pre;
    hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, w_->embed_bf16,
                       ws_.d_token_ids, B_blk, HC, H, h_cur, pm_cur);
    gpu_detail::CheckLaunch("DsparkEmbedExpand");

    const int hist = capture ? W : std::min(W, p0);
    const int bank_len = hist + B_blk;
    hipLaunchKernelGGL(Dsv41BuildAttnIdxsKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, nullptr, 0,
                       B_blk, p0, W, /*win_mode=*/3, bank_len, bank_len, 0, ws_.attn_idxs,
                       positions, 0, live_count);
    gpu_detail::CheckLaunch("DsparkBuildIdxs");

    for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
      const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];

      // Attention sub-block (non-causal over [last hist main-kv ++ whole block]).
      gpu_detail::RunHcMixesAndPreNormGpu(h_cur, ml.hc_attn_fn, ml.hc_attn_scale, ml.hc_attn_base, pm_cur, ml.attn_norm,
                                          B_blk, HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, exact_mode,
                                          ws_.hc_part, ws_.hc_inv_rms, ws_.attn_pre, ws_.attn_post, ws_.attn_comb,
                                          ws_.sub_in, stream);

      float* kv_blk = ws_.kv_bank + static_cast<size_t>(hist) * static_cast<size_t>(HD);
      RunQueryAndWindow(ml, B_blk, exact_mode, kv_blk, stream);
      gpu_detail::RunDeviceLinear(ml.wq_b, ws_.qr, B_blk, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn, ws_.q,
                                  stream, ws_.exl3_part_attn_cap);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(128), 0, stream, ws_.q,
                         ws_.rope_slide_freqs, ws_.d_positions, B_blk, NH, HD, RD, 0, 1);

      if (hist > 0) {
        hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(hist)), dim3(256), 0, stream,
                           st.mtp_window_kv[m], p0, hist, W, HD, ws_.kv_bank, st.native, positions);
      }
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk)), dim3(128), 0, stream, kv_blk,
                         ws_.rope_slide_freqs, ws_.d_positions, B_blk, 1, HD, RD, 0, 1);
      if (simulate_act_quant_) {
        const int n_blks = B_blk * (HD / 32);
        hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                           stream, kv_blk, n_blks);
      }

      if (!exact_mode && HD == 512 && (NH % 16) == 0) {
        hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(B_blk)),
                           dim3(256), 0, stream, ws_.q, ws_.kv_bank, bank_len, nullptr, ml.attn_sink, ws_.attn_idxs,
                           B_blk, NH, HD, bank_len, attn_scale, 1, ws_.attn_o, live_count);
      } else {
        hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(256), 0, stream,
                           ws_.q, ws_.kv_bank, bank_len, nullptr, ml.attn_sink, ws_.attn_idxs, B_blk, NH, HD, bank_len,
                           attn_scale, 1, ws_.attn_o, live_count);
      }
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(128), 0, stream,
                         ws_.attn_o, ws_.rope_slide_freqs, ws_.d_positions, B_blk, NH, HD, RD, 1, 1);
      if (simulate_act_quant_) {
        const int n_blks = B_blk * (NH * HD / 32);
        hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                           stream, ws_.attn_o, n_blks);
      }
      gpu_detail::RunWoAGroupsGpu(ml.wo_a_groups, ml.d_wo_a_groups, ml.wo_a_exl3_k, g, B_blk, exact_mode, ws_.attn_o,
                                  ws_.q, ws_.exl3_part_attn, ws_.exl3_part_attn_cap, ws_.o_mid, stream);
      gpu_detail::RunDeviceLinear(ml.wo_b, ws_.o_mid, B_blk, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                  ws_.sub_out, stream, ws_.exl3_part_attn_cap);

      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(B_blk * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, B_blk, HC, H, 1, h_nxt);
      std::swap(h_cur, h_nxt);

      // FFN sub-block.
      gpu_detail::RunHcMixesAndPreNormGpu(h_cur, ml.hc_ffn_fn, ml.hc_ffn_scale, ml.hc_ffn_base, ws_.attn_pre,
                                          ml.ffn_norm, B_blk, HC, H, g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps,
                                          exact_mode, ws_.hc_part, ws_.hc_inv_rms, pm_nxt, ws_.ffn_post, ws_.ffn_comb,
                                          ws_.sub_in, stream);
      gpu_detail::RunDeviceMoeSublayer(ml.gate_proj, ml.gate_bias, nullptr, ml.d_experts, ml.experts,
                                       ml.all_experts_exl3, ml.all_experts_dense, ml.moe_widths,
                                       ml.shared_expert, w_->dspark.n_routed_experts, w_->dspark.topk,
                                       g.n_shared_experts > 0, g, gpu_detail::ScoringModeFromConfig(w_->cfg.scoring_func),
                                       ws_.sub_in, nullptr, B_blk, exact_mode, ws_, ws_.sub_out, stream);
      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(B_blk * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, B_blk, HC, H, 1, h_nxt);
      gpu_detail::CheckLaunch("DsparkHcPostFfn");
      std::swap(h_cur, h_nxt);
      std::swap(pm_cur, pm_nxt);
    }

    // Final collapse (ws_.collapsed holds pre_norm for confidence_head!) -> final_norm -> shared trunk head.
    hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur, pm_cur,
                       B_blk, HC, H, 1, ws_.collapsed);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, ws_.collapsed,
                       w_->dspark.final_norm, B_blk, H, g.rms_norm_eps, 1, ws_.normed);
    gpu_detail::CheckLaunch("DsparkFinalNorm");
    ProjectHead(0, screen_blocks ? k_cap : B_blk, exact_mode, stream, screen_blocks);

    // Zero-sync on-device sequential Markov bigram bias + argmax + confidence head (only k_cap steps needed!).
    HIP_OK(hipMemcpyAsync(ws_.dspark_draft_ids, ws_.d_token_ids, sizeof(int), hipMemcpyDeviceToDevice, stream));
    const int m_rank = g.dspark_markov_rank;
    for (int t = 0; t < k_cap; ++t) {
      float* row_logits = ws_.logits + static_cast<size_t>(t) * static_cast<size_t>(g.vocab_size);
      if (prefix) {
        const auto& d = w_->dspark;
        auto* input = ws_.dspark_conf_in + size_t(t) * (H + m_rank);
        auto* scores = ws_.dspark_conf_out;
        Dsv41ConcatMarkovConfKernel<<<1, 256, 0, stream>>>(ws_.collapsed + size_t(t) * H, d.markov_w1_f32,
            d.markov_w1_bf16, ws_.dspark_draft_ids + t, H, m_rank, input);
        gpu_detail::RunDeviceLinear(d.confidence_proj, input, 1, false, false, ws_.exl3_xh_post, ws_.exl3_part_a,
                                    scores + t, stream, ws_.exl3_part_a_cap);
        Dsv41SigmoidInplaceKernel<<<1, 64, 0, stream>>>(scores + t, 1);
        RunMarkovPrefix(input + H, d.markov_w2.weight_f16, row_logits, g.vocab_size, scores, t,
                         ws_.dspark_markov_bias, ws_.dspark_draft_ids + t + 1, stream);
        continue;
      }
      const float* bias_ptr = nullptr;
      const int* blocks = screen_blocks ? screen_.Blocks(t, screen_blocks) : nullptr;
      if (m_rank > 0 && (w_->dspark.markov_w1_f32 != nullptr || w_->dspark.markov_w1_bf16 != nullptr)) {
        hipLaunchKernelGGL(Dsv41GatherRowF32Kernel, dim3(1), dim3(256), 0, stream, w_->dspark.markov_w1_f32,
                           w_->dspark.markov_w1_bf16, ws_.dspark_draft_ids + t, m_rank, ws_.sub_in);
        gpu_detail::CheckLaunch("DsparkMarkovGather");
        const auto& w2 = w_->dspark.markov_w2;
        if (blocks && w2.IsDenseF16()) {
          // Only the retained 128-token blocks can win the draft argmax.
          hipLaunchKernelGGL((Dsv41DenseLinearF16TiledKernel<1, true>), dim3(screen_blocks * 16), dim3(256), 0,
                             stream, ws_.sub_in, w2.weight_f16, 1, m_rank, g.vocab_size, 0,
                             ws_.dspark_markov_bias, blocks);
          gpu_detail::CheckLaunch("DsparkBiasBlocks");
        } else {
          gpu_detail::RunDeviceLinear(w2, ws_.sub_in, 1, false, exact_mode, ws_.exl3_xh_post,
                                      ws_.exl3_part_a, ws_.dspark_markov_bias, stream, ws_.exl3_part_a_cap);
        }
        bias_ptr = ws_.dspark_markov_bias;
      }
      hipLaunchKernelGGL(Dsv41AddBiasArgmaxKernel, dim3(1), dim3(256), 0, stream, row_logits, bias_ptr, g.vocab_size,
                         ws_.dspark_draft_ids + t + 1, blocks, screen_blocks);
      gpu_detail::CheckLaunch("DsparkArgmax");
      if (w_->dspark.has_confidence) {
        hipLaunchKernelGGL(Dsv41ConcatMarkovConfKernel, dim3(1), dim3(256), 0, stream,
                           ws_.collapsed + static_cast<size_t>(t) * static_cast<size_t>(H), w_->dspark.markov_w1_f32,
                           w_->dspark.markov_w1_bf16, ws_.dspark_draft_ids + t, H, m_rank,
                           ws_.dspark_conf_in + static_cast<size_t>(t) * static_cast<size_t>(H + m_rank));
        gpu_detail::CheckLaunch("DsparkConfConcat");
      }
    }
    if (!prefix && w_->dspark.has_confidence) {
      gpu_detail::RunDeviceLinear(w_->dspark.confidence_proj, ws_.dspark_conf_in, k_cap, false, exact_mode,
                                  ws_.exl3_xh_post, ws_.exl3_part_a, ws_.dspark_conf_out, stream, ws_.exl3_part_a_cap);
      hipLaunchKernelGGL(Dsv41SigmoidInplaceKernel, dim3(static_cast<unsigned>((k_cap + 63) / 64)), dim3(64), 0, stream,
                         ws_.dspark_conf_out, k_cap);
      gpu_detail::CheckLaunch("DsparkConfSigmoid");
    }
  }

  // Layer 20 also produces global keys for the rows that have no decoder queries.
  void StoreKeys(const float* src, uint8_t* dst, int rows, int width, bool index, int first,
                 const int* positions, int ratio, hipStream_t stream, Dsv41KvPaging pg = {}) {
    if (simulate_act_quant_) {
      hipLaunchKernelGGL(Dsv41StoreFp4Kernel, dim3(rows), dim3(256), 0, stream, src, dst,
                         rows, width, index, first, positions, ratio, pg);
    } else if (pg.Paged()) {
      hipLaunchKernelGGL(Dsv41StoreBf16PagedKernel, dim3(rows), dim3(256), 0, stream, src, dst, rows, width, first,
                         positions, ratio, pg);
    } else {
      auto* bf = reinterpret_cast<uint16_t*>(dst) + (positions ? 0 : size_t(first) * width);
      hipLaunchKernelGGL(Dsv41F32ToBf16CopyKernel, dim3(rows), dim3(256), 0, stream, src, bf,
                         size_t(rows) * width, positions, ratio, width);
    }
    gpu_detail::CheckLaunch("StoreKeys");
  }

  int RunCompressedGpu(const Dsv41DeviceLayerWeights& dl, int start_pos, int seqlen, bool exact_mode,
                       Dsv41DeviceState& st, int& shared_kv_src_slot, int& shared_comp_k,
                       Dsv41VerifyRollback* rb, hipStream_t stream, int limit, bool keys_only) {
    const auto& cfg = w_->cfg;
    const auto& g = cfg.geom;
    const int HD = g.head_dim, RD = g.qk_rope_head_dim;
    const int ratio = dl.compress_ratio, end_pos = start_pos + seqlen;
    const int* positions = limit ? ws_.d_positions : nullptr;
    int compress_len = 0;
    if (ratio > 0) {
      if (prof_.enabled) prof_.StartGpu(stream);
      // Padded indexer blocks only read keys below each row's live length.
      compress_len = (limit ? limit : end_pos) / ratio;
      int first_new_group = start_pos / ratio;
      int n_new_groups = 0;

      if (dl.is_kv_source) {
        shared_kv_src_slot = cfg.KvSourceSlotIndex(dl.layer_id);
        if (ratio == 1) {
          n_new_groups = seqlen;
          first_new_group = start_pos;
          gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_attn,
                                      ws_.exl3_part_attn, ws_.comp_latents, stream, ws_.exl3_part_attn_cap);
          hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                             ws_.comp_latents, dl.compressor.norm_weight, seqlen, HD, g.rms_norm_eps, 1,
                             ws_.comp_latents);
        } else {
          gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, seqlen, false, exact_mode, ws_.exl3_xh_attn,
                                      ws_.exl3_part_attn, ws_.comp_kv_tmp, stream, ws_.exl3_part_attn_cap);
          gpu_detail::RunDeviceLinear(dl.compressor.wgate, ws_.sub_in, seqlen, false, exact_mode, ws_.exl3_xh_attn,
                                      ws_.exl3_part_attn, ws_.comp_sc_tmp, stream, ws_.exl3_part_attn_cap);
          float* kv_st = st.comp_kv_state[static_cast<size_t>(shared_kv_src_slot)];
          float* sc_st = st.comp_score_state[static_cast<size_t>(shared_kv_src_slot)];
          const size_t row_b = static_cast<size_t>(HD) * sizeof(float);
          const size_t st_b = static_cast<size_t>(ratio) * static_cast<size_t>(HD) * sizeof(float);
          // Complete groups are independent. Only a partial group or rollback
          // needs the intermediate state after each token.
          if (!rb && !limit && !exact_mode && seqlen > 8 && start_pos % ratio == 0 && seqlen % ratio == 0) {
            n_new_groups = seqlen / ratio;
            const size_t last = static_cast<size_t>(seqlen - ratio) * HD;
            HIP_OK(hipMemcpyAsync(kv_st, ws_.comp_kv_tmp + last, st_b, hipMemcpyDeviceToDevice, stream));
            HIP_OK(hipMemcpyAsync(sc_st, ws_.comp_sc_tmp + last, st_b, hipMemcpyDeviceToDevice, stream));
            hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(n_new_groups), dim3(256), 0, stream,
                               ws_.comp_kv_tmp, ws_.comp_sc_tmp, dl.compressor.norm_weight, n_new_groups, ratio,
                               HD, g.rms_norm_eps, 1, ws_.comp_latents);
            gpu_detail::CheckLaunch("CompressorPool");
          } else {
            for (int t = 0; t < seqlen; ++t) {
              const int pos = start_pos + t;
              const int slot = pos % ratio;
              HIP_OK(hipMemcpyAsync(kv_st + static_cast<size_t>(slot) * static_cast<size_t>(HD),
                                    ws_.comp_kv_tmp + static_cast<size_t>(t) * static_cast<size_t>(HD), row_b,
                                    hipMemcpyDeviceToDevice, stream));
              HIP_OK(hipMemcpyAsync(sc_st + static_cast<size_t>(slot) * static_cast<size_t>(HD),
                                    ws_.comp_sc_tmp + static_cast<size_t>(t) * static_cast<size_t>(HD), row_b,
                                    hipMemcpyDeviceToDevice, stream));
              if (rb != nullptr) {
                HIP_OK(hipMemcpyAsync(
                    rb->step_comp_kv[static_cast<size_t>(shared_kv_src_slot)] +
                        static_cast<size_t>(t) * static_cast<size_t>(ratio) * static_cast<size_t>(HD),
                    kv_st, st_b, hipMemcpyDeviceToDevice, stream));
                HIP_OK(hipMemcpyAsync(
                    rb->step_comp_sc[static_cast<size_t>(shared_kv_src_slot)] +
                        static_cast<size_t>(t) * static_cast<size_t>(ratio) * static_cast<size_t>(HD),
                    sc_st, st_b, hipMemcpyDeviceToDevice, stream));
              }
              if (((pos + 1) % ratio) == 0) {
                if (n_new_groups == 0) first_new_group = pos / ratio;
                hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(1), dim3(256), 0, stream, kv_st, sc_st,
                                   dl.compressor.norm_weight, 1, ratio, HD, g.rms_norm_eps, 1,
                                   ws_.comp_latents + static_cast<size_t>(n_new_groups) * static_cast<size_t>(HD));
                ++n_new_groups;
              }
            }
          }
        }
      }

      // Indexer runs BEFORE compressed KV RoPE + FP4 quant (needs pre-RoPE latent!).
      if (prof_.enabled) prof_.StopGpu(stream, prof_.comp_ms);
      if (dl.is_index_source) {
        if (compress_len == 0) {
          shared_comp_k = 0;
        } else {
          shared_comp_k = RunIndexerGpu(dl, first_new_group, n_new_groups, start_pos, seqlen, shared_kv_src_slot,
                                        exact_mode, st, stream, limit, keys_only);
        }
      }

      // Now rotate newly completed latents, FP4 g16 E4M3 quantize, and store in compress_kv cache.
      if (dl.is_kv_source && n_new_groups > 0) {
        if (prof_.enabled) prof_.StartGpu(stream);
        hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((n_new_groups + 255) / 256)), dim3(256), 0,
                           stream, ws_.d_comp_positions, n_new_groups, first_new_group * ratio, ratio, 0, positions);
        hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(128), 0, stream,
                           ws_.comp_latents, ws_.rope_comp_freqs, ws_.d_comp_positions, n_new_groups, 1, HD, RD, 0, 1);
        StoreKeys(ws_.comp_latents, st.compress_kv[shared_kv_src_slot], n_new_groups, HD,
                  false, first_new_group, positions, ratio, stream, st.CompPaging(shared_kv_src_slot));
        if (prof_.enabled) prof_.StopGpu(stream, prof_.comp_ms);
      }
    }
    return compress_len;
  }

  // Normalized query latents (ws_.qr) and window keys of one attention layer.
  template <class Layer>
  void RunQueryAndWindow(const Layer& l, int rows, bool exact_mode, float* kv, hipStream_t stream) {
    const auto& g = w_->cfg.geom;
    if (exact_mode || !gpu_detail::RunFusedPair(l.wq_a, l.wkv, ws_.sub_in, rows, ws_.exl3_part_attn, ws_.exl3_part_attn_cap,
                                                ws_.qr, kv, stream)) {
      gpu_detail::RunDeviceLinear(l.wq_a, ws_.sub_in, rows, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn, ws_.qr,
                                  stream, ws_.exl3_part_attn_cap);
      gpu_detail::RunDeviceLinear(l.wkv, ws_.sub_in, rows, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn, kv,
                                  stream, ws_.exl3_part_attn_cap);
    }
    hipLaunchKernelGGL(Dsv41RmsNormPairKernel, dim3(static_cast<unsigned>(rows), 2), dim3(256), 0, stream, ws_.qr, l.q_norm,
                       g.q_lora_rank, kv, l.kv_norm, g.head_dim, rows, g.rms_norm_eps);
    gpu_detail::CheckLaunch("QueryAndWindow");
  }

  void RunAttentionLayerGpu(const Dsv41DeviceLayerWeights& dl, int start_pos, int seqlen, bool exact_mode,
                            Dsv41DeviceState& st, int& shared_kv_src_slot, int& shared_comp_k,
                            Dsv41VerifyRollback* rb, hipStream_t stream, int limit, int history) {
    const int* positions = limit ? ws_.d_positions : nullptr;
    int* live_count = limit ? ws_.d_comp_positions : nullptr;
    const DeepseekV41Config& cfg = w_->cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    const int H = g.hidden_size;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int ratio = dl.compress_ratio;
    const double* rope_freqs = (ratio > 0) ? ws_.rope_comp_freqs : ws_.rope_slide_freqs;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Q-LoRA down projection and window KV projection + RoPE + window ring update across all seqlen rows.
    //    wq_b -> RoPE -> SparseAttn -> InvRoPE -> wo_a runs in strips of ws_.attn_strip_rows (<= 2048) below so
    //    ws_.q and ws_.attn_o halve at T=4096 while keeping PHASE_ATTN <= PHASE_MOE.
    if (prof_.enabled) prof_.StartGpu(stream);
    RunQueryAndWindow(dl, seqlen, exact_mode, ws_.cur_win_kv, stream);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen)), dim3(128), 0, stream,
                       ws_.cur_win_kv, rope_freqs, ws_.d_positions, seqlen, 1, HD, RD, 0, 1);
    // Read the old prefix before the chunk overwrites it. Single-token
    // attention uses physical ring order, as in the reference implementation.
    auto* ring = st.window_kv[dl.layer_id];
    const int win_mode = !limit && history == 0 ? 0 : seqlen == 1 && history == start_pos ? 1 : 2;
    const int prev_len = limit ? W : std::min(history, W);
    const int win_bank_len = win_mode == 0 ? seqlen : win_mode == 1 ? W : prev_len + seqlen;
    const int win_k = win_mode == 1 || limit ? W : std::min(history + seqlen, W);
    const float* win_bank_ptr = win_mode == 0 ? ws_.cur_win_kv : ws_.kv_bank;
    if (win_mode == 2 && prev_len > 0) {
      hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(prev_len), dim3(256), 0, stream, ring,
                         start_pos, prev_len, W, HD, ws_.kv_bank, st.native, positions);
    }
    auto* steps = rb && seqlen > W ? rb->step_win_write[dl.layer_id] : nullptr;
    hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(seqlen), dim3(256), 0, stream, ws_.cur_win_kv,
                       start_pos, seqlen, W, HD, ring, st.native, positions, steps);
    if (win_mode == 1) {
      hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(W), dim3(256), 0, stream, ring,
                         W, W, W, HD, ws_.kv_bank, st.native, nullptr);
    } else if (win_mode == 2) {
      HIP_OK(hipMemcpyAsync(ws_.kv_bank + size_t(prev_len) * HD, ws_.cur_win_kv,
                            size_t(seqlen) * HD * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
    gpu_detail::CheckLaunch("WindowRing");

    // 2. Compressed KV + Two-Level Sparse Indexer (when ratio > 0).
    if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_qkv_ms);
    const int compress_len = RunCompressedGpu(dl, start_pos, seqlen, exact_mode, st, shared_kv_src_slot,
                                              shared_comp_k, rb, stream, limit, /*keys_only=*/false);

    // 3. Zero-sync on-device attn_idxs build across all seqlen rows, then strip-chunked wq_b -> Attn -> wo_a.
    if (prof_.enabled) prof_.StartGpu(stream);
    const int comp_k = (ratio > 0 && compress_len > 0) ? shared_comp_k : 0;
    const int n_topk_total = win_k + comp_k;
    hipLaunchKernelGGL(Dsv41BuildAttnIdxsKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                       (comp_k > 0) ? ws_.shared_topk_raw : nullptr, std::max(1, g.index_topk), seqlen, history, W,
                       win_mode, win_k, win_bank_len, comp_k, ws_.attn_idxs, positions, ratio, live_count);
    gpu_detail::CheckLaunch("BuildAttnIdxs");

    const Dsv41KvBank comp_bank = (ratio > 0 && compress_len > 0)
        ? Dsv41KvBank(st.compress_kv[shared_kv_src_slot], st.native, st.CompPaging(shared_kv_src_slot))
        : Dsv41KvBank(nullptr, st.native);
    const bool flash = !exact_mode && HD == 512 && (NH % 16) == 0;
    constexpr int max_split_keys = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;
    const int strip_cap = std::max(1, ws_.attn_strip_rows);
    const bool use_flash32 = flash && NH % 32 == 0 && seqlen >= 6 && n_topk_total >= 256 &&
                             n_topk_total <= max_split_keys;
    const bool stage = use_flash32 && !limit && seqlen >= 32 && compress_len <= seqlen * 128;
    const bool can_hoist_stage = stage &&
        gpu_detail::CanHoistPrefillKeys(dl, g, seqlen, strip_cap, ws_.exl3_xh_attn != nullptr);
    const auto hoisted_bank =
        can_hoist_stage
            ? gpu_detail::StagePrefillKeys(comp_bank, compress_len, ws_.exl3_part_attn, ws_.exl3_part_attn_cap, stream)
            : comp_bank;
    if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_core_ms);

    const int OT = g.OTotalRank();
    for (int s0 = 0; s0 < seqlen; s0 += strip_cap) {
      const int sc = std::min(strip_cap, seqlen - s0);
      const int* strip_pos = ws_.d_positions + s0;
      const int* strip_idxs = ws_.attn_idxs + static_cast<size_t>(s0) * static_cast<size_t>(n_topk_total);

      if (prof_.enabled) prof_.StartGpu(stream);
      gpu_detail::RunDeviceLinear(dl.wq_b, ws_.qr + static_cast<size_t>(s0) * static_cast<size_t>(QL), sc, true,
                                  exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn, ws_.q, stream,
                                  ws_.exl3_part_attn_cap);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(sc * NH)), dim3(128), 0, stream, ws_.q,
                         rope_freqs, strip_pos, sc, NH, HD, RD, 0, 1);
      if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_qkv_ms);

      if (prof_.enabled) prof_.StartGpu(stream);
      // Between wq_b and wo_a, exl3_part_attn holds SplitAttention scratch or staged compressed keys.
      if (flash && seqlen == 1 && n_topk_total >= 256 && n_topk_total <= max_split_keys && NH <= 64 &&
          gpu_detail::SplitAttentionFloats(sc, NH, n_topk_total) <= ws_.exl3_part_attn_cap) {
        gpu_detail::RunSplitAttention(ws_.q, win_bank_ptr, win_bank_len, comp_bank, dl.attn_sink, strip_idxs, sc, NH,
                                      n_topk_total, attn_scale, ws_.exl3_part_attn, ws_.attn_o, stream, live_count);
      } else if (use_flash32) {
        const auto bank =
            can_hoist_stage
                ? hoisted_bank
                : (stage ? gpu_detail::StagePrefillKeys(comp_bank, compress_len, ws_.exl3_part_attn,
                                                        ws_.exl3_part_attn_cap, stream)
                         : comp_bank);
        auto launch = [&]<bool Prefill, bool Expanded>() {
          hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, Prefill, Expanded>), dim3(NH / 32, sc), dim3(512), 0,
                             stream, ws_.q, win_bank_ptr, win_bank_len, bank, dl.attn_sink, strip_idxs, sc, NH, HD,
                             n_topk_total, attn_scale, 1, ws_.attn_o, live_count);
        };
        if (seqlen <= 8) launch.template operator()<false, false>();
        else if (gpu_detail::UseExpandedPrefillKeys(bank)) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
        gpu_detail::CheckLaunch("Flash32");
      } else if (flash) {
        hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>,
                           dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(sc)), dim3(256), 0, stream,
                           ws_.q, win_bank_ptr, win_bank_len, comp_bank, dl.attn_sink, strip_idxs, sc, NH, HD,
                           n_topk_total, attn_scale, 1, ws_.attn_o, live_count);
        gpu_detail::CheckLaunch("SparseAttnSplitWmma");
      } else {
        hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(sc * NH)), dim3(256), 0, stream,
                           ws_.q, win_bank_ptr, win_bank_len, comp_bank, dl.attn_sink, strip_idxs, sc, NH, HD,
                           n_topk_total, attn_scale, 1, ws_.attn_o, live_count);
        gpu_detail::CheckLaunch("SparseAttnSplit");
      }

      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(sc * NH)), dim3(128), 0, stream,
                         ws_.attn_o, rope_freqs, strip_pos, sc, NH, HD, RD, 1, 1);
      gpu_detail::CheckLaunch("AttnInvRope");
      if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_core_ms);

      if (prof_.enabled) prof_.StartGpu(stream);
      gpu_detail::RunWoAGroupsGpu(dl.wo_a_groups, dl.d_wo_a_groups, dl.wo_a_exl3_k, g, sc, exact_mode, ws_.attn_o,
                                  ws_.q, ws_.exl3_part_attn, ws_.exl3_part_attn_cap,
                                  ws_.o_mid + static_cast<size_t>(s0) * static_cast<size_t>(OT), stream,
                                  simulate_act_quant_);
      if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_out_ms);
    }

    if (prof_.enabled) prof_.StartGpu(stream);
    gpu_detail::RunDeviceLinear(dl.wo_b, ws_.o_mid, seqlen, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                ws_.sub_out, stream, ws_.exl3_part_attn_cap);
    if (prof_.enabled) prof_.StopGpu(stream, prof_.attn_out_ms);
  }

  struct IdxChunkPlan {
    int chunk_rows = 1;
    int score_stride = 0;
    int mask_stride = 0;
    int bscore_stride = 0;
  };

  IdxChunkPlan PlanIndexerStrides(int ec, int nb, bool cand_src, bool use_c, int block_size) const {
    const size_t idx_rows = static_cast<size_t>(std::max(1, ws_.idx_score_rows));
    const size_t scores_cap = idx_rows * static_cast<size_t>(std::max(1, ws_.max_comp_len));
    const size_t cbs = static_cast<size_t>(std::max(1, block_size));
    const size_t max_cblocks = (static_cast<size_t>(std::max(1, ws_.max_comp_len)) + cbs - 1u) / cbs;
    const size_t bscores_cap = idx_rows * max_cblocks;
    // Preserve chunk_rows >= min(idx_score_rows, 8) so UseIu4Index stays active at 1M context.
    const size_t min_rc = std::min<size_t>(idx_rows, 8u);

    int s_st = Dsv41PadRowStrideElems(ec, sizeof(float));
    if (s_st <= 0 || scores_cap / static_cast<size_t>(s_st) < min_rc) s_st = ec;
    int m_st = use_c ? Dsv41PadRowStrideElems(ec, sizeof(uint8_t)) : ec;
    if (m_st <= 0 || scores_cap / static_cast<size_t>(m_st) < min_rc) m_st = ec;
    int b_st = cand_src ? Dsv41PadRowStrideElems(nb, sizeof(float)) : nb;
    if (cand_src && (b_st <= 0 || bscores_cap / static_cast<size_t>(b_st) < min_rc)) b_st = nb;

    size_t chunk = idx_rows;
    if (s_st > 0) chunk = std::min<size_t>(chunk, scores_cap / static_cast<size_t>(s_st));
    if (use_c && m_st > 0) chunk = std::min<size_t>(chunk, scores_cap / static_cast<size_t>(m_st));
    if (cand_src && b_st > 0) chunk = std::min<size_t>(chunk, bscores_cap / static_cast<size_t>(b_st));
    return {static_cast<int>(std::max<size_t>(1u, chunk)), s_st, m_st, b_st};
  }

  int RunIndexerGpu(const Dsv41DeviceLayerWeights& dl, int first_new_group, int n_new_groups, int start_pos,
                    int seqlen, int kv_src_slot, bool exact_mode, Dsv41DeviceState& st, hipStream_t stream, int limit,
                    bool keys_only) {
    const int* positions = limit ? ws_.d_positions : nullptr;
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int ratio = dl.compress_ratio;
    const int IHD = g.index_head_dim;
    const int INH = g.index_n_heads;
    const int RD = g.qk_rope_head_dim;
    const int end_pos = start_pos + seqlen;
    const int end_comp = (limit ? limit : end_pos) / ratio;
    const bool is_cand_src = (dl.layer_id == g.candidate_source_layer_id);
    const bool uses_cand = (g.candidate_source_layer_id >= 0 && g.candidate_source_layer_id < dl.layer_id);

    // 1. Append new index keys if this layer owns k_cache.
    if (prof_.enabled) prof_.StartGpu(stream);
    if (dl.indexer.owns_k && n_new_groups > 0) {
      gpu_detail::RunDeviceLinear(dl.indexer.wk, ws_.comp_latents, n_new_groups, true, exact_mode, ws_.exl3_xh_attn,
                                  ws_.exl3_part_attn, ws_.idx_k_tmp, stream, ws_.exl3_part_attn_cap);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(256), 0, stream,
                         ws_.idx_k_tmp, dl.indexer.k_norm, n_new_groups, IHD, g.rms_norm_eps, 1, ws_.idx_k_tmp);
      hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((n_new_groups + 255) / 256)), dim3(256), 0,
                         stream, ws_.d_comp_positions, n_new_groups, first_new_group * ratio, ratio, 0, positions);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(128), 0, stream,
                         ws_.idx_k_tmp, ws_.rope_comp_freqs, ws_.d_comp_positions, n_new_groups, 1, IHD, RD, 0, 1);
      StoreKeys(ws_.idx_k_tmp, st.index_k[kv_src_slot], n_new_groups, IHD,
                true, first_new_group, positions, ratio, stream, st.IndexPaging(kv_src_slot));
    }

    if (keys_only) {
      if (prof_.enabled) prof_.StopGpu(stream, prof_.idx_gpu_ms);
      return 0;
    }

    // 2. Project indexer queries & head weights, apply RoPE + FP4 g32 UE8M0 quant.
    gpu_detail::RunDeviceLinear(dl.indexer.wq_b, ws_.qr, seqlen, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                ws_.idx_q, stream, ws_.exl3_part_attn_cap);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen * INH)), dim3(128), 0, stream,
                       ws_.idx_q, ws_.rope_comp_freqs, ws_.d_positions, seqlen, INH, IHD, RD, 0, 1);
    gpu_detail::CheckLaunch("IndexerQRope");
    if (simulate_act_quant_) {
      const int total_el = seqlen * INH * IHD;
      const int n_waves = (total_el + 31) / 32;
      hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>((n_waves + 7) / 8)), dim3(256), 0, stream,
                         ws_.idx_q, total_el, 32, /*scale_e4m3=*/0);
      gpu_detail::CheckLaunch("IndexerQFp4");
    }
    gpu_detail::RunDeviceLinear(dl.indexer.weights_proj, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_attn,
                                ws_.exl3_part_attn, ws_.idx_head_w, stream, ws_.exl3_part_attn_cap);

    hipLaunchKernelGGL(Dsv41SetSeqIntsKernel, dim3(static_cast<unsigned>((seqlen + 255) / 256)), dim3(256), 0, stream,
                       ws_.d_comp_lens, seqlen, start_pos, ratio, 1, positions);
    gpu_detail::CheckLaunch("SetCompLens");

    const float w_scale = (1.0f / std::sqrt(static_cast<float>(IHD))) * (1.0f / std::sqrt(static_cast<float>(INH)));
    const int topk = std::min(g.index_topk, end_comp);
    const int num_blocks = is_cand_src
                               ? static_cast<int>((static_cast<size_t>(end_comp) +
                                                   static_cast<size_t>(g.candidate_block_size) - 1u) /
                                                  static_cast<size_t>(g.candidate_block_size))
                               : 0;
    const int kb = is_cand_src ? std::min(g.candidate_topk_blocks, num_blocks) : 0;

    const IdxChunkPlan idx_plan = PlanIndexerStrides(end_comp, num_blocks, is_cand_src, uses_cand, g.candidate_block_size);

    // Zero-sync on-GPU scoring + radix top-K + candidate block expansion across bounded, bank-staggered score chunks!
    const int cand_stride = std::max(1, g.candidate_topk_blocks);
    const int cand_num_blocks =
        (g.candidate_block_size > 0) ? ((end_comp + g.candidate_block_size - 1) / g.candidate_block_size) : 0;
    const int max_cand_blocks = std::min(g.candidate_topk_blocks, cand_num_blocks);
    const bool use_cand_only =
        uses_cand && !is_cand_src && INH == 32 && IHD == 128 && g.candidate_block_size == 8 &&
        max_cand_blocks > 0 && (max_cand_blocks * 16) <= end_comp;
    const int max_rc_layout = std::min(idx_plan.chunk_rows, seqlen);
    bool iu4_keys_packed = false;
    bool byte_keys_packed = false;
    const Dsv41KvBank keys(st.index_k[kv_src_slot], st.native, st.IndexPaging(kv_src_slot));

    for (int r0 = 0; r0 < seqlen; r0 += idx_plan.chunk_rows) {
      const int rc = std::min(idx_plan.chunk_rows, seqlen - r0);
      const auto* queries = ws_.idx_q + static_cast<size_t>(r0) * INH * IHD;
      const auto* weights = ws_.idx_head_w + static_cast<size_t>(r0) * INH;

      // Level-2 consumer layers (24/28/32/36): score ONLY candidate blocks from layer 20 (abs-2 Rank 3).
      if (use_cand_only) {
        const int max_cand_keys = max_cand_blocks * 8;
        int c_stride = Dsv41PadRowStrideElems(max_cand_keys, sizeof(float));
        const size_t scores_cap =
            static_cast<size_t>(idx_plan.chunk_rows) * static_cast<size_t>(idx_plan.score_stride);
        if (c_stride <= 0 || static_cast<size_t>(rc) * static_cast<size_t>(c_stride) > scores_cap) {
          c_stride = max_cand_keys;
        }
        const bool want_iu4_cand =
            !exact_mode && simulate_act_quant_ && seqlen >= 16 && rc >= 8 && end_comp >= 128 &&
            Iu4CandIndexFloats(rc, end_comp, max_cand_blocks) <= ws_.exl3_part_attn_cap;
        if (want_iu4_cand) {
          RunIu4CandIndex(queries, weights, keys, ws_.d_comp_lens + r0, ws_.shared_cand_blocks,
                          ws_.shared_cand_counts, cand_stride, r0, rc, max_cand_blocks, end_comp, w_scale,
                          ws_.exl3_part_attn, ws_.idx_scores, c_stride, stream);
        } else {
          const unsigned y_blks = ClampGridDimY(static_cast<size_t>(max_cand_blocks));
          hipLaunchKernelGGL(Dsv41CandTiledIndexKernel, dim3(static_cast<unsigned>(rc), y_blks), dim3(256), 0, stream,
                             queries, weights, keys, ws_.d_comp_lens + r0, ws_.shared_cand_blocks,
                             ws_.shared_cand_counts, cand_stride, r0, rc, max_cand_blocks, end_comp, w_scale,
                             ws_.idx_scores, c_stride);
          gpu_detail::CheckLaunch("CandTiledIndex");
        }
        hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.idx_scores, ws_.d_comp_lens + r0, ws_.shared_cand_blocks, ws_.shared_cand_counts,
                           cand_stride, g.candidate_block_size, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                           ws_.shared_topk_raw, c_stride, /*gather_from_full=*/0);
        gpu_detail::CheckLaunch("RadixCandOnlyTopK");
        continue;
      }

      const bool use_iu4_path =
          !exact_mode && simulate_act_quant_ && INH == 32 && IHD == 128 &&
          UseIu4Index(seqlen, rc, end_comp, ws_.exl3_part_attn_cap);
      const bool use_byte_path =
          !use_iu4_path && !exact_mode && simulate_act_quant_ && INH == 32 && IHD == 128 &&
          gpu_detail::UseByteIndex(seqlen, rc, end_comp, ws_.exl3_part_attn_cap);

      const uint8_t* d_cand_ptr = nullptr;
      if (uses_cand) {
        hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.shared_cand_blocks, ws_.shared_cand_counts, cand_stride, r0,
                           rc, end_comp, g.candidate_block_size, ws_.cand_mask, idx_plan.mask_stride);
        gpu_detail::CheckLaunch("ExpandCandMask");
        d_cand_ptr = ws_.cand_mask;
      }

      // The PHASE_ATTN partial buffer (280 MiB at T >= 2048) is free after projecting the head weights.
      // Default prefill uses the orthonormal Wht128 INT4 WMMA indexer (32 keys/wave, 68.52 MiB at 1M);
      // CRUCIBLE_EXACT=1 keeps exact FP32 scoring.
      if (use_iu4_path) {
        const bool can_reuse_keys = Iu4IndexFloats(max_rc_layout, end_comp) <= ws_.exl3_part_attn_cap;
        RunIu4Index(queries, weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, w_scale,
                    ws_.exl3_part_attn, ws_.idx_scores, stream, idx_plan.score_stride, idx_plan.mask_stride,
                    ws_.exl3_part_attn_cap, !(can_reuse_keys && iu4_keys_packed),
                    can_reuse_keys ? max_rc_layout : rc);
        if (can_reuse_keys) iu4_keys_packed = true;
      } else if (use_byte_path) {
        const bool can_reuse_keys = gpu_detail::ByteIndexFloats(max_rc_layout, end_comp) <= ws_.exl3_part_attn_cap;
        gpu_detail::RunByteIndex(queries, weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp,
                                 w_scale, ws_.exl3_part_attn, ws_.idx_scores, stream,
                                 idx_plan.score_stride, idx_plan.mask_stride, ws_.exl3_part_attn_cap,
                                 !(can_reuse_keys && byte_keys_packed), can_reuse_keys ? max_rc_layout : rc);
        if (can_reuse_keys) byte_keys_packed = true;
      } else if (INH == 32 && IHD == 128 && (rc > 1 || end_comp >= 2048)) {
        const unsigned x_grps = static_cast<unsigned>((rc + 7) / 8);
        const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(end_comp) + 7u) / 8u);
        hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3(x_grps, y_tiles), dim3(256), 0, stream,
                           queries, weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, w_scale,
                           ws_.idx_scores, idx_plan.score_stride, idx_plan.mask_stride);
      } else {
        hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(end_comp, rc), dim3(256), 0, stream, queries, weights,
                           keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, INH, IHD, w_scale, ws_.idx_scores,
                           idx_plan.score_stride, idx_plan.mask_stride);
      }
      gpu_detail::CheckLaunch("IndexerScore");

      if (is_cand_src) {
        const unsigned gx = static_cast<unsigned>((num_blocks + 255) / 256);
        hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.idx_scores, ws_.d_comp_lens + r0, rc, end_comp, g.candidate_block_size,
                           ws_.cand_bscores, idx_plan.score_stride, idx_plan.bscore_stride);
        gpu_detail::CheckLaunch("CandidateBlockMax");
        hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.cand_bscores, nullptr, r0, rc, num_blocks, kb, cand_stride,
                           /*is_cand_blocks=*/1, ws_.shared_cand_blocks, ws_.shared_cand_counts,
                           idx_plan.bscore_stride);
        gpu_detail::CheckLaunch("RadixCandTopK");
        if (kb > topk && g.candidate_block_size > 0 && (kb * g.candidate_block_size) < end_comp) {
          hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                             ws_.idx_scores, ws_.d_comp_lens + r0, ws_.shared_cand_blocks, ws_.shared_cand_counts,
                             cand_stride, g.candidate_block_size, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                             ws_.shared_topk_raw, idx_plan.score_stride, /*gather_from_full=*/1);
          gpu_detail::CheckLaunch("RadixIdxCandGatherTopK");
          continue;
        }
      }

      hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                         ws_.idx_scores, ws_.d_comp_lens + r0, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                         /*is_cand_blocks=*/0, ws_.shared_topk_raw, nullptr, idx_plan.score_stride);
      gpu_detail::CheckLaunch("RadixIdxTopK");
    }
    if (prof_.enabled) prof_.StopGpu(stream, prof_.idx_gpu_ms);
    return topk;
  }

  void RunBatchedCompressedGpu(const Dsv41DeviceLayerWeights& dl, const std::vector<Dsv41GpuBatchSlot>& slots, int C,
                               const int* row_off, const int* row_cnt, const int* start_pos, int total_rows,
                               bool exact_mode, int& shared_kv_src_slot, int* shared_comp_k, hipStream_t stream) {
    const auto& cfg = w_->cfg;
    const auto& g = cfg.geom;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int ratio = dl.compress_ratio;
    if (ratio <= 0) return;

    int total_new_groups = 0;
    Dsv41BatchedCompStepArgs cargs = {};
    Dsv41BatchedStoreKeyArgs sk_kv = {};
    Dsv41BatchedStoreKeyArgs sk_idx = {};
    std::vector<int> comp_positions;
    comp_positions.reserve(static_cast<size_t>(total_rows));

    if (dl.is_kv_source) {
      shared_kv_src_slot = cfg.KvSourceSlotIndex(dl.layer_id);
      for (int b = 0; b < C; ++b) {
        const auto& s = slots[static_cast<size_t>(b)];
        Dsv41DeviceState& st = *s.state;
        sk_kv.dst_base[b] = st.compress_kv[static_cast<size_t>(shared_kv_src_slot)];
        sk_idx.dst_base[b] = st.index_k[static_cast<size_t>(shared_kv_src_slot)];
        sk_kv.dst_pg[b] = st.CompPaging(shared_kv_src_slot);
        sk_idx.dst_pg[b] = st.IndexPaging(shared_kv_src_slot);
        cargs.start_pos[b] = start_pos[b];
        cargs.row_off[b] = row_off[b];
        cargs.row_cnt[b] = row_cnt[b];
        cargs.grp_off[b] = total_new_groups;
        if (ratio > 1) {
          cargs.kv_st[b] = st.comp_kv_state[static_cast<size_t>(shared_kv_src_slot)];
          cargs.sc_st[b] = st.comp_score_state[static_cast<size_t>(shared_kv_src_slot)];
          cargs.step_kv[b] = s.rb ? s.rb->step_comp_kv[static_cast<size_t>(shared_kv_src_slot)] : nullptr;
          cargs.step_sc[b] = s.rb ? s.rb->step_comp_sc[static_cast<size_t>(shared_kv_src_slot)] : nullptr;
        }
        for (int t = 0; t < row_cnt[b]; ++t) {
          const int pos = start_pos[b] + t;
          if (((pos + 1) % ratio) == 0) {
            const int g_idx = pos / ratio;
            sk_kv.grp_slot[total_new_groups] = static_cast<uint8_t>(b);
            sk_kv.grp_idx[total_new_groups] = g_idx;
            sk_idx.grp_slot[total_new_groups] = static_cast<uint8_t>(b);
            sk_idx.grp_idx[total_new_groups] = g_idx;
            comp_positions.push_back(g_idx * ratio);
            ++total_new_groups;
          }
        }
      }
      if (ratio == 1) {
        gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, total_rows, true, exact_mode, ws_.exl3_xh_attn,
                                    ws_.exl3_part_attn, ws_.comp_latents, stream, ws_.exl3_part_attn_cap);
        hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                           ws_.comp_latents, dl.compressor.norm_weight, total_rows, HD, g.rms_norm_eps, 1,
                           ws_.comp_latents);
        gpu_detail::CheckLaunch("BatchedCompNormR1");
      } else {
        gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, total_rows, false, exact_mode, ws_.exl3_xh_attn,
                                    ws_.exl3_part_attn, ws_.comp_kv_tmp, stream, ws_.exl3_part_attn_cap);
        gpu_detail::RunDeviceLinear(dl.compressor.wgate, ws_.sub_in, total_rows, false, exact_mode, ws_.exl3_xh_attn,
                                    ws_.exl3_part_attn, ws_.comp_sc_tmp, stream, ws_.exl3_part_attn_cap);
        hipLaunchKernelGGL(Dsv41BatchedCompressorStepKernel, dim3(static_cast<unsigned>(C)), dim3(256), 0, stream,
                           ws_.comp_kv_tmp, ws_.comp_sc_tmp, dl.compressor.norm_weight, cargs, C, ratio, HD,
                           g.rms_norm_eps, 1, ws_.comp_latents);
        gpu_detail::CheckLaunch("BatchedCompStep");
      }
      if (total_new_groups > 0) {
        const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_, stream);
        HIP_OK(hipMemcpyWithStream(ws_.d_comp_positions, comp_positions.data(),
                                   static_cast<size_t>(total_new_groups) * sizeof(int), hipMemcpyHostToDevice, stream));
      }
    }

    if (dl.is_index_source) {
      RunBatchedIndexerGpu(dl, slots, C, row_off, row_cnt, start_pos, total_rows, total_new_groups, sk_idx,
                           shared_kv_src_slot, exact_mode, shared_comp_k, stream);
    }

    if (dl.is_kv_source && total_new_groups > 0) {
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_new_groups)), dim3(128), 0, stream,
                         ws_.comp_latents, ws_.rope_comp_freqs, ws_.d_comp_positions, total_new_groups, 1, HD, RD, 0, 1);
      hipLaunchKernelGGL(Dsv41BatchedStoreKeysKernel, dim3(static_cast<unsigned>(total_new_groups)), dim3(256), 0,
                         stream, ws_.comp_latents, sk_kv, total_new_groups, HD, /*index=*/false, simulate_act_quant_);
      gpu_detail::CheckLaunch("BatchedStoreCompKv");
    }
  }

  void RunBatchedIndexerGpu(const Dsv41DeviceLayerWeights& dl, const std::vector<Dsv41GpuBatchSlot>& slots, int C,
                            const int* row_off, const int* row_cnt, const int* start_pos, int total_rows,
                            int total_new_groups, const Dsv41BatchedStoreKeyArgs& sk_idx, int kv_src_slot,
                            bool exact_mode, int* shared_comp_k, hipStream_t stream) {
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int ratio = dl.compress_ratio;
    const int IHD = g.index_head_dim;
    const int INH = g.index_n_heads;
    const int RD = g.qk_rope_head_dim;
    const bool is_cand_src = (dl.layer_id == g.candidate_source_layer_id);
    const bool uses_cand = (g.candidate_source_layer_id >= 0 && g.candidate_source_layer_id < dl.layer_id);

    // 1. Append new index keys for all completed groups across all C slots in one pass.
    if (dl.indexer.owns_k && total_new_groups > 0) {
      gpu_detail::RunDeviceLinear(dl.indexer.wk, ws_.comp_latents, total_new_groups, true, exact_mode, ws_.exl3_xh_attn,
                                  ws_.exl3_part_attn, ws_.idx_k_tmp, stream, ws_.exl3_part_attn_cap);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(total_new_groups)), dim3(256), 0, stream,
                         ws_.idx_k_tmp, dl.indexer.k_norm, total_new_groups, IHD, g.rms_norm_eps, 1, ws_.idx_k_tmp);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_new_groups)), dim3(128), 0, stream,
                         ws_.idx_k_tmp, ws_.rope_comp_freqs, ws_.d_comp_positions, total_new_groups, 1, IHD, RD, 0, 1);
      hipLaunchKernelGGL(Dsv41BatchedStoreKeysKernel, dim3(static_cast<unsigned>(total_new_groups)), dim3(256), 0,
                         stream, ws_.idx_k_tmp, sk_idx, total_new_groups, IHD, /*index=*/true, simulate_act_quant_);
      gpu_detail::CheckLaunch("BatchedStoreIdxK");
    }

    // Check if any slot has compressed keys to index.
    bool any_comp = false;
    for (int b = 0; b < C; ++b) {
      if ((start_pos[b] + row_cnt[b]) / ratio > 0) any_comp = true;
    }
    if (!any_comp) {
      for (int b = 0; b < C; ++b) shared_comp_k[b] = 0;
      return;
    }

    // 2. Shared indexer query & head-weight projections across all total_rows.
    gpu_detail::RunDeviceLinear(dl.indexer.wq_b, ws_.qr, total_rows, true, exact_mode, ws_.exl3_xh_attn,
                                ws_.exl3_part_attn, ws_.idx_q, stream, ws_.exl3_part_attn_cap);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows * INH)), dim3(128), 0, stream,
                       ws_.idx_q, ws_.rope_comp_freqs, ws_.d_positions, total_rows, INH, IHD, RD, 0, 1);
    gpu_detail::CheckLaunch("BatchedIdxQRope");
    if (simulate_act_quant_) {
      const int total_el = total_rows * INH * IHD;
      const int n_waves = (total_el + 31) / 32;
      hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>((n_waves + 7) / 8)), dim3(256), 0, stream,
                         ws_.idx_q, total_el, 32, /*scale_e4m3=*/0);
      gpu_detail::CheckLaunch("BatchedIdxQFp4");
    }
    gpu_detail::RunDeviceLinear(dl.indexer.weights_proj, ws_.sub_in, total_rows, true, exact_mode, ws_.exl3_xh_attn,
                                ws_.exl3_part_attn, ws_.idx_head_w, stream, ws_.exl3_part_attn_cap);

    std::vector<int> comp_lens(static_cast<size_t>(total_rows));
    for (int b = 0; b < C; ++b) {
      for (int t = 0; t < row_cnt[b]; ++t) {
        comp_lens[static_cast<size_t>(row_off[b] + t)] = (start_pos[b] + t + 1) / ratio;
      }
    }
    {
      const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_, stream);
      HIP_OK(hipMemcpyWithStream(ws_.d_comp_lens, comp_lens.data(), static_cast<size_t>(total_rows) * sizeof(int),
                                 hipMemcpyHostToDevice, stream));
    }

    // 3. Per-slot zero-waste scoring & radix top-K (exact match to solo C=1 on every slot's own end_comp).
    const float w_scale = (1.0f / std::sqrt(static_cast<float>(IHD))) * (1.0f / std::sqrt(static_cast<float>(INH)));
    for (int b = 0; b < C; ++b) {
      const int end_comp = (start_pos[b] + row_cnt[b]) / ratio;
      if (end_comp <= 0) {
        shared_comp_k[b] = 0;
        continue;
      }
      const int topk = std::min(g.index_topk, end_comp);
      shared_comp_k[b] = topk;
      const int num_blocks = is_cand_src
                                 ? static_cast<int>((static_cast<size_t>(end_comp) +
                                                     static_cast<size_t>(g.candidate_block_size) - 1u) /
                                                    static_cast<size_t>(g.candidate_block_size))
                                 : 0;
      const int kb = is_cand_src ? std::min(g.candidate_topk_blocks, num_blocks) : 0;
      const Dsv41KvBank keys(slots[static_cast<size_t>(b)].state->index_k[static_cast<size_t>(kv_src_slot)],
                             simulate_act_quant_, slots[static_cast<size_t>(b)].state->IndexPaging(kv_src_slot));

      const IdxChunkPlan bplan = PlanIndexerStrides(end_comp, num_blocks, is_cand_src, uses_cand, g.candidate_block_size);
      const int chunk_rows = bplan.chunk_rows;
      const int s_st = bplan.score_stride;
      const int m_st = bplan.mask_stride;
      const int b_st = bplan.bscore_stride;

      const int cand_stride = std::max(1, g.candidate_topk_blocks);
      const int cand_num_blocks =
          (g.candidate_block_size > 0) ? ((end_comp + g.candidate_block_size - 1) / g.candidate_block_size) : 0;
      const int max_cand_blocks = std::min(g.candidate_topk_blocks, cand_num_blocks);
      const bool use_cand_only =
          uses_cand && !is_cand_src && INH == 32 && IHD == 128 && g.candidate_block_size == 8 &&
          max_cand_blocks > 0 && (max_cand_blocks * 16) <= end_comp;
      const int max_rc_layout = std::min(chunk_rows, row_cnt[b]);
      bool iu4_keys_packed = false;
      bool byte_keys_packed = false;

      for (int r_loc = 0; r_loc < row_cnt[b]; r_loc += chunk_rows) {
        const int r0 = row_off[b] + r_loc;
        const int rc = std::min(chunk_rows, row_cnt[b] - r_loc);
        const auto* queries = ws_.idx_q + static_cast<size_t>(r0) * static_cast<size_t>(INH * IHD);
        const auto* weights = ws_.idx_head_w + static_cast<size_t>(r0) * static_cast<size_t>(INH);

        if (use_cand_only) {
          const int max_cand_keys = max_cand_blocks * 8;
          int c_stride = Dsv41PadRowStrideElems(max_cand_keys, sizeof(float));
          const size_t scores_cap = static_cast<size_t>(chunk_rows) * static_cast<size_t>(s_st);
          if (c_stride <= 0 || static_cast<size_t>(rc) * static_cast<size_t>(c_stride) > scores_cap) {
            c_stride = max_cand_keys;
          }
          const bool want_iu4_cand =
              !exact_mode && simulate_act_quant_ && row_cnt[b] >= 16 && rc >= 8 && end_comp >= 128 &&
              Iu4CandIndexFloats(rc, end_comp, max_cand_blocks) <= ws_.exl3_part_attn_cap;
          if (want_iu4_cand) {
            RunIu4CandIndex(queries, weights, keys, ws_.d_comp_lens + r0, ws_.shared_cand_blocks,
                            ws_.shared_cand_counts, cand_stride, r0, rc, max_cand_blocks, end_comp, w_scale,
                            ws_.exl3_part_attn, ws_.idx_scores, c_stride, stream);
          } else {
            const unsigned y_blks = ClampGridDimY(static_cast<size_t>(max_cand_blocks));
            hipLaunchKernelGGL(Dsv41CandTiledIndexKernel, dim3(static_cast<unsigned>(rc), y_blks), dim3(256), 0, stream,
                               queries, weights, keys, ws_.d_comp_lens + r0, ws_.shared_cand_blocks,
                               ws_.shared_cand_counts, cand_stride, r0, rc, max_cand_blocks, end_comp, w_scale,
                               ws_.idx_scores, c_stride);
            gpu_detail::CheckLaunch("BatchedCandTiledIndex");
          }
          hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                             ws_.idx_scores, ws_.d_comp_lens + r0, ws_.shared_cand_blocks, ws_.shared_cand_counts,
                             cand_stride, g.candidate_block_size, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                             ws_.shared_topk_raw, c_stride, /*gather_from_full=*/0);
          gpu_detail::CheckLaunch("BatchedRadixCandOnlyTopK");
          continue;
        }

        const bool use_iu4_path =
            !exact_mode && simulate_act_quant_ && INH == 32 && IHD == 128 &&
            UseIu4Index(row_cnt[b], rc, end_comp, ws_.exl3_part_attn_cap);
        const bool use_byte_path =
            !use_iu4_path && !exact_mode && simulate_act_quant_ && INH == 32 && IHD == 128 &&
            gpu_detail::UseByteIndex(row_cnt[b], rc, end_comp, ws_.exl3_part_attn_cap);

        const uint8_t* d_cand_ptr = nullptr;
        if (uses_cand) {
          hipLaunchKernelGGL(Dsv41ExpandCandMaskKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                             ws_.shared_cand_blocks, ws_.shared_cand_counts, cand_stride, r0,
                             rc, end_comp, g.candidate_block_size, ws_.cand_mask, m_st);
          gpu_detail::CheckLaunch("BatchedExpandCandMask");
          d_cand_ptr = ws_.cand_mask;
        }
        if (use_iu4_path) {
          const bool can_reuse_keys = Iu4IndexFloats(max_rc_layout, end_comp) <= ws_.exl3_part_attn_cap;
          RunIu4Index(queries, weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, w_scale,
                      ws_.exl3_part_attn, ws_.idx_scores, stream, s_st, m_st, ws_.exl3_part_attn_cap,
                      !(can_reuse_keys && iu4_keys_packed), can_reuse_keys ? max_rc_layout : rc);
          if (can_reuse_keys) iu4_keys_packed = true;
        } else if (use_byte_path) {
          const bool can_reuse_keys = gpu_detail::ByteIndexFloats(max_rc_layout, end_comp) <= ws_.exl3_part_attn_cap;
          gpu_detail::RunByteIndex(queries, weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, w_scale,
                                   ws_.exl3_part_attn, ws_.idx_scores, stream, s_st, m_st, ws_.exl3_part_attn_cap,
                                   !(can_reuse_keys && byte_keys_packed), can_reuse_keys ? max_rc_layout : rc);
          if (can_reuse_keys) byte_keys_packed = true;
        } else if (INH == 32 && IHD == 128 && (rc > 1 || end_comp >= 2048)) {
          const unsigned x_grps = static_cast<unsigned>((rc + 7) / 8);
          const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(end_comp) + 7u) / 8u);
          hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3(x_grps, y_tiles), dim3(256), 0, stream, queries,
                             weights, keys, ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, w_scale, ws_.idx_scores,
                             s_st, m_st);
        } else {
          hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(end_comp, rc), dim3(256), 0, stream, queries, weights, keys,
                             ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, INH, IHD, w_scale, ws_.idx_scores,
                             s_st, m_st);
        }
        gpu_detail::CheckLaunch("BatchedIdxScore");

        if (is_cand_src) {
          const unsigned gx = static_cast<unsigned>((num_blocks + 255) / 256);
          hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(rc)), dim3(256), 0, stream,
                             ws_.idx_scores, ws_.d_comp_lens + r0, rc, end_comp, g.candidate_block_size,
                             ws_.cand_bscores, s_st, b_st);
          hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                             ws_.cand_bscores, nullptr, r0, rc, num_blocks, kb, cand_stride,
                             /*is_cand_blocks=*/1, ws_.shared_cand_blocks, ws_.shared_cand_counts, b_st);
          gpu_detail::CheckLaunch("BatchedRadixCandTopK");
          if (kb > topk && g.candidate_block_size > 0 && (kb * g.candidate_block_size) < end_comp) {
            hipLaunchKernelGGL(Dsv41RadixTopKSelectCandKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                               ws_.idx_scores, ws_.d_comp_lens + r0, ws_.shared_cand_blocks, ws_.shared_cand_counts,
                               cand_stride, g.candidate_block_size, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                               ws_.shared_topk_raw, s_st, /*gather_from_full=*/1);
            gpu_detail::CheckLaunch("BatchedRadixIdxCandGatherTopK");
            continue;
          }
        }
        hipLaunchKernelGGL(Dsv41RadixTopKSelectKernel, dim3(static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.idx_scores, ws_.d_comp_lens + r0, r0, rc, end_comp, topk, std::max(1, g.index_topk),
                           /*is_cand_blocks=*/0, ws_.shared_topk_raw, nullptr, s_st);
        gpu_detail::CheckLaunch("BatchedRadixIdxTopK");
      }
    }
  }

  void RunBatchedAttentionLayerGpu(const Dsv41DeviceLayerWeights& dl, const std::vector<Dsv41GpuBatchSlot>& slots,
                                   int C, const int* row_off, const int* row_cnt, const int* start_pos, int total_rows,
                                   bool exact_mode, float* dead_h_nxt, int& shared_kv_src_slot, int* shared_comp_k,
                                   hipStream_t stream) {
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int ratio = dl.compress_ratio;
    const double* rope_freqs = (ratio > 0) ? ws_.rope_comp_freqs : ws_.rope_slide_freqs;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    if (total_rows > ws_.attn_strip_rows) {
      throw std::invalid_argument("deepseek_v41 gpu_model: RunBatchedAttentionLayerGpu exceeds attn_strip_rows");
    }
    // 1. Shared Q + window KV projections & RoPE across all total_rows.
    RunQueryAndWindow(dl, total_rows, exact_mode, ws_.cur_win_kv, stream);
    gpu_detail::RunDeviceLinear(dl.wq_b, ws_.qr, total_rows, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                ws_.q, stream, ws_.exl3_part_attn_cap);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows * NH)), dim3(128), 0, stream,
                       ws_.q, rope_freqs, ws_.d_positions, total_rows, NH, HD, RD, 0, 1);

    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows)), dim3(128), 0, stream,
                       ws_.cur_win_kv, rope_freqs, ws_.d_positions, total_rows, 1, HD, RD, 0, 1);

    Dsv41BatchedWindowArgs wargs = {};
    Dsv41BatchedAttnArgs aargs = {};
    int total_win_rows = 0;
    int max_phase0 = 0;
    bool has_phase1 = false;
    for (int b = 0; b < C; ++b) {
      const auto& s = slots[static_cast<size_t>(b)];
      const int sp = start_pos[b];
      const int cnt = row_cnt[b];
      const uint8_t wm = (sp == 0) ? 0u : (cnt == 1 ? 1u : 2u);
      const int prev_len = std::min(sp, W);
      const int bank_len = (wm == 0u) ? cnt : (wm == 1u ? W : prev_len + cnt);
      const int wk = (wm == 1u) ? W : std::min(sp + cnt, W);

      wargs.ring[b] = s.state->window_kv[static_cast<size_t>(dl.layer_id)];
      wargs.steps[b] = (s.rb && cnt > W) ? s.rb->step_win_write[static_cast<size_t>(dl.layer_id)] : nullptr;
      wargs.start_pos[b] = sp;
      wargs.row_off[b] = row_off[b];
      wargs.row_cnt[b] = cnt;
      wargs.prev_len[b] = prev_len;
      wargs.win_bank_off[b] = total_win_rows;
      wargs.win_mode[b] = wm;

      aargs.win_bank_off[b] = total_win_rows;
      aargs.win_bank_len[b] = bank_len;
      aargs.win_k[b] = wk;
      aargs.start_pos[b] = sp;
      aargs.row_off[b] = row_off[b];
      aargs.win_mode[b] = wm;

      for (int t = 0; t < cnt; ++t) {
        const int r = row_off[b] + t;
        wargs.row_slot[r] = static_cast<uint8_t>(b);
        aargs.row_slot[r] = static_cast<uint8_t>(b);
      }
      if (wm == 2u) max_phase0 = std::max(max_phase0, prev_len);
      if (wm == 1u) has_phase1 = true;
      total_win_rows += bank_len;
    }

    const size_t h_nxt_rows = (static_cast<size_t>(ws_.max_rows) * static_cast<size_t>(HC) * static_cast<size_t>(H)) /
                              static_cast<size_t>(HD);
    const bool use_coalesced_bank = (static_cast<size_t>(total_win_rows) <= h_nxt_rows);

    if (use_coalesced_bank) {
      if (max_phase0 > 0) {
        hipLaunchKernelGGL(Dsv41BatchedWindowRingCopyKernel,
                           dim3(static_cast<unsigned>(max_phase0), static_cast<unsigned>(C)), dim3(256), 0, stream,
                           wargs, C, W, HD, dead_h_nxt, simulate_act_quant_, /*phase=*/0);
      }
      hipLaunchKernelGGL(Dsv41BatchedWindowRingWriteKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0,
                         stream, ws_.cur_win_kv, wargs, total_rows, W, HD, simulate_act_quant_, dead_h_nxt);
      if (has_phase1) {
        hipLaunchKernelGGL(Dsv41BatchedWindowRingCopyKernel,
                           dim3(static_cast<unsigned>(W), static_cast<unsigned>(C)), dim3(256), 0, stream, wargs, C, W,
                           HD, dead_h_nxt, simulate_act_quant_, /*phase=*/1);
      }
      gpu_detail::CheckLaunch("BatchedWindowRing");
    }

    // 2. Compressed KV + Two-Level Sparse Indexer (when ratio > 0).
    RunBatchedCompressedGpu(dl, slots, C, row_off, row_cnt, start_pos, total_rows, exact_mode, shared_kv_src_slot,
                            shared_comp_k, stream);

    // 3. Batched attention core (coalesced via dead_h_nxt, or per-slot ws_.kv_bank fallback for tiny workspaces).
    int max_n_topk = 0;
    for (int b = 0; b < C; ++b) {
      const int comp_len = (ratio > 0) ? ((start_pos[b] + row_cnt[b]) / ratio) : 0;
      const int ck = (ratio > 0 && comp_len > 0) ? shared_comp_k[b] : 0;
      aargs.comp_k[b] = ck;
      aargs.comp_data[b] =
          (ratio > 0 && comp_len > 0) ? slots[static_cast<size_t>(b)].state->compress_kv[static_cast<size_t>(shared_kv_src_slot)] : nullptr;
      aargs.comp_pg[b] = (ratio > 0 && comp_len > 0)
                             ? slots[static_cast<size_t>(b)].state->CompPaging(shared_kv_src_slot)
                             : Dsv41KvPaging{};
      max_n_topk = std::max(max_n_topk, aargs.win_k[b] + ck);
    }

    const bool flash = !exact_mode && HD == 512 && (NH % 16) == 0;
    constexpr int max_split_keys = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;

    if (use_coalesced_bank) {
      hipLaunchKernelGGL(Dsv41BatchedBuildAttnIdxsKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                         ws_.shared_topk_raw, std::max(1, g.index_topk), aargs, total_rows, W, max_n_topk,
                         ws_.attn_idxs);
      gpu_detail::CheckLaunch("BatchedBuildAttnIdxs");

      if (flash && total_rows <= 4 && max_n_topk >= 256 && max_n_topk <= max_split_keys && NH <= 64 &&
          gpu_detail::SplitAttentionFloats(total_rows, NH, max_n_topk) <= ws_.exl3_part_attn_cap) {
        gpu_detail::RunBatchedSplitAttention(ws_.q, dead_h_nxt, aargs, simulate_act_quant_, dl.attn_sink, ws_.attn_idxs,
                                             total_rows, NH, max_n_topk, attn_scale, ws_.exl3_part_attn, ws_.attn_o,
                                             stream);
      } else if (flash && NH % 32 == 0 && total_rows >= 6 && max_n_topk >= 256 && max_n_topk <= max_split_keys) {
        hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitWmmaKernel<32>,
                           dim3(static_cast<unsigned>(NH / 32), static_cast<unsigned>(total_rows)), dim3(512), 0,
                           stream, ws_.q, dead_h_nxt, aargs, simulate_act_quant_, dl.attn_sink, ws_.attn_idxs,
                           max_n_topk, total_rows, NH, HD, attn_scale, 1, ws_.attn_o);
        gpu_detail::CheckLaunch("BatchedFlash32");
      } else if (flash) {
        hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitWmmaKernel<16>,
                           dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(total_rows)), dim3(256), 0,
                           stream, ws_.q, dead_h_nxt, aargs, simulate_act_quant_, dl.attn_sink, ws_.attn_idxs,
                           max_n_topk, total_rows, NH, HD, attn_scale, 1, ws_.attn_o);
        gpu_detail::CheckLaunch("BatchedFlash16");
      } else {
        hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitKernel, dim3(static_cast<unsigned>(total_rows * NH)), dim3(256),
                           0, stream, ws_.q, dead_h_nxt, aargs, simulate_act_quant_, dl.attn_sink, ws_.attn_idxs,
                           max_n_topk, total_rows, NH, HD, attn_scale, 1, ws_.attn_o);
        gpu_detail::CheckLaunch("BatchedSparseAttnSplit");
      }
    } else {
      for (int b = 0; b < C; ++b) {
        const int sp = start_pos[b];
        const int cnt = row_cnt[b];
        const int wm = static_cast<int>(wargs.win_mode[b]);
        const int prev_len = wargs.prev_len[b];
        const int bank_len = aargs.win_bank_len[b];
        const int wk = aargs.win_k[b];
        const int ck = aargs.comp_k[b];
        const int n_topk = wk + ck;
        float* cur_b = ws_.cur_win_kv + static_cast<size_t>(row_off[b]) * static_cast<size_t>(HD);
        const float* win_ptr = (wm == 0) ? cur_b : ws_.kv_bank;
        if (wm == 2 && prev_len > 0) {
          hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(prev_len)), dim3(256), 0, stream,
                             wargs.ring[b], sp, prev_len, W, HD, ws_.kv_bank, simulate_act_quant_, nullptr);
        }
        hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(static_cast<unsigned>(cnt)), dim3(256), 0, stream, cur_b, sp,
                           cnt, W, HD, wargs.ring[b], simulate_act_quant_, nullptr, wargs.steps[b]);
        if (wm == 1) {
          hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(W)), dim3(256), 0, stream,
                             wargs.ring[b], W, W, W, HD, ws_.kv_bank, simulate_act_quant_, nullptr);
        } else if (wm == 2) {
          HIP_OK(hipMemcpyAsync(ws_.kv_bank + static_cast<size_t>(prev_len) * static_cast<size_t>(HD), cur_b,
                                static_cast<size_t>(cnt) * static_cast<size_t>(HD) * sizeof(float),
                                hipMemcpyDeviceToDevice, stream));
        }
        const int* topk_src =
            (ck > 0) ? (ws_.shared_topk_raw + static_cast<size_t>(row_off[b]) * static_cast<size_t>(std::max(1, g.index_topk)))
                     : nullptr;
        hipLaunchKernelGGL(Dsv41BuildAttnIdxsKernel, dim3(static_cast<unsigned>(cnt)), dim3(256), 0, stream, topk_src,
                           std::max(1, g.index_topk), cnt, sp, W, wm, wk, bank_len, ck, ws_.attn_idxs, nullptr, ratio,
                           nullptr);
        const Dsv41KvBank comp_bank(aargs.comp_data[b], simulate_act_quant_, aargs.comp_pg[b]);
        const float* q_b = ws_.q + static_cast<size_t>(row_off[b]) * static_cast<size_t>(NH * HD);
        float* o_b = ws_.attn_o + static_cast<size_t>(row_off[b]) * static_cast<size_t>(NH * HD);
        if (flash) {
          hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>,
                             dim3(static_cast<unsigned>(NH / 16), static_cast<unsigned>(cnt)), dim3(256), 0, stream,
                             q_b, win_ptr, bank_len, comp_bank, dl.attn_sink, ws_.attn_idxs, cnt, NH, HD, n_topk,
                             attn_scale, 1, o_b, nullptr);
        } else {
          hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(cnt * NH)), dim3(256), 0, stream,
                             q_b, win_ptr, bank_len, comp_bank, dl.attn_sink, ws_.attn_idxs, cnt, NH, HD, n_topk,
                             attn_scale, 1, o_b, nullptr);
        }
      }
      gpu_detail::CheckLaunch("BatchedAttnFallback");
    }

    // 4. Shared inverse RoPE + wo_a + wo_b across all total_rows.
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(total_rows * NH)), dim3(128), 0, stream,
                       ws_.attn_o, rope_freqs, ws_.d_positions, total_rows, NH, HD, RD, 1, 1);
    gpu_detail::CheckLaunch("BatchedAttnInvRope");
    gpu_detail::RunWoAGroupsGpu(dl.wo_a_groups, dl.d_wo_a_groups, dl.wo_a_exl3_k, g, total_rows, exact_mode, ws_.attn_o,
                                ws_.q, ws_.exl3_part_attn, ws_.exl3_part_attn_cap, ws_.o_mid, stream,
                                simulate_act_quant_);
    gpu_detail::RunDeviceLinear(dl.wo_b, ws_.o_mid, total_rows, true, exact_mode, ws_.exl3_xh_attn, ws_.exl3_part_attn,
                                ws_.sub_out, stream, ws_.exl3_part_attn_cap);
  }

  const Dsv41DeviceWeights* w_ = nullptr;
  bool simulate_act_quant_ = true;
  Dsv41DeviceWorkspace ws_;
  crucible::runtime::PassWait<crucible::runtime::StreamEvent> pass_wait_;
  EngramPrefetchWorker engram_worker_;
  gpu_detail::Dsv41PhaseProfiler prof_;
  Dsv41HeadScreen screen_;
  gpu_detail::Dsv41GraphCache graphs_;
};

}  // namespace crucible::deepseekv41
