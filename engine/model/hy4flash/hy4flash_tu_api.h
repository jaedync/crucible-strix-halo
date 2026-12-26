// Host linkage only. Implement each launch in its owning TU, never in a
// second plugin object. All buffers are device addresses on the supplied stream.
#pragma once

#include "kv_pool_layout.h"
#include "prefill_policy.h"

struct ihipStream_t;

namespace crucible::hy4flash {

using Hy4Stream = ::ihipStream_t*;

struct Hy4LinearScratch {
  uint16_t* xh = nullptr;
  float* partial = nullptr;
  uint64_t xh_bytes = 0, partial_bytes = 0;
};

// One launch sequence. Multi-slot passes use row_slot for at most 128 rows.
// A single prompt uses slot[0] for all rows and never indexes row_slot.
// pos_dev is the KV slot, not a rotary position. axes contains one triple
// per input row, or null for text. For images, restore each slot's rotary
// prefix from the accepted span metadata before upload or graph replay.
struct Hy4Pass {
  Hy4BatchPlan batch;
  Hy4FlashKvPaging paging;
  Hy4Workspace workspace;
  const int32_t* tokens = nullptr;
  const Hy4Axes* axes = nullptr;
  int32_t index_limit = 0;  // group bucket, not a host copy of the live position
  bool exact_mode = false, verify = false;
  Hy4Stream stream = nullptr;

  // A prompt occupies one slot. Neither other slots nor rejected draft rows
  // may change the reduction order of a committed decode row.
  bool DecodeMath() const { return verify || batch.slots > 1 || batch.rows == 1; }
};

// W1: hy4flash_kernels_tu.hip. Linear strides count float elements. The
// epilogue writes logical_out columns; K is local to this descriptor only.
void RunHy4DeviceLinearTu(const Hy4DeviceLinear& linear, const float* src, int rows, int src_stride,
                          float* dst, int dst_stride, Hy4LinearScratch scratch, bool exact_mode, Hy4Stream stream);

// Keep target projections on the same GEMV path as one-row decode. A wider
// verify batch would otherwise select WMMA at 16 rows, including for the head.
inline void RunHy4TargetLinear(const Hy4DeviceLinear& w, const float* src, int rows, int stride, float* dst,
                               int out_stride, Hy4LinearScratch scratch, const Hy4Pass& p) {
  if (!src || !dst || rows <= 0 || stride < w.in_dim || out_stride < w.logical_out)
    throw std::invalid_argument("Hy4.1: invalid target projection");
  const int tile = !p.exact_mode && p.DecodeMath() ? kVerifyRows : rows;
  for (int first = 0; first < rows; first += tile) {
    RunHy4DeviceLinearTu(w, src + size_t(first) * stride, std::min(tile, rows - first), stride,
                         dst + size_t(first) * out_stride, out_stride, scratch, p.exact_mode, p.stream);
  }
}

// Embed initializes all four streams. iHC pre writes normalized and post;
// post applies the output norm to branch (+ shared) before the residual add.
void RunHy4EmbedTu(const Hy4DeviceWeights& weights, const Hy4Pass& pass);
// The screen consumes packed rows. Gather from the padded normalized stride
// into x_saved [count, kHidden] before calling LaunchHeadScreenLinIn.
void RunHy4GatherHeadTu(const int32_t* row_ids, int count, float* x_saved, const Hy4Pass& pass);
void RunHy4IhcPreTu(const Hy4DeviceIhc& hc, const uint16_t* norm_bf16, bool head, const Hy4Pass& pass);
void RunHy4IhcPostTu(const uint16_t* norm_bf16, bool add_shared, const Hy4Pass& pass);
void RunHy4DenseMlpTu(const Hy4DeviceMlp& mlp, const Hy4Pass& pass);
void RunHy4LatentMoeTu(const Hy4DeviceMoe& moe, const Hy4Pass& pass);
void RunHy4EngramMixTu(const Hy4DeviceEngram& weights, const float* rows, const Hy4Pass& pass);

// Adjacent pairs in the final 64 channels. Coordinates are per row, or
// pos_dev + row for text. inv_freq points to 32 doubles, not a host table.
void RunHy4MRopeTu(float* data, int rows, int heads, int head_dim, int row_stride, const double* inv_freq,
                   const int32_t* pos_dev, const Hy4Axes* axes, Hy4Stream stream);

// Projection keeps normalized q_latent for the indexer. The indexer writes
// 511 prior group IDs and the causal current group, with -1 for unused IDs.
// During verify, retain the five draft sources in workspace.verify_groups.
// Outside verify, export the last committed selection to slot.draft_indices.
void RunHy4MlaProjectTu(const Hy4DeviceAttention& attention, int layer, const double* inv_freq,
                        const Hy4Pass& pass);
void RunHy4CompressedIndexerTu(const Hy4DeviceIndexer& indexer, int source, const double* inv_freq,
                               const Hy4Pass& pass);
void RunHy4MlaAbsorbedTu(const Hy4DeviceAttention& attention, int layer, const Hy4Pass& pass);
void RunHy4MlaFlashTu(const Hy4DeviceAttention& attention, int layer, const Hy4Pass& pass);
void RunHy4CommitSwaRingTu(int ring, const Hy4Pass& pass);
void RunHy4MlaOutputTu(const Hy4DeviceAttention& attention, int layer, const Hy4Pass& pass);

// W2 may call this composite launch instead of the individual operations.
// Execute iHC + attention + MLP for one target layer, after any Engram mix.
void RunHy4LayerTu(const Hy4DeviceWeights& weights, int layer, const Hy4PrefillPolicy& policy, const Hy4Pass& pass);

// W2: hy4flash_dfly2_kernels_tu.hip. The draft reads accepted target pages
// and indices. Its five causal layers append only to local draft_kv.
struct Hy4DflyPass {
  const int32_t *seed_ids = nullptr, *history_indices = nullptr;
  const float* accepted_hidden = nullptr;
  const int32_t *page_ids = nullptr, *pos_dev = nullptr;
  const Hy4RotaryState* rotary = nullptr;  // draft row i rotates at next_time + i after an image
  const Hy4FlashKvSegTables* tables = nullptr;
  Hy4FlashKvPaging paging;
  Hy4KvRow* draft_kv = nullptr;
  int32_t* proposals = nullptr;
  float *confidence = nullptr, *logits = nullptr;
  int32_t rows = kDflyMaxDraft;
  bool exact_mode = false, use_confidence = false;
  Hy4Workspace workspace;
  Hy4Stream stream = nullptr;
};
void RunHy4DflyFuse012Tu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft, const Hy4DflyPass& pass);
void RunHy4DflyLayerTu(const Hy4DeviceDflyLayer& weights, int layer, const double* inv_freq, const Hy4DflyPass& pass);
// Correct the full vocabulary in place. slot 0 uses the seed, then the previous proposal.
void RunHy4DflyLogitCorrectionTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft,
                                 int slot, const Hy4DflyPass& pass);
void RunHy4DflyProposeTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft, const Hy4DflyPass& pass);

// Snapshot before the first write. committed_rows includes the anchor; zero
// restores the initial state. Clear rejected KV rows and newly completed groups.
// Index verify_groups and committed_rows by packed slot. Promote Committed()
// and CommittedRow() to that slot's draft_indices and accepted_hidden pointers.
// Keep both original values when no row commits.
// The host restores Hy4EngramHistory and advances it only over committed inputs.
void RunHy4VerifySnapshotTu(const Hy4Pass& pass);
void RunHy4VerifyRollbackTu(const Hy4Pass& pass, const int32_t* committed_rows);

// W2: hy4flash_vision_kernels_tu.hip. Input is normalized planar RGB F16.
// The 128x128 learned grid excludes the class slot. There is no ViT RoPE.
// Zero channels [4304,4352) before GELU and the padded down projection.
struct Hy4VisionPass {
  const uint16_t* pixels_f16 = nullptr;
  int32_t grid_h = 0, grid_w = 0;  // patch grid before the 2x2 merge
  float* embeddings = nullptr;     // [(grid_h/2)*(grid_w/2+1), kHidden], including newlines
  Hy4Workspace workspace;
  bool exact_mode = false;
  Hy4Stream stream = nullptr;
};
void RunHy4VisionPatchEmbedTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& pass);
void RunHy4VisionLayerTu(const Hy4DeviceVisionLayer& weights, const Hy4VisionPass& pass);
void RunHy4VisionMergeTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& pass);
void RunHy4VisionEncodeTu(const Hy4DeviceVisionWeights& weights, const Hy4VisionPass& pass);
// Encode before text prefill reuses the scratch arena. Scatter the requested
// slice from the separate embedding buffer after RunHy4EmbedTu.
void RunHy4VisionScatterTu(const float* embeddings, const int32_t* image_rows, const Hy4Pass& pass);

}  // namespace crucible::hy4flash
