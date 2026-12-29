// Decode and verify pass row dispatch without the R > 8 cliff (A2-F4, verify16).
// Pure host rules tested by tests/verify16_dispatch_test.cpp:
//   - Single-stream verify spans (R = 1..span_limit, up to kPackedRows = 16) stay on
//     the fast Engine::Forward path instead of switching onto ForwardVerifySpans at R = 9.
//   - Static dense projections (LinRingRowsKernel) and dense router/PLE matvecs
//     (DenseRowsKernel) dispatch exact R for R = 1..16 instead of jumping 9..15 -> 16.
//   - Explicit in_prefill guards keep decode/verify passes at R = 9..16 on decode kernels
//     (HcW2, DenseRows, PleMixSpan) rather than falling through to bulk prefill kernels.
#pragma once

#include <cstddef>

#include "../layers/bf16_dispatch.h"
#include "../layers/moe_chunk_map.h"
#include "../model/flashnext/geometry.h"
#include "bounds.h"
#include "spec_span.h"

namespace crucible {

// One HC WMMA tile width (decoupled from kPackedRows = 32; HcRead chunks R > 16 into <=16-row passes).
inline constexpr int kHcWRowsMax = 16;

// Exact row count for static dense projections (LinRingRowsKernel) across R = 1..kPackedRows.
constexpr int VerifyStaticRows(int R) {
  return R >= 1 && R <= kPackedRows ? R : -1;
}

// Exact row count for dense fp16 matvecs (router, PLE kv: DenseRowsKernel) across R = 1..kPackedRows.
constexpr int VerifyDenseRows(int R) {
  return R >= 1 && R <= kPackedRows ? R : -1;
}

enum class VerifyRoute { kRejected, kSingleStreamFast, kPackedMultiSpan };

struct VerifyPassPlan {
  VerifyRoute route = VerifyRoute::kRejected;
  int static_rows = -1;
  int dense_rows = -1;
  bool uses_ple_side = false;
};

// Plans a verify pass for `spans` streams totaling `total_rows`.
// Single-stream passes up to `span_limit` stay on kSingleStreamFast (Engine::Forward);
// multi-stream packed passes (up to kMaxStreams = 16 streams, kPackedRows = 32 rows) route to kPackedMultiSpan.
constexpr VerifyPassPlan PlanVerifyPass(int spans, int total_rows, int span_limit, int max_pass_rows) {
  if (spans < 1 || spans > kMaxStreams || max_pass_rows < 1 || max_pass_rows > kPackedRows) return {};
  if (total_rows < spans || total_rows > max_pass_rows) return {};
  if (spans == 1) {
    if (span_limit < 1 || total_rows > span_limit) return {};
    return {VerifyRoute::kSingleStreamFast, total_rows, total_rows, total_rows > kMaxRows};
  }
  return {VerifyRoute::kPackedMultiSpan, total_rows, total_rows, false};
}

struct VerifyScratchDemand {
  bool valid = false;
  int row_slots = 0;
  int hc_rows = 0;
  int moe_jobs = 0;
  size_t moe_gu_halves = 0;
  size_t moe_dn_halves = 0;
  int sg_ctl_words = 0;
};

// Computes and bounds-checks every Engine scratch buffer requirement for a pass of R rows.
constexpr VerifyScratchDemand VerifyScratchFor(int R, int top_k = kTopK) {
  if (R < 1 || R > kPackedRows || top_k < 1) return {};
  const int jobs = MoeExpertJobs(R, top_k);
  const size_t gu_halves = MoeGateUpHalves(R, top_k);
  const size_t dn_halves = MoeDownHalves(R, top_k);
  const int ctl_words = 2 + 8 * jobs;
  const int hc_rows = R < kHcWRowsMax ? R : kHcWRowsMax;
  const bool fits = R <= kPackedRows && hc_rows <= kHcWRowsMax && jobs <= MoeExpertJobs(kPackedRows, top_k) &&
                    gu_halves <= MoeGateUpHalves(kPackedRows, top_k) && dn_halves <= MoeDownHalves(kPackedRows, top_k) &&
                    ctl_words <= 2 + 8 * (kPackedRows * top_k + MoeSharedChunks(kPackedRows));
  return {fits, R, hc_rows, jobs, gu_halves, dn_halves, ctl_words};
}

constexpr bool VerifyScratchFits(int R, int top_k = kTopK) { return VerifyScratchFor(R, top_k).valid; }

// Decode/verify passes at R = 9..16 must stay on exact decode kernels (HcW2, DenseRows, PleMixSpan)
// instead of falling through to bulk prefill kernels when VerificationSpansActive() is false.
constexpr bool HcReadUsesBulkPrefill(bool in_prefill, int R, int prefill_rows) {
  return in_prefill && R > kMaxRows && prefill_rows > 0;
}

constexpr bool DenseUsesBulkPrefill(bool in_prefill, int R) {
  return in_prefill && R > kMaxRows;
}

// Tiled projections accumulate in K order instead of the decode kernels' block reduction.
// Exact verification must keep that reduction even when two rows per request fill a tile.
// Preserve the existing prefill and default-mode paths.
constexpr bool LoopUsesTiledProjection(bool in_prefill, int R, bool exact) {
  constexpr int kLoopTiledMinRows = 16;
  return R >= kLoopTiledMinRows && (in_prefill || !exact);
}

constexpr bool PleUsesBulkPrefill(bool in_prefill, int R, int prefill_rows) {
  return in_prefill && R > kMaxRows && prefill_rows > 0;
}

constexpr bool PleUsesSpanSide(bool in_prefill, int batch_streams, int R) {
  return !in_prefill && batch_streams == 0 && R > kMaxRows;
}

// Overlapping MTP head (AsyncHead) allocates kMaxRows (8) row buffers; reject R > kMaxRows whenever mtp_pos >= 0.
inline bool OverlappingMtpWindowFits(int mtp_pos, int R, int mtp_capacity) {
  return R <= kMaxRows && ContextRowsFit(mtp_pos, R - 1, mtp_capacity, kMaxRows);
}

// Exclusive row threshold for narrow packed WMMA. Wide K7/K8 jobs still require two tiles.
constexpr int VerifyWmmaMinRows(int ring_chunk_rows) {
#ifdef QWEN4_MODEL_TARGET
  return ring_chunk_rows;
#else
  (void)ring_chunk_rows;
  return kMaxRows;
#endif
}

// VerifyWmmaOutSplitKernel<K> covers front-order G.a_out projections for K in {5, 6, 7, 8} at R = 17..32.
constexpr bool VerifyWmmaOutSplitWidthSupported(int K) {
  return K >= 5 && K <= 8;
}

// Qwen4 int8 HC WMMA HiLo dispatch (HcRead and MtpSpans): wins from R = 7..kHcWRowsMax when !exact;
// R = 1..6 keep scalar VALU LaunchHcQ8Rows and CRUCIBLE_EXACT=1 disables WMMA HiLo.
constexpr bool UseHcQ8WmmaHiLo(bool has_q8, bool exact, int rows) {
  return has_q8 && !exact && rows >= 7 && rows <= kHcWRowsMax;
}

// Upper-bound device bytes allocated by Engine::WarmPlans(max_rows) across r = 1..max_rows for EXL3 checkpoints.
// Mirrors Build() descriptor tables (LinJob=96B, GemvItem=16B, XfItem=12B) for dense attention, LM head, and MoE.
// Skipping unused XfItem tables on MoE fixedS expert groups (include_moe_xf = false) keeps r = 1..32 well within
// kAdmissionPlanReserve (512 MiB) for both Qwen4-35B-A3B and Flash-Next.
constexpr size_t EstimateWarmPlanDeviceBytes(int max_rows, bool include_moe_xf = false, int top_k = kTopK) {
  if (max_rows < 1 || max_rows > kPackedRows) return 0;
  constexpr size_t kLinJobBytes = 96;
  constexpr size_t kGemvItemBytes = 16;
  constexpr size_t kXfItemBytes = 12;
  constexpr int kQsaLayers = kLayers / kQsaPeriod;
  constexpr int kGdnLayers = kLayers - kQsaLayers;
  size_t total = 0;
  for (int R = 1; R <= max_rows; ++R) {
    const int N = VerifyStaticRows(R);
    const int expert_rows = R < kMaxRows ? R : kMaxRows;
    const size_t moe_jobs = size_t(MoeExpertJobs(R, top_k));
    const size_t layers_in_plan = size_t(kLayers + (R <= kMaxRows ? 1 : 0));
    // MoE G.gu (2 * moe_jobs) + G.dn (moe_jobs), fixedS=1, item_blocks=16 (gu_items=2, dn_items=kHidden/256).
    const size_t gu_jobs = 2 * moe_jobs;
    const size_t dn_jobs = moe_jobs;
    const size_t gu_items = gu_jobs * size_t((kMoeInter / 16 + 15) / 16);
    const size_t dn_items = dn_jobs * size_t((kHidden / 16 + 15) / 16);
    size_t moe_layer = (gu_jobs + dn_jobs) * kLinJobBytes + (gu_items + dn_items) * kGemvItemBytes;
    if (R == 1) moe_layer += gu_jobs * size_t((kMoeInter / 16 + 7) / 8) * kGemvItemBytes;  // d_gu8
    if (include_moe_xf) {
      const size_t gu_xf = gu_jobs * size_t(expert_rows) * size_t(kHidden / 128 + kMoeInter / 128);
      const size_t dn_xf = dn_jobs * size_t(expert_rows) * size_t(kMoeInter / 128 + kHidden / 128);
      moe_layer += (gu_xf + dn_xf) * kXfItemBytes;
    }
    total += layers_in_plan * moe_layer;
    // Dense attention projections (a_in + a_out, upper-bound S=4, item_blocks=8) + LM head (S=1).
    const size_t qsa_o = size_t(kQsaQWidth + 2 * kQsaKvWidth + kQsaIdxWidth);
    const size_t gdn_o = size_t(kGdnQkvWidth + kGdnValueWidth);
    const size_t qsa_attn = 5 * kLinJobBytes +
                            (4 * (qsa_o / 128) + 4 * (size_t(kHidden) / 128)) * kGemvItemBytes +
                            size_t(N) * (4 * (size_t(kHidden) / 128) + qsa_o / 128 +
                                         size_t(kQsaOutWidth) / 128 + size_t(kHidden) / 128) * kXfItemBytes;
    const size_t gdn_attn = 3 * kLinJobBytes +
                            (4 * (gdn_o / 128) + 4 * (size_t(kHidden) / 128)) * kGemvItemBytes +
                            size_t(N) * (2 * (size_t(kHidden) / 128) + gdn_o / 128 +
                                         size_t(kGdnValueWidth) / 128 + size_t(kHidden) / 128) * kXfItemBytes;
    const size_t head = kLinJobBytes + (size_t(kVocab) / 128) * kGemvItemBytes +
                        size_t(N) * (size_t(kHidden) / 128 + size_t(kVocab) / 128) * kXfItemBytes;
    total += size_t(kQsaLayers + (R <= kMaxRows ? 1 : 0)) * qsa_attn + size_t(kGdnLayers) * gdn_attn + head;
  }
  return total;
}

}  // namespace crucible
