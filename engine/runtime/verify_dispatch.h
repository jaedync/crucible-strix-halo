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

#include "../layers/moe_chunk_map.h"
#include "../model/flashnext/geometry.h"
#include "bounds.h"
#include "spec_span.h"

namespace crucible {

inline constexpr int kHcWRowsMax = kPackedRows;

// Exact row count for static dense projections (LinRingRowsKernel<R>) across R = 1..16.
// Eliminates the R = 9 -> 16 cliff that previously computed 7 dead scratch rows at R = 9.
constexpr int VerifyStaticRows(int R) {
  return R >= 1 && R <= kPackedRows ? R : -1;
}

// Exact row count for dense fp16 matvecs (router, PLE kv: DenseRowsKernel<R, 1>) across R = 1..16.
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
// multi-stream packed passes route to kPackedMultiSpan (Engine::ForwardVerifySpans).
constexpr VerifyPassPlan PlanVerifyPass(int spans, int total_rows, int span_limit, int max_pass_rows) {
  if (spans < 1 || spans > kMaxRows || max_pass_rows < 1 || max_pass_rows > kPackedRows) return {};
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
constexpr VerifyScratchDemand VerifyScratchFor(int R) {
  if (R < 1 || R > kPackedRows) return {};
  const int jobs = MoeExpertJobs(R);
  const size_t gu_halves = MoeGateUpHalves(R);
  const size_t dn_halves = MoeDownHalves(R);
  const int ctl_words = 2 + 8 * jobs;
  const bool fits = R <= kPackedRows && R <= kHcWRowsMax && jobs <= MoeExpertJobs(kPackedRows) &&
                    gu_halves <= MoeGateUpHalves(kPackedRows) && dn_halves <= MoeDownHalves(kPackedRows) &&
                    ctl_words <= 2 + 8 * (kPackedRows * kTopK + 2);
  return {fits, R, R, jobs, gu_halves, dn_halves, ctl_words};
}

constexpr bool VerifyScratchFits(int R) { return VerifyScratchFor(R).valid; }

// Decode/verify passes at R = 9..16 must stay on exact decode kernels (HcW2, DenseRows, PleMixSpan)
// instead of falling through to bulk prefill kernels when VerificationSpansActive() is false.
constexpr bool HcReadUsesBulkPrefill(bool in_prefill, int R, int prefill_rows) {
  return in_prefill && R > kMaxRows && prefill_rows > 0;
}

constexpr bool DenseUsesBulkPrefill(bool in_prefill, int R) {
  return in_prefill && R > kMaxRows;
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

}  // namespace crucible
