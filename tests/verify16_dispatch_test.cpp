// CPU unit tests for Lane 2 (A2-F4): verify16 R>8 dispatch cliff fix (engine/runtime/verify_dispatch.h).
// Tests:
//   1. Single-stream verify span planning for R = 1..16 stays on the fast Engine::Forward path (no cliff at R = 9).
//   2. Static dense ring row count and dense router/PLE row count match exact R for R = 1..16 (no 9 -> 16 jump).
//   3. Scratch buffer capacity bounds hold for all R = 1..16 (kPackedRows) and reject R = 0 or R > 16.
//   4. Decode/verify passes at R = 9..16 stay on decode kernels (HcW2, DenseRows, PleMixSpan) instead of bulk prefill.
//   5. Multi-stream packed spans (2..8 streams, total <= 16) still route safely to ForwardVerifySpans.
#include "../engine/layers/gdn_verify_switch.h"
#include "../engine/runtime/verify_dispatch.h"

#include <cassert>
#include <iostream>

using namespace crucible;

namespace {

void TestExactRowCountsNoCliffAtR9() {
  for (int R = 1; R <= kPackedRows; ++R) {
    assert(VerifyStaticRows(R) == R);
    assert(VerifyDenseRows(R) == R);
  }
  // Confirm specifically that R = 9..15 do NOT jump to kPackedRows (16).
  for (int R = kMaxRows + 1; R < kPackedRows; ++R) {
    assert(VerifyStaticRows(R) != kPackedRows);
    assert(VerifyDenseRows(R) != kPackedRows);
  }
  // Out-of-range row counts are rejected.
  for (int bad : {-4, -1, 0, kPackedRows + 1, 64}) {
    assert(VerifyStaticRows(bad) == -1);
    assert(VerifyDenseRows(bad) == -1);
  }
}

void TestSingleStreamFastPathR1To16() {
  // With span_limit = 16 (and max_pass_rows = 16), every single-stream R = 1..16 stays on kSingleStreamFast.
  for (int R = 1; R <= kPackedRows; ++R) {
    const VerifyPassPlan plan = PlanVerifyPass(/*spans=*/1, R, /*span_limit=*/kPackedRows, /*max_pass_rows=*/kPackedRows);
    assert(plan.route == VerifyRoute::kSingleStreamFast);
    assert(plan.static_rows == R);
    assert(plan.dense_rows == R);
    assert(plan.uses_ple_side == (R > kMaxRows));
  }
  // With CRUCIBLE_SPEC_SPAN=13 (ring-safe cap), R = 1..13 stay on kSingleStreamFast; R = 14 is rejected.
  for (int R = 1; R <= kSpecSpanMax; ++R) {
    const VerifyPassPlan plan = PlanVerifyPass(/*spans=*/1, R, /*span_limit=*/kSpecSpanMax, /*max_pass_rows=*/kPackedRows);
    assert(plan.route == VerifyRoute::kSingleStreamFast);
    assert(plan.static_rows == R);
    assert(plan.dense_rows == R);
    assert(plan.uses_ple_side == (R > kMaxRows));
  }
  assert(PlanVerifyPass(1, kSpecSpanMax + 1, kSpecSpanMax, kPackedRows).route == VerifyRoute::kRejected);
  // Default trunk (span_limit = 8): R = 1..8 fast path, R = 9 rejected.
  for (int R = 1; R <= kMaxRows; ++R) {
    const VerifyPassPlan plan = PlanVerifyPass(1, R, kMaxRows, kPackedRows);
    assert(plan.route == VerifyRoute::kSingleStreamFast);
    assert(!plan.uses_ple_side);
  }
  assert(PlanVerifyPass(1, 9, kMaxRows, kPackedRows).route == VerifyRoute::kRejected);
}

void TestMultiStreamPackedRouting() {
  // Multi-stream packed passes (including 12 and 16 concurrent streams up to kPackedRows = 32)
  // route to kPackedMultiSpan with exact static_rows and dense_rows.
  static_assert(kMaxRows == 8 && kMaxStreams == 16 && kPackedRows == 32);
  for (int streams : {2, 3, 4, 8, 12, 16}) {
    for (int total = streams; total <= kPackedRows; ++total) {
      const VerifyPassPlan plan = PlanVerifyPass(streams, total, kSpecSpanMax, kPackedRows);
      assert(plan.route == VerifyRoute::kPackedMultiSpan);
      assert(plan.static_rows == total);
      assert(plan.dense_rows == total);
      assert(!plan.uses_ple_side);  // Each packed span is <= kMaxRows.
    }
  }
  // Exceeding max_pass_rows or invalid stream counts must be rejected.
  assert(PlanVerifyPass(2, kPackedRows + 1, kSpecSpanMax, kPackedRows).route == VerifyRoute::kRejected);
  assert(PlanVerifyPass(2, 9, kSpecSpanMax, kMaxRows).route == VerifyRoute::kRejected);
  assert(PlanVerifyPass(0, 4, kSpecSpanMax, kPackedRows).route == VerifyRoute::kRejected);
  assert(PlanVerifyPass(4, 3, kSpecSpanMax, kPackedRows).route == VerifyRoute::kRejected);           // total < spans
  assert(PlanVerifyPass(kMaxStreams + 1, kPackedRows, kSpecSpanMax, kPackedRows).route == VerifyRoute::kRejected);
}

void TestScratchBufferCapacityBoundsR16() {
  static_assert(kHcWRowsMax == 16);
  static_assert(MoeSharedChunks(32) == 4);
  for (int R = 1; R <= kPackedRows; ++R) {
    assert(VerifyScratchFits(R));
    const VerifyScratchDemand d = VerifyScratchFor(R);
    assert(d.valid);
    assert(d.row_slots <= kPackedRows);
    assert(d.hc_rows <= kHcWRowsMax);
    assert(d.moe_jobs == MoeExpertJobs(R));
    assert(d.moe_jobs <= MoeExpertJobs(kPackedRows));
    assert(d.moe_gu_halves <= MoeGateUpHalves(kPackedRows));
    assert(d.moe_dn_halves <= MoeDownHalves(kPackedRows));
    assert(d.sg_ctl_words <= 2 + 8 * (kPackedRows * kTopK + MoeSharedChunks(kPackedRows)));
  }
  assert(!VerifyScratchFits(0));
  assert(!VerifyScratchFits(-1));
  assert(!VerifyScratchFits(kPackedRows + 1));
  assert(!VerifyScratchFor(kPackedRows + 1).valid);
}

void TestBf16DecodeBitExactGuardR17To32() {
  // Decode/verify passes (exact_decode = true, or any R <= kPackedRows = 32) MUST stay on <=16-row GEMV loops
  // and never switch to 64x64/64x128 WMMA prefill GEMM (which breaks 32/32 bit-exactness).
  for (int R = 1; R <= 16; ++R) {
    assert(SelectBf16LinearPath(R, kHidden, false, true) == Bf16LinearPath::kGemvExact);
    assert(SelectBf16LinearPath(R, kHidden, true, false) == Bf16LinearPath::kGemvExact);
  }
  for (int R = 17; R <= kPackedRows; ++R) {
    assert(SelectBf16LinearPath(R, kHidden, false, true) == Bf16LinearPath::kGemvChunked16);
    assert(SelectBf16LinearPath(R, kHidden, false, false) == Bf16LinearPath::kGemvChunked16);
    assert(SelectBf16LinearPath(R, kMixerOutWidth, true, false) == Bf16LinearPath::kGemvChunked16);
  }
  // Bulk prefill (exact_decode = false) above kPackedRows uses WMMA; exact_decode = true stays on chunked GEMV.
  assert(SelectBf16LinearPath(kPackedRows + 1, kHidden, false, false) == Bf16LinearPath::kWmma64);
  assert(SelectBf16LinearPath(64, kHidden, false, false) == Bf16LinearPath::kWmma128);
  assert(SelectBf16LinearPath(64, kHidden, true, false) == Bf16LinearPath::kWmma64);
  assert(SelectBf16LinearPath(64, kHidden, false, true) == Bf16LinearPath::kGemvChunked16);

  // Issue #124: bulk_prefill = true removes the R <= 32 GEMV cliff for R > kMaxRows (8).
  for (int R = 1; R <= kMaxRows; ++R) {
    assert(SelectBf16LinearPath(R, kHidden, false, false, true) == Bf16LinearPath::kGemvExact);
    assert(SelectBf16LinearPath(R, kHidden, true, false, true) == Bf16LinearPath::kGemvExact);
  }
  for (int R : {9, 16, 29, 32, 33}) {
    assert(SelectBf16LinearPath(R, kHidden, false, false, true) == Bf16LinearPath::kWmma64);
    assert(SelectBf16LinearPath(R, kMixerOutWidth, true, false, true) == Bf16LinearPath::kWmma64);
    assert(SelectBf16LinearPath(R, kHidden, false, true, true) ==
           (R > 16 ? Bf16LinearPath::kGemvChunked16 : Bf16LinearPath::kGemvExact));
  }
  assert(SelectBf16LinearPath(64, kHidden, false, false, true) == Bf16LinearPath::kWmma128);
  assert(SelectBf16LinearPath(64, kMixerOutWidth, true, false, true) == Bf16LinearPath::kWmma64);
  assert(SelectBf16LinearPath(64, kHidden, false, true, true) == Bf16LinearPath::kGemvChunked16);
  // Explicit bulk_prefill = false preserves decode/verify GEMV guard.
  assert(SelectBf16LinearPath(9, kHidden, false, false, false) == Bf16LinearPath::kGemvExact);
  assert(SelectBf16LinearPath(16, kHidden, false, false, false) == Bf16LinearPath::kGemvExact);
  assert(SelectBf16LinearPath(29, kHidden, false, false, false) == Bf16LinearPath::kGemvChunked16);
  assert(SelectBf16LinearPath(32, kHidden, false, false, false) == Bf16LinearPath::kGemvChunked16);
  assert(SelectBf16LinearPath(33, kHidden, false, false, false) == Bf16LinearPath::kWmma64);
  assert(SelectBf16LinearPath(64, kHidden, false, false, false) == Bf16LinearPath::kWmma128);
}

void TestPrefillVsDecodeKernelSelection() {
  // Single-stream Forward at R = 9..16 (in_prefill = false) MUST NOT route to bulk prefill kernels.
  for (int R = 1; R <= kPackedRows; ++R) {
    assert(!HcReadUsesBulkPrefill(/*in_prefill=*/false, R, /*prefill_rows=*/4096));
    assert(!DenseUsesBulkPrefill(/*in_prefill=*/false, R));
    assert(!LoopUsesTiledProjection(/*in_prefill=*/false, R, /*exact=*/true));
    assert(LoopUsesTiledProjection(false, R, /*exact=*/false) == (R >= 16));
    assert(PleUsesSpanSide(/*in_prefill=*/false, /*batch_streams=*/0, R) == (R > kMaxRows));
    assert(!PleUsesBulkPrefill(/*in_prefill=*/false, R, /*prefill_rows=*/4096));
  }
  // Bulk prefill (in_prefill = true) keeps its bulk kernels for R > 8 when prefill_rows > 0.
  assert(!HcReadUsesBulkPrefill(true, 8, 4096));
  assert(HcReadUsesBulkPrefill(true, 9, 4096));
  assert(HcReadUsesBulkPrefill(true, 16, 4096));
  assert(!HcReadUsesBulkPrefill(true, 16, 0));
  assert(!DenseUsesBulkPrefill(true, 8));
  assert(DenseUsesBulkPrefill(true, 9));
  assert(DenseUsesBulkPrefill(true, 16));
  for (bool exact : {false, true}) {
    assert(!LoopUsesTiledProjection(true, 15, exact));
    assert(LoopUsesTiledProjection(true, 16, exact));
    assert(LoopUsesTiledProjection(true, 64, exact));
  }
  assert(PleUsesBulkPrefill(true, 9, 4096));
  assert(!PleUsesSpanSide(true, 0, 13));
  assert(!PleUsesSpanSide(false, 4, 4));
}

void TestOverlappingMtpWindowRejectsAboveMaxRows() {
  // AsyncHead allocates kMaxRows (8) row buffers. At R = 9, R - 1 == 8 fits ContextRowsFit(..., kMaxRows),
  // so OverlappingMtpWindowFits must explicitly reject R > kMaxRows whenever mtp_pos >= 0 (HIGH-13).
  assert(!OverlappingMtpWindowFits(/*mtp_pos=*/16, /*R=*/9, /*mtp_capacity=*/1024));
  for (int R = kMaxRows + 1; R <= kPackedRows; ++R) {
    assert(!OverlappingMtpWindowFits(0, R, 1024));
    assert(!OverlappingMtpWindowFits(16, R, 1024));
  }
  // R = 2..8 pass when mtp_pos + (R - 1) <= mtp_capacity; R = 1 has 0 MTP rows and is rejected.
  assert(!OverlappingMtpWindowFits(0, 1, 1024));
  for (int R = 2; R <= kMaxRows; ++R) {
    assert(OverlappingMtpWindowFits(0, R, 1024));
    assert(OverlappingMtpWindowFits(1024 - (R - 1), R, 1024));
    assert(!OverlappingMtpWindowFits(1024 - (R - 1) + 1, R, 1024));
  }
  assert(!OverlappingMtpWindowFits(-1, 4, 1024));
}

void TestWarmPlanDeviceBytesFitAdmissionReserve() {
  // Skipping unused XfItem tables on MoE fixedS expert groups keeps r=1..32 EXL3 plans
  // cleanly within kAdmissionPlanReserve (512 MiB) on both Qwen4-35B-A3B and Flash-Next.
  constexpr size_t kAdmissionPlanReserve = size_t(512) << 20;
  const size_t with_xf = EstimateWarmPlanDeviceBytes(kPackedRows, /*include_moe_xf=*/true);
  const size_t without_xf = EstimateWarmPlanDeviceBytes(kPackedRows, /*include_moe_xf=*/false);
  assert(with_xf > kAdmissionPlanReserve);
  assert(without_xf > 0 && without_xf < kAdmissionPlanReserve);
  assert(without_xf * 6 < with_xf);  // >83% reduction from skipping unused MoE XfItem tables
  assert(EstimateWarmPlanDeviceBytes(kMaxRows, false) < without_xf);
  assert(EstimateWarmPlanDeviceBytes(0, false) == 0);
  assert(EstimateWarmPlanDeviceBytes(kPackedRows + 1, false) == 0);
}

void TestPackedVerifyThresholds() {
#ifdef QWEN4_MODEL_TARGET
  constexpr unsigned max_spans = 8;
  static_assert(VerifyWmmaMinRows(16) == 16);
#else
  constexpr unsigned max_spans = 0;
  static_assert(!PreferSplitGdnVerify(1, 2, 2));
  static_assert(VerifyWmmaMinRows(16) == 8);
#endif
  for (unsigned spans = 0; spans <= kMaxStreams; ++spans) {
    for (int r = 1; r <= kSpecSpanMax; ++r) {
      assert(PreferSplitGdnVerify(spans, r, 31) == (spans > 0 && spans <= max_spans && r >= 2));
      assert(!PreferSplitGdnVerify(spans, r, 32));
    }
  }
}

void TestStage1AndStage3aDispatchPolicies() {
  // Stage 3A: VerifyWmmaOutSplitKernel supports K in {5, 6, 7, 8} (unblocking K=8 G.a_out on ProCreations 4.5/5.05
  // and turboderp >= 4 bpw), while rejecting narrower or non-integer widths.
  for (int k : {5, 6, 7, 8}) assert(VerifyWmmaOutSplitWidthSupported(k));
  for (int k : {0, 2, 3, 4, 9, 25, 35}) assert(!VerifyWmmaOutSplitWidthSupported(k));

  // Stage 1: HcQ8WmmaHiLoLaunch runs on Qwen4 int8 HC (HcRead and MtpSpans) for R = 7..16 when !exact;
  // R = 1..6 keep VALU LaunchHcQ8Rows, and CRUCIBLE_EXACT=1 always disables WMMA HiLo.
  for (int r = 1; r <= 6; ++r) {
    assert(!UseHcQ8WmmaHiLo(/*has_q8=*/true, /*exact=*/false, r));
    assert(!UseHcQ8WmmaHiLo(/*has_q8=*/true, /*exact=*/true, r));
  }
  for (int r = 7; r <= kHcWRowsMax; ++r) {
    assert(UseHcQ8WmmaHiLo(/*has_q8=*/true, /*exact=*/false, r));
    assert(!UseHcQ8WmmaHiLo(/*has_q8=*/true, /*exact=*/true, r));
    assert(!UseHcQ8WmmaHiLo(/*has_q8=*/false, /*exact=*/false, r));
  }
  assert(!UseHcQ8WmmaHiLo(true, false, 0));
  assert(!UseHcQ8WmmaHiLo(true, false, kHcWRowsMax + 1));
}

}  // namespace

int main() {
  TestExactRowCountsNoCliffAtR9();
  TestSingleStreamFastPathR1To16();
  TestMultiStreamPackedRouting();
  TestScratchBufferCapacityBoundsR16();
  TestBf16DecodeBitExactGuardR17To32();
  TestPrefillVsDecodeKernelSelection();
  TestOverlappingMtpWindowRejectsAboveMaxRows();
  TestWarmPlanDeviceBytesFitAdmissionReserve();
  TestPackedVerifyThresholds();
  TestStage1AndStage3aDispatchPolicies();
  std::cout << "verify16_dispatch_test: ok\n";
  return 0;
}
