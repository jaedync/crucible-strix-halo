// CPU checks of the value-aware draft length rule (engine/runtime/draft_value.h).
#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/draft_accept.h"
#include "../engine/runtime/draft_value.h"
#include "../engine/runtime/spec_span.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace crucible;

static void GeneratedDraftDepths() {
  std::mt19937 rng(67139);
  const float margins[] = {NAN, -INFINITY, -1.f, 0.f, 1.f, 2.f, 3.f, 6.f, 12.f, INFINITY};
  DFlashBurstState burst;
  for (int trial = 0; trial < 2048; ++trial) {
    std::array<int, 15> ids{};
    std::array<float, 15> scores{};
    const int usable = int(rng() % 16);
    if (usable < 15) ids[usable] = -1;
    for (int i = 0; i < 15; ++i) {
      scores[i] = margins[rng() % std::size(margins)];
      const float p = DFlashLogisticSlotProb(scores[i], i);
      assert(p >= 0 && p <= 1);
      if (!(scores[i] >= 0)) assert(p == 0);
    }
    const auto depth = [&](float q) {
      return DFlashAdaptiveProposalCount(ids.data(), scores.data(), 15, q);
    };
    assert(depth(0) == usable);
    assert(depth(1) == (usable ? 1 : 0));
    assert(depth(0.75f) <= depth(0.25f) && depth(0.25f) <= usable);
    const int chosen = depth(kDFlashDefaultDraftQ);
    assert(chosen >= (usable ? 1 : 0) && chosen <= usable);
    const bool solo = rng() % 2;
    const int block = burst.BlockSize(16, solo);
    const int proposed = std::min(usable, block - 1);
    const int accepted = int(rng() % (proposed + 1));
    burst.Observe(block, proposed, accepted, solo);
    assert(burst.BlockSize(16, true) == (solo && accepted >= 7 ? 16 : 8));
    assert(burst.BlockSize(16, false) == 8);
  }
}

int main() {
  GeneratedDraftDepths();
  const auto c = DraftCosts::Default();
  static_assert(kDraftValueRows == kSpecSpanMax);
  assert(c.StepMs(0) == c.verify_ms[1]);
  assert(c.StepMs(7) == c.verify_ms[8] + 7 * c.mtp_ms);
  assert(c.StepMs(15) == c.verify_ms[16] + 15 * c.mtp_ms);
  for (int r = 2; r <= kDraftValueRows; ++r) assert(c.verify_ms[size_t(r)] > c.verify_ms[size_t(r - 1)]);
  assert(DraftMarginBucket(0.5f) == 0 && DraftMarginBucket(4.f) == 4 && DraftMarginBucket(100.f) == 7);
  // DraftAcceptProb (runtime/draft_accept.h) reads the same buckets: the edges and values must not drift.
  for (float m = -1.f; m < 15.f; m += 0.25f)
    assert(DraftAcceptProb(m) == kDraftBucketPrior[size_t(DraftMarginBucket(m))]);
  assert(kDraftNextPrior == 0.75f);
  // A confident chain keeps growing; a weak draft stops it.
  DraftValue v;
  assert(v.Keep(c, 0.9f));
  v.Add(0.9f);
  assert(v.Try(c, 0.9f) && v.Keep(c, 0.9f));
  v.Add(0.9f);
  assert(!v.Keep(c, 0.05f));
  // The bar rises with E: after many drafts a mid-confidence draft no longer pays.
  DraftValue deep;
  for (int k = 0; k < 6; ++k) deep.Add(0.95f);
  DraftValue shallow;
  shallow.Add(0.95f);
  assert(shallow.Keep(c, 0.5f) || !deep.Keep(c, 0.5f));
  // Calibration: misses lower the bucket's estimate, hits raise it, and the prior holds with no data.
  DraftCalibration cal;
  assert(cal.P(4) == kDraftBucketPrior[4]);
  const std::vector<int> buckets(8, 4);
  for (int i = 0; i < 40; ++i) cal.Observe(buckets, 3, 0);  // draft 0 rejected each time
  assert(cal.P(4) < 0.3f && cal.Mean() < 0.3f);
  DraftCalibration up;
  for (int i = 0; i < 40; ++i) up.Observe(buckets, 3, 3);  // all accepted
  assert(up.P(4) > 0.95f);
  // Only observed drafts count: proposed 5, accepted 1 records draft 0 (hit) and draft 1 (miss), not drafts 2-4.
  DraftCalibration one;
  one.Observe(std::vector<int>{0, 1, 2, 3, 4}, 5, 1);
  assert(one.P(2) == kDraftBucketPrior[2] && one.P(0) > kDraftBucketPrior[0] && one.P(1) < kDraftBucketPrior[1]);
  // ChainMean separates k>=1 chain acceptance from k=0 trunk-state acceptance.
  DraftCalibration split;
  for (int i = 0; i < 30; ++i) split.Observe(std::vector<int>{5, 2, 1}, 2, 1);  // draft 0 always hits, draft 1 always misses
  assert(split.Mean() > 0.45f && split.ChainMean() < split.Mean() - 0.15f);
  // Qwen4 calibrated costs and prior remain distinct from Flash-Next Default().
  const auto q4 = DraftCosts::Qwen4();
  assert(q4.verify_ms[1] < c.verify_ms[1] && q4.mtp_ms < c.mtp_ms);
  assert(q4.StepMs(15) == q4.verify_ms[16] + 15 * q4.mtp_ms);
  for (int r = 2; r <= kDraftValueRows; ++r) assert(q4.verify_ms[size_t(r)] > q4.verify_ms[size_t(r - 1)]);
  // Verify R=9..16 (drafts=7..14) regime where kDraftValueRows=8 previously clamped extra = 0.0f.
  for (const auto* costs : {&c, &q4}) {
    DraftValue full;
    for (int d = 0; d < 15; ++d) {
      assert(full.Try(*costs, 0.98f));
      assert(full.Keep(*costs, 0.98f));
      full.Add(0.98f);
    }
    assert(full.drafts == 15);
    for (int d = 7; d <= 14; ++d) {
      DraftValue at_d;
      for (int k = 0; k < d; ++k) at_d.Add(0.98f);
      assert(!at_d.Keep(*costs, 0.05f));
      assert(!at_d.Try(*costs, 0.05f));
    }
  }
  // DraftCalibration::Observe handles a full 15-proposal chain cleanly.
  {
    const std::vector<int> wide_buckets(15, 4);
    DraftCalibration cal_partial;
    cal_partial.Observe(wide_buckets, 15, 12);
    assert(cal_partial.P(4) > kDraftBucketPrior[4]);
    DraftCalibration cal_full;
    cal_full.Observe(wide_buckets, 15, 15);
    assert(cal_full.P(4) > cal_partial.P(4));
  }
  assert(kQwen4DraftBucketPrior[1] > kDraftBucketPrior[1] && kQwen4DraftBucketPrior[2] > kDraftBucketPrior[2]);
  const auto target_costs = DraftCosts::ForTarget();
  const auto target_cal = DraftCalibration::ForTarget();
#ifdef QWEN4_MODEL_TARGET
  assert(target_costs.verify_ms == q4.verify_ms && target_costs.mtp_ms == q4.mtp_ms);
  assert(target_cal.P(1, 0) == kQwen4DraftBucketPrior[1]);
  assert(target_cal.P(1, 1) == kQwen4ChainBucketPrior[1]);
  assert(target_cal.P(1, 0) > target_cal.P(1, 1));
  // Depth-separated calibration: misses at k>=1 lower chain bucket P(b, 1) without distorting k=0 bucket P(b, 0).
  DraftCalibration q4_cal = DraftCalibration::ForTarget();
  for (int i = 0; i < 12; ++i) q4_cal.Observe(std::vector<int>{5, 5, 1}, 2, 1);
  assert(q4_cal.P(5, 0) > 0.90f && q4_cal.P(5, 1) < 0.40f && q4_cal.NextMean(2) == q4_cal.ChainMean());
#else
  assert(target_costs.verify_ms == c.verify_ms && target_costs.mtp_ms == c.mtp_ms);
  assert(target_cal.P(1) == kDraftBucketPrior[1]);
#endif
  std::puts("draft_value_test PASS");
}
