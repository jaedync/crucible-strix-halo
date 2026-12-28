// Value-aware draft length (exact: it chooses drafts only; verification commits the target's tokens).
// A chain grows while the next draft's expected accepted tokens pay for its extra time:
//   E(d) = 1 + Q_1 + ... + Q_d expected tokens of a step with d drafts, Q_k = p_1 * ... * p_k,
//   T(d) = verify time of d + 1 rows plus d MTP chain calls.
// Adding draft d + 1 raises tokens per ms when Q_{d+1} * T(d) > E(d) * (T(d + 1) - T(d)).
// p comes from the MTP margin table, calibrated by the request's own recent acceptance.
#pragma once

#include <algorithm>
#include <array>

namespace crucible {

inline constexpr int kDraftValueRows = 16;  // matches kSpecSpanMax (engine/runtime/spec_span.h)
inline constexpr int kDraftBuckets = 8;

// Margin buckets of DraftAcceptProb and SampledDepthConfidence (same edges and values).
inline int DraftMarginBucket(float margin) {
  static constexpr float edges[] = {1, 2, 3, 4, 6, 8, 12};
  int b = 0;
  while (b < 7 && margin >= edges[b]) ++b;
  return b;
}
inline constexpr std::array<float, kDraftBuckets> kDraftBucketPrior{0.35f, 0.43f, 0.51f, 0.75f, 0.87f, 0.94f,
                                                                   0.99f, 0.99f};
// Pooled Qwen4-35B-A3B empirical acceptance by margin bucket (8 prompts, 788 draft observations on gfx1151):
// draft 1 (k = 0, real trunk stack) vs chained MTP drafts (k >= 1, speculative MTP stack).
inline constexpr std::array<float, kDraftBuckets> kQwen4DraftBucketPrior{0.34f, 0.68f, 0.78f, 0.83f, 0.88f, 0.87f,
                                                                        0.94f, 0.98f};
inline constexpr std::array<float, kDraftBuckets> kQwen4ChainBucketPrior{0.34f, 0.48f, 0.52f, 0.81f, 0.84f, 0.92f,
                                                                        0.96f, 0.98f};

// Verify time by row count (ms) and the cost of one MTP chain call. Only ratios matter for the rule.
struct DraftCosts {
  std::array<float, kDraftValueRows + 1> verify_ms{};  // [R], R = 1..16
  float mtp_ms = 1.0f;
  // Short-context single-stream defaults (Flash-Next 4.05 bpw, Strix Halo gfx1151, R=1..16 verify sweep with
  // D=2 MoeSgStageKernel<1..5>, D=2 MoeSgKernel<6..8>, and F16RouterSplit5Kernel<1..6,8>; R=9..16 extrapolated
  // pending silicon sweep update).
  static DraftCosts Default() {
    DraftCosts c;
    c.verify_ms = {0.f,  23.1f, 26.8f, 30.4f, 33.7f, 37.6f, 40.0f, 42.7f, 44.4f,
                   46.8f, 49.1f, 51.3f, 53.5f, 55.6f, 57.7f, 59.7f, 61.7f};
    c.mtp_ms = 0.88f;
    return c;
  }
  // Single-stream Qwen4-35B-A3B defaults (4.08bpw-hq, Strix Halo gfx1151, R=1..8 verify sweep;
  // R=9..16 linearly extrapolated pending a silicon sweep. Note OverlappingMtpWindowFits disables
  // AsyncHead overlap for R >= 9).
  static DraftCosts Qwen4() {
    DraftCosts c;
    c.verify_ms = {0.f,  15.2f, 17.6f, 19.9f, 22.1f, 24.2f, 26.0f, 27.7f, 29.6f,
                   31.1f, 32.5f, 33.9f, 35.3f, 36.6f, 37.9f, 39.2f, 40.5f};
    c.mtp_ms = 0.80f;
    return c;
  }
  static DraftCosts ForTarget() {
#ifdef QWEN4_MODEL_TARGET
    return Qwen4();
#else
    return Default();
#endif
  }
  float StepMs(int drafts) const {
    return verify_ms[size_t(std::clamp(drafts + 1, 1, kDraftValueRows))] + mtp_ms * float(std::max(0, drafts));
  }
};

// Per-request acceptance by margin bucket: a prior from the static table plus decayed observations.
class DraftCalibration {
 public:
  explicit DraftCalibration(const std::array<float, kDraftBuckets>& prior = kDraftBucketPrior, float weight = 8.f,
                            float decay = 0.98f, bool separate_chain = false,
                            const std::array<float, kDraftBuckets>& chain_prior = kDraftBucketPrior)
      : prior_(prior),
        chain_prior_(separate_chain ? chain_prior : prior),
        weight_(weight),
        decay_(decay),
        separate_chain_(separate_chain) {}
  static DraftCalibration ForTarget() {
#ifdef QWEN4_MODEL_TARGET
    return DraftCalibration(kQwen4DraftBucketPrior, 4.f, 0.98f, true, kQwen4ChainBucketPrior);
#else
    return DraftCalibration(kDraftBucketPrior, 4.f, 0.98f, true, kDraftBucketPrior);
#endif
  }
  float P(int bucket, int step = 0) const {
    const size_t b = size_t(std::clamp(bucket, 0, kDraftBuckets - 1));
    if (separate_chain_ && step > 0)
      return std::clamp((chain_hits_b_[b] + weight_ * chain_prior_[b]) / (chain_trials_b_[b] + weight_), 0.02f, 0.995f);
    return std::clamp((hits_[b] + weight_ * prior_[b]) / (trials_[b] + weight_), 0.02f, 0.995f);
  }
  // Acceptance of a draft whose margin is not known yet: the request's recent mean.
  float Mean() const { return std::clamp((all_hits_ + weight_ * 0.75f) / (all_trials_ + weight_), 0.02f, 0.995f); }
  // Acceptance of a chained draft (k >= 1), shrunk toward Mean() until chain observations accumulate.
  float ChainMean() const {
    const float prior_mean = Mean();
    const float w = 4.f;
    return std::clamp((chain_hits_ + w * prior_mean) / (chain_trials_ + w), 0.02f, 0.995f);
  }
  // Expected acceptance for computing the next chained draft (k >= 1).
  // Uses ChainMean() across all k >= 1 observations to avoid cold-start lockout at deeper steps.
  float NextMean(int /*next_step*/) const { return ChainMean(); }
  // One verified chain: drafts [0, accepted) matched; draft `accepted` (if proposed) did not. Later drafts were not
  // observed, because acceptance stops at the first mismatch.
  template <class Buckets> void Observe(const Buckets& buckets, int proposed, int accepted) {
    for (int k = 0; k < proposed && k <= accepted; ++k) {
      const size_t b = size_t(std::clamp(int(buckets[size_t(k)]), 0, kDraftBuckets - 1));
      const float hit = k < accepted ? 1.f : 0.f;
      if (separate_chain_ && k > 0) {
        chain_hits_b_[b] = chain_hits_b_[b] * decay_ + hit;
        chain_trials_b_[b] = chain_trials_b_[b] * decay_ + 1.f;
      } else {
        hits_[b] = hits_[b] * decay_ + hit;
        trials_[b] = trials_[b] * decay_ + 1.f;
      }
      all_hits_ = all_hits_ * decay_ + hit;
      all_trials_ = all_trials_ * decay_ + 1.f;
      if (k > 0) {
        chain_hits_ = chain_hits_ * decay_ + hit;
        chain_trials_ = chain_trials_ * decay_ + 1.f;
      }
    }
  }

 private:
  std::array<float, kDraftBuckets> prior_, chain_prior_, hits_{}, trials_{}, chain_hits_b_{}, chain_trials_b_{};
  float weight_, decay_, all_hits_ = 0.f, all_trials_ = 0.f;
  float chain_hits_ = 0.f, chain_trials_ = 0.f;
  bool separate_chain_ = false;
};

// The growing chain of one step.
struct DraftValue {
  float q = 1.f;   // Q of the last kept draft (1 before any draft)
  float e = 1.f;   // E(d)
  int drafts = 0;  // d
  // Before an MTP call: is draft d + 1 worth computing, with acceptance p_next expected?
  bool Try(const DraftCosts& c, float p_next) const {
    return q * p_next * c.StepMs(drafts) > e * (c.StepMs(drafts + 1) - c.StepMs(drafts));
  }
  // After the call (its MTP cost is spent): keep the draft with acceptance p?
  bool Keep(const DraftCosts& c, float p) const {
    const float extra = c.verify_ms[size_t(std::min(drafts + 2, kDraftValueRows))] -
                        c.verify_ms[size_t(std::min(drafts + 1, kDraftValueRows))];
    return q * p * c.StepMs(drafts) > e * extra;
  }
  void Add(float p) {
    q *= p;
    e += q;
    ++drafts;
  }
};

}  // namespace crucible
