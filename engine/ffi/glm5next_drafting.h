// Only proposals use the gate. The target always draws from its own logits and committed history.
#pragma once

#include "../model/glm5next/arena_plan.h"
#include "../model/glm5next/draft_chain.h"
#include "../runtime/sampling_penalty.h"

#include <array>
#include <cmath>

namespace crucible::ffi::glm5next {
using AdaptiveDraft = crucible::glm5next::Glm5NextAdaptiveDraftState;

// A top-p draw uses the full normalizer before truncation. Reducing an unrestricted row changes its support.
inline HeadScreenHint TargetHeadHint(const sampling::Options& options) {
  if (!options.HostDraw()) return HeadScreenHint::kGreedy;
  // The first 20 tokens fit within 43 blocks on the calibration rows. Top-32 needed up to 71.
  constexpr int kMaxTestedTopK = 20;
  if (!sampling::UseShortlist(options) || options.top_k > kMaxTestedTopK || options.top_p > 0.99) {
    return HeadScreenHint::kExact;
  }
  return HeadScreenHint::kTopK;
}

struct DraftFeedback {
  static constexpr int kLossLimit = 2, kGreedyChains = 8;
  std::array<int, AdaptiveDraft::kMaxDepth> keyed_argmax;
  int losses = 0, cooldown = 0;

  DraftFeedback() { keyed_argmax.fill(-1); }

  bool Begin(const sampling::Options& options) {
    keyed_argmax.fill(-1);
    if (cooldown) { --cooldown; return false; }
    return options.temperature > 0 && options.top_k != 1 && options.top_p > 0;
  }

  // Compare the two choices only on rows the target actually reached, including the first rejection.
  void Observe(std::span<const int> drafts, std::span<const int> emitted) {
    const size_t n = std::min({drafts.size(), emitted.size(), keyed_argmax.size()});
    for (size_t j = 0; j < n; ++j) {
      if (keyed_argmax[j] < 0 || drafts[j] == keyed_argmax[j]) continue;
      if (emitted[j] == drafts[j]) losses = std::max(0, losses - 1);
      else if (emitted[j] == keyed_argmax[j]) ++losses;
    }
    if (losses >= kLossLimit) {
      cooldown = kGreedyChains;
      losses = 0;
    }
  }

  // For coupled draws top-one mass is not match probability. Convert the existing measured
  // prefix survival into conditional probabilities for the multiplicative pruning rule.
  void Calibrate(std::span<float> probabilities, const AdaptiveDraft& adaptive) const {
    for (size_t j = 0; j < std::min(probabilities.size(), keyed_argmax.size()); ++j) {
      if (keyed_argmax[j] < 0) continue;
      const float prior = j ? adaptive.survival[j - 1] : 1.0f;
      probabilities[j] = prior > 0 ? std::clamp(adaptive.survival[j] / prior, 0.0f, 1.0f) : 0.0f;
    }
  }
};

class DraftSampler final : public crucible::glm5next::DraftSelector {
 public:
  DraftSampler(const sampling::Options& options, sampling::PenaltyHistory& history, uint64_t position,
               DraftFeedback& feedback, size_t max_step = AdaptiveDraft::kMaxDepth)
      : DraftSelector(max_step), options_(options), history_(history), provisional_(history), position_(position),
        feedback_(feedback), enabled_(feedback.Begin(options)) {}

  bool Enabled() const { return enabled_; }

  int Select(size_t step, int greedy, std::span<const float> logits) override {
    if (step >= feedback_.keyed_argmax.size()) throw std::invalid_argument("glm5next draft: invalid depth");
    int token = greedy;
    if (enabled_ && !logits.empty()) {
      const auto q = sampling::PenalizedDistribution(logits, options_, history_);
      if (Couple(q)) {
        token = q.KeyedSample(options_.seed, position_ + step);
        feedback_.keyed_argmax[step] = greedy;
      }
    }
    provisional_.Add(token);
    return token;
  }

 private:
  // Conservative probe band: avoid both nearly uniform rows and near-deterministic predictions.
  static constexpr double kMinTop = 0.30, kPeak = 0.85;
  static constexpr double kMinNats = 0.5, kMaxNats = 2.5;
  bool NeedsDistribution(float top) const override {
    if (!enabled_ || !(top > 0)) return false;
    // Under ordinary nucleus filtering, p_max can grow by at most 1/top_p. Other transforms
    // can reorder the support or change its shape, so inspect their actual filtered distribution.
    if (options_.temperature != 1 || options_.Penalized() || options_.top_k || options_.min_p) return true;
    return top >= kMinTop * options_.top_p && top < kPeak;
  }

  static bool Couple(const sampling::Distribution& q) {
    const auto& probabilities = q.Probabilities();
    const double top = *std::max_element(probabilities.begin(), probabilities.end());
    if (top < kMinTop || top >= kPeak) return false;
    double entropy = 0;
    for (double p : probabilities) entropy -= p * std::log(p);
    return entropy >= kMinNats && entropy <= kMaxNats;
  }

  const sampling::Options options_;
  sampling::PenaltyHistory& history_;
  sampling::ProvisionalTokens provisional_;
  uint64_t position_;
  DraftFeedback& feedback_;
  bool enabled_;
};

struct VerifiedDraft {
  std::vector<int> emitted;
  int accepted = 0;
  bool stopped = false, done = false;
};

template<class Draw, class Stop>
VerifiedDraft VerifyDraft(std::span<const int> drafts, int remaining, sampling::PenaltyHistory& history,
                          Draw draw, Stop stop) {
  VerifiedDraft result;
  result.emitted.reserve(drafts.size() + 1);
  for (size_t j = 0; j <= drafts.size(); ++j) {
    const int token = draw(j);
    if (token < 0) throw std::invalid_argument("nonfinite model logits");
    result.emitted.push_back(token);
    if (history.Active()) history.Add(token);
    result.stopped = stop(token);
    result.done = result.stopped || int(result.emitted.size()) >= remaining;
    if (j == drafts.size() || token != drafts[j]) break;
    ++result.accepted;
    if (result.done) break;
  }
  return result;
}
}  // namespace crucible::ffi::glm5next
