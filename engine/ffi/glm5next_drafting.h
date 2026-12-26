// Only proposals use the gate. The target always draws from its own logits and committed history.
#pragma once

#include "../model/glm5next/draft_chain.h"
#include "glm5next_backend.h"

#include <array>
#include <cmath>
#include <iterator>
#include <limits>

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

struct StepRoute {
  crucible::glm5next::Glm5NextMoeRoute moe;
  bool single_step;
  bool operator==(const StepRoute&) const = default;
};

// Keep peers with the same route in a single weight pass. Return events and logits in caller order,
// including the bonus token and a possible done event after each accepted prefix.
inline Events SplitSteps(std::span<const uint64_t> ids, bool single, auto route_for, auto run) {
  struct Group {
    StepRoute route;
    std::vector<uint64_t> ids;
  };
  std::vector<Group> groups;
  for (uint64_t id : ids) {
    const auto route = route_for(id);
    const auto it = single ? groups.end() : std::find_if(groups.begin(), groups.end(),
        [&](const Group& group) { return group.route == route; });
    if (it == groups.end()) groups.push_back({route, {id}});
    else it->ids.push_back(id);
  }
  const auto index = [&](uint64_t id) { return size_t(std::find(ids.begin(), ids.end(), id) - ids.begin()); };
  Events out;
  for (const auto& group : groups) {
    auto events = run(group.ids, index);
    out.insert(out.end(), std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
  }
  std::stable_sort(out.begin(), out.end(), [&](const Event& a, const Event& b) {
    return index(a.request_id) < index(b.request_id);
  });
  return out;
}

// Like SplitSteps, but resilient to cross-group and in-group LIFO preemption:
// - filters each route group via `is_live(id)` before invoking `run(live_group)` and skips empty groups;
// - copies logits ONLY for the exact `row_ids` returned by `copy_group_logits(dst_index_fn)`.
inline Events SplitStepsLive(std::span<const uint64_t> ids, bool single, auto route_for, auto is_live, auto run) {
  struct Group {
    StepRoute route;
    std::vector<uint64_t> ids;
  };
  std::vector<Group> groups;
  for (uint64_t id : ids) {
    const auto route = route_for(id);
    const auto it = single ? groups.end() : std::find_if(groups.begin(), groups.end(),
        [&](const Group& group) { return group.route == route; });
    if (it == groups.end()) groups.push_back({route, {id}});
    else it->ids.push_back(id);
  }
  const auto index = [&](uint64_t id) { return size_t(std::find(ids.begin(), ids.end(), id) - ids.begin()); };
  Events out;
  for (const auto& group : groups) {
    std::vector<uint64_t> live_group;
    live_group.reserve(group.ids.size());
    for (uint64_t id : group.ids) {
      if (is_live(id)) live_group.push_back(id);
    }
    if (live_group.empty()) continue;
    auto events = run(live_group, index);
    out.insert(out.end(), std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
  }
  std::stable_sort(out.begin(), out.end(), [&](const Event& a, const Event& b) {
    return index(a.request_id) < index(b.request_id);
  });
  return out;
}

struct PrefillPass {
  crucible::glm5next::Glm5NextMoeRoute moe;
  size_t rows;
};

// A proposal and a verify pass each get a private cursor. Only Record on a published token
// advances the request. Neither a rejected marker nor a lookahead row can change the next pass.
struct SamplingState {
  sampling::Options base;
  sampling::Phases phases;
  sampling::Phase phase;

  SamplingState(const sampling::Options& options, const sampling::Phases& config = {})
      : base(options), phases(config), phase(phases.Initial()) {}

  const sampling::Options& Active() const { return phases.Active(base, phase); }
  void Record(int token) { phase = phases.Next(phase, token); }

  crucible::glm5next::Glm5NextMoeRoute Moe(const crucible::glm5next::Glm5NextGeometry& g, sampling::Phase p) const {
    const int k = phases.RouteK(p, g.num_experts_per_tok, g.NativeTopK());
    return {k, k != g.NativeTopK() && phases.RouteAlpha(p, g.moe_alpha_norm)};
  }

  StepRoute Route(const crucible::glm5next::Glm5NextGeometry& g) const {
    const auto moe = Moe(g, phase);
    // A verify launch has one route, so it cannot contain rows on both sides of a change in k.
    return {moe, moe.top_k != g.NativeTopK() && phases.think_moe_top_k > 0 && phase == sampling::Phase::Thinking};
  }

  PrefillPass Prefill(const crucible::glm5next::Glm5NextGeometry& g, size_t off, size_t length, size_t chunk) const {
    // Split the one grid cell that contains a continuation's route change. Keep all other cache
    // frontiers aligned. A native k needs no split and retains the original arithmetic shape.
    const size_t rows = std::min(length - off, chunk - off % chunk);
    const auto current = Moe(g, phase);
    if (phases.think_moe_end > 0 && off < size_t(phases.think_moe_end)) {
      const auto thinking = Moe(g, sampling::Phase::Thinking);
      if (thinking != current) return {thinking, std::min(rows, size_t(phases.think_moe_end) - off)};
    }
    return {current, rows};
  }

  void Reachable(auto visit) const { phases.Reachable(base, phase, visit); }
};

// The tenant of a request that opened in a routed thought names the experts of the thought (PhaseTenant). The model can
// close that thought itself. The rows from the close token on run with the native experts, so only the rows before it
// may serve another prompt of the tenant, as shared blocks or as a checkpoint.
class SharedRows {
 public:
  // Call after sampler.Record(token). position: the row that the token gets when a pass consumes it.
  void Note(const SamplingState& sampler, const crucible::glm5next::Glm5NextGeometry& g, size_t position) {
    if (sampler.Moe(g, sampler.phase) != sampler.Moe(g, sampler.phases.Initial())) end_ = std::min(end_, position);
  }
  // Whether every one of the first n rows can serve a prompt of the tenant.
  bool Cover(size_t n) const { return n <= end_; }
  size_t Clamp(size_t n) const { return std::min(n, end_); }

 private:
  size_t end_ = std::numeric_limits<size_t>::max();
};

struct TargetPlan {
  HeadScreenHint hint = HeadScreenHint::kGreedy;
  bool all_greedy = true;
  bool can_compact = true;
  int max_top_k = 0;

  void Include(const SamplingState& sampler, const sampling::PenaltyHistory& history = {},
               std::span<const int> drafts = {}) {
    sampler.Reachable([&](const sampling::Options& active) {
      if (history.GreedySpan(active, drafts)) return;
      hint = CombineHeadScreenHint(hint, TargetHeadHint(active));
      all_greedy = false;
      can_compact &= sampling::UseShortlist(active);
      max_top_k = std::max(max_top_k, active.top_k);
    });
  }
};

inline bool CanCouple(const sampling::Options& options) {
  return options.temperature > 0 && options.top_k != 1 && options.top_p > 0;
}

struct DraftFeedback {
  static constexpr int kLossLimit = 2, kGreedyChains = 8;
  std::array<int, AdaptiveDraft::kMaxDepth> keyed_argmax;
  int losses = 0, cooldown = 0;

  DraftFeedback() { keyed_argmax.fill(-1); }

  bool Begin(const SamplingState& sampler) {
    keyed_argmax.fill(-1);
    if (cooldown) { --cooldown; return false; }
    bool possible = false;
    sampler.Reachable([&](const sampling::Options& active) { possible |= CanCouple(active); });
    return possible;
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
  DraftSampler(const SamplingState& sampler, sampling::PenaltyHistory& history, uint64_t position,
               DraftFeedback& feedback, size_t max_step = AdaptiveDraft::kMaxDepth)
      : DraftSelector(max_step), sampler_(sampler), history_(history), provisional_(history), position_(position),
        feedback_(feedback), enabled_(feedback.Begin(sampler)) {}

  bool Enabled() const { return enabled_; }

  int Select(size_t step, int greedy, std::span<const float> logits) override {
    if (step >= feedback_.keyed_argmax.size()) throw std::invalid_argument("glm5next draft: invalid depth");
    int token = greedy;
    const auto& options = sampler_.Active();
    if (enabled_ && !logits.empty() && CanCouple(options)) {
      const auto q = sampling::PenalizedDistribution(logits, options, history_);
      if (Couple(q)) {
        token = q.KeyedSample(options.seed, position_ + step);
        feedback_.keyed_argmax[step] = greedy;
      }
    }
    provisional_.Add(token);
    sampler_.Record(token);
    return token;
  }

 private:
  // Conservative probe band: avoid both nearly uniform rows and near-deterministic predictions.
  static constexpr double kMinTop = 0.30, kPeak = 0.85;
  static constexpr double kMinNats = 0.5, kMaxNats = 2.5;
  bool NeedsDistribution(float top) const override {
    const auto& options = sampler_.Active();
    if (!enabled_ || !(top > 0) || !CanCouple(options)) return false;
    // Under ordinary nucleus filtering, p_max can grow by at most 1/top_p. Other transforms
    // can reorder the support or change its shape, so inspect their actual filtered distribution.
    if (options.temperature != 1 || options.Penalized() || options.top_k || options.min_p) return true;
    return top >= kMinTop * options.top_p && top < kPeak;
  }

  static bool Couple(const sampling::Distribution& q) {
    const auto& probabilities = q.Probabilities();
    const double top = *std::max_element(probabilities.begin(), probabilities.end());
    if (top < kMinTop || top >= kPeak) return false;
    double entropy = 0;
    for (double p : probabilities) entropy -= p * std::log(p);
    return entropy >= kMinNats && entropy <= kMaxNats;
  }

  SamplingState sampler_;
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

// Each row uses only the accepted tokens before it. A mixed batch may supply greedy IDs
// plus shortlists, or full logits when any phase needs penalties or an unrestricted draw.
struct TargetRows {
  size_t offset;
  int vocab;
  std::span<const int> greedy;
  std::span<const float> logits;
  sampling::CandidateRows& candidates;

  VerifiedDraft Verify(std::span<const int> drafts, int remaining, sampling::PenaltyHistory& history,
                       SamplingState sampler, uint64_t position, auto stop) const {
    return VerifyDraft(drafts, remaining, history, [&](size_t j) {
      if (j) sampler.Record(drafts[j - 1]);  // VerifyDraft only enters this row after a match.
      const auto& options = sampler.Active();
      const size_t index = offset + j;
      // TargetPlan proved that a compact pass has no DRY match on any reachable prefix.
      if (!greedy.empty() && options.GreedyProposal()) return greedy[index];
      if (!candidates.empty()) {
        return sampling::FromShortlist(std::move(candidates[index]), options).KeyedSample(options.seed, position + j);
      }
      return SampleGlm5NextToken(logits.data() + index * vocab, vocab, options, history, position + j);
    }, stop);
  }
};
}  // namespace crucible::ffi::glm5next
