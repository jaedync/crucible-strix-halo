// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../model/nemochonk/model.h"
#include "../runtime/constraint.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace crucible::nemochonk::screen_cert {

// Only committed, unpenalized Flash rows need this scan. Keep the first block
// with the maximum so that ties, including signed zeros, use the lowest ID.
inline int DrawFlash(std::span<const float> logits, const sampling::Options& active,
                     const sampling::PenaltyHistory& history, uint64_t position) {
  constexpr size_t kBlock = 4096;
  static_assert(kVocab % kBlock == 0);
  if (active.temperature == 0 && !active.Penalized() && logits.size() == kVocab &&
      active.Error(std::numeric_limits<int>::max()).empty()) {
    float peak = -std::numeric_limits<float>::infinity();
    size_t first = 0;
    for (size_t i = 0; i < logits.size(); i += kBlock) {
      const float before = peak;
      if (!sampling::RaisePeak(logits.subspan(i, kBlock), peak))
        return sampling::Draw(logits, active, history, position);
      if (peak > before) first = i;
    }
    if (std::isfinite(peak)) {
      const auto block = logits.subspan(first, kBlock);
      return int(first + (std::find(block.begin(), block.end(), peak) - block.begin()));
    }
  }
  return sampling::Draw(logits, active, history, position);
}

inline bool EligiblePenalties(const sampling::Options& o) {
  return !o.BasePenalized() && o.dry_multiplier >= 0;
}

inline Race BuildRace(const sampling::Options& o, int top_logprobs) {
  Race race{};
  if (o.temperature > 0 && o.top_k == 0 && o.top_p == 1 && o.min_p > 0 && EligiblePenalties(o)) {
    // Round outward. The host repeats the exact min-p comparison and grammar/penalty checks.
    race = {o.temperature, o.temperature * (std::log(o.min_p) - 1e-6), o.seed};
  }
  const bool greedy_screen = o.temperature == 0 && EligiblePenalties(o);
  race.screen = !top_logprobs && (greedy_screen || race.temperature > 0);
  return race;
}

inline bool GreedyCertified(const sampling::Options& active, const sampling::PenaltyHistory& history,
                            int greedy_id, bool have_greedy) {
  return active.temperature == 0 && have_greedy &&
         (!active.Penalized() ||
          (EligiblePenalties(active) && history.Active() && sampling::PenaltiesKeepWinner(active, history, greedy_id)));
}

inline std::optional<int> TryPacketDraw(const Packet* p, const sampling::Options& active,
                                        const sampling::PenaltyHistory& history, Constraint* grammar,
                                        uint64_t position) {
  if (!(active.temperature > 0 && active.top_k == 0 && active.top_p == 1 && active.min_p > 0 &&
        EligiblePenalties(active)))
    return std::nullopt;
  if (!p || p->count <= 0 || p->count > Packet::capacity) return std::nullopt;
  const bool penalized = active.Penalized();
  if (penalized && !history.Active()) return std::nullopt;
  float raw_peak = -std::numeric_limits<float>::infinity();
  float eff_peak = -std::numeric_limits<float>::infinity();
  std::vector<sampling::Candidate> candidates;
  candidates.reserve(size_t(p->count));
  for (int i = 0; i < p->count; ++i) {
    const int id = p->items[i].id;
    const float raw = p->items[i].value;
    if (id < 0 || id >= kVocab || !std::isfinite(raw)) return std::nullopt;
    if (raw > raw_peak) raw_peak = raw;
    if (grammar && !grammar->Allows(id)) continue;
    const float val = penalized ? history.Penalize(raw, id, active) : raw;
    if (!std::isfinite(val)) return std::nullopt;
    if (val > eff_peak) eff_peak = val;
    candidates.push_back({id, val});
  }
  // With non-increasing penalties and grammar masking, eff_peak == raw_peak certifies that
  // every omitted token has eff(u) <= raw(u) < eff_peak + margin and cannot survive min_p.
  if (candidates.empty() || !std::isfinite(raw_peak) || eff_peak != raw_peak) return std::nullopt;
  const int token = sampling::FromCandidates(std::move(candidates), active).KeyedSample(active.seed, position);
  if (grammar && !grammar->Accept(token)) return std::nullopt;
  return token;
}

}  // namespace crucible::nemochonk::screen_cert
