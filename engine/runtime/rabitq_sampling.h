// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../exl3/rabitq_policy.h"
#include "sampling_penalty.h"
#include <array>

namespace crucible::rabitq {
// With omitted mass in [0, M], the same retained prefix must cross
// both endpoints. Its last token must also outrank every omitted ID.
inline bool NucleusComplete(const std::vector<sampling::Candidate>& ranked, const Packet& pkt,
                            const sampling::Options& o) {
  const double best = ranked.front().value;
  const double omitted = std::exp((double(pkt.omitted) - best) / o.temperature);
  double total = 0, upper = 0;
  // Adding unknown tokens can only increase each order statistic. The
  // jth weight cannot exceed max(retained[j], omitted), with zero padding.
  for (auto c : ranked) {
    const double weight = std::exp((c.value - best) / o.temperature);
    total += weight;
    upper += std::max(weight, omitted);
  }
  if (o.top_k) upper += (o.top_k - int(ranked.size())) * omitted;
  else {
    if (!(pkt.mass > 0)) return false;
    upper = total + pkt.mass * std::exp((pkt.peak - best) / o.temperature);
  }
  if (!std::isfinite(upper)) return false;
  // The dense sampler sums in ID order. Enclose either order for up to 262144 terms.
  const double lo = o.top_p * total * (1 - 1e-9);
  const double hi = o.top_p * upper * (1 + 1e-9);
  // Nucleus sorts the rounded weights, not the logits. An omitted
  // lower ID can win a tie even across a strictly positive logit gap.
  double sum = 0;
  for (auto c : ranked) {
    const double weight = std::exp((c.value - best) / o.temperature);
    if (!(weight > omitted)) return false;
    sum += weight;
    if (sum >= lo) return sum >= hi;
  }
  return false;
}

inline std::optional<sampling::Distribution> Verify(const Packet& pkt, int vocab, const sampling::Options& o,
                                                     const sampling::PenaltyHistory& history) {
  const Plan plan = MakePlan(o);
  if (!plan.enabled || pkt.bad || pkt.count < 1 || pkt.count >= kCap || !std::isfinite(pkt.peak) ||
      !std::isfinite(pkt.omitted) || !std::isfinite(pkt.mass) || (o.Penalized() && !history.Active())) return std::nullopt;
  std::vector<sampling::Candidate> ranked;
  ranked.reserve(pkt.count);
  std::array<int, kCap> ids;
  float raw_peak = -INFINITY;
  for (int i = 0; i < pkt.count; ++i) {
    const auto [id, raw] = pkt.items[i];
    if (id < 0 || id >= vocab || !std::isfinite(raw)) return std::nullopt;
    ids[i] = id;
    raw_peak = std::max(raw_peak, raw);
    const float score = o.Penalized() ? history.Penalize(raw, id, o) : raw;
    if (!std::isfinite(score)) return std::nullopt;
    ranked.push_back({id, score});
  }
  if (raw_peak < pkt.peak) return std::nullopt;
  // Reject repeats before top-k truncation can hide a duplicate.
  const auto end = ids.begin() + pkt.count;
  std::sort(ids.begin(), end);
  if (std::adjacent_find(ids.begin(), end) != end) return std::nullopt;
  if (o.top_k > 0 && o.temperature > 0) {
    const int count = std::min(plan.k, pkt.count);
    std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(), sampling::Higher);
    ranked.resize(count);
  } else {
    std::sort(ranked.begin(), ranked.end(), sampling::Higher);
  }
  if (o.top_k && o.temperature > 0) {
    const bool exact_k = pkt.count >= plan.k && pkt.omitted < ranked.back().value;
    if (!exact_k && (o.top_p == 1 || !NucleusComplete(ranked, pkt, o))) return std::nullopt;
  } else if (plan.mass) {
    if (!NucleusComplete(ranked, pkt, o)) return std::nullopt;
  } else if (!(pkt.omitted < ranked.front().value + plan.margin)) {
    return std::nullopt;
  }
  if (!o.top_k && o.temperature > 0 && !plan.mass &&
      std::exp((pkt.omitted - ranked.front().value) / o.temperature) >= o.min_p) return std::nullopt;
  return sampling::FromCandidates(std::move(ranked), o, true);
}

#ifdef RABITQ_BENCH
namespace bench { extern int uncertified; }
#endif
inline std::optional<int> Draw(const Request& request, int vocab, const sampling::Options& o,
                               const sampling::PenaltyHistory& history, uint64_t position) {
  if (!request.packet) return std::nullopt;
  if (auto dist = Verify(*request.packet, vocab, o, history)) return dist->KeyedSample(o.seed, position);
#ifdef RABITQ_BENCH
  ++bench::uncertified;
#endif
  return std::nullopt;
}
}  // namespace crucible::rabitq
