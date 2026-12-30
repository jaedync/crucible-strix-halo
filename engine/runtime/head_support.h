// Certify the complete filtered support or request the original, unmodified head row.
#pragma once

#include "../exl3/head_support.h"
#include "constraint.h"

namespace crucible::sampling {

inline bool CanScreenSupport(const Options& o) {
  return o.temperature >= 0x1p-20 && o.temperature <= 0x1p20 && (o.top_k > 0 || o.top_p < 1 || o.min_p > 0) &&
         o.presence_penalty >= 0 && o.frequency_penalty >= 0 && o.repetition_penalty >= 1 && o.dry_multiplier >= 0;
}

inline std::optional<Distribution> VerifyHeadSupport(const HeadSupport& p, int vocab, const Options& o,
                                                      const PenaltyHistory& history,
                                                      std::span<const uint32_t> mask = {}) {
  if (vocab < 1 || vocab > 262144 || p.temperature != o.temperature || !CanScreenSupport(o) ||
      !o.Error(vocab).empty() || (o.Penalized() && !history.Active()) || p.invalid || !p.count ||
      p.count > kSupportCapacity || !std::isfinite(p.peak)) return std::nullopt;
  std::vector<Candidate> high;
  high.reserve(p.count);
  for (unsigned i = 0; i < p.count; ++i) {
    const auto [id, raw] = p.items[i];
    if (id < 0 || id >= vocab || !std::isfinite(raw) || raw > p.peak) return std::nullopt;
    if (!mask.empty() && !MaskAllows(mask, id)) continue;
    const float value = o.Penalized() && history.Listed(id) ? history.Penalize(raw, id, o) : raw;
    high.push_back({id, value});
  }
  if (high.empty()) return std::nullopt;
  std::sort(high.begin(), high.end(), Higher);
  const double shift = (p.peak - high.front().value) / o.temperature;
  constexpr double slack = 1e-8;  // Includes two differently ordered sums over <= 262144 terms.
  if (!(shift >= 0 && shift < kSupportGap - slack)) return std::nullopt;
  if (o.top_k > 0) {
    if (high.size() < size_t(o.top_k)) return std::nullopt;
    high.resize(size_t(o.top_k));
    if ((p.peak - high.back().value) / o.temperature >= kSupportGap - slack) return std::nullopt;
    return FromCandidates(std::move(high), o, true);
  }
  const double omitted = std::exp(shift - kSupportGap) * (1 + slack);
  if (o.top_p == 1) {
    if (o.min_p <= omitted) return std::nullopt;
    return FromCandidates(std::move(high), o);
  }
  const double peak = high.front().value;
  double sum = 0, tail = 0;
  for (auto& item : high) {
    item.value = std::exp((item.value - peak) / o.temperature);
    sum += item.value;
  }
  for (const double mass : p.tail) {
    if (!(mass >= 0)) return std::nullopt;
    tail += mass;
  }
  // Penalties can only decrease omitted logits. A grammar may reject all of them.
  const double lo = sum + (o.Penalized() || !mask.empty() ? 0 : tail);
  const double hi = sum + (tail + vocab * std::exp(-kSupportEnd)) * std::exp(shift);
  return CertifiedDistribution(std::move(high), lo * (1 - slack), hi * (1 + slack), o, omitted);
}

// The mask must reflect this position, including any accepted tool delimiter.
// A failed certificate leaves the grammar untouched for the full-row draw.
inline std::optional<int> TryHeadDraw(const HeadSupport& p, int vocab, const Options& o,
                                      const PenaltyHistory& history, uint64_t position, Constraint* grammar) {
  std::vector<uint32_t> mask;
  if (grammar && !grammar->Free()) grammar->FillMask(mask);
  const auto dist = VerifyHeadSupport(p, vocab, o, history, mask);
  if (!dist) return std::nullopt;
  const int token = dist->KeyedSample(o.seed, position);
  if (grammar && !grammar->Accept(token)) return std::nullopt;
  return token;
}

}  // namespace crucible::sampling
