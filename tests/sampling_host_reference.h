// The direct form of the host sampling code: one std::exp for each weight, one std::log for each candidate and a full copy
// of a penalized row. sampling_host_exact_test.cpp compares the engine headers with it bit for bit.
#pragma once
#include "../engine/runtime/shortlist_draw.h"

namespace reference {

using namespace crucible::sampling;

inline double Rate(const Distribution& d, size_t i, uint64_t seed, uint64_t position) {
  return d.Probabilities()[i] / -std::log(KeyedUniform(seed, position, d.Ids()[i]));
}

// The largest rate over the legal support, ties to the lower ID. -1 for an empty support.
template <class Legal>
int KeyedSampleWhere(const Distribution& d, uint64_t seed, uint64_t position, Legal&& legal) {
  int best = -1;
  double best_rate = 0;
  for (size_t i = 0; i < d.Ids().size(); ++i) {
    if (!legal(d.Ids()[i])) continue;
    const double rate = Rate(d, i, seed, position);
    if (best < 0 || rate > best_rate) { best_rate = rate; best = d.Ids()[i]; }  // the IDs increase
  }
  return best;
}

inline int KeyedSample(const Distribution& d, uint64_t seed, uint64_t position) {
  return KeyedSampleWhere(d, seed, position, [](int) { return true; });
}

inline std::vector<float> PenalizedCopy(std::span<const float> logits, const Options& o, const PenaltyHistory& history,
                                        std::span<const int> mapping) {
  std::vector<float> copy(logits.begin(), logits.end());
  constexpr float kMax = std::numeric_limits<float>::max();
  if (!mapping.empty() && mapping.size() != logits.size())
    throw std::invalid_argument("empty logits or mismatched token mapping");
  const auto dry_only = [&](float& x, int token) {
    const float pen = history.DryPenalty(token, o);
    if (pen == 0.f || !std::isfinite(x)) return;
    const float v = x - pen;
    x = std::isnan(v) ? x : std::clamp(v, -kMax, kMax);
  };
  const auto penalize = [&](float& x, int token) {
    if (o.BasePenalized()) x = history.Listed(token) ? history.Penalize(x, token, o) : x;
    else dry_only(x, token);
  };
  if (!mapping.empty()) {
    for (size_t i = 0; i < copy.size(); ++i) penalize(copy[i], mapping[i]);
    return copy;
  }
  for (const int token : history.ListedTokens()) {
    if (size_t(token) >= copy.size()) {
      if (!o.BasePenalized() && history.DryPenalty(token, o) == 0.f) continue;
      throw std::invalid_argument("penalty token is outside the logits row");
    }
    penalize(copy[size_t(token)], token);
  }
  return copy;
}

inline Distribution FromCandidates(std::vector<Candidate> candidates, const Options& options, bool sorted) {
  if (candidates.empty()) throw std::invalid_argument("model logits have no finite value");
  const Candidate best = sorted ? candidates.front() : *std::min_element(candidates.begin(), candidates.end(), Higher);
  if (options.temperature == 0) return Distribution::Point(best.token);
  double sum = 0;
  for (Candidate& item : candidates) {
    item.value = std::exp((item.value - best.value) / options.temperature);
    sum += item.value;
  }
  if (options.top_p < 1) Nucleus(candidates, sum, options.top_p);
  std::erase_if(candidates, [&](const Candidate& c) { return !(c.value > 0 && c.value >= options.min_p); });
  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.token < b.token; });
  std::vector<int> ids;
  std::vector<double> weights;
  for (const Candidate& item : candidates) { ids.push_back(item.token); weights.push_back(item.value); }
  return Distribution(std::move(ids), std::move(weights));
}

inline Distribution FromLogits(std::span<const float> logits, const Options& o, std::span<const int> mapping = {}) {
  if (logits.empty() || (!mapping.empty() && mapping.size() != logits.size()))
    throw std::invalid_argument("empty logits or mismatched token mapping");
  if (const std::string error = o.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  const bool cut = o.temperature > 0 && o.top_k > 0 && size_t(o.top_k) < logits.size();
  const bool ranked = cut || (o.temperature > 0 && o.top_k > 0 && o.top_p < 1);
  if (cut)
    for (const int token : mapping)
      if (token < 0) throw std::invalid_argument("negative token mapping");
  std::vector<Candidate> all;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<float>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    if (!std::isfinite(logits[i])) continue;
    all.push_back({mapping.empty() ? int(i) : mapping[i], logits[i]});
    if (all.back().token < 0) throw std::invalid_argument("negative token mapping");
  }
  if (ranked) std::sort(all.begin(), all.end(), Higher);
  if (cut && all.size() > size_t(o.top_k)) all.resize(size_t(o.top_k));
  return reference::FromCandidates(std::move(all), o, ranked);
}

inline int Draw(std::span<const float> logits, const Options& o, const PenaltyHistory& history, uint64_t position,
                std::span<const int> mapping) {
  if (o.temperature == 0) return PenalizedArgmax(logits, o, history, mapping);  // one pass over the row, no copy
  const std::vector<float> copy = PenalizedCopy(logits, o, history, mapping);
  return KeyedSample(reference::FromLogits(copy, o, mapping), o.seed, position);
}

inline NucleusMass GatherNucleus(std::span<const float> logits, const Options& o, double peak) {
  NucleusMass mass;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double w = std::exp((double(logits[i]) - peak) / o.temperature);
    mass.sum += w;
    if (w >= kNucleusCutoff) mass.high.push_back({int(i), w});
  }
  return mass;
}

// The race over every value within 48 * temperature of the peak. nullopt when the two best rates are too close.
inline std::optional<int> SparseRace(std::span<const float> logits, const Options& o, uint64_t pos,
                                     std::span<const int> mapping, double peak) {
  int winner = -1;
  double best = 0, second = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] < peak - 48 * o.temperature) continue;
    const double w = std::exp((logits[i] - peak) / o.temperature);
    if (w < o.min_p) continue;
    const int token = mapping.empty() ? int(i) : mapping[i];
    const double rate = w / -std::log(KeyedUniform(o.seed, pos, token));
    if (rate > best) {
      second = best;
      best = rate;
      winner = token;
    } else second = std::max(second, rate);
  }
  if (second >= best * (1 - 0x1p-40)) return std::nullopt;
  return winner;
}

inline std::optional<int> ShortlistDraw(const Shortlist& list, const Options& o, uint64_t pos) {
  if (!list.count || list.count > kShortlistLimit) return std::nullopt;
  const double peak = *std::max_element(list.values, list.values + list.count);
  if (o.top_p == 1) return reference::SparseRace({list.values, list.count}, o, pos, {list.ids, list.count}, peak);
  std::vector<Candidate> high;
  double sum = 0;
  for (unsigned i = 0; i < list.count; ++i) {
    const double w = std::exp((list.values[i] - peak) / o.temperature);
    high.push_back({list.ids[i], w});
    sum += w;
  }
  sum += double(list.masked_mass) * 0x1p-52;
  double lo = sum, hi = sum + crucible::kVocab * std::exp(-kTailStart - double(kTailBins) / kBinsPerUnit);
  for (int i = 0; i < kTailBins; ++i) {
    lo += list.tail[i] * std::exp(-kTailStart - double(i + 1) / kBinsPerUnit);
    hi += list.tail[i] * std::exp(-kTailStart - double(i) / kBinsPerUnit);
  }
  constexpr double slack = 1e-8;
  auto dist = CertifiedDistribution(std::move(high), lo * (1 - slack), hi * (1 + slack), o,
                                    std::exp(-kTailStart) * (1 + slack));
  if (!dist) return std::nullopt;
  return reference::KeyedSample(*dist, o.seed, pos);
}

}  // namespace reference
