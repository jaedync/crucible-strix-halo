// The host side of the sampling shortlist: the certified draw from one packet. No HIP, so CPU tests can include it.
#pragma once
#include "../exl3/head_support.h"
#include "../model/flashnext/geometry.h"
#include "sampling_penalty.h"

#include <array>

namespace crucible::sampling {

constexpr int kShortlistLimit = 1024;
constexpr int kTailStart = 8;
constexpr int kBinsPerUnit = 4;
constexpr int kTailBins = 96;
struct Shortlist {
  unsigned count;
  unsigned tail[kTailBins];
  unsigned long long masked_mass;
  int ids[kShortlistLimit];
  float values[kShortlistLimit];
};

inline std::optional<float> ChosenLogit(const Shortlist& list, int chosen) {
  if (list.count > kShortlistLimit) return std::nullopt;
  for (unsigned i = 0; i < list.count; ++i)
    if (list.ids[i] == chosen) return list.values[i];
  return std::nullopt;
}

// exp(-gap) at the kTailBins + 1 edges of the tail bins. The gaps depend only on constants, so one table serves every
// row. A bin's bounds are two neighboring entries.
inline const std::array<double, kTailBins + 1>& TailEdgeWeights() {
  static const auto table = [] {
    std::array<double, kTailBins + 1> weights{};
    for (int i = 0; i <= kTailBins; ++i) weights[i] = std::exp(-kTailStart - double(i) / kBinsPerUnit);
    return weights;
  }();
  return table;
}

// Bound the omitted mass by both ends of each bin. The slack covers rounding
// in the bin index and in the reference's sequential sum (kVocab * DBL_EPSILON).
inline std::optional<int> ShortlistDraw(const Shortlist& list, const Options& o, uint64_t pos) {
  if (!list.count || list.count > kShortlistLimit) return std::nullopt;
  const std::span<const float> values(list.values, list.count);
  const double peak = *std::max_element(values.begin(), values.end());
  if (o.top_p == 1) return SparseRace(values, o, pos, {list.ids, list.count}, peak);
  std::vector<Candidate> high;
  double sum = 0;
  for (unsigned i = 0; i < list.count; ++i) {
    const double w = std::exp((list.values[i] - peak) / o.temperature);
    high.push_back({list.ids[i], w});
    sum += w;
  }
  // The 1e-8 interval also covers SupportTailWeight error and fixed-point truncation.
  sum += double(list.masked_mass) * 0x1p-52;
  const auto& edges = TailEdgeWeights();
  double lo = sum, hi = sum + kVocab * std::exp(-kTailStart - double(kTailBins) / kBinsPerUnit);
  for (int i = 0; i < kTailBins; ++i) {
    lo += list.tail[i] * edges[i + 1];
    hi += list.tail[i] * edges[i];
  }
  constexpr double slack = 1e-8;
  return CertifiedNucleus(std::move(high), lo * (1 - slack), hi * (1 + slack), o, pos,
                          std::exp(-kTailStart) * (1 + slack));
}

}  // namespace crucible::sampling
