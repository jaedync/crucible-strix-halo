// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../engine/exl3/rabitq_policy.h"
#include <array>
#include <bit>
#include <cstdio>
#include <numeric>
#include <vector>

namespace crucible::rabitq::bench {
inline int Median(std::vector<int> values) {
  if (values.empty()) return 0;
  auto mid = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), mid, values.end());
  return *mid;
}

struct Tail {
  double lo = 0, hi = 0, sum = 0, sum2 = 0, sum4 = 0;
  long total = 0, zero = 0;
  std::array<long, 7> exceed{}, misses{};
  std::array<std::vector<int>, 7> survivors, nested;
  void Add(double z) {
    if (!std::isfinite(z)) throw std::runtime_error("nonfinite residual");
    lo = std::min(lo, z); hi = std::max(hi, z);
    sum += z; sum2 += z*z; sum4 += z*z*z*z;
    ++total;
    for (int k = 0; k < 7; ++k) exceed[k] += std::abs(z) >= k + 2;
  }
};
static Tail tails[2];
static long audited = 0, mismatch = 0, cs = 0, queries = 0;

// Audit the actual pair of upper scores for every vocabulary row, even
// when the live pipeline would skip the second plane or the exact row.
void Inspect(int n, const AuditRow* rows, const float* full) {
  ++queries;
  std::vector<int> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  for (int i : ids) {
    ++audited;
    const auto& a = rows[i];
    if (!std::isfinite(full[i]) || !std::isfinite(a.exact))
      throw std::runtime_error("invalid reference");
    mismatch += std::bit_cast<unsigned>(full[i]) != std::bit_cast<unsigned>(a.exact);
    for (int s : {0, 1}) {
      cs += !(std::isfinite(a.cs_lo[s]) && std::isfinite(a.cs_hi[s]) &&
              a.cs_lo[s] <= full[i] && full[i] <= a.cs_hi[s]);
      if (!std::isfinite(a.upper[s])) throw std::runtime_error("nonfinite upper");
      if (a.sigma[s] > 0) tails[s].Add((double(full[i]) - a.estimate[s]) / a.sigma[s]);
      else ++tails[s].zero;
    }
  }
  std::sort(ids.begin(), ids.end(), [&](int i, int j) {
    return full[i] > full[j] || (full[i] == full[j] && i < j);
  });
  const double peak = full[ids[0]];
  double mass = 0, prefix = 0;
  for (int i = 0; i < n; ++i) mass += std::exp(full[i] - peak);
  int size = 0;
  while (prefix < .95 * mass && size < n) prefix += std::exp(full[ids[size++]] - peak);
  const double cutoff[] = {peak, full[ids[19]], full[ids[39]], full[ids[63]],
                           peak + std::log(.005), peak + std::log(.05), full[ids[size-1]]};
  for (int s : {0, 1}) {
    for (int k = 0; k < 7; ++k) {
      int kept = 0, nested = 0;
      for (int i = 0; i < n; ++i) {
        const bool live = rows[i].upper[s] >= cutoff[k];
        kept += live;
        nested += live && rows[i].upper[0] >= cutoff[k];
        tails[s].misses[k] += full[i] >= cutoff[k] && !live;
      }
      tails[s].survivors[k].push_back(kept);
      tails[s].nested[k].push_back(nested);
    }
  }
}

inline void Report() {
  std::printf("rows=%ld pairs=%ld cs=%ld different_bits=%ld\n", queries, audited, cs, mismatch);
  bool failed = !queries || mismatch || cs;
  constexpr const char* criteria[] = {"argmax", "top20", "top40", "top64", "minp005", "minp05", "topp95"};
  for (int s : {0, 1}) {
    auto& t = tails[s];
    const double mean = t.total ? t.sum / t.total : 0;
    const double var = t.total ? t.sum2 / t.total - mean * mean : 0;
    const double kurtosis = var > 0 ? t.sum4 / t.total / (var * var) : 0;
    std::printf("stage=%d zero=%ld mean=%.5f variance=%.5f kurtosis_raw=%.5f min=%.4f max=%.4f\n",
        s * 2, t.zero, mean, var, kurtosis, t.lo, t.hi);
    for (int k = 0; k < 7; ++k) {
      const double z = k + 2;
      const double limit = 2 * std::exp(-z*z / 2) * t.total;
      std::printf("z=%.0f count=%ld envelope=%.4g criterion=%s misses=%ld survivors=%d nested=%d\n",
                  z, t.exceed[k], limit, criteria[k], t.misses[k], Median(t.survivors[k]), Median(t.nested[k]));
      failed |= !t.total || t.misses[k] || t.exceed[k] > limit;
    }
  }
  if (failed) throw std::runtime_error("tail or parity check failed");
}
}  // namespace crucible::rabitq::bench
