// Keep the simple full-sort algorithm as an oracle for faster nucleus filtering.
#include "../engine/runtime/sampling.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace crucible::sampling;

static Distribution Reference(std::span<const float> logits, const Options& options, std::span<const int> mapping) {
  std::vector<Candidate> candidates;
  Candidate best{-1, -INFINITY};
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) continue;
    Candidate item{mapping.empty() ? int(i) : mapping[i], logits[i]};
    if (best.token < 0 || Higher(item, best)) best = item;
    candidates.push_back(item);
  }
  if (options.temperature == 0) return Distribution::Point(best.token);
  if (options.top_k > 0) {
    // Top-k sums in rank order. A partition alone changes the crossing near top_p = 1.
    std::sort(candidates.begin(), candidates.end(), Higher);
    candidates.resize(std::min(candidates.size(), size_t(options.top_k)));
  }
  double sum = 0;
  for (Candidate& item : candidates) { item.value = std::exp((item.value - best.value) / options.temperature); sum += item.value; }
  if (options.top_p < 1) {
    std::sort(candidates.begin(), candidates.end(), Higher);
    size_t keep = 0;
    double prefix = 0;
    do { prefix += candidates[keep++].value; }
    while (keep < candidates.size() && prefix < options.top_p * sum);
    candidates.resize(keep);
  }
  std::vector<Candidate> kept;
  for (const Candidate& item : candidates) if (item.value > 0 && item.value >= options.min_p) kept.push_back(item);
  std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) { return a.token < b.token; });
  std::vector<int> ids;
  std::vector<double> weights;
  for (const Candidate& item : kept) { ids.push_back(item.token); weights.push_back(item.value); }
  return Distribution(std::move(ids), std::move(weights));
}

static void GeneratedFilters() {
  std::mt19937_64 rng(35397);
  const double temps[] = {0, 1e-300, 0.5, 1, 1e300};
  const double cutoffs[] = {0, 0.125, 0.9, std::nextafter(1., 0.), 1};
  constexpr float peak = std::numeric_limits<float>::max();
  for (int trial = 0; trial < 4096; ++trial) {
    std::vector<float> logits(2 + rng() % 80);
    for (auto& v : logits) v = float(int(rng() % 33) - 16);
    if (trial % 2) logits.back() = -INFINITY;
    if (trial % 3 == 0) logits[0] = trial % 2 ? peak : -peak;
    Options o;
    o.temperature = temps[rng() % std::size(temps)];
    o.top_k = int(rng() % (logits.size() + 8));
    o.top_p = cutoffs[rng() % std::size(cutoffs)];
    o.min_p = cutoffs[rng() % std::size(cutoffs)];
    o.seed = rng();
    const auto dist = FromLogits(logits, o);
    const auto expected = Reference(logits, o, {});
    if (dist.Ids() != expected.Ids() || dist.Probabilities() != expected.Probabilities()) {
      std::fprintf(stderr, "trial=%d logits=%zu T=%g k=%d top_p=%.17g min_p=%g actual=%zu reference=%zu\n",
                   trial, logits.size(), o.temperature, o.top_k, o.top_p, o.min_p, dist.Ids().size(), expected.Ids().size());
      assert(false);
    }
    assert(dist.KeyedSample(o.seed, trial) == expected.KeyedSample(o.seed, trial));
    const auto& probs = dist.Probabilities();
    assert(std::all_of(probs.begin(), probs.end(), [](double p) { return p > 0 && p <= 1; }));
    assert(std::abs(std::accumulate(probs.begin(), probs.end(), 0.) - 1.) < 1e-12);
  }
}

int main() {
  {
    // H2 regression: top_k > logits.size() with top_p < 1 must keep rank-order summation and stay monotonic.
    const float wide[] = {-36.1f, -36.1f, 0.0f, 0.0f};
    const Options k4{.temperature = 1.0, .top_k = 4, .top_p = 0.5};
    const Options k5{.temperature = 1.0, .top_k = 5, .top_p = 0.5};
    const auto d4 = FromLogits(wide, k4);
    const auto d5 = FromLogits(wide, k5);
    const auto r5 = Reference(wide, k5, {});
    assert(d5.Ids() == r5.Ids() && d5.Probabilities() == r5.Probabilities());
    assert(d5.Ids() == d4.Ids() && d5.Probabilities() == d4.Probabilities());
    assert(d5.KeyedSample(1, 0) == d4.KeyedSample(1, 0));
  }
  GeneratedFilters();
  std::mt19937_64 random(7654321);
  size_t cases = 0;
  for (int size : {7, 64, 65, 129, 1024, 10000}) {
    std::vector<float> logits(size);
    std::vector<int> mapping(size);
    std::iota(mapping.begin(), mapping.end(), 0);
    std::shuffle(mapping.begin(), mapping.end(), random);
    for (float& value : logits) value = float(int(random() % 101) - 50) / 10;
    for (double temperature : {0., 0.0001, 0.7, 2.})
      for (int top_k : {0, 1, 50})
        for (double top_p : {0., 0.1, 0.5, 0.95, 0.999999, 1.})
          for (double min_p : {0., 0.05, 1.}) {
            Options options;
            options.temperature = temperature; options.top_k = top_k; options.top_p = top_p; options.min_p = min_p;
            const auto expected = Reference(logits, options, mapping);
            const auto actual = FromLogits(logits, options, mapping);
            assert(expected.Ids() == actual.Ids());
            assert(expected.Probabilities() == actual.Probabilities());
            ++cases;
          }
  }
  std::printf("PASS: %zu filter cases match the full-sort reference bit for bit\n", cases);
}
