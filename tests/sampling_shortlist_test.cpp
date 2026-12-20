// A bound on the candidate set may change work but must not change a single probability bit.
#include "../engine/runtime/sampling.h"
#include <cassert>
#include <numeric>

using namespace crucible::sampling;

int main() {
  // With k equal to the row width, a different sum order shifts the nucleus
  // by one token at the last representable cutoff below 1.
  const float logits[] = {-1, -6, -36, 0};
  const Options full{.temperature = 1, .top_k = 4, .top_p = std::nextafter(1., 0.)};
  const auto dense = FromLogits(logits, full);
  const auto compact = FromShortlist({{2, -36}, {3, 0}, {1, -6}, {0, -1}}, full);
  assert(dense.Ids() == compact.Ids() && dense.Probabilities() == compact.Probabilities());

  Options options;
  options.temperature = 0.8;
  options.top_k = 40;
  assert(UseShortlist(options));
  options.presence_penalty = 0.1;
  assert(!UseShortlist(options));
  options.presence_penalty = 0;
  for (int k : {0, 65, 1000}) {
    options.top_k = k;
    assert(!UseShortlist(options));
  }
  options.top_k = 1;
  // A bad logit must fail even when it falls outside the top-k cut.
  for (double invalid : {std::nan(""), std::numeric_limits<double>::infinity()}) {
    try {
      FromShortlist({{0, 2}, {1, invalid}}, options);
      assert(false);
    } catch (const std::invalid_argument& error) {
      assert(std::string_view(error.what()) == "nonfinite model logits");
    }
  }
  const double masked = -std::numeric_limits<double>::infinity();
  assert(FromShortlist({{0, masked}, {1, 1}}, options).Ids() == std::vector<int>{1});
  try {
    FromShortlist({{1, masked}}, options);
    assert(false);
  } catch (const std::invalid_argument& error) {
    assert(std::string_view(error.what()) == "model logits have no finite value");
  }
  options.top_p = 2;
  bool rejected = false;
  try {
    (void)FromShortlist({{0, 1.0}}, options);
  } catch (const std::invalid_argument& e) {
    rejected = e.what() == options.Error(std::numeric_limits<int>::max());
  }
  assert(rejected);
  options.top_p = 1;
  std::mt19937 rng(1007);
  constexpr int n = 300;
  std::vector<int> mapping(n);
  std::iota(mapping.begin(), mapping.end(), 7);
  for (int trial = 0; trial < 1000; ++trial) {
    std::shuffle(mapping.begin(), mapping.end(), rng);
    std::vector<float> x(n);
    for (float& v : x) v = int(rng() % 200) / 10.f;
    options.top_k = 1 + int(rng() % 64);
    options.top_p = trial % 2 ? 1.0 : (rng() % 100) / 100.;
    options.min_p = (rng() % 10) / 100.;
    std::vector<Candidate> shortlist = TopCandidates(x, mapping, options.top_k + rng() % 32);
    std::shuffle(shortlist.begin(), shortlist.end(), rng);
    const auto expected = FromLogits(x, options, mapping);
    const auto actual = FromShortlist(std::move(shortlist), options);
    assert(expected.Ids() == actual.Ids());
    assert(expected.Probabilities() == actual.Probabilities());
    assert(expected.KeyedSample(123, trial) == actual.KeyedSample(123, trial));
  }
}
