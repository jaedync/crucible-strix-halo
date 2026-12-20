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

  // H2 regression: top_k > logits.size() with top_p < 1 must match FromLogits and stay monotonic with top_k == size.
  {
    const float wide[] = {-36.1f, -36.1f, 0.0f, 0.0f};
    const Options k4{.temperature = 1.0, .top_k = 4, .top_p = 0.5};
    const Options k5{.temperature = 1.0, .top_k = 5, .top_p = 0.5};
    const auto dense4 = FromLogits(wide, k4);
    const auto dense5 = FromLogits(wide, k5);
    const auto short5 = FromShortlist({{0, -36.1}, {1, -36.1}, {2, 0.0}, {3, 0.0}}, k5);
    assert(dense5.Ids() == short5.Ids() && dense5.Probabilities() == short5.Probabilities());
    assert(dense5.Ids() == dense4.Ids() && dense5.Probabilities() == dense4.Probabilities());
    assert(dense5.KeyedSample(1, 0) == short5.KeyedSample(1, 0));
    // M1 regression: top_k == 0 in FromShortlist must match FromLogits instead of wiping candidates.
    const Options k0{.temperature = 1.0, .top_k = 0, .top_p = 0.5};
    const auto dense0 = FromLogits(wide, k0);
    const auto short0 = FromShortlist({{2, 0.0}, {0, -36.1}, {3, 0.0}, {1, -36.1}}, k0);
    assert(dense0.Ids() == short0.Ids() && dense0.Probabilities() == short0.Probabilities());
    assert(dense0.KeyedSample(1, 0) == short0.KeyedSample(1, 0));
  }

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
  // M1 regression: negative token IDs must fail even when dropped by top_k.
  try {
    (void)FromShortlist({{0, 2.0}, {-1, 1.0}}, options);
    assert(false);
  } catch (const std::invalid_argument& error) {
    assert(std::string_view(error.what()) == "negative token mapping");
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
