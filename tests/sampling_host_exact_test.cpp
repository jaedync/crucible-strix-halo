// The host sampling shortcuts (pruned keyed races, penalized rows without a copy, skipped exp calls, the tail-bin table)
// must not change a token, a probability bit or an error. Usage: sampling_host_exact_test [scale], for a longer run.
#include "sampling_host_reference.h"
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>

using namespace crucible::sampling;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
const float kNan = std::nanf("");

struct Random {
  std::mt19937_64 bits;
  uint64_t Below(uint64_t n) { return bits() % n; }
  bool OneIn(uint64_t n) { return Below(n) == 0; }
  double Unit() { return double(bits() >> 11) * 0x1p-53; }
  template <class T, size_t N> T Pick(const T (&values)[N]) { return values[Below(N)]; }
};

bool SameBits(double a, double b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }

bool SameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double x, double y) { return SameBits(x, y); });
}

// A result as text, or the message of the exception, so that both forms compare in one step.
std::string Outcome(const std::function<std::string()>& call) {
  try { return call(); } catch (const std::invalid_argument& error) { return std::string("error: ") + error.what(); }
}

std::string Text(const Distribution& d) {
  std::string text;
  for (size_t i = 0; i < d.Ids().size(); ++i)
    text += std::to_string(d.Ids()[i]) + ":" + std::to_string(std::bit_cast<uint64_t>(d.Probabilities()[i])) + " ";
  return text;
}

// Weights that stress the pruning bound: flat, peaked, equal, subnormal, and races that end in a tie or within a few ulp.
std::vector<double> RaceWeights(Random& random, const std::vector<int>& ids, uint64_t seed, uint64_t position) {
  std::vector<double> weights(ids.size(), 1);
  const unsigned kind = unsigned(random.Below(6));
  const double scale = random.Unit() * 40;
  for (size_t i = 0; i < ids.size(); ++i) {
    double& w = weights[i];
    if (kind == 1) w = random.Unit() + 0x1p-60;
    if (kind == 2) w = std::exp(-scale * random.Unit());
    if (kind == 3) w = random.OneIn(3) ? std::numeric_limits<double>::denorm_min() * double(1 + random.Below(9)) : random.Unit();
    if (kind >= 4) w = -std::log(KeyedUniform(seed, position, ids[i])) * 0x1p-8;
    if (kind == 5)
      for (uint64_t step = random.Below(4); step; --step) w = std::nextafter(w, 0);
  }
  if (random.OneIn(4)) weights[random.Below(ids.size())] *= 100;
  return weights;
}

void KeyedRaces(int trials) {
  Random random{std::mt19937_64(816)};
  for (int trial = 0; trial < trials; ++trial) {
    const size_t n = trial % 64 == 0 ? 4096 : 1 + random.Below(trial % 8 ? 96 : 1024);
    std::vector<int> ids(n);
    int next = 0;
    for (int& id : ids) { next += 1 + int(random.Below(3)); id = next; }
    const uint64_t seed = random.OneIn(4) ? random.Below(3) : random.bits(), position = random.Below(200000);
    const Distribution d(ids, RaceWeights(random, ids, seed, position));
    assert(d.KeyedSample(seed, position) == reference::KeyedSample(d, seed, position));
    const uint64_t mask = random.bits() & (random.OneIn(3) ? random.bits() & random.bits() : ~uint64_t(0));
    const auto legal = [&](int id) { return bool(mask >> (id % 64) & 1); };
    assert(d.KeyedSampleWhere(seed, position, legal) == reference::KeyedSampleWhere(d, seed, position, legal));
  }
}

Options RandomFilters(Random& random) {
  Options o;
  o.temperature = random.Pick({0.01, 0.05, 0.2, 0.7, 1.0, 1.7, 0.0});
  o.top_k = random.OneIn(3) ? int(1 + random.Below(80)) : 0;
  o.top_p = random.Pick({1.0, 1.0, 0.95, 0.5, 0.0});
  o.min_p = random.OneIn(4) ? 0.05 : 0;
  o.seed = random.bits();
  if (random.OneIn(60)) o.top_p = 1.5;  // an invalid request keeps its error
  return o;
}

void AddPenalties(Random& random, Options& o) {
  const uint64_t kinds = 1 + random.Below(15);
  if (kinds & 1) o.presence_penalty = random.Pick({-2.0, 0.4, 2.0});
  if (kinds & 2) o.frequency_penalty = random.Pick({-0.5, 0.3, 2.0});
  if (kinds & 4) o.repetition_penalty = random.Pick({0.01, 0.8, 1.3, 2.0});
  if (kinds & 8) {
    o.dry_multiplier = random.Pick({0.5, 3.0});
    o.dry_allowed_length = 1 + int(random.Below(3));
  }
}

std::vector<float> RandomRow(Random& random, size_t n) {
  std::vector<float> row(n);
  const double width = random.Pick({0.5, 8.0, 40.0, 2000.0});
  const bool rounded = random.OneIn(3), masked = random.OneIn(4);
  for (float& x : row) {
    x = float((random.Unit() - 0.7) * width);
    if (rounded) x = std::round(x);  // ties
    if (masked && random.OneIn(3)) x = -float(kInf);
  }
  if (random.OneIn(3)) row[random.Below(n)] = float(width);
  if (random.OneIn(5)) row[random.Below(n)] = random.Pick({3e38f, std::numeric_limits<float>::lowest(), 1e-42f, -1e-42f, 0.f, -0.f});
  if (random.OneIn(25)) row[random.Below(n)] = random.Pick({kNan, float(kInf)});
  return row;
}

PenaltyHistory RandomHistory(Random& random, int vocabulary) {
  std::vector<int> prompt(random.OneIn(6) ? 0 : random.Below(random.OneIn(4) ? size_t(vocabulary) : 40));
  for (int& id : prompt) id = int(random.Below(uint64_t(vocabulary)));
  PenaltyHistory history(prompt, prompt.size(), vocabulary);
  // A cycle gives DRY one long match. A random walk over few IDs gives it several continuations in any ID order.
  const uint64_t few = 1 + random.Below(5);
  const int first = int(random.Below(uint64_t(vocabulary)));
  const bool walk = random.OneIn(2);
  for (uint64_t i = random.Below(30); i; --i)
    history.Add((first + 701 * int(walk ? random.Below(few) : i % few)) % vocabulary);  // 701: more than one block apart
  if (random.OneIn(5)) { history.Add(first); history.Remove(first); }
  return history;
}

std::vector<int> RandomMapping(Random& random, size_t n, int vocabulary) {
  std::vector<int> mapping(size_t(std::max<int>(vocabulary, int(n))));
  std::iota(mapping.begin(), mapping.end(), 0);
  std::shuffle(mapping.begin(), mapping.end(), random.bits);
  mapping.resize(n);
  if (n > 1 && random.OneIn(6)) mapping[0] = mapping[1];
  if (random.OneIn(12)) mapping[random.Below(n)] = random.Pick({-1, vocabulary + 5});
  if (random.OneIn(20)) mapping.push_back(0);
  return mapping;
}

// Duplicate and out-of-order IDs are invalid only for the distribution, so compare the errors too.
void PenalizedRows(int trials) {
  Random random{std::mt19937_64(817)};
  int drawn = 0;
  for (int trial = 0; trial < trials; ++trial) {
    const int vocabulary = trial % 4 ? 1 + int(random.Below(80)) : 1024 + int(random.Below(1024));
    const PenaltyHistory history = RandomHistory(random, vocabulary);
    const size_t n = random.OneIn(15) ? 1 + random.Below(uint64_t(vocabulary)) : size_t(vocabulary);
    const std::vector<float> row = RandomRow(random, n);
    const std::vector<int> mapping = random.OneIn(3) ? RandomMapping(random, n, vocabulary) : std::vector<int>{};
    Options o = RandomFilters(random);
    AddPenalties(random, o);
    const uint64_t position = random.bits();
    const std::vector<float> before = row;

    const std::string token = Outcome([&] { return std::to_string(Draw(row, o, history, position, mapping)); });
    assert(token == Outcome([&] { return std::to_string(reference::Draw(row, o, history, position, mapping)); }));
    assert(Outcome([&] { return Text(PenalizedDistribution(row, o, history, mapping)); }) ==
           Outcome([&] { return Text(reference::FromLogits(reference::PenalizedCopy(row, o, history, mapping), o, mapping)); }));
    assert(!std::memcmp(row.data(), before.data(), n * sizeof(float)));

    // Apply and Patches come from one visitor; the direct copy checks the values of both.
    std::vector<float> applied = row, patched = row;
    const std::string error = Outcome([&] { history.Apply(applied, o, mapping); return ""; });
    assert(error == Outcome([&] {
      int64_t last = -1;
      for (const auto& [index, value] : history.Patches(row, o, mapping)) {
        assert(int64_t(index) > last);  // LogitRow needs increasing indexes
        last = index;
        patched[index] = value;
      }
      return "";
    }));
    if (!error.empty()) continue;
    const std::vector<float> copy = reference::PenalizedCopy(row, o, history, mapping);
    assert(!std::memcmp(applied.data(), copy.data(), n * sizeof(float)));
    assert(!std::memcmp(patched.data(), copy.data(), n * sizeof(float)));
    drawn += token.rfind("error", 0) != 0;
  }
  assert(drawn > trials / 2);
}

void CheckNucleusMass(std::span<const float> row, const Options& o, double peak) {
  const auto actual = GatherNucleus(LogitRow(row), o, {}, peak);
  const auto expected = reference::GatherNucleus(row, o, peak);
  assert(SameBits(actual.sum, expected.sum) && actual.high.size() == expected.high.size());
  for (size_t i = 0; i < actual.high.size(); ++i)
    assert(actual.high[i].token == expected.high[i].token && SameBits(actual.high[i].value, expected.high[i].value));
}

// Gaps around each limit: exp underflow (745.1 T), the engine's bound (750 T) and the half-ulp bound (38 T).
void SkippedWeights(int trials) {
  Random random{std::mt19937_64(826)};
  for (int trial = 0; trial < trials; ++trial) {
    const size_t n = trial % 4 ? 1 + random.Below(64) : 2048;  // the half-ulp bound starts in the second 1024
    Options o;
    o.temperature = random.Pick({0.01, 0.05, 0.2, 0.7, 1.0});
    o.top_p = random.Pick({0.05, 0.5, 0.95, 0.999999, 1.0});
    o.seed = random.bits();
    const float peak = float(random.Unit() * 60 - 30);
    std::vector<float> row(n);
    for (float& x : row) {
      const double edge = random.Pick({0.0, 1.0, 10.0, 36.0, 36.7, 37.4, 38.0, 60.0, 745.13, 746.0, 750.0, 900.0});
      x = float(peak - (edge + (random.Unit() - .5) * random.Pick({0.0, 1e-3, 2.0})) * o.temperature);
      x = std::min(x, peak);
      if (random.OneIn(30)) x = -float(kInf);
    }
    row[random.OneIn(3) ? n - 1 : random.Below(n)] = peak;
    if (random.OneIn(4)) {  // one weight of 1, then weights of about half an ulp: each can move the sum by one bit
      row.assign(2048, -float(kInf));
      row[random.Below(1024)] = peak;
      for (size_t i = 1024; i < row.size(); ++i) row[i] = float(peak - (35.5 + random.Unit() * 3) * o.temperature);
    }
    CheckNucleusMass(row, o, peak);
    const Distribution wide = FromLogits(row, o), direct = reference::FromLogits(row, o);
    assert(wide.Ids() == direct.Ids() && SameBits(wide.Probabilities(), direct.Probabilities()));
    assert(Draw(row, o, PenaltyHistory{}, uint64_t(trial)) == reference::KeyedSample(direct, o.seed, uint64_t(trial)));
  }
}

// exp rounds up to the smallest double for a gap of 745.05. That is half an ulp of a sum below 2^-1020, so the weight
// moves an odd sum by one ulp. Later weights carry this ulp to the nucleus cut, where it decides whether a token stays.
void SubnormalWeights() {
  constexpr float kTiny = -745.049988f;
  const std::vector<float> head{-707.010132f, -718.789001f, -733.410828f, -743.746948f};
  double without = 0;  // the sum of a row that loses the tiny weights
  for (const float x : head) without += std::exp(double(x));
  assert(SameBits(without, 0x1.fffffffffffffp-1021) && std::exp(double(kTiny)) == 0x1p-1074);
  double with = without + 0x1p-1074;
  assert(with == 0x1p-1020);

  std::vector<float> row(1024, -float(kInf));  // the tiny weights start in the second block
  std::copy(head.begin(), head.end(), row.begin());
  row.insert(row.end(), 96, kTiny);
  Options o{.temperature = 1, .top_p = .9};
  CheckNucleusMass(row, o, 0);

  // Each step takes the next logit that keeps the two sums apart. The last one is a weight of 0.75 before two peaks.
  constexpr float kLast = -0.28768f;
  for (float x = head[0]; x < kLast - 1;) {
    x = std::min(x + 2.6f, kLast);
    const bool last = x == kLast;
    const auto apart = [&](double w) {
      return last ? without + w + 1 + 1 != with + w + 1 + 1 : without + w != with + w;
    };
    while (!apart(std::exp(double(x)))) x = std::nextafter(x, -float(kInf));
    without += std::exp(double(x));
    with += std::exp(double(x));
    row.push_back(x);
  }
  const int cut = int(row.size()) - 1;
  row.insert(row.end(), 2, 0.f);
  without += 2, with += 2;
  o.top_p = 2 / with - 0x1p-48;
  while (!(o.top_p * with > 2)) o.top_p = std::nextafter(o.top_p, 1);
  assert(o.top_p * without <= 2);
  CheckNucleusMass(row, o, 0);
  int drawn = 0;
  for (o.seed = 0; o.seed < 64; ++o.seed) {
    const int expected = reference::KeyedSample(reference::FromLogits(row, o), o.seed, 0);
    const auto actual = TrySparseDraw(LogitRow(row), o, 0, {});
    assert(!actual || *actual == expected);
    assert(Draw(row, o, PenaltyHistory{}, 0) == expected);
    drawn += expected == cut;
  }
  assert(drawn > 0);
}

// Few candidates near the peak: any of them can win the race, so a wrong early rejection changes the token.
void SparseRaces(int trials) {
  Random random{std::mt19937_64(818)};
  int moved = 0;
  for (int trial = 0; trial < trials; ++trial) {
    std::vector<float> row(1024, random.OneIn(2) ? -float(kInf) : -200.f);
    Options o;
    o.temperature = random.Pick({0.05, 0.7, 1.0, 3.0});
    o.min_p = random.OneIn(5) ? 0.02 : 0;
    o.seed = random.bits();
    const size_t top = random.Below(row.size());
    for (uint64_t near = 1 + random.Below(12); near; --near)
      row[random.Below(row.size())] = float(-random.Unit() * random.Pick({2.0, 9.0, 20.0}) * o.temperature);
    row[top] = 0;
    const int token = Draw(row, o, PenaltyHistory{}, uint64_t(trial));
    assert(token == reference::KeyedSample(reference::FromLogits(row, o), o.seed, uint64_t(trial)));
    moved += token != int(top);
  }
  assert(moved > trials / 20);
}

// Temperatures at the ends of the double range: the bounds overflow or become subnormal.
void ExtremeTemperatures() {
  const std::vector<float> row{0.f, -1e-45f, -1.f, 5.f, -3e38f, 3e38f, -float(kInf), 3e38f};
  for (const double t : {5e-324, 1e-310, 1e-300, 1e-40, 1e30, 1e36, 1e300, 1.7e308}) {
    Options o{.temperature = t, .top_p = .9};
    CheckNucleusMass(row, o, 3e38f);
    const Distribution actual = FromLogits(row, o), expected = reference::FromLogits(row, o);
    assert(actual.Ids() == expected.Ids() && SameBits(actual.Probabilities(), expected.Probabilities()));
  }
}

// The same temperatures on rows that take the sparse path, with values past the first block. Logits a few subnormal
// steps apart make gaps of a few units at the lowest temperatures, and logits of 1e38 do so at the highest.
void ExtremeSparseRows(int trials) {
  Random random{std::mt19937_64(1021)};
  int drawn = 0;
  for (int trial = 0; trial < trials; ++trial) {
    Options o;
    o.temperature = random.Pick({5e-324, 1e-310, 1e-300, 4e-47, 4e-46, 1e-40, 1e30, 1e36, 1e37, 1e300, 1.7e308});
    o.top_p = random.OneIn(2) ? 1 : random.Pick({0.5, 0.9, 0.9999});
    o.min_p = random.OneIn(5) ? 0.02 : 0;
    o.seed = random.bits();
    const float step = random.Pick({1.4e-45f, 1e-39f, 1.f, 1e34f});
    const float peak = random.Pick({0.f, 3e38f, -3e38f});
    std::vector<float> row(1024 + random.Below(2048));
    for (float& x : row) x = random.OneIn(20) ? -float(kInf) : std::max(peak - step * float(random.Below(40000)), -3.4e38f);
    for (uint64_t near = 1 + random.Below(40); near; --near)
      row[random.Below(row.size())] = std::max(peak - step * float(random.Below(50)), -3.4e38f);
    row[random.Below(row.size())] = peak;
    CheckNucleusMass(row, o, peak);
    assert(SparseRace(row, o, uint64_t(trial), {}, peak) == reference::SparseRace(row, o, uint64_t(trial), {}, peak));
    const int expected = reference::KeyedSample(reference::FromLogits(row, o), o.seed, uint64_t(trial));
    const auto actual = TrySparseDraw(LogitRow(row), o, uint64_t(trial), {});
    assert(!actual || *actual == expected);
    drawn += actual.has_value();
  }
  assert(drawn > trials / 4);
}

void TailBins(int trials) {
  const auto& edges = TailEdgeWeights();
  assert(edges.size() == 97);
  for (int i = 0; i < 97; ++i) {
    volatile double gap = -kTailStart - double(i) / kBinsPerUnit;  // a run-time call, not a folded constant
    assert(SameBits(edges[size_t(i)], std::exp(gap)));
  }
  Random random{std::mt19937_64(655)};
  int certified = 0;
  for (int trial = 0; trial < trials; ++trial) {
    Shortlist list{};
    list.count = 1 + unsigned(random.Below(trial % 16 ? 48 : kShortlistLimit));
    Options o;
    o.temperature = 0.05 + random.Unit() * 1.5;
    o.top_p = random.Pick({0.3, 0.8, 0.95, 0.999, 0.9999, 1.0});  // 1 takes the race, not the tail bound
    o.min_p = random.OneIn(4) ? 0.02 : 0;
    o.seed = random.bits();
    for (unsigned i = 0; i < list.count; ++i) {
      list.ids[i] = int(i * 7 + random.Below(7));
      list.values[i] = float(10 - random.Unit() * 8 * o.temperature);
    }
    for (unsigned& bin : list.tail) bin = random.OneIn(3) ? unsigned(random.Below(1 + random.Below(3000))) : 0;
    if (random.OneIn(4)) list.masked_mass = random.Below(uint64_t(1) << 50);
    const auto actual = ShortlistDraw(list, o, uint64_t(trial));
    assert(actual == reference::ShortlistDraw(list, o, uint64_t(trial)));
    certified += actual.has_value();
  }
  assert(certified > trials / 4 && certified < trials);  // both outcomes occur
}

}  // namespace

int main(int argc, char** argv) {
  const int scale = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
  KeyedRaces(4000 * scale);
  PenalizedRows(4000 * scale);
  SkippedWeights(4000 * scale);
  SparseRaces(4000 * scale);
  SubnormalWeights();
  ExtremeTemperatures();
  ExtremeSparseRows(1000 * scale);
  TailBins(4000 * scale);
  std::printf("sampling_host_exact_test: ok (%d rows)\n", 21000 * scale);
}
