// The reference builds the full distribution, even when one token has almost all the mass.
#include "../engine/runtime/sampling_penalty.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace crucible::sampling;

static void Compare(const std::vector<float>& row, const Options& o, uint64_t pos,
                    std::span<const int> ids = {}, bool require_sparse = false) {
  const int expected = FromLogits(row, o, ids).KeyedSample(o.seed, pos);
  const auto token = TrySparseDraw(row, o, pos, ids);
  if (require_sparse) assert(token);
  if (token) assert(*token == expected);
  assert(Draw(row, o, PenaltyHistory{}, pos, ids) == expected);
}

static void FuzzRows() {
  std::mt19937_64 rng(5169);
  std::vector<int> ids(1025);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<float> row(ids.size());
  for (unsigned trial = 0; trial < 1200; ++trial) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (float& x : row) x = rng() % 7 == 0 ? -INFINITY : float(rng() % 97) - 80.f;
    row[trial % row.size()] = trial % 3 ? 21.f : 5.f;
    Options o;
    o.seed = rng();
    o.temperature = trial % 13 ? 0.05 + double(rng() % 500) / 100. : 1e-100;
    o.min_p = trial % 5 ? 0 : .02;
    o.top_p = trial % 2 ? 1 : double(rng() % 101) / 100.;
    Compare(row, o, rng(), trial % 3 ? std::span<const int>(ids) : std::span<const int>{});
  }
}

static void Boundaries() {
  std::vector<float> row(248320, -28.f);
  row.back() = 5.f;
  row[0] = 4.f;
  Options o;
  o.temperature = 1;
  for (double p : {0., .75, .95, 1.}) {
    o.top_p = p;
    Compare(row, o, 987, {}, true);
  }
  row[0] = -INFINITY;
  row[1] = 5.f;
  row[2] = 5.f;
  for (double p : {std::nextafter(.5, 0.), .5, std::nextafter(.5, 1.)}) {
    o.top_p = p;
    Compare(row, o, 127);
  }
  // Invalid data and unsupported requests must still go through the reference checks.
  for (float bad : {INFINITY, NAN}) {
    row[17] = bad;
    assert(!TrySparseDraw(row, o, 0, {}));
  }
  row.assign(row.size(), -INFINITY);
  assert(!TrySparseDraw(row, o, 0, {}));
  row[0] = 1;
  o.top_k = 17;
  assert(!TrySparseDraw(row, o, 0, {}));
  o.top_k = 0;
  std::vector<int> ids(row.size(), 0);
  assert(!TrySparseDraw(row, o, 0, ids));
  ids.pop_back();
  assert(!TrySparseDraw(row, o, 0, ids));
}

// Set T so the second token's weight equals its noise divided by the first
// token's noise. Only the reference can resolve the two rounded divisions.
static void CloseRaces() {
  std::vector<float> row(1024, -INFINITY);
  Options o;
  for (uint64_t pos = 0; pos < 128; ++pos) {
    const double a = -std::log(KeyedUniform(o.seed, pos, 0));
    const double b = -std::log(KeyedUniform(o.seed, pos, 1));
    row[0] = a > b ? 1.f : 0.f;
    row[1] = 1.f - row[0];
    o.temperature = -1. / std::log(std::min(a, b) / std::max(a, b));
    assert(!TrySparseDraw(row, o, pos, {}));
    Compare(row, o, pos);
  }
  // Many individually small weights together can change the nucleus.
  row.assign(8192, -12.f);
  row.front() = 0;
  o.temperature = 1;
  o.top_p = .999;
  assert(!TrySparseDraw(row, o, 0, {}));
  Compare(row, o, 0);
}

static void IntervalCertificates() {
  Options o;
  o.temperature = 1;
  o.top_p = .5;
  const std::vector<Candidate> high{{7, .5}, {2, 1}, {5, .25}};
  // Full mass straddles 2, so the crossing token depends on the missing weights.
  assert(!CertifiedNucleus(high, 1.9, 2.1, o, 0, 0));
  assert(CertifiedNucleus(high, 1.9, 2., o, 0, 0) == 2);
  assert(!CertifiedNucleus(high, 2.1, 2.2, o, 0, .5));
  assert(!CertifiedNucleus(high, 4., 5., o, 0, .01));
  for (uint64_t pos = 0; pos < 100; ++pos)
    assert(CertifiedNucleus(high, 2.1, 2.2, o, pos, .1) == Distribution({2, 7}, {1., .5}).KeyedSample(0, pos));
}

int main() {
  CloseRaces();
  IntervalCertificates();
  FuzzRows();
  Boundaries();
  std::puts("sampling_sparse_test: ok");
}
