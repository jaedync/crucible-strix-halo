// SPDX-License-Identifier: Apache-2.0
#include "kld_long.h"
#include <cassert>
#include <numeric>
#include <sstream>

namespace {
struct Fake {
  int end = -1, rows = 0;
  std::array<float, 6> scores{};
  void Reset() { end = 0; }
  void Target(std::span<const int> ids, int pos, int count) {
    // huffman::Project accepts only 1..4 rows in the exact readout.
    if (count>4) throw std::runtime_error("unsupported exact head width");
    assert(pos == end && count == int(ids.size()));
    for (int id : ids) assert(id == end++);
    rows = count;
  }
  void Commit(std::span<const int> ids, int pos, bool mtp) {
    assert(!mtp && pos + int(ids.size()) == end);
  }
  int LogitRows() const { return rows; }
  auto Logits(int i) {
    scores[0] = float(end - rows + i);
    return std::span<const float>(scores);
  }
};
}  // namespace

int main() {
  using namespace nano_kld;
  std::array<float,6> p{1000,1000,1000,1000,1000,1000}, q{0,0,0,0,0,1};
  auto same = Compare(p,p,1);
  assert(same.kl == 0 && same.top1 && same.top5);
  assert(std::abs(same.ref_nll - std::log(6.)) < 1e-12);
  auto drift = Compare(p,q,5);
  const double z = 5 + std::exp(1.);
  assert(std::abs(drift.kl - (std::log(z/6) - 1./6)) < 1e-12);
  assert(std::abs(drift.run_nll - (std::log(z)-1)) < 1e-12);
  assert(!drift.top1 && drift.top5);
  // Top-5 miss and ascending-ID boundary tie: rank-5 tie keeps IDs 0..4, excludes ID 5.
  std::array<float,6> p_hi{0,0,0,0,0,2}, q_tie{1,1,1,1,1,1};
  auto miss_tie = Compare(p_hi, q_tie, 5);
  assert(!miss_tie.top1 && !miss_tie.top5);
  std::array<float,6> p_rank5{0,0,0,0,2,0};
  auto hit_tie = Compare(p_rank5, q_tie, 4);
  assert(!hit_tie.top1 && hit_tie.top5);
  std::array<float,6> q_clear{5,4,3,2,1,0};
  auto miss_clear = Compare(p_hi, q_clear, 5);
  assert(!miss_clear.top1 && !miss_clear.top5);
  q[2] = INFINITY;
  try { Compare(p,q,1); assert(false); } catch (const std::runtime_error&) {}
  assert(TrunkField("")==R"("trunk":"stock")");
  const std::string digest(64,'a');
  assert(TrunkField(digest)=="\"trunk_digest\":\""+digest+"\"");
  assert(setenv("CRUCIBLE_NEMO_TRUNK","test-pack",1)==0);
  try {
    WithStockTrunk([] {
      assert(!std::getenv("CRUCIBLE_NEMO_TRUNK"));
      throw std::runtime_error("oracle failed");
    });
    assert(false);
  } catch (const std::runtime_error&) {}
  auto restored=[] {
    const auto* value=std::getenv("CRUCIBLE_NEMO_TRUNK");
    return value && std::string(value)=="test-pack";
  };
  assert(restored());
  WithStockTrunk([] { assert(!std::getenv("CRUCIBLE_NEMO_TRUNK")); });
  assert(restored());
  assert(unsetenv("CRUCIBLE_NEMO_TRUNK")==0);
  WithStockTrunk([] { assert(!std::getenv("CRUCIBLE_NEMO_TRUNK")); });
  assert(!std::getenv("CRUCIBLE_NEMO_TRUNK"));
  Fake net;
  for (int n : {2050, 4096, 8192}) {
    std::vector<int> ids(n);
    std::iota(ids.begin(),ids.end(),0);
    Scores agg;
    Replay(net,ids,[&](int pos, int target, auto logits) {
      assert(target == pos && logits[0] == pos-1);
      agg.Add(pos, pos > 2048 ? drift : same);
    });
    assert(net.end == n-1 && agg.all.kl.size() == size_t(n-1));
    assert(agg.before.kl.size() == 2048 && agg.after.kl.size() == size_t(n-2049));
    assert(agg.before.Mean() == 0 && agg.after.Mean() > 0);
    assert(!agg.Pass(agg.all.Mean()) && agg.Pass(1));
    std::ostringstream report;
    agg.Write(report);
    assert(report.str().find("\"reference_ppl\":6") != std::string::npos);
    if (n == 4096) assert(agg.all.Quantile(.5) == 0 && agg.all.Quantile(.95) == drift.kl);
  }
}
