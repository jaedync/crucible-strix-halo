// TDD unit, integration, and property/fuzz tests for penalty-aware GPU top-k shortlists.
// Verifies bit-identical distributions and keyed draws against the full-vocabulary reference,
// independent per-row fallback, phased output_sampling transitions, and multi-stream BatchSession wiring.
#include "../engine/runtime/sampling_penalty.h"
#include "../engine/runtime/sampling_generation.h"
#include "batch_mock_engine.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace crucible::sampling;

namespace {

Options VendorNonThinking() {
  Options o;
  o.temperature = 0.7;
  o.top_k = 20;
  o.top_p = 0.80;
  o.presence_penalty = 1.5;
  o.seed = 0x123456789abcdef0ULL;
  return o;
}

Options VendorThinking() {
  Options o;
  o.temperature = 1.0;
  o.top_k = 20;
  o.top_p = 0.95;
  o.presence_penalty = 0.0;
  o.seed = 0x123456789abcdef0ULL;
  return o;
}

// Simulate the 256-shard strided (i % 256) GPU shortlist selector on host (with shuffled output order).
ShortlistPacket SimulateGpuPacket(std::span<const float> logits, int k, float margin, std::mt19937& rng,
                                  std::span<const int> mapping = {}) {
  constexpr int kShards = 256;
  ShortlistPacket pkt{};
  float maxima[kShards];
  std::fill(std::begin(maxima), std::end(maxima), -std::numeric_limits<float>::infinity());
  for (size_t i = 0; i < logits.size(); ++i) {
    const int shard = int(i % kShards);
    maxima[shard] = std::fmax(maxima[shard], logits[i]);
  }
  const int k_eff = std::max(k, 2);
  float pivot = -std::numeric_limits<float>::infinity();
  for (int t = 0; t < kShards; ++t) {
    int rank = 0;
    for (int j = 0; j < kShards; ++j)
      rank += (maxima[j] > maxima[t]) || (maxima[j] == maxima[t] && j < t);
    if (rank == k_eff - 1) { pivot = maxima[t]; break; }
  }
  const float bound = pivot - margin;
  pkt.cutoff = std::fabs(bound) < 0x1p-126f ? -0x1p-126f : bound;
  std::vector<ShortlistPacket::Item> collected;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) { pkt.invalid = 1; continue; }
    if (std::isfinite(v) && v >= pkt.cutoff) {
      const int id = mapping.empty() ? int(i) : mapping[i];
      collected.push_back({id, v});
    }
  }
  std::shuffle(collected.begin(), collected.end(), rng);
  pkt.count = int(collected.size());
  const int store = std::min(pkt.count, kShortlistCapacity);
  for (int i = 0; i < store; ++i) pkt.items[i] = collected[size_t(i)];
  return pkt;
}

void TestEligibilityAndSpecs() {
  const Options nt = VendorNonThinking();
  const Options th = VendorThinking();
  assert(CanPenaltyShortlist(nt));
  assert(CanPenaltyShortlist(th));
  assert(PenaltyShortlistMargin(nt) == 1.5f);
  assert(PenaltyShortlistMargin(th) == 0.0f);

  Options freq = nt;
  freq.frequency_penalty = 0.5;
  assert(CanPenaltyShortlist(freq));
  assert(PenaltyShortlistMargin(freq) == 2.5f);

  Options rep = nt;
  rep.repetition_penalty = 1.2;
  assert(CanPenaltyShortlist(rep));
  assert(PenaltyShortlistMargin(rep) == 3.5f);

  Options capped = freq;
  capped.repetition_penalty = 1.5;
  assert(PenaltyShortlistMargin(capped) == 4.0f);

  // Ineligible configurations must return false.
  for (int i = 0; i < 7; ++i) {
    Options bad = nt;
    if (i == 0) bad.temperature = 0;
    if (i == 1) bad.top_k = 0;
    if (i == 2) bad.top_k = kShortlistMaxK + 1;
    if (i == 3) bad.presence_penalty = -0.01;
    if (i == 4) bad.frequency_penalty = -0.01;
    if (i == 5) bad.repetition_penalty = 0.99;
    if (i == 6) bad.temperature = -1.0;
    assert(!CanPenaltyShortlist(bad));
  }

  ShortlistRowSpecs specs{};
  FillShortlistRowSpec(specs, 0, th, nt, false);
  assert(specs.k[0] == 20 && specs.margin[0] == 0.0f);
  FillShortlistRowSpec(specs, 1, th, nt, true);
  assert(specs.k[1] == 20 && specs.margin[1] == 1.5f);
  Options greedy{};
  FillShortlistRowSpec(specs, 2, greedy, std::nullopt, false);
  assert(specs.k[2] == 0 && specs.margin[2] == 0.0f);
  FillShortlistRowSpec(specs, 3, greedy, nt, true);
  assert(specs.k[3] == 20 && specs.margin[3] == 1.5f);
}

void TestBoundaryTiesAndCertification() {
  std::mt19937 rng(42);
  constexpr int n = 4096;
  const Options o = VendorNonThinking();

  // Exact tie after penalty: logit_a - P == logit_b, plus all top-20 raw tokens penalized.
  std::vector<int> seen(25);
  std::iota(seen.begin(), seen.end(), 1000);
  PenaltyHistory history(seen, 0, n);
  std::vector<float> logits(n, -50.f);
  for (int id : seen) logits[size_t(id)] = 5.5f;  // drops to 4.0f after P=1.5
  for (int id = 0; id < 25; ++id) logits[size_t(id)] = 4.0f;  // exact tie with penalized 5.5f!
  logits[500] = std::nextafter(4.0f, 0.f);

  const ShortlistPacket pkt = SimulateGpuPacket(logits, o.top_k, PenaltyShortlistMargin(o), rng);
  assert(pkt.invalid == 0 && pkt.count <= kShortlistCapacity);
  const auto got = VerifyShortlistPacket(pkt, o, history);
  assert(got.has_value());
  const auto expected = PenalizedDistribution(logits, o, history);
  assert(got->Ids() == expected.Ids());
  assert(got->Probabilities() == expected.Probabilities());
  for (uint64_t pos = 0; pos < 16; ++pos)
    assert(got->KeyedSample(o.seed, 1000 + pos) == expected.KeyedSample(o.seed, 1000 + pos));

  // Unshifted cutoff (margin = 0) fails certification when top-20 drops below raw 20th logit.
  const ShortlistPacket unshifted = SimulateGpuPacket(logits, o.top_k, 0.0f, rng);
  assert(!VerifyShortlistPacket(unshifted, o, history).has_value());

  // Overflow packet must never be certified.
  ShortlistPacket overflow = pkt;
  overflow.count = kShortlistCapacity + 1;
  assert(!VerifyShortlistPacket(overflow, o, history).has_value());

  // Invalid (NaN/+Inf) packet must return nullopt (caller falls back and throws).
  ShortlistPacket invalid = pkt;
  invalid.invalid = 1;
  assert(!VerifyShortlistPacket(invalid, o, history).has_value());

  // Negative mapped token ID must return nullopt.
  ShortlistPacket neg = pkt;
  neg.items[0].token = -1;
  assert(!VerifyShortlistPacket(neg, o, history).has_value());

  // Subnormal boundary around 0 / +-1e-40.
  std::vector<float> sub(512, -10.f);
  for (int i = 0; i < 30; ++i) sub[size_t(i)] = (i < 15) ? 1.5f + 1e-40f : -1e-40f;
  PenaltyHistory sub_hist(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, 0, 512);
  const ShortlistPacket sub_pkt = SimulateGpuPacket(sub, o.top_k, PenaltyShortlistMargin(o), rng);
  assert(sub_pkt.cutoff <= -0x1p-126f || sub_pkt.cutoff >= 0x1p-126f || sub_pkt.cutoff == -INFINITY);
  const auto sub_got = VerifyShortlistPacket(sub_pkt, o, sub_hist);
  assert(sub_got.has_value());
  const auto sub_exp = PenalizedDistribution(sub, o, sub_hist);
  assert(sub_got->Ids() == sub_exp.Ids() && sub_got->Probabilities() == sub_exp.Probabilities());

  // Masked row with fewer than top_k finite logits (cutoff == -INFINITY).
  std::vector<float> sparse(512, -std::numeric_limits<float>::infinity());
  for (int i = 0; i < 7; ++i) sparse[size_t(i * 17 + 3)] = float(i) * 0.25f;
  const ShortlistPacket sparse_pkt = SimulateGpuPacket(sparse, o.top_k, PenaltyShortlistMargin(o), rng);
  assert(sparse_pkt.cutoff == -std::numeric_limits<float>::infinity() && sparse_pkt.count == 7);
  const auto sparse_got = VerifyShortlistPacket(sparse_pkt, o, sub_hist);
  assert(sparse_got.has_value());
  const auto sparse_exp = PenalizedDistribution(sparse, o, sub_hist);
  assert(sparse_got->Ids() == sparse_exp.Ids() && sparse_got->Probabilities() == sparse_exp.Probabilities());

  // Raw top-2 margin helper for draft heads.
  assert(std::fabs(ShortlistRawMargin(sparse_pkt) - 0.25f) < 1e-6f);
}

void TestPhasedAndRollback() {
  std::mt19937 rng(777);
  constexpr int n = 2048;
  const Options base = VendorThinking();
  const Options output = VendorNonThinking();
  const int think_end = 7;

  // Prompt has token 5; output has token 10 twice.
  PenaltyHistory history(std::vector<int>{5, 10, 10}, 1, n);
  const std::vector<int> drafts{7, 5, 4, 13};
  std::vector<std::vector<float>> logits(5, std::vector<float>(n, -INFINITY));
  for (int r = 0; r < 5; ++r)
    for (int i = 0; i < 64; ++i) logits[size_t(r)][size_t(100 + i)] = -10.f - float(i) * 0.1f;
  logits[0][7] = 10.f;  // row 0 emits think_end=7, flipping phase to output (P=1.5)
  logits[1][7] = 6.f;   // provisional draft 7 gets P=1.5 -> 4.5
  logits[1][10] = 6.f;  // already in output -> 4.5
  logits[1][5] = 5.99f; // prompt only -> stays 5.99 -> wins row 1!
  logits[2][3] = 10.f;  // mismatches draft 4 -> rows 3 and 4 must never run!

  std::vector<ShortlistPacket> packets;
  std::vector<float> flat;
  for (int r = 0; r < 5; ++r) {
    const float margin = r == 0 ? 0.f : 1.5f;
    packets.push_back(SimulateGpuPacket(logits[size_t(r)], 20, margin, rng));
    flat.insert(flat.end(), logits[size_t(r)].begin(), logits[size_t(r)].end());
  }
  // Force overflow on row 2 (mismatch) and rows 3, 4 (unused).
  for (int r = 2; r < 5; ++r) packets[size_t(r)].count = kShortlistCapacity + 1;

  std::vector<int> copied_rows;
  const auto copy_row = [&](int r) { copied_rows.push_back(r); return logits[size_t(r)]; };
  const auto expected = MatchAcceptPhased(drafts, {}, base, Phases{.output_sampling=output, .think_end_id=think_end}, Phase::Thinking, 4096, flat, n, copy_row, &history);
  assert(copied_rows.empty());
  assert((expected == std::vector<int>{7, 5, 3}));

  const auto got = MatchAcceptPhased(drafts, {}, base, Phases{.output_sampling=output, .think_end_id=think_end}, Phase::Thinking, 4096, {}, n, copy_row, &history, false,
                                     packets);
  assert(got == expected);
  assert((copied_rows == std::vector<int>{2}));  // ONLY row 2 fell back; rows 0, 1 certified; 3, 4 skipped!
  assert(history.Count(5) == 0 && history.Count(7) == 0 && history.Count(10) == 2);

  // Exception rollback: row 0 matches draft 7, row 1 has NaN -> must throw and restore history.Count(7) == 0!
  std::vector<std::vector<float>> bad_logits(2, std::vector<float>(n, -INFINITY));
  bad_logits[0][7] = 10.f;
  bad_logits[1][42] = std::numeric_limits<float>::quiet_NaN();
  std::vector<ShortlistPacket> bad_pkts{
      SimulateGpuPacket(bad_logits[0], 20, 1.5f, rng),
      SimulateGpuPacket(bad_logits[1], 20, 1.5f, rng),
  };
  assert(bad_pkts[1].invalid == 1);
  bool threw = false;
  try {
    (void)MatchAcceptPhased(std::vector<int>{7}, {}, output, {}, Phase::Output, 123, {}, n,
                            [&](int r) { return bad_logits[size_t(r)]; }, &history, false, bad_pkts);
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()) == "nonfinite model logits";
  }
  assert(threw && history.Count(7) == 0 && history.Count(10) == 2);
}

void TestPropertyFuzz() {
  std::mt19937 rng(0x5eed2026);
  int certified = 0, fallbacks = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const int n = (trial % 3 == 0) ? 512 : (trial % 3 == 1 ? 2049 : 4096);
    Options o;
    o.temperature = 0.2 + double(rng() % 18) * 0.1;
    o.top_k = 1 + int(rng() % kShortlistMaxK);
    o.top_p = (trial % 5 == 0) ? 1.0 : 0.1 + double(rng() % 90) * 0.01;
    o.min_p = (trial % 4 == 0) ? 0.0 : double(rng() % 15) * 0.01;
    o.presence_penalty = (trial % 3 == 0) ? 1.5 : double(rng() % 21) * 0.1;
    o.frequency_penalty = (trial % 7 == 0) ? double(rng() % 11) * 0.1 : 0.0;
    o.repetition_penalty = (trial % 11 == 0) ? 1.0 + double(rng() % 11) * 0.1 : 1.0;
    o.seed = uint64_t(rng()) ^ (uint64_t(trial) << 32);

    std::vector<int> ids(size_t(16 + rng() % 128));
    for (int& id : ids) id = int(rng() % n);
    const size_t prompt = rng() % (ids.size() + 1);
    PenaltyHistory history(ids, prompt, n);

    std::vector<float> logits(static_cast<size_t>(n));
    const bool quantized_ties = (trial % 5 == 0);
    for (float& x : logits) {
      if (trial % 17 == 0 && (rng() % 10 == 0)) x = -std::numeric_limits<float>::infinity();
      else x = quantized_ties ? float(int(rng() % 30) - 15) * 0.5f
                              : (float(int(rng() % 20000) - 10000) * 0.002f);
    }
    // Guarantee at least one finite logit.
    logits[size_t(rng() % n)] = 3.0f;

    const ShortlistPacket pkt = SimulateGpuPacket(logits, o.top_k, PenaltyShortlistMargin(o), rng);
    const auto expected = PenalizedDistribution(logits, o, history);
    const auto got = VerifyShortlistPacket(pkt, o, history);
    if (got) {
      ++certified;
      assert(got->Ids() == expected.Ids());
      assert(got->Probabilities() == expected.Probabilities());
      const uint64_t pos = 1000 + uint64_t(trial);
      assert(got->KeyedSample(o.seed, pos) == expected.KeyedSample(o.seed, pos));
    } else {
      ++fallbacks;
      // Pure presence penalty with non-overflowing packet MUST certify 100%!
      if (o.frequency_penalty == 0 && o.repetition_penalty == 1 && pkt.count <= kShortlistCapacity) {
        std::fprintf(stderr, "FAIL: pure presence penalty failed certification at trial %d (count=%d cutoff=%g)\n",
                     trial, pkt.count, pkt.cutoff);
        assert(false);
      }
    }
  }
  assert(certified > 1500);
  std::printf("fuzz: %d certified, %d fallbacks\n", certified, fallbacks);
}

// Mock engine subclass exposing TargetShortlistPackets to verify BatchSession multi-stream wiring.
struct ShortlistMockEngine : MockEngine {
  mutable int shortlist_calls = 0;
  mutable std::mt19937 rng{999};
  mutable std::vector<ShortlistPacket> last_packets;

  ShortlistPackets TargetShortlistPackets(int rows, int first, const ShortlistRowSpecs& specs) const {
    ++shortlist_calls;
    last_packets.resize(size_t(rows));
    for (int r = 0; r < rows; ++r) {
      if (specs.k[r] == 0) {
        last_packets[size_t(r)] = ShortlistPacket{0, 1, std::numeric_limits<float>::infinity(), 0, {}};
        continue;
      }
      // Reconstruct the exact same logits row that MockEngine::CopyLogits produces.
      const int g = last.at(size_t(first + r));
      std::vector<float> row(16);
      for (int j = 0; j < 16; ++j) row[size_t(j)] = -float(std::abs(g - j));
      last_packets[size_t(r)] = SimulateGpuPacket(row, specs.k[r], specs.margin[r], rng);
    }
    return last_packets;
  }
};

void TestMultiStreamBatchSession() {
  std::vector<crucible::ServeRequest> reqs;
  // Mix greedy, neutral top-k, presence_penalty=1.5 top-k, frequency+rep top-k, negative presence fallback.
  auto make = [](int first_tok, int k, double p, double f, double r, double t, uint64_t seed) {
    auto req = Request(first_tok, 12, t, seed);
    req.ids = {first_tok, (first_tok + 1) % 16};
    req.sampling.top_k = k;
    req.sampling.top_p = 0.80;
    req.sampling.presence_penalty = p;
    req.sampling.frequency_penalty = f;
    req.sampling.repetition_penalty = r;
    return req;
  };
  reqs.push_back(make(3, 0, 0.0, 0.0, 1.0, 0.0, 1));    // greedy
  reqs.push_back(make(4, 6, 0.0, 0.0, 1.0, 0.7, 2));    // neutral top-6
  reqs.push_back(make(5, 6, 1.5, 0.0, 1.0, 0.7, 3));    // vendor presence_penalty=1.5
  reqs.push_back(make(6, 8, 1.5, 0.3, 1.2, 0.8, 4));    // all three nonnegative penalties
  reqs.push_back(make(7, 6, -0.5, 0.0, 1.0, 0.7, 5));   // negative presence -> must fallback cleanly

  // Reference run on plain MockEngine (full CopyLogits only).
  MockEngine ref_eng;
  ref_eng.forced_greedy = 5;
  crucible::BatchSession<MockEngine> ref_sess(ref_eng, int(reqs.size()));
  std::map<uint64_t, std::vector<int>> ref_out, got_out;
  std::set<uint64_t> active;
  auto collect = [](auto& out, auto& act, const std::vector<crucible::BatchEvent>& evs) {
    for (const auto& e : evs) {
      if (e.token) out[e.request_id].push_back(*e.token);
      if (e.done) act.erase(e.request_id);
    }
  };
  for (size_t i = 0; i < reqs.size(); ++i) {
    active.insert(i + 1);
    collect(ref_out, active, ref_sess.Open(i + 1, reqs[i]));
  }
  while (!active.empty()) {
    std::vector<uint64_t> ids(active.begin(), active.end());
    collect(ref_out, active, ref_sess.Step(ids));
  }

  // Shortlist run on ShortlistMockEngine.
  ShortlistMockEngine sl_eng;
  sl_eng.forced_greedy = 5;
  crucible::BatchSession<ShortlistMockEngine> sl_sess(sl_eng, int(reqs.size()));
  for (size_t i = 0; i < reqs.size(); ++i) {
    active.insert(i + 1);
    collect(got_out, active, sl_sess.Open(i + 1, reqs[i]));
  }
  const int copies_after_open = sl_eng.copied_logits;
  while (!active.empty()) {
    std::vector<uint64_t> ids(active.begin(), active.end());
    collect(got_out, active, sl_sess.Step(ids));
  }
  for (size_t i = 0; i < reqs.size(); ++i) assert(got_out.at(i + 1) == ref_out.at(i + 1));
  assert(sl_eng.shortlist_calls > 0);
  // Only request 5 (negative presence) and any rare freq/rep fallback should copy full logits during decode!
  const int decode_copies = sl_eng.copied_logits - copies_after_open;
  const int ref_decode_copies = ref_eng.copied_logits - copies_after_open;
  assert(decode_copies < ref_decode_copies / 2);

  // Pure presence_penalty=1.5 batch must do ZERO full CopyLogits during decode steps!
  ShortlistMockEngine pure_eng;
  pure_eng.forced_greedy = 5;
  crucible::BatchSession<ShortlistMockEngine> pure_sess(pure_eng, 2);
  active.clear();
  std::map<uint64_t, std::vector<int>> pure_out;
  for (uint64_t id : {1ULL, 2ULL}) {
    active.insert(id);
    collect(pure_out, active, pure_sess.Open(id, make(5, 6, 1.5, 0.0, 1.0, 0.7, 10 + id)));
  }
  const int pure_open_copies = pure_eng.copied_logits;
  while (!active.empty()) {
    std::vector<uint64_t> ids(active.begin(), active.end());
    collect(pure_out, active, pure_sess.Step(ids));
  }
  assert(pure_eng.copied_logits == pure_open_copies);
  assert(pure_eng.shortlist_calls == 11);
}

// Verify grouped multi-stream draft packets (mixed greedy + sampled + phased + provisional drafts)
// match full-logit keyed draft draws token-for-token and leave PenaltyHistory untouched.
void TestGroupedDraftShortlistWithProvisionalPenalties() {
  std::mt19937 rng(20261212);
  constexpr int kV = 64;
  constexpr int kStreams = 4;
  auto make_opt = [](double temp, int k, double p, double pres, double freq, double rep, uint64_t seed) {
    Options o;
    o.temperature = temp; o.top_k = k; o.top_p = p;
    o.presence_penalty = pres; o.frequency_penalty = freq; o.repetition_penalty = rep;
    o.seed = seed;
    return o;
  };
  std::vector<Options> opts(kStreams);
  opts[0] = make_opt(0.0, 0, 1.0, 0.0, 0.0, 1.0, 100);          // greedy (skipped by shortlist)
  opts[1] = make_opt(0.7, 10, 0.80, 1.5, 0.0, 1.0, 101);        // vendor presence_penalty=1.5
  opts[2] = make_opt(0.7, 8, 0.85, 1.5, 0.25, 1.1, 102);        // presence + freq + rep
  opts[3] = make_opt(0.8, 12, 0.90, 0.0, 0.0, 1.0, 103);        // neutral sampled

  std::vector<PenaltyHistory> hists;
  for (int s = 0; s < kStreams; ++s) {
    hists.emplace_back(std::vector<int>{1, 2, 3, s + 4}, 4, kV);
    hists.back().Add(5 + s);
  }
  std::vector<std::vector<int>> prev_drafts = {{}, {2, 7}, {7, 7}, {9}};

  ShortlistRowSpecs specs{};
  std::vector<std::vector<float>> rows(kStreams, std::vector<float>(kV));
  std::vector<ShortlistPacket> pkts(kStreams);
  for (int s = 0; s < kStreams; ++s) {
    for (int i = 0; i < kV; ++i) rows[size_t(s)][size_t(i)] = float(int(rng() % 200) - 100) / 10.f;
    if (opts[size_t(s)].HostDraw() && CanPenaltyShortlist(opts[size_t(s)])) {
      specs.k[s] = uint8_t(opts[size_t(s)].top_k);
      specs.margin[s] = PenaltyShortlistMargin(opts[size_t(s)]);
      pkts[size_t(s)] = SimulateGpuPacket(rows[size_t(s)], specs.k[s], specs.margin[s], rng);
    }
  }
  assert(specs.k[0] == 0 && specs.k[1] == 10 && specs.k[2] == 8 && specs.k[3] == 12);

  for (int s = 0; s < kStreams; ++s) {
    if (!specs.k[s]) continue;
    const int before7 = hists[size_t(s)].Count(7);
    int got = -1, ref = -1;
    {
      ProvisionalTokens prov(hists[size_t(s)]);
      for (int tok : prev_drafts[size_t(s)]) prov.Add(tok);
      const uint64_t pos = 50 + uint64_t(prev_drafts[size_t(s)].size());
      ref = Draw(rows[size_t(s)], opts[size_t(s)], hists[size_t(s)], pos);
      auto dist = VerifyShortlistPacket(pkts[size_t(s)], opts[size_t(s)], hists[size_t(s)]);
      assert(dist.has_value());
      got = dist->KeyedSample(opts[size_t(s)].seed, pos);
    }
    assert(got == ref);
    assert(hists[size_t(s)].Count(7) == before7);
  }
}

void TestDryShortlistMarginsAndCertification() {
  std::mt19937 rng(20261223);
  constexpr int n = 2048;
  Options think = VendorThinking();
  think.dry_multiplier = 0.8;
  think.dry_base = 1.75;
  think.dry_allowed_length = 4;
  think.dry_range = 1024;
  think.dry_penalty_cap = 12.0;
  const Options answer = VendorNonThinking();  // dry_multiplier == 0

  assert(CanPenaltyShortlist(think));
  // 1-arg fallback margin includes dry_penalty_cap for callers without history.
  assert(std::fabs(PenaltyShortlistMargin(think) - 12.0f) < 1e-6f);

  PenaltyHistory hist(std::vector<int>{1, 2, 3}, 3, n);
  for (int t : {10, 11, 12, 13, 14, 10, 11, 12}) hist.Add(t);
  // Non-repeating step (max suffix L=3 < 4): DRY margin MUST be 0.0f!
  assert(PenaltyShortlistMargin(think, hist) == 0.0f);
  ShortlistRowSpecs specs{};
  FillShortlistRowSpec(specs, 0, think, std::nullopt, false, &hist);
  assert(specs.k[0] == 20 && specs.margin[0] == 0.0f);

  // Provisional draft token 13 completes L=4 match -> row 1 margin rises to 0.8f while row 0 stays 0.0f!
  const int draft1[] = {13};
  FillShortlistRowSpec(specs, 1, think, std::nullopt, false, &hist, draft1);
  assert(specs.k[1] == 20 && std::fabs(specs.margin[1] - 0.8f) < 1e-5f);

  // Phase shortlist: in Phase::Thinking, reachable includes thinking_sampling (DRY) and answer (P=1.5).
  Phases phases;
  phases.thinking_sampling = think;
  phases.output_sampling = answer;
  phases.think_end_id = 7;
  phases.in_thinking = true;
  Options base = VendorThinking();
  FillPhaseShortlist(specs, 2, base, phases, Phase::Thinking, &hist, draft1);
  assert(specs.k[2] == 20 && std::fabs(specs.margin[2] - 1.5f) < 1e-5f);  // max(0.8, 1.5)
  // After pushing 5 more repeating tokens (L=9 -> cap 12.0), Thinking margin is 12.0 (> 8.0 fallback threshold),
  // whereas Output phase margin drops immediately back to 1.5 (DRY completely off!).
  for (int t : {13, 14, 10, 11, 12, 13, 14, 10, 11}) hist.Add(t);
  assert(std::fabs(PenaltyShortlistMargin(think, hist) - 12.0f) < 1e-5f);
  FillPhaseShortlist(specs, 3, base, phases, Phase::Thinking, &hist);
  assert(specs.margin[3] == 12.0f);
  FillPhaseShortlist(specs, 4, base, phases, Phase::Output, &hist);
  assert(specs.margin[4] == 1.5f);  // DRY off in Output!

  // Certify exact VerifyShortlistPacket on a DRY rescue step (L=5 -> penalty 1.4 on token 14).
  PenaltyHistory rescue(std::vector<int>{0}, 1, n);
  for (int t : {20, 21, 22, 23, 24, 25, 20, 21, 22, 23, 24}) rescue.Add(t);  // L=5 -> token 25 penalized by 1.4
  assert(std::fabs(rescue.DryPenalty(25, think) - 1.4f) < 1e-5f);
  std::vector<float> logits(n, -20.f);
  logits[25] = 8.0f;  // penalized to 6.6f
  for (int i = 0; i < 25; ++i) logits[size_t(100 + i)] = 7.0f - float(i) * 0.05f;
  const float margin = PenaltyShortlistMargin(think, rescue);
  assert(std::fabs(margin - 1.4f) < 1e-5f);
  const ShortlistPacket pkt = SimulateGpuPacket(logits, think.top_k, margin, rng);
  const auto got = VerifyShortlistPacket(pkt, think, rescue);
  assert(got.has_value());
  const auto exp = PenalizedDistribution(logits, think, rescue);
  assert(got->Ids() == exp.Ids());
  assert(got->Probabilities() == exp.Probabilities());
  for (uint64_t pos = 0; pos < 16; ++pos)
    assert(got->KeyedSample(think.seed, 500 + pos) == exp.KeyedSample(think.seed, 500 + pos));

  // M2 regression: solo SampledDraftPick passes exact active DryMaxPenalty as spec_opts.dry_penalty_cap
  // (0.0 on non-repeating steps, exact active penalty on repeating steps) for both top_k > 0 and top_k == 0.
  struct DraftMock {
    std::vector<float> row;
    mutable Options captured_spec{};
    mutable float captured_margin = -1.f;
    mutable ShortlistPacket pkt{};
    mutable std::mt19937 rng{1234};
    const ShortlistPacket* DraftShortlistPacket(int /*rows*/, const Options& o) {
      captured_spec = o;
      captured_margin = PenaltyShortlistMargin(o);
      pkt = SimulateGpuPacket(row, o.top_k, captured_margin, rng);
      return &pkt;
    }
    std::pair<std::vector<float>, std::vector<int>> DraftLogits(int /*rows*/) { return {row, {}}; }
  };
  DraftMock dm;
  dm.row = logits;
  // 1. Non-repeating history (L < 4): spec_opts.dry_penalty_cap == 0.0 and margin == 0.0f.
  PenaltyHistory clean(std::vector<int>{0}, 1, n);
  for (int t : {1, 2, 3, 4, 5}) clean.Add(t);
  for (int k : {20, 0}) {
    Options draft_o = think;
    draft_o.top_k = k;
    const auto [picked, raw_margin] = crucible::SampledDraftPick(dm, 1, draft_o, clean, 600);
    assert(dm.captured_spec.dry_penalty_cap == 0.0);
    assert(dm.captured_margin == 0.0f);
    assert(raw_margin >= 0.f);
    Options verify_o = draft_o;
    if (verify_o.top_k == 0) verify_o.top_k = kShortlistMaxK;
    assert(picked == Draw(dm.row, verify_o, clean, 600));
  }
  // 2. Repeating history (L = 5 -> DryMaxPenalty == 1.4f): spec_opts.dry_penalty_cap == 1.4f and exact draw!
  for (int k : {20, 0}) {
    Options draft_o = think;
    draft_o.top_k = k;
    const auto [picked, _] = crucible::SampledDraftPick(dm, 1, draft_o, rescue, 601);
    assert(std::fabs(dm.captured_spec.dry_penalty_cap - 1.4) < 1e-5);
    assert(std::fabs(dm.captured_margin - 1.4f) < 1e-5f);
    Options verify_o = draft_o;
    if (verify_o.top_k == 0) verify_o.top_k = kShortlistMaxK;
    assert(picked == Draw(dm.row, verify_o, rescue, 601));
  }
}

}  // namespace

int main() {
  TestDryShortlistMarginsAndCertification();
  TestEligibilityAndSpecs();
  TestBoundaryTiesAndCertification();
  TestPhasedAndRollback();
  TestPropertyFuzz();
  TestMultiStreamBatchSession();
  TestGroupedDraftShortlistWithProvisionalPenalties();
  std::puts("sampling_penalty_shortlist_test: ok");
  return 0;
}
