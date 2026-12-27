// Compare with serial target draws, including every rejection and stop position.
#include "../../engine/ffi/glm5next_drafting.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

namespace glm = crucible::ffi::glm5next;
namespace sampling = crucible::sampling;
using Row = std::array<float, 4>;
using Tokens = std::vector<int>;
constexpr unsigned seeds = 16384;
constexpr uint64_t position = 4096;

static Row Logits(double a, double b, double c, double d) {
  return {float(std::log(a)), float(std::log(b)), float(std::log(c)), float(std::log(d))};
}

static int Proposal(glm::DraftSampler& sampler, const Row& row, size_t step) {
  const auto top = std::max_element(row.begin(), row.end());
  float sum = 0;
  for (float v : row) sum += std::exp(v - *top);
  const auto values = sampler.NeedsLogits(step, 1 / sum) ? std::span<const float>(row) : std::span<const float>{};
  return sampler.Select(step, int(top - row.begin()), values);
}

static void Probe(Row target, Row proposal, int expected_greedy, int expected_shared, int expected_gate) {
  int greedy = 0, shared = 0, gated = 0;
  for (unsigned seed = 0; seed < seeds; ++seed) {
    sampling::Options options{.temperature = 1, .seed = seed};
    sampling::PenaltyHistory history;
    glm::DraftFeedback feedback;
    glm::DraftSampler draft(options, history, position, feedback);
    const int t = sampling::Draw(target, options, history, position);
    greedy += t == 0;
    shared += t == sampling::Draw(proposal, options, history, position);
    gated += t == Proposal(draft, proposal, 0);
  }
  std::printf("seeds=%u argmax=%d shared=%d gated=%d\n", seeds, greedy, shared, gated);
  std::fflush(stdout);
  assert(greedy == expected_greedy && shared == expected_shared && gated == expected_gate);
}

static void Gates() {
  const auto target = Logits(.4, .3, .2, .1);
  const auto peaked = Logits(.94, .02, .02, .02);
  Probe(target, target, 6603, 16384, 16384);
  Probe(target, Logits(.46, .24, .18, .12), 6603, 14915, 14915);
  Probe(peaked, Logits(.26, .25, .25, .24), 15394, 5219, 15394);
  Probe(peaked, peaked, 15394, 16384, 15394);

  sampling::PenaltyHistory history;
  glm::DraftFeedback evidence;
  sampling::Options opts{.temperature = 1, .top_p = .95};
  int wins = 0;
  for (; wins < 2; ++opts.seed) {
    glm::DraftSampler draft(opts, history, position, evidence);
    const int d = Proposal(draft, target, 0);
    if (d == 0) continue;
    evidence.Observe(Tokens{d}, Tokens{0});
    ++wins;
  }
  glm::DraftSampler losing(opts, history, position, evidence);
  assert(!losing.Enabled());
  glm::DraftFeedback fresh;
  glm::DraftSampler good(opts, history, position, fresh);
  assert(good.Enabled());
  std::vector<float> probabilities(3, .4f);
  for (int j = 0; j < 3; ++j) Proposal(good, target, j);
  crucible::glm5next::Glm5NextAdaptiveDraftState adaptive;
  assert(adaptive.PruneByConfidence(probabilities.data(), 3, 1) == 1);
  fresh.Calibrate(probabilities, adaptive);
  assert(adaptive.PruneByConfidence(probabilities.data(), 3, 1) == 3);
  opts.temperature = 0;
  glm::DraftSampler greedy(opts, history, position, fresh);
  assert(!greedy.Enabled());
}

// Model an uninterrupted run in the coupled band. The target controls the accepted prefix.
static int CoupledStep(glm::AdaptiveDraft& state, int batch, int cap, int accepted) {
  const int depth = state.ChooseDraftDepth(cap, batch);
  assert(depth >= 0 && depth <= cap);
  glm::DraftFeedback feedback;
  feedback.keyed_argmax.fill(0);
  std::vector<float> probs(depth, .4f);
  feedback.Calibrate(probs, state);
  const int keep = state.PruneByConfidence(probs.data(), depth, batch);
  state.Observe(depth, keep, std::min(keep, accepted), probs.data(), cap);
  return keep;
}

static void ProbeRecovery(int batch) {
  glm::AdaptiveDraft state;
  const auto step = [&](int accepted) { return CoupledStep(state, batch, 3, accepted); };
  const auto wait = [&] {
    const int need = glm::AdaptiveDraft::kProbeInterval - state.steps_since_probe;
    assert(need > 0 && need <= glm::AdaptiveDraft::kProbeInterval);
    for (int i = 0; i < need; ++i) {
      assert(state.ChooseDraftDepth(3, batch) == 0);
      step(0);
    }
    assert(state.ChooseDraftDepth(3, batch) == 1);
  };
  for (int i = 0; i < 5; ++i) assert(step(0) > 0);
  assert(std::abs(state.survival[0] - .2136f) < .0001f);
  wait();
  if (batch == 1) {
    assert(step(0) == 1);
    assert(std::abs(state.survival[0] - .1602f) < .0001f);
    wait();  // A rejected probe must not cause another draft on the next token.
  }
  assert(state.survival[0] < state.VerifyConfidenceFloor(0, batch));
  assert(step(1) == 1);
  assert(state.survival[0] > state.VerifyConfidenceFloor(0, batch));
  assert(state.steps_since_probe == 0);
  assert(step(1) == 1);
  assert(state.survival[1] < state.VerifyConfidenceFloor(1, batch));
  assert(state.ChooseDraftDepth(3, batch) == 2);
  assert(step(2) == 2);
  assert(state.survival[1] > state.VerifyConfidenceFloor(1, batch));
}

static void ProbeGuardrails() {
  glm::AdaptiveDraft state;
  const Row weak{.1f, .1f, .1f, 0};
  assert(state.PruneByConfidence(weak.data(), 3, 2) == 0);
  for (int i = 0; i < 12; ++i) state.Observe(3, 1, 1, nullptr, 3);
  assert(state.PruneByConfidence(weak.data(), 3, 2) == 3);
  for (float invalid : {0.f, -1.f, NAN, INFINITY}) {
    const Row probs{.1f, invalid, .1f, 0};
    assert(state.PruneByConfidence(probs.data(), 3, 2) == 1);
  }
  state.Observe(3, 3, 3, weak.data(), 3);
  assert(state.PruneByConfidence(weak.data(), 3, 2) == 0);
}

static void RecoveryAfterMixedOutcomes() {
  std::minstd_rand rng(427);
  for (int batch = 1; batch <= 4; ++batch) for (int cap : {1, 2, 3, 5, 7}) {
    for (int trial = 0; trial < 100; ++trial) {
      glm::AdaptiveDraft state;
      for (int j = 0; j < 64; ++j) {
        const int streams = 1 + rng() % 4;
        const int depth = 1 + rng() % 7;
        CoupledStep(state, streams, depth, rng() % (depth + 1));
      }
      // Sustained agreement must recover even after changes in batch size and context limits.
      for (int j = 0; j < 96; ++j) CoupledStep(state, batch, cap, cap);
      assert(CoupledStep(state, batch, cap, cap) == cap);
    }
  }
}

static void EntropyAndPenalties() {
  sampling::Options opts{.temperature = 1, .seed = 33};
  sampling::PenaltyHistory history;
  glm::DraftFeedback feedback;
  glm::DraftSampler gate(opts, history, position, feedback);
  // Both rows pass the confidence check. Entropy alone excludes them.
  const std::array<float, 2> narrow{float(std::log(.84)), float(std::log(.16))};
  std::vector<float> broad(154880, float(std::log(.6 / 154879)));
  broad.front() = float(std::log(.4));
  assert(gate.NeedsLogits(0, .84f) && gate.NeedsLogits(1, .4f));
  assert(gate.Select(0, 0, narrow) == 0 && gate.Select(1, 0, broad) == 0);
  assert(feedback.keyed_argmax[0] < 0 && feedback.keyed_argmax[1] < 0);

  opts.presence_penalty = .4;
  opts.frequency_penalty = .1;
  opts.top_p = .95;
  const Tokens prompt{1, 2, 3};
  auto counts = sampling::RequestPenalties(prompt, opts, 4);
  const auto row = Logits(.46, .24, .18, .12);
  {
    glm::DraftSampler sampler(opts, counts, position, feedback);
    auto reference = counts;
    for (int j = 0; j < 3; ++j) {
      const int expected = sampling::Draw(row, opts, reference, position + j);
      const int d = Proposal(sampler, row, j);
      assert(feedback.keyed_argmax[j] >= 0 && d == expected);
      reference.Add(expected);
      for (int i = 0; i < 4; ++i) assert(counts.Count(i) == reference.Count(i));
    }
  }
  for (int i = 0; i < 4; ++i) assert(!counts.Count(i));
}

static void MixedBatch() {
  const auto row = Logits(.4, .3, .2, .1);
  const sampling::Options opts{.temperature = 1, .top_p = .95, .seed = 453};
  glm::DraftFeedback first, last;
  sampling::PenaltyHistory history;
  glm::DraftSampler a(opts, history, 27, first), b(opts, history, 4567, last);
  std::array<crucible::glm5next::DraftSelector*, 4> selectors{&a, nullptr, &b, nullptr};
  std::vector<float> scratch;
  int synced = 0;
  for (size_t j = 0; j < 3; ++j) {
    Tokens ids{0, 2, 0, 3};
    const Row top{j == 1 ? .99f : .4f, .5f, .4f, .6f};
    Tokens reads;
    bool changed = crucible::glm5next::SelectDraftRows(selectors, j, ids, top, 4, scratch,
        [&](size_t slot, std::span<float> dest) {
          reads.push_back(int(slot));
          std::copy(row.begin(), row.end(), dest.begin());
        }, [&] { ++synced; });
    assert(reads == (j == 1 ? Tokens{2} : Tokens{0, 2}));
    assert(ids[0] == (j == 1 ? 0 : sampling::Draw(row, opts, history, 27 + j)));
    assert(ids[1] == 2 && ids[3] == 3 && ids[2] == sampling::Draw(row, opts, history, 4567 + j));
    assert(changed == (ids[0] != 0 || ids[2] != 0));
  }
  assert(synced == 3);
}

static void UnequalDraftDepths() {
  const auto row = Logits(.4, .3, .2, .1);
  const sampling::Options opts{.temperature = 1};
  sampling::PenaltyHistory short_history({}, 0, 4), long_history({}, 0, 4);
  glm::DraftFeedback first, second;
  glm::DraftSampler short_chain(opts, short_history, position, first, 1);
  glm::DraftSampler long_chain(opts, long_history, position, second, 3);
  std::array<crucible::glm5next::DraftSelector*, 2> selectors{&short_chain, &long_chain};
  const std::array<float, 2> top{.4f, .4f};
  std::vector<float> scratch;
  for (size_t j = 0; j < 3; ++j) {
    assert(short_chain.NeedsLogits(j, .4f) == (j == 0));
    assert(long_chain.NeedsLogits(j, .4f));
    Tokens ids{0, 0}, reads;
    crucible::glm5next::SelectDraftRows(selectors, j, ids, top, 4, scratch,
        [&](size_t slot, std::span<float> dest) {
          reads.push_back(int(slot));
          std::copy(row.begin(), row.end(), dest.begin());
        }, [] {});
    assert(reads == (j == 0 ? Tokens{0, 1} : Tokens{1}));
    assert(j == 0 || ids[0] == 0);
  }
  // Select also records greedy IDs when a row is in range but needs no logits.
  int short_count = 0, long_count = 0;
  for (int token = 0; token < 4; ++token) {
    short_count += short_history.Count(token);
    long_count += long_history.Count(token);
  }
  assert(short_count == 1 && long_count == 3);
}

static void Boundaries() {
  for (int depth = 0; depth <= 3; ++depth) for (int reject = 0; reject <= depth; ++reject) {
    for (int stop = -1; stop <= depth; ++stop) for (int limit = 1; limit <= 5; ++limit) {
      Tokens drafts(size_t(depth), 1);
      if (reject < depth) drafts[reject] = 2;
      int draws = 0;
      sampling::PenaltyHistory history({}, 0, 4);
      auto got = glm::VerifyDraft(drafts, limit, history, [&](size_t j) {
        assert(int(j) == draws && history.Count(1) == draws);
        ++draws;
        return 1;
      }, [&](int tok) { return tok == 1 && draws - 1 == stop; });
      const int n = std::min({reject + 1, limit, stop < 0 ? 10 : stop + 1});
      assert(got.emitted == Tokens(size_t(n), 1));
      assert(got.accepted == std::min(n, reject));
      assert(got.stopped == (n - 1 == stop) && got.done == (got.stopped || n == limit));
      assert(history.Count(1) == n && !history.Count(2));
    }
  }
}

static Row Scores(int previous, int index) {
  auto row = Logits(.40, .30, .20, .10);
  std::rotate(row.begin(), row.begin() + (previous + index) % 4, row.end());
  return row;
}

static Tokens Serial(const Tokens& prompt, const sampling::Options& opts, int stop, int limit) {
  auto history = sampling::RequestPenalties(prompt, opts, 4);
  Tokens result;
  for (int i = 0; i < limit; ++i) {
    const auto row = Scores(i ? result.back() : prompt.back(), i);
    const int t = sampling::Draw(row, opts, history, prompt.size() + i);
    result.push_back(t);
    if (t == stop) break;
    if (history.Active()) history.Add(t);
  }
  return result;
}

static Tokens Speculate(const Tokens& prompt, const sampling::Options& opts, int stop, int limit, int depth,
                        bool perturb, int& rejects) {
  auto history = sampling::RequestPenalties(prompt, opts, 4);
  glm::DraftFeedback evidence;
  Tokens result;
  while (int(result.size()) < limit) {
    const int index = int(result.size());
    const uint64_t next = prompt.size() + index;
    const int anchor = index ? result.back() : prompt.back();
    const int k = std::min(depth, limit - index - 1);
    Tokens drafts;
    const auto before = history;
    {
      glm::DraftSampler sampler(opts, history, next, evidence);
      for (int j = 0; j < k; ++j) {
        auto row = Scores(j ? drafts.back() : anchor, index + j);
        if (perturb && (index + j) % 3 == 1) std::swap(row[0], row[3]);
        const int d = Proposal(sampler, row, j);
        if (d == stop) break;
        drafts.push_back(d);
      }
    }
    if (history.Active()) for (int t = 0; t < 4; ++t) assert(history.Count(t) == before.Count(t));
    const auto verified = glm::VerifyDraft(drafts, limit - index, history, [&](size_t j) {
      const auto row = Scores(j ? drafts[j - 1] : anchor, index + int(j));
      return sampling::Draw(row, opts, history, next + j);
    }, [&](int tok) { return tok == stop; });
    evidence.Observe(drafts, verified.emitted);
    rejects += size_t(verified.accepted) < drafts.size();
    result.insert(result.end(), verified.emitted.begin(), verified.emitted.end());
    if (verified.done) break;
  }
  return result;
}

static void SerialParity() {
  const Tokens prompt{2, 1, 0, 0, 2, 3};
  int rejects = 0, stopped = 0;
  for (unsigned seed = 0; seed < seeds; ++seed) {
    sampling::Options opts{.temperature = 1, .top_p = .95, .seed = seed};
    if (seed % 2) {
      opts.temperature = seed % 5 ? .8 : 0;
      opts.top_k = 3;
      opts.min_p = .12;
      opts.presence_penalty = .7;
      opts.frequency_penalty = -.15;
      opts.repetition_penalty = 1.2;
      opts.penalty_prompt = 3;
    }
    const int stop = seed % 3 ? -1 : int(seed % 4);
    const auto serial = Serial(prompt, opts, stop, 10);
    stopped += serial.back() == stop;
    for (int depth = 1; depth <= 3; ++depth) {
      const auto out = Speculate(prompt, opts, stop, 10, depth, seed % 7 != 0, rejects);
      assert(serial == out);
    }
  }
  assert(rejects > 0 && stopped > 0);
  std::printf("spec=0 comparisons=%u rejects=%d stops=%d mismatches=0\n", 3 * seeds, rejects, stopped);
}

static void TruncatedBatchDraftObserve() {
  // H1 regression: heterogeneous room_ctx can truncate batch_chain to actual_steps < spec_k_draft[b].
  crucible::glm5next::Glm5NextAdaptiveDraftState st;
  const std::vector<float> trunc_probs = {0.85f, 0.72f, 0.61f};  // actual_steps == 3 while spec_k_draft == 7
  const int spec_k_draft = 7;
  const int k_drafted = std::min(spec_k_draft, static_cast<int>(trunc_probs.size()));
  const float* probs_ptr =
      (k_drafted > 0 && static_cast<int>(trunc_probs.size()) >= k_drafted) ? trunc_probs.data() : nullptr;
  st.Observe(k_drafted, /*k_verified=*/2, /*n_accepted=*/2, probs_ptr, /*k_cap=*/7);
  for (int j = 0; j < crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth; ++j) {
    assert(std::isfinite(st.survival[j]) && st.survival[j] >= 0.02f && st.survival[j] <= 0.99f);
  }
  // Also check zero-draft probe skip (di < 0 -> k_drafted == 0, probs_ptr == nullptr).
  st.Observe(0, 0, 0, nullptr, 7);
  assert(st.ChooseDraftDepth(7, 2) >= 0 && st.ChooseDraftDepth(7, 2) <= 7);
}

static void ScreenPolicy() {
  using enum crucible::HeadScreenHint;
  sampling::Options o;
  assert(glm::TargetHeadHint(o) == kGreedy);
  o.temperature = 1;
  o.top_p = 0.95;
  assert(glm::TargetHeadHint(o) == kExact);  // Unbounded nucleus needs the entire normalization sum.
  for (int k = 1; k <= 64; ++k) {
    o.top_k = k;
    assert(glm::TargetHeadHint(o) == (k <= 20 ? kTopK : kExact));
  }
  o.top_k = 20;
  o.top_p = 1;
  assert(glm::TargetHeadHint(o) == kExact);
  o.top_p = 0.95;
  o.presence_penalty = 0.5;
  assert(glm::TargetHeadHint(o) == kExact);
  o.temperature = 0;
  assert(glm::TargetHeadHint(o) == kExact);
  for (auto a : {kGreedy, kTopK, kExact}) {
    for (auto b : {kGreedy, kTopK, kExact}) {
      const auto expected = a == kExact || b == kExact ? kExact : a == kTopK || b == kTopK ? kTopK : kGreedy;
      assert(CombineHeadScreenHint(a, b) == expected);
    }
  }
}

static sampling::Phases Phases(unsigned seed) {
  sampling::Phases phases;
  phases.in_thinking = true;
  phases.think_end_id = 3;
  phases.tool_start_id = 1;
  phases.tool_end_id = 2;
  phases.output_sampling = sampling::Options{.temperature = 1, .top_k = 2, .top_p = .95, .seed = seed};
  phases.tool_sampling = sampling::Options{.temperature = .6, .top_k = 3, .top_p = .9, .seed = seed};
  return phases;
}

static void PhasePolicies() {
  using enum sampling::Phase;
  using enum crucible::HeadScreenHint;
  auto phases = Phases(7);
  auto g = crucible::glm5next::kGlm5NextFlash;
  const auto plan = [](const glm::SamplingState& sampler) {
    glm::TargetPlan result;
    result.Include(sampler);
    return result;
  };
  for (int k = 0; k <= 32; ++k) for (bool alpha : {false, true}) {
    phases.think_moe_top_k = k;
    phases.think_moe_alpha_norm = k && alpha;
    glm::SamplingState sampler({}, phases);
    auto route = sampler.Route(g);
    assert(route.moe.top_k == (k ? k : 8));
    assert(route.moe.alpha_norm == (k && k != 8 && alpha));
    assert(route.single_step == (k && k != 8));
    assert(plan(sampler).hint == kTopK && plan(sampler).max_top_k == 3 && plan(sampler).can_compact);
    sampler.Record(1);  // A tool marker in thinking is text.
    assert(sampler.phase == Thinking && sampler.Route(g) == route);
    sampler.Record(3);
    for (int call = 0; call < 2; ++call) {
      assert(sampler.phase == Output && sampler.Active().top_k == 2);
      assert(sampler.Route(g).moe.top_k == 8 && !sampler.Route(g).moe.alpha_norm && !sampler.Route(g).single_step);
      sampler.Record(1);
      assert(sampler.phase == ToolCall && sampler.Active().top_k == 3 && sampler.Route(g).moe.top_k == 8);
      sampler.Record(2);
    }
    assert(sampler.phase == Output);
  }
  g.native_num_experts_per_tok = 8;
  g.num_experts_per_tok = 16;
  g.moe_alpha_norm = true;
  const glm::SamplingState stock({}, {});
  assert(stock.Route(g).moe.top_k == 16 && stock.Route(g).moe.alpha_norm && !stock.Route(g).single_step);
  assert(plan(stock).all_greedy && plan(stock).hint == kGreedy);
  phases.tool_sampling->presence_penalty = .5;
  glm::SamplingState sampler({}, phases);
  assert(plan(sampler).hint == kExact && !plan(sampler).can_compact);
  sampler.Record(3);
  assert(sampler.Route(g).moe.top_k == 8 && !sampler.Route(g).moe.alpha_norm);
  // Once thinking ends, its unrestricted distribution no longer prevents a compact verify pass.
  glm::SamplingState exact({.temperature = 1}, Phases(14));
  assert(plan(exact).hint == kExact);
  exact.Record(3);
  assert(plan(exact).hint == kTopK && plan(exact).can_compact);
}

static void MixedRoutes() {
  const auto& g = crucible::glm5next::kGlm5NextFlash;
  const std::vector<uint64_t> ids{6, 1, 3, 5, 2, 4};
  const auto route = [&](uint64_t id) {
    auto phases = Phases(unsigned(id));
    phases.think_moe_top_k = id == 6 ? 8 : 12;
    phases.think_moe_alpha_norm = id % 2;
    glm::SamplingState state({}, phases);
    if (id == 5) state.Record(3);  // Already back at native k.
    return state.Route(g);
  };
  for (bool single : {false, true}) {
    std::vector<std::vector<uint64_t>> launches;
    std::vector<uint64_t> rows(ids.size());
    auto events = glm::SplitSteps(ids, single, route, [&](const auto& group, auto index) {
      launches.push_back(group);
      crucible::ffi::Events result;
      for (auto id : group) {
        assert(route(id) == route(group.front()));
        rows.at(index(id)) = id;
        for (int token : {3, 1}) {
          auto& event = result.emplace_back();
          event.request_id = id;
          event.token = token;
        }
      }
      return result;
    });
    if (single) assert(launches.size() == ids.size());
    else assert((launches == std::vector<std::vector<uint64_t>>{{6, 5}, {1, 3}, {2, 4}}));
    assert(rows == ids && events.size() == 2 * ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      assert(events[2 * i].request_id == ids[i] && events[2 * i].token == 3);
      assert(events[2 * i + 1].request_id == ids[i] && events[2 * i + 1].token == 1);
    }
  }
}

static void ContinuationRoutes() {
  const auto& g = crucible::glm5next::kGlm5NextFlash;
  auto phases = Phases(11);
  phases.in_thinking = false;
  phases.in_tool_call = true;
  phases.think_moe_alpha_norm = true;
  constexpr size_t length = 37;
  for (int end = 0; end <= int(length); ++end) for (int k : {1, 8, 13, 32}) {
    phases.think_moe_top_k = k;
    phases.think_moe_end = end;
    glm::SamplingState sampler({}, phases);
    assert(sampler.phase == sampling::Phase::ToolCall && sampler.Active().top_k == 3);
    for (size_t chunk : {1, 8, 16, 64}) {
      for (size_t off = 0; off < length;) {
        const auto pass = sampler.Prefill(g, off, length, chunk);
        assert(pass.rows > 0 && pass.rows <= chunk && off + pass.rows <= length);
        for (size_t row = off; row < off + pass.rows; ++row) {
          assert(pass.moe.top_k == (row < size_t(end) ? k : 8));
          assert(pass.moe.alpha_norm == (row < size_t(end) && k != 8));
        }
        off += pass.rows;
        assert(off == length || off % chunk == 0 || (k != 8 && off == size_t(end)));
      }
    }
    assert(sampler.Route(g).moe.top_k == 8 && !sampler.Route(g).single_step);
    sampler.Record(2);
    assert(sampler.phase == sampling::Phase::Output);
  }
}

// Oracle: a row may serve the tenant when it ran with the experts that a cold prefill of the same tenant gives it.
static void SharedThoughtRows() {
  std::mt19937 rng(93);
  int closed = 0, whole = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    auto g = crucible::glm5next::kGlm5NextFlash;
    if (rng() % 4 == 0) { g.native_num_experts_per_tok = 8; g.num_experts_per_tok = 16; }
    auto phases = Phases(unsigned(trial));
    phases.in_thinking = rng() % 4 != 0;
    phases.in_tool_call = !phases.in_thinking && rng() % 2;
    const std::array<int, 6> widths{0, 1, 7, 8, 12, 16};
    phases.think_moe_top_k = widths[rng() % widths.size()];
    phases.think_moe_alpha_norm = phases.think_moe_top_k && rng() % 2;
    const size_t prompt = 1 + rng() % 9;
    if (!phases.in_thinking) phases.think_moe_end = int(rng() % (prompt + 1));
    glm::SamplingState live({}, phases);
    const glm::SamplingState cold({}, phases);
    glm::SharedRows shared;
    std::vector<crucible::glm5next::Glm5NextMoeRoute> ran;
    for (size_t row = 0; row < prompt; ++row) ran.push_back(live.Prefill(g, row, prompt, 1).moe);
    for (int i = 0; i < 12; ++i) {
      live.Record(int(rng() % 8));  // 3 closes the thought, 1 and 2 are the tool markers
      shared.Note(live, g, ran.size());
      ran.push_back(live.Route(g).moe);
      bool same = true;
      size_t clean = 0;
      for (size_t row = 0; row < ran.size(); ++row) {
        assert(shared.Cover(row) == same);
        same = same && ran[row] == cold.Prefill(g, row, ran.size(), 1).moe;
        clean += same;
      }
      assert(shared.Cover(ran.size()) == same && shared.Clamp(ran.size()) == clean);
      closed += !same;
      whole += same;
    }
  }
  assert(closed > 10000 && whole > 10000);
}

static void ProvisionalPhases() {
  auto phases = Phases(15);
  phases.tool_sampling->temperature = 0;
  glm::SamplingState target({}, phases);
  sampling::PenaltyHistory history({}, 0, 4);
  glm::DraftFeedback feedback;
  {
    glm::DraftSampler draft(target, history, position, feedback);
    assert(draft.Enabled());
    int j = 0;
    for (int token : {1, 3, 1, 2, 1, 2, 0}) {
      assert(draft.NeedsLogits(j, .4f) == (j == 2 || j == 4 || j == 6));
      assert(draft.Select(j++, token, {}) == token);
    }
    assert(history.Count(1) == 3);
  }
  for (int t = 0; t < 4; ++t) assert(history.Count(t) == 0);
  assert(target.phase == sampling::Phase::Thinking);

  // Proposals in the last sampled chain must not affect pruning after a switch to greedy output.
  phases.output_sampling->temperature = 0;
  glm::SamplingState greedy({.temperature = 1}, phases);
  greedy.Record(3);
  feedback.keyed_argmax.fill(1);
  glm::DraftSampler disabled(greedy, history, position, feedback);
  assert(!disabled.Enabled());
  for (auto key : feedback.keyed_argmax) assert(key == -1);
}

// Compare the packed target row selector with an independent serial state machine. Make the
// rejected suffix contain different phase markers. Neither the phase nor the counts may leak.
static void PhaseSerialParity() {
  using enum sampling::Phase;
  constexpr size_t offset = 2, depth = 7, trials = 4096;
  std::minstd_rand rng(483);
  const Tokens prompt{1, 0, 0};
  unsigned repeated_calls = 0, rejected = 0;
  for (unsigned seed = 0; seed < trials; ++seed) {
    auto phases = Phases(seed);
    const sampling::Options base{.seed = seed};
    if (seed % 2) phases.tool_sampling->frequency_penalty = .65;
    glm::SamplingState target(base, phases);
    glm::TargetPlan plan;
    plan.Include(target);
    assert(!plan.all_greedy && plan.can_compact == !(seed % 2));
    const bool compact = plan.can_compact && seed % 7;  // Include a failed shortlist readback.
    auto history = sampling::RequestPenalties(prompt, base, phases, 4);
    auto reference = history;
    std::vector<float> logits(compact ? 0 : offset * 4);
    Tokens greedy(plan.can_compact ? offset : 0), serial;
    sampling::CandidateRows candidates(compact ? offset : 0);
    std::vector<sampling::Phase> expected_phase;
    auto phase = Thinking;
    unsigned starts = 0;
    for (size_t j = 0; j <= depth; ++j) {
      Row row = Scores(int(rng() % 4), int(j));
      if (seed % 5 == 0) row[std::array{1, 3, 1, 2, 1, 2, 0, 1}[j]] = 50;
      const auto& active = phase == Thinking ? base : phase == Output ? *phases.output_sampling : *phases.tool_sampling;
      const int token = sampling::Draw(row, active, reference, position + j);
      serial.push_back(token);
      if (reference.Active()) reference.Add(token);
      if (phase == Thinking && token == 3) phase = Output;
      else if (phase == Output && token == 1) { phase = ToolCall; ++starts; }
      else if (phase == ToolCall && token == 2) phase = Output;
      expected_phase.push_back(phase);
      if (plan.can_compact) greedy.push_back(int(std::max_element(row.begin(), row.end()) - row.begin()));
      if (compact) candidates.push_back(sampling::TopCandidates(row, {}, plan.max_top_k));
      else logits.insert(logits.end(), row.begin(), row.end());
    }
    const size_t accept = seed % 5 == 0 ? depth : rng() % (depth + 1);
    Tokens drafts(serial.begin(), serial.begin() + depth);
    for (size_t j = accept; j < depth; ++j) drafts[j] = (serial[j] + 1) % 4;
    const glm::TargetRows rows{offset, 4, greedy, logits, candidates};
    const auto got = rows.Verify(drafts, 16, history, target, position, [](int) { return false; });
    assert(size_t(got.accepted) == accept && !got.done && !got.stopped);
    assert(got.emitted == Tokens(serial.begin(), serial.begin() + accept + 1));
    assert(target.phase == Thinking);
    for (int token : got.emitted) target.Record(token);
    assert(target.phase == expected_phase[accept]);
    if (history.Active()) for (int t = 0; t < 4; ++t)
      assert(history.Count(t) == std::count(got.emitted.begin(), got.emitted.end(), t));
    repeated_calls += starts >= 2 && accept == depth;
    rejected += accept != depth;
  }
  assert(repeated_calls && rejected);
  std::printf("phased trials=%zu repeated_calls=%u rejects=%u mismatches=0\n", trials, repeated_calls, rejected);
}

static void GuardedGreedySpan() {
  sampling::Phases phases;
  phases.in_thinking = true;
  phases.think_end_id = 0;
  phases.thinking_sampling = sampling::Options{.dry_multiplier = .8, .dry_allowed_length = 2, .dry_min_matches = 3};
  const glm::SamplingState target({}, phases);
  const Tokens prefix{1, 2, 3, 1, 2, 3, 1, 2, 3, 1};
  sampling::PenaltyHistory history(prefix, 0, 4);
  glm::TargetPlan fast;
  fast.Include(target, history, Tokens{1});
  assert(fast.all_greedy && fast.can_compact && fast.hint == crucible::HeadScreenHint::kGreedy);
  sampling::CandidateRows candidates;
  const Tokens greedy{0, 1, 2};
  const glm::TargetRows compact{1, 4, greedy, {}, candidates};
  auto trial = history;
  const auto stop = [](int) { return false; };
  assert((compact.Verify(Tokens{1}, 2, trial, target, 10, stop).emitted == Tokens{1, 2}));

  // A packed peer needs the native head: its accepted draft completes a match on the bonus row.
  fast.Include(target, history, Tokens{2});
  assert(!fast.all_greedy && !fast.can_compact && fast.hint == crucible::HeadScreenHint::kExact);
  const std::vector<float> logits{0, 0, 1, 0, 0, .5f, 0, 1};
  const glm::TargetRows full{0, 4, {}, logits, candidates};
  auto serial = history;
  serial.Add(2);
  const int rescue = sampling::Draw(std::span(logits).last(4), target.Active(), serial, 11);
  assert(rescue == 1);
  const auto result = full.Verify(Tokens{2}, 2, history, target, 10, stop);
  assert((result.emitted == Tokens{2, rescue} && result.accepted == 1));
  assert(history.Count(2) == 4 && history.Count(1) == 5 && history.Count(3) == 3);
}

static void CostTableShape() {
  using Adaptive = glm::AdaptiveDraft;
  for (int batch = 1; batch <= 4; ++batch) {
    float prev_step = Adaptive::StepCostRatio(1, batch) - Adaptive::StepCostRatio(0, batch);
    for (int k = 2; k <= Adaptive::kMaxDepth; ++k) {
      assert(Adaptive::StepCostRatio(k, batch) >= Adaptive::StepCostRatio(k - 1, batch));
      const float step = Adaptive::StepCostRatio(k, batch) - Adaptive::StepCostRatio(k - 1, batch);
      assert(step <= prev_step + 1e-6f);
      prev_step = step;
    }
    if (batch > 1) {
      for (int k = 0; k <= Adaptive::kMaxDepth; ++k)
        assert(Adaptive::StepCostRatio(k, batch) >= Adaptive::StepCostRatio(k, batch - 1));
    }
  }
  bool selects_three = false;
  for (int pct = 1; pct < 100; ++pct) {
    Adaptive state;
    const float p = float(pct) / 100.0f;
    for (int j = 0; j < Adaptive::kMaxDepth; ++j) state.survival[j] = std::pow(p, j + 1);
    selects_three = selects_three || state.ChooseDraftDepth(7, 1) == 3;
  }
  assert(selects_three);
}

int main() {
  CostTableShape();
  GuardedGreedySpan();
  PhasePolicies();
  MixedRoutes();
  ContinuationRoutes();
  SharedThoughtRows();
  ProvisionalPhases();
  PhaseSerialParity();
  ScreenPolicy();
  ProbeRecovery(2);
  ProbeRecovery(1);
  ProbeGuardrails();
  RecoveryAfterMixedOutcomes();
  TruncatedBatchDraftObserve();
  Gates();
  MixedBatch();
  UnequalDraftDepths();
  EntropyAndPenalties();
  Boundaries();
  SerialParity();
  std::puts("GLM sampled draft tests: PASS");
}
