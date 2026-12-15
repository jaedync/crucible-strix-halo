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
    for (int i = 0; i < 12; ++i) {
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

int main() {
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
