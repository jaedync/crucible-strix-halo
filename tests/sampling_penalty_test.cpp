// CPU reference tests of the sampling penalties (engine/runtime/sampling_penalty.h).
// The semantics: repetition_penalty over the prompt and the output tokens (divide a positive
// logit, multiply the others), then frequency_penalty * count and presence_penalty over the output tokens only.
#include "../engine/runtime/sampling_penalty.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace crucible::sampling;

static Options Penalties(double repetition, double presence, double frequency) {
  Options o;
  o.repetition_penalty = repetition; o.presence_penalty = presence; o.frequency_penalty = frequency;
  return o;
}

static std::string Message(auto&& call) {
  try { call(); } catch (const std::invalid_argument& error) { return error.what(); }
  return "";
}

// Hand-computed rows on a vocabulary of six tokens.
static void HandComputed() {
  // Prompt {0, 1, 1}; output {3, 3, 2}.
  PenaltyHistory history(std::vector<int>{0, 1, 1}, 3, 6);
  for (const int token : {3, 3, 2}) history.Add(token);
  assert(history.Count(3) == 2 && history.Count(2) == 1 && history.Count(0) == 0);
  assert(history.InPrompt(0) && history.InPrompt(1) && !history.InPrompt(3));
  std::vector<float> logits{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  history.Apply(logits, Penalties(2, 0.5, 0.25));
  // 0: prompt, 2 / 2. 1: prompt, -1 * 2. 2: output once, 0.5 / 2 - 0.25 - 0.5. 3: output twice, 3 / 2 - 0.5 - 0.5.
  // 4 and 5: not seen, unchanged.
  const std::vector<float> expected{1.0f, -2.0f, -0.5f, 0.5f, -2.0f, 0.0f};
  assert(logits == expected);
  // Presence and frequency count the output only: a prompt token gets the repetition penalty only.
  std::vector<float> only_counts{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  history.Apply(only_counts, Penalties(1, 0.5, 0.25));
  assert((only_counts == std::vector<float>{2.0f, -1.0f, -0.25f, 2.0f, -2.0f, 0.0f}));
  // A negative presence or frequency penalty makes a seen token more probable (OpenAI range [-2, 2]).
  std::vector<float> negative{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  history.Apply(negative, Penalties(1, -1, -0.5));
  assert((negative == std::vector<float>{2.0f, -1.0f, 2.0f, 5.0f, -2.0f, 0.0f}));
  // A repetition penalty below 1 also makes a seen token more probable; zero stays zero.
  std::vector<float> below{2.0f, -1.0f, 0.0f, 3.0f, -2.0f, 0.0f};
  history.Apply(below, Penalties(0.5, 0, 0));
  assert((below == std::vector<float>{4.0f, -0.5f, 0.0f, 6.0f, -2.0f, 0.0f}));
  // Greedy: the penalized argmax moves from token 3 to token 0.
  const std::vector<float> raw{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  assert(PenalizedArgmax(raw, Penalties(2, 0.5, 0.25), history) == 0);
  assert(Draw(raw, Penalties(2, 0.5, 0.25), history, 9) == 0);
  // The prompt boundary: the IDs after it are output tokens of an earlier job of the same request.
  PenaltyHistory continued(std::vector<int>{0, 1, 1, 3, 3}, 3, 6);
  continued.Add(2);
  std::vector<float> same{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  continued.Apply(same, Penalties(2, 0.5, 0.25));
  assert(same == expected);
  assert(Message([] { PenaltyHistory(std::vector<int>{0, 1}, 3, 6); }) == "penalty prompt boundary is outside the IDs");
  assert(Message([] { PenaltyHistory(std::vector<int>{0, 6}, 2, 6); }) == "penalty token is outside the vocabulary");
  // Remove undoes Add (a draft that the verify step did not keep).
  history.Add(4); history.Add(3);
  history.Remove(3); history.Remove(4);
  std::vector<float> undone{2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.0f};
  history.Apply(undone, Penalties(2, 0.5, 0.25));
  assert(undone == expected);
  assert(Message([&] { history.Remove(4); }) == "penalty history has no such output token");
}

static void Ranges() {
  Options o;
  assert(!o.Penalized() && !o.HostDraw() && o.Error(4).empty());
  o.temperature = 0.5;
  assert(!o.Penalized() && o.HostDraw());
  o.temperature = 0;
  o.presence_penalty = -0.0;
  assert(!o.Penalized());
  for (const double good : {-2.0, -0.5, 0.25, 2.0}) {
    o = Options{}; o.presence_penalty = good; assert(o.Error(4).empty() && o.Penalized() && o.HostDraw());
    o = Options{}; o.frequency_penalty = good; assert(o.Error(4).empty() && o.Penalized());
  }
  const double nan = std::nan(""), inf = std::numeric_limits<double>::infinity();
  for (const double bad : {-2.01, 2.01, nan, inf, -inf}) {
    o = Options{}; o.presence_penalty = bad; assert(o.Error(4) == "presence_penalty must be in [-2, 2]");
    o = Options{}; o.frequency_penalty = bad; assert(o.Error(4) == "frequency_penalty must be in [-2, 2]");
  }
  for (const double good : {0.01, 0.9, 1.1, 2.0}) {
    o = Options{}; o.repetition_penalty = good; assert(o.Error(4).empty() && o.Penalized());
  }
  // A tiny value (1e-50 is 0 as a float) took a positive logit to +inf. The floor is 0.01.
  for (const double bad : {0.0, -0.0, -1.0, 2.01, nan, inf, 1e-50, 1e-38, 0.0099}) {
    o = Options{}; o.repetition_penalty = bad; assert(o.Error(4) == "repetition_penalty must be in [0.01, 2]");
  }
}

// PenalizedArgmax and Draw equal FromLogits on a penalized copy: the same token, the same ties, the same errors.
static void MatchesFilteredCopy() {
  std::mt19937 random(7);
  std::uniform_real_distribution<float> value(-4, 4);
  std::uniform_int_distribution<int> pick(0, 31);
  for (int trial = 0; trial < 2000; ++trial) {
    std::vector<int> prompt;
    for (int i = 0; i < 6; ++i) prompt.push_back(pick(random));
    PenaltyHistory history(prompt, prompt.size(), 32);
    for (int i = 0; i < trial % 9; ++i) history.Add(pick(random));
    Options o = Penalties(trial % 3 ? 1.3 : 1, trial % 4 ? 0.4 : 0, trial % 5 ? -0.3 : 0.7);
    std::vector<float> logits(32);
    for (float& x : logits) x = trial % 7 ? value(random) : std::round(value(random));  // rounding makes ties
    if (trial % 11 == 0) logits[size_t(pick(random))] = -std::numeric_limits<float>::infinity();
    std::vector<float> copy = logits;
    history.Apply(copy, o);
    assert(PenalizedArgmax(logits, o, history) == FromLogits(copy, o).Ids().front());
    o.temperature = 0.8; o.top_k = trial % 3 ? 0 : 5; o.top_p = trial % 2 ? 1 : 0.9; o.seed = uint64_t(trial);
    assert(Draw(logits, o, history, 100 + uint64_t(trial)) ==
           FromLogits(copy, o).KeyedSample(o.seed, 100 + uint64_t(trial)));
    // A mapped row (the draft head's subset): the row's index i holds token mapping[i].
    const std::vector<int> mapping{1, 4, 9, 16, 25, 31};
    std::vector<float> sub{logits[1], logits[4], logits[9], logits[16], logits[25], logits[31]};
    std::vector<float> sub_copy = sub;
    history.Apply(sub_copy, o, mapping);
    for (size_t i = 0; i < mapping.size(); ++i) assert(sub_copy[i] == copy[size_t(mapping[i])]);
    o.temperature = 0;
    assert(PenalizedArgmax(sub, o, history, mapping) == FromLogits(sub_copy, o, mapping).Ids().front());
  }
  PenaltyHistory history(std::vector<int>{0}, 1, 4);
  const Options o = Penalties(1.5, 0, 0);
  const float nan_row[] = {1, std::nanf(""), 0, 0};
  assert(Message([&] { PenalizedArgmax(nan_row, o, history); }) == "nonfinite model logits");
  const float inf_row[] = {1, 0, std::numeric_limits<float>::infinity(), 0};
  assert(Message([&] { PenalizedArgmax(inf_row, o, history); }) == "nonfinite model logits");
  const float inf = std::numeric_limits<float>::infinity();
  const float masked[] = {-inf, -inf, -inf, -inf};
  assert(Message([&] { PenalizedArgmax(masked, o, history); }) == "model logits have no finite value");
  // A finite logit stays finite: the penalty clamps it to the float range, so no request's options can
  // make a +inf (an error that stops the batch session) or a -inf (a masked token).
  const float huge[] = {3e38f, 0, 0, 0};
  assert(PenalizedArgmax(huge, Penalties(0.5, 0, 0), history) == 0);
  const int bad_mapping[] = {0, -1};
  const float two[] = {0, 1};
  assert(Message([&] { PenalizedArgmax(two, o, history, bad_mapping); }) == "negative token mapping");
}

// A model whose next logits depend on the whole history: speculation with match acceptance gives the tokens of
// serial decoding, for greedy and sampled penalized requests, whatever the drafts are.
static std::vector<float> ModelRow(const std::vector<int>& sequence) {
  uint64_t hash = 1469598103934665603ull;
  for (const int token : sequence) hash = (hash ^ uint64_t(token)) * 1099511628211ull;
  std::vector<float> row(16);
  for (int t = 0; t < 16; ++t) row[size_t(t)] = float((Mix64(hash + uint64_t(t)) >> 40) % 1000) / 250.0f - 2.0f;
  row[size_t(sequence.back() % 16)] += 3;  // a strong repeat tendency that the penalties must fight
  return row;
}

static void SpeculationMatchesSerial() {
  const std::vector<int> prompt{3, 5, 3, 7};
  for (const double temperature : {0.0, 0.9}) {
    Options o = Penalties(1.25, 0.3, 0.2);
    o.temperature = temperature; o.seed = 41;
    std::vector<int> serial = prompt;
    PenaltyHistory serial_history(prompt, prompt.size(), 16);
    for (int i = 0; i < 40; ++i) {
      const int token = Draw(ModelRow(serial), o, serial_history, serial.size());
      serial.push_back(token);
      serial_history.Add(token);
    }
    // Neutral options pick other tokens: the penalties take effect on this model.
    std::vector<int> plain = prompt;
    Options neutral; neutral.temperature = temperature; neutral.seed = 41;
    PenaltyHistory none;
    for (int i = 0; i < 40; ++i) plain.push_back(Draw(ModelRow(plain), neutral, none, plain.size()));
    assert(plain != serial);
    for (const int depth : {1, 3, 7}) {
      std::mt19937 random{uint32_t(depth)};
      std::vector<int> sequence = prompt;
      PenaltyHistory history(prompt, prompt.size(), 16);
      while (sequence.size() < serial.size()) {
        // Drafts: some right (copied from the serial run), some wrong.
        std::vector<int> drafts;
        for (int k = 0; k < depth; ++k) {
          const size_t at = sequence.size() + size_t(k);
          drafts.push_back(at < serial.size() && random() % 4 ? serial[at] : int(random() % 16));
        }
        const auto verified = MatchAccept(drafts, &history, [&](size_t row) {
          std::vector<int> rows(sequence.begin(), sequence.end());
          rows.insert(rows.end(), drafts.begin(), drafts.begin() + long(row));
          return Draw(ModelRow(rows), o, history, rows.size());
        });
        assert(!verified.empty() && verified.size() <= drafts.size() + 1);
        for (const int token : verified) {
          if (sequence.size() == serial.size()) break;
          sequence.push_back(token);
          history.Add(token);
        }
      }
      assert(sequence == serial);
    }
  }
}

// Penalize maps every finite logit to a finite logit, also for options that Error refuses (defense in depth: one
// request must never poison the batch session). A nonfinite model logit stays as it is (the model's own error).
static void FiniteStaysFinite() {
  constexpr float kMax = std::numeric_limits<float>::max(), kInf = std::numeric_limits<float>::infinity();
  PenaltyHistory history(std::vector<int>{0, 1, 2, 3, 4, 5}, 6, 8);
  for (const int token : {0, 1, 2}) for (int i = 0; i < 1000; ++i) history.Add(token);
  for (const double r : {1e-50, 1e-38, 0.01, 2.0, 1e30}) {
    for (const double counts : {-2.0, 0.0, 2.0}) {
      const Options o = Penalties(r, counts, counts);
      std::vector<float> row{kMax, -kMax, 3e38f, -3e38f, 1.0f, -1.0f, 0.0f, 5.0f};
      history.Apply(row, o);
      for (const float x : row) assert(std::isfinite(x));
    }
  }
  std::vector<float> model{kInf, -kInf, std::nanf(""), 1.0f, 0, 0, 0, 0};
  history.Apply(model, Penalties(1e-50, 2, 2));
  assert(model[0] == kInf && model[1] == -kInf && std::isnan(model[2]) && std::isfinite(model[3]));
  // The order of the clamped values stays the order of the penalized values: 3e38 / 0.5 and FLT_MAX / 0.5 tie at
  // FLT_MAX, and the lower ID wins.
  PenaltyHistory prompt(std::vector<int>{0, 1}, 2, 4);
  const float tied[] = {3e38f, kMax, 1, 0};
  assert(PenalizedArgmax(tied, Penalties(0.5, 0, 0), prompt) == 0);
}

// A device argmax is a proof only if no competitor can gain and the winner cannot lose.
// Change the history between draws, including temporary drafts and a transition to output sampling.
static void PackedGreedyPenalties() {
  constexpr int vocab = 32;
  std::mt19937 rng(431);
  PenaltyHistory history(std::vector<int>{1, 5, 7}, 3, vocab);
  const Options common = Penalties(1, 1.5, 0);
  int fast = 0, slow = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const int token = int(rng() % 16);
    if (history.Count(token) && rng() % 2) history.Remove(token);
    else history.Add(token);
    Options o = trial % 3 ? common : Penalties(trial % 2 ? 0.75 : 1.2, trial % 5 ? 1 : -1, 0.1);
    if (trial % 11 == 0) o.temperature = 0.7;
    if (trial % 13 == 0) o.frequency_penalty = -0.5;
    std::vector<float> row(vocab);
    for (float& x : row) x = float(int(rng() % 12) - 6);
    const int best = int(std::max_element(row.begin(), row.end()) - row.begin());
    const int target = Draw(row, o, history, trial);
    int copies = 0;
    auto copy_row = [&](int i) { assert(i == 0); ++copies; return row; };
    auto result = MatchAcceptPhased({}, std::span(&best, 1), o, {}, Phase::Output, trial, {}, vocab, copy_row, &history, true);
    assert(result == std::vector<int>{target});
    if (!copies) ++fast; else ++slow;
  }
  assert(fast > 50 && slow > 50);
  // The first accepted token changes the second row's penalty. Undo it before returning.
  const int drafts[] = {22}, greedy[] = {22, 22};
  int copies = 0;
  auto copy_row = [&](int i) {
    assert(i == 1); ++copies;
    std::vector<float> row(vocab, -1.f);
    row[22] = 2.f; row[23] = 1.f;
    return row;
  };
  const auto out = MatchAcceptPhased(drafts, greedy, common, {}, Phase::Output, 1, {}, vocab, copy_row, &history, true);
  assert((out == std::vector<int>{22, 23}) && copies == 1 && history.Count(22) == 0);

  // The think-end token changes the sampling law before the next row, even with an untouched winner.
  Options output = common;
  output.temperature = 0.7;
  output.top_k = 1;
  const int phased_greedy[] = {22, 23};
  copies = 0;
  auto output_row = [&](int i) {
    assert(i == 1); ++copies;
    std::vector<float> row(vocab, -1.f);
    row[23] = 4.f;
    return row;
  };
  const auto phased = MatchAcceptPhased(drafts, phased_greedy, common, Phases{.output_sampling=output, .think_end_id=22}, Phase::Thinking, 1, {}, vocab,
                                         output_row, &history, true);
  assert(phased == out && copies == 1 && history.Count(22) == 0);
  assert(!PenaltiesKeepWinner(common, history, 0));
  assert(!PenaltiesKeepWinner(Penalties(1, -0.5, 0), history, 22));
  assert(!PenaltiesKeepWinner(Penalties(1.5, 0, 0), history, 5));
}

// Recompute from the committed sequence after every speculative add or rollback.
static void GeneratedHistories() {
  std::mt19937 rng(14391);
  constexpr int vocab = 11;
  for (int trial = 0; trial < 2048; ++trial) {
    std::vector<int> ids(rng() % 16);
    for (int& id : ids) id = int(rng() % vocab);
    const size_t prompt = rng() % (ids.size() + 1);
    PenaltyHistory history(ids, prompt, vocab);
    const double reps[] = {0.01, 0.5, 1., 2.};
    const auto opts = Penalties(reps[rng() % 4], int(rng() % 5) - 2, int(rng() % 5) - 2);
    for (int step = 0; step < 12; ++step) {
      std::vector<float> row(vocab);
      for (float& value : row) value = float(int(rng() % 129) - 64) / 8;
      auto expected = row;
      const auto output = ids.begin() + prompt;
      for (int id = 0; id < vocab; ++id) {
        const int n = int(std::count(output, ids.end(), id));
        const bool seen = std::find(ids.begin(), output, id) != output;
        assert(history.Count(id) == n && history.InPrompt(id) == seen);
        float& x = expected[id];
        const float r = float(opts.repetition_penalty);
        if (seen || n) x = x > 0 ? x / r : x * r;
        if (n) x = x - float(opts.frequency_penalty) * n - float(opts.presence_penalty);
      }
      assert(Draw(row, opts, history, step) == std::max_element(expected.begin(), expected.end()) - expected.begin());
      history.Apply(row, opts);
      assert(row == expected);
      if (ids.size() > prompt && rng() % 2) {
        history.Remove(ids.back());
        ids.pop_back();
      } else {
        ids.push_back(int(rng() % vocab));
        history.Add(ids.back());
      }
    }
  }
}

static Options DryOptions(double mult = 0.8, double base = 1.75, int allowed = 8, int range = 1024, double cap = 12.0) {
  Options o;
  o.dry_multiplier = mult;
  o.dry_base = base;
  o.dry_allowed_length = allowed;
  o.dry_range = range;
  o.dry_penalty_cap = cap;
  return o;
}

// Reference DRY penalty computed directly from output sequence without caching.
static float RefDryPenalty(std::span<const int> seq, int token, const Options& o) {
  if (!o.DryActive() || o.dry_penalty_cap <= 0 || o.dry_range <= o.dry_allowed_length) return 0.f;
  const size_t n = seq.size();
  const size_t al = size_t(o.dry_allowed_length);
  const size_t range = size_t(o.dry_range);
  if (n <= al) return 0.f;
  const size_t start = n > range ? n - range : 0;
  int best_len = 0;
  for (size_t j = start + al - 1; j + 1 < n; ++j) {
    if (seq[j + 1] != token) continue;
    size_t k = 0;
    while (j - k >= start && seq[j - k] == seq[n - 1 - k]) {
      ++k;
      if (j < k) break;
    }
    if (int(k) >= o.dry_allowed_length && int(k) > best_len) best_len = int(k);
  }
  if (best_len < o.dry_allowed_length) return 0.f;
  const double raw = o.dry_multiplier * std::pow(o.dry_base, double(best_len - o.dry_allowed_length));
  const double clamped = std::min(o.dry_penalty_cap, raw);
  return float(std::isfinite(clamped) ? clamped : o.dry_penalty_cap);
}

static void DryHandComputedAndRanges() {
  // Validation ranges for DRY options.
  const double nan = std::nan(""), inf = std::numeric_limits<double>::infinity();
  for (const double bad : {-0.1, 10.1, nan, inf, -inf}) {
    Options o = DryOptions(bad);
    assert(o.Error(16) == "dry_multiplier must be in [0, 10]");
  }
  for (const double bad : {0.99, 4.01, nan, inf, -inf}) {
    Options o = DryOptions(0.8, bad);
    assert(o.Error(16) == "dry_base must be in [1, 4]");
  }
  for (const int bad : {0, -1, 65}) {
    Options o = DryOptions(0.8, 1.75, bad);
    assert(o.Error(16) == "dry_allowed_length must be in [1, 64]");
  }
  for (const int bad : {-1, 8193}) {
    Options o = DryOptions(0.8, 1.75, 8, bad);
    assert(o.Error(16) == "dry_range must be in [0, 8192]");
  }
  for (const double bad : {-0.1, 64.1, nan, inf, -inf}) {
    Options o = DryOptions(0.8, 1.75, 8, 1024, bad);
    assert(o.Error(16) == "dry_penalty_cap must be in [0, 64]");
  }
  Options neutral;
  assert(!neutral.DryActive() && !neutral.Penalized() && !neutral.HostDraw() && neutral.Error(16).empty());
  const Options dry = DryOptions(0.8, 1.75, 4, 32, 12.0);
  assert(dry.DryActive() && !dry.BasePenalized() && dry.Penalized() && dry.HostDraw() && dry.Error(16).empty());

  // Prompt tokens must never trigger DRY penalties; only output tokens match.
  PenaltyHistory hist(std::vector<int>{1, 2, 3, 4, 5, 1, 2, 3, 4}, 9, 16);
  std::vector<float> logits{0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> orig = logits;
  hist.Apply(logits, dry);
  assert(logits == orig);
  assert(hist.DryMaxPenalty(dry) == 0.f);
  assert(!hist.DryMatched(5, dry));

  // Non-repeating output below allowed_length: zero penalty, 0.000000 KL, exact untouched logits.
  for (int t : {1, 2, 3, 4, 5, 1, 2, 3}) hist.Add(t);
  hist.Apply(logits, dry);
  assert(logits == orig);
  assert(hist.DryMaxPenalty(dry) == 0.f);

  // Suffix [1, 2, 3, 4] of length L=4 matches earlier [1, 2, 3, 4] followed by token 5 ONLY.
  hist.Add(4);
  assert(hist.DryMatched(5, dry));
  for (int t = 0; t < 16; ++t) assert(hist.DryMatched(t, dry) == (t == 5));
  assert(std::fabs(hist.DryPenalty(5, dry) - 0.8f) < 1e-6f);
  assert(std::fabs(hist.DryMaxPenalty(dry) - 0.8f) < 1e-6f);
  hist.Apply(logits, dry);
  for (int t = 0; t < 16; ++t) {
    const float want = t == 5 ? orig[5] - 0.8f : orig[t];
    assert(std::fabs(logits[size_t(t)] - want) < 1e-6f);
  }

  // Continuing the cycle grows penalty exponentially: L=5 -> 0.8 * 1.75 = 1.40 on token 1.
  hist.Add(5);
  assert(std::fabs(hist.DryPenalty(1, dry) - 1.4f) < 1e-5f);
  // Adding a non-matching branch immediately resets DRY penalty to 0.
  hist.Add(9);
  assert(hist.DryMaxPenalty(dry) == 0.f);
  // Removing token 9 restores exact L=5 penalty on token 1!
  hist.Remove(9);
  assert(std::fabs(hist.DryPenalty(1, dry) - 1.4f) < 1e-5f);

  // Overlapping period-1 loop ("dawn" x 7 vs 9 with allowed_length=8): 7 copies untouched, 9 copies penalized.
  const Options def_dry = DryOptions();  // mult=0.8, base=1.75, AL=8, range=1024, cap=12.0
  PenaltyHistory dawn(std::vector<int>{0}, 1, 16);
  for (int i = 0; i < 8; ++i) dawn.Add(7);
  assert(dawn.DryMaxPenalty(def_dry) == 0.f);  // 8 copies -> max L=7 < 8
  dawn.Add(7);                                  // 9th copy -> L=8 >= 8 -> penalty 0.8 on token 7
  assert(std::fabs(dawn.DryPenalty(7, def_dry) - 0.8f) < 1e-6f);
  for (int i = 0; i < 6; ++i) dawn.Add(7);      // L=14 -> capped at 12.0
  assert(std::fabs(dawn.DryPenalty(7, def_dry) - 12.0f) < 1e-6f);

  // Fast greedy helper PenaltiesKeepWinner: pure DRY keeps greedy winner even if seen before, unless DRY-matched.
  assert(PenaltiesKeepWinner(def_dry, dawn, 3));   // unseen, unmatched -> keep
  dawn.Add(3);                                     // breaks run of 7s; token 3 now has Count(3) == 1
  assert(dawn.Count(3) == 1 && !dawn.DryMatched(3, def_dry));
  assert(PenaltiesKeepWinner(def_dry, dawn, 3));   // pure DRY: seen token still keeps winner when not DRY-matched!
  dawn.Remove(3);
  assert(!PenaltiesKeepWinner(def_dry, dawn, 7));  // token 7 is DRY-matched -> must fall back!
  assert(!PenaltiesKeepWinner(def_dry, dawn, 0));  // token 0 always falls back (all-masked sentinel)

  // LIFO rollback of ProvisionalTokens and MatchAccept preserves exact sequence order.
  {
    ProvisionalTokens prov(hist);
    prov.Add(1);
    prov.Add(2);
    prov.Add(3);
    assert(hist.DryMatched(4, dry));
  }
  // After LIFO rollback, we are back at suffix ending [..., 1, 2, 3, 4, 5] -> token 1 penalized by 1.4.
  assert(std::fabs(hist.DryPenalty(1, dry) - 1.4f) < 1e-5f);
  assert(!hist.DryMatched(4, dry));
}

// Randomized property test: DRY penalty + Add/Remove rollback + spec > 0 == spec = 0 exact parity.
static void DrySpecParityProperty() {
  std::mt19937 rng(20261223);
  constexpr int vocab = 12;
  const std::vector<int> prompt{1, 2, 3, 4};

  // 1. Random Add/Remove/Provisional sequences match naive O(W^2) reference exactly.
  for (int trial = 0; trial < 256; ++trial) {
    std::vector<int> seq;
    PenaltyHistory hist(prompt, prompt.size(), vocab);
    const Options o = DryOptions(
        0.5 + double(rng() % 5) * 0.25,
        (trial % 5 == 0) ? 1.0 : 1.25 + double(rng() % 4) * 0.25,
        2 + int(rng() % 5),
        8 + int(rng() % 24),
        3.0 + double(rng() % 10));
    for (int step = 0; step < 48; ++step) {
      if (!seq.empty() && rng() % 4 == 0) {
        hist.Remove(seq.back());
        seq.pop_back();
      } else {
        // Bias toward short repeating motifs to exercise dense DRY hits and overlaps.
        const int tok = (seq.size() >= 4 && rng() % 2 == 0) ? seq[seq.size() - 1 - (rng() % 4)] : int(rng() % vocab);
        hist.Add(tok);
        seq.push_back(tok);
      }
      float ref_max = 0.f;
      for (int t = 0; t < vocab; ++t) {
        const float rp = RefDryPenalty(seq, t, o);
        ref_max = std::max(ref_max, rp);
        assert(std::fabs(hist.DryPenalty(t, o) - rp) < 1e-5f);
        assert(hist.DryMatched(t, o) == (rp > 0.f));
      }
      assert(std::fabs(hist.DryMaxPenalty(o) - ref_max) < 1e-5f);

      // Verify DryMaxPenalty with provisional extra prefix matches pushing those tokens.
      std::vector<int> extra(rng() % 5);
      for (int& e : extra) e = int(rng() % vocab);
      std::vector<int> ext = seq;
      ext.insert(ext.end(), extra.begin(), extra.end());
      float ext_max = 0.f;
      for (int t = 0; t < vocab; ++t) ext_max = std::max(ext_max, RefDryPenalty(ext, t, o));
      assert(std::fabs(hist.DryMaxPenalty(o, extra) - ext_max) < 1e-5f);

      // Verify Apply and Draw equal Penalized copy for both greedy and sampled.
      std::vector<float> logits(vocab);
      for (float& x : logits) x = float(int(rng() % 80) - 40) / 8.f;
      std::vector<float> expected = logits;
      for (int t = 0; t < vocab; ++t) expected[size_t(t)] -= RefDryPenalty(seq, t, o);
      std::vector<float> got = logits;
      hist.Apply(got, o);
      for (int t = 0; t < vocab; ++t) assert(std::fabs(got[size_t(t)] - expected[size_t(t)]) < 1e-5f);
      assert(Draw(logits, o, hist, uint64_t(step)) == FromLogits(expected, o).Ids().front());
    }
  }

  // 2. Speculative MatchAccept parity (depth 1, 3, 7) vs serial decoding under pure DRY and combined penalties.
  for (const double temp : {0.0, 0.8}) {
    for (const bool with_base : {false, true}) {
      Options o = DryOptions(0.8, 1.75, 3, 64, 12.0);
      o.temperature = temp;
      o.seed = 9001;
      if (with_base) {
        o.presence_penalty = 0.3;
        o.repetition_penalty = 1.1;
      }
      std::vector<int> serial = prompt;
      PenaltyHistory serial_hist(prompt, prompt.size(), 16);
      for (int i = 0; i < 60; ++i) {
        const int tok = Draw(ModelRow(serial), o, serial_hist, serial.size());
        serial.push_back(tok);
        serial_hist.Add(tok);
      }
      for (const int depth : {1, 3, 7}) {
        std::mt19937 drng{uint32_t(depth * 13 + int(temp * 10) + int(with_base))};
        std::vector<int> seq = prompt;
        PenaltyHistory hist(prompt, prompt.size(), 16);
        while (seq.size() < serial.size()) {
          std::vector<int> drafts;
          for (int k = 0; k < depth; ++k) {
            const size_t at = seq.size() + size_t(k);
            drafts.push_back(at < serial.size() && drng() % 3 ? serial[at] : int(drng() % 16));
          }
          const auto verified = MatchAccept(drafts, &hist, [&](size_t row) {
            std::vector<int> rows(seq.begin(), seq.end());
            rows.insert(rows.end(), drafts.begin(), drafts.begin() + ptrdiff_t(row));
            return Draw(ModelRow(rows), o, hist, rows.size());
          });
          for (const int tok : verified) {
            if (seq.size() == serial.size()) break;
            seq.push_back(tok);
            hist.Add(tok);
          }
        }
        assert(seq == serial);
      }
    }
  }
}

// A history that goes on with a longer prompt equals a new history of all the IDs, over chained turns, and it stays equal
// while tokens come. A refused suffix changes nothing.
static void ExtendedPromptEqualsAFreshHistory() {
  std::mt19937 rng(41);
  const int vocab = 24;
  const auto same = [&](PenaltyHistory& a, PenaltyHistory& b) {
    assert(std::ranges::equal(a.ListedTokens(), b.ListedTokens()));
    for (int token = 0; token < vocab; ++token) assert(a.Count(token) == b.Count(token) && a.InPrompt(token) == b.InPrompt(token));
    std::vector<float> left(vocab), right;
    for (float& x : left) x = float(int(rng() % 200) - 100) / 16;
    right = left;
    Options o = Penalties(1.3, 0.5, 0.25);
    o.dry_multiplier = 0.8;
    o.dry_base = 1.75;
    o.dry_allowed_length = 2;
    a.Apply(left, o);
    b.Apply(right, o);
    assert(left == right);
  };
  for (int round = 0; round < 400; ++round) {
    std::vector<int> ids(rng() % 20);
    for (int& id : ids) id = int(rng() % vocab);
    PenaltyHistory history(ids, ids.empty() ? 0 : rng() % (ids.size() + 1), vocab);
    for (int turn = 0; turn < 4; ++turn) {
      for (int n = int(rng() % 9); n > 0; --n) ids.push_back(int(rng() % vocab)), history.Add(ids.back());
      std::vector<int> suffix(rng() % 12);
      for (int& id : suffix) id = int(rng() % vocab);
      if (rng() % 4 == 0) {
        PenaltyHistory before = history;
        auto bad = suffix;
        bad.push_back(rng() % 2 ? vocab : -1);
        assert(!Message([&] { history.PrepareExtend(bad); }).empty());
        same(history, before);
      }
      history.PrepareExtend(suffix);
      history.ExtendPrompt(suffix);
      ids.insert(ids.end(), suffix.begin(), suffix.end());
      PenaltyHistory fresh(ids, ids.size(), vocab);
      same(history, fresh);
      for (int n = int(rng() % 5); n > 0; --n) {
        ids.push_back(int(rng() % vocab));
        history.Add(ids.back());
        fresh.Add(ids.back());
      }
      same(history, fresh);
    }
  }
}

int main() {
  ExtendedPromptEqualsAFreshHistory();
  DryHandComputedAndRanges();
  DrySpecParityProperty();
  GeneratedHistories();
  PackedGreedyPenalties();
  HandComputed();
  Ranges();
  MatchesFilteredCopy();
  SpeculationMatchesSerial();
  FiniteStaysFinite();
  std::printf("sampling_penalty_test: ok\n");
  return 0;
}
