#include "../engine/runtime/sampling_generation.h"
#include "../engine/runtime/retained_prefix.h"
#include "../engine/runtime/head_support.h"
#include <cassert>
#include <cstring>
#include <array>
#include <cstdio>

using namespace crucible;

struct Metrics {
  enum Kind { kVerify, kMtpFirst, kMtpChain };
  void Begin() {} void End(Kind, int) {} void Margin(int, float) {}
  void Accepted(int, int) {} void StepDone() {}
};

struct Engine {
  int context = 64, resets = 0, mtp_base = 0, mtp_resets = 0;
  int span = kMaxRows;
  int SpanRows() const { return span; }
  void ResetMtp() { ++mtp_resets; }
  bool sparse = false, identical = false;
  float stale_margin = 2;
  std::vector<int> history;
  std::vector<float> hidden = std::vector<float>(kSpecSpanMax * kWide);
  std::vector<float> target, draft;
  std::vector<std::pair<size_t, std::vector<int>>> verifies;  // (history length before, rows) of each Forward
  RetainedPrefix retained;
  int Context() const { return context; }
  int Vocabulary() const { return 3; }
  size_t Length() const { return history.size(); }
  float* H() { return hidden.data(); }
  float DraftMargin() const { return stale_margin; }
  void ClearExpertCounts() {} void EnableProfile() {} void ObserveDraft(const int*, int) {}
  void Synchronize() {}
  bool dflash_active = false;
  size_t dflash_committed = 0;
  void Reset() { ++resets; history.clear(); retained.Reset(); dflash_committed = 0; }
  void Truncate(size_t n) { assert(retained.Truncate(n).empty()); history.resize(n); }
  static std::array<float, 3> Logits(int token, bool proposal) {
    const std::array<float, 3> p = token == 0 ? std::array<float, 3>{1.1, 0.2, -0.8} :
        token == 1 ? std::array<float, 3>{-0.3, 0.2, 1.4} : std::array<float, 3>{0.5, 0.8, 0.5};
    return proposal ? std::array<float, 3>{p[2], p[0], p[1]} : p;
  }
  std::vector<int> Forward(const int* tokens, int rows, int replay, int commit, const std::string& = "") {
    assert(retained.Forward(rows, replay, commit).empty());
    const size_t pos0 = history.size();
    verifies.emplace_back(pos0, std::vector<int>(tokens, tokens + rows));
    history.insert(history.end(), tokens, tokens + rows);
    if (dflash_active && commit == rows) {
      assert(dflash_committed == pos0);
      dflash_committed += size_t(rows);
    }
    target.clear();
    for (int r = 0; r < rows; ++r) {
      const auto row = Logits(tokens[r], false);
      target.insert(target.end(), row.begin(), row.end());
      hidden[r * kWide] = tokens[r];
    }
    return std::vector<int>(rows, 0);
  }
  std::vector<int> Mtp(const float* stacks, const int* tokens, int rows, int mpos, bool score = true) {
    assert(rows <= kMaxRows);
    for (int r = 0; r < rows && size_t(mtp_base + mpos + r) < history.size(); ++r)
      assert(stacks[r * kWide] == history[mtp_base + mpos + r]);
    for (int r = 0; r < rows; ++r) hidden[r * kWide] = tokens[r];
    if (score) {
      const auto row = Logits(tokens[rows - 1], !identical);
      draft = sparse ? std::vector<float>{row[0], row[2]} : std::vector<float>(row.begin(), row.end());
    }
    return std::vector<int>(rows, 0);
  }
  bool compact = false;
  int compact_targets = 0, compact_drafts = 0;
  using Rows = std::vector<std::vector<sampling::Candidate>>;
  Rows TargetShortlist(int rows, int first, int k) {
    if (k == 1) return {};
    assert(compact && k == 2);
    Rows out;
    for (int i = 0; i < rows; ++i)
      out.push_back(sampling::TopCandidates(std::span(target).subspan((first + i) * 3, 3), {}, k));
    // Some rows require a full read. Test both paths in one request.
    return ++compact_targets % 3 ? out : Rows{};
  }
  Rows DraftShortlist(int rows, int k) {
    assert(compact && k == 2);
    const auto [logits, map] = DraftLogits(rows);
    ++compact_drafts;
    return {sampling::TopCandidates(logits, map, k)};
  }
  std::vector<float> CopyLogits(int rows, int first = 0) const {
    assert(target.size() >= size_t(rows + first) * 3);
    return {target.begin() + first * 3, target.begin() + (first + rows) * 3};
  }
  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int) const {
    return {draft, sparse ? std::vector<int>{0, 2} : std::vector<int>{}};
  }
};

// Penalized requests: the reference applies the formula to the fake target rows serially.
static std::vector<int> PenaltyReference(const std::vector<int>& prompt, const sampling::Options& o, int n) {
  std::vector<int> out, count(3, 0);
  int last = prompt.back();
  for (int i = 0; i < n; ++i) {
    const auto raw = Engine::Logits(last, false);
    std::vector<float> row(raw.begin(), raw.end());
    for (int t = 0; t < 3; ++t) {
      const bool in_prompt = std::find(prompt.begin(), prompt.end(), t) != prompt.end();
      float v = row[size_t(t)];
      if (in_prompt || count[size_t(t)]) v = v > 0 ? v / float(o.repetition_penalty) : v * float(o.repetition_penalty);
      if (count[size_t(t)]) { v -= float(o.frequency_penalty) * float(count[size_t(t)]); v -= float(o.presence_penalty); }
      row[size_t(t)] = v;
    }
    sampling::Options plain;
    plain.temperature = o.temperature; plain.seed = o.seed;
    last = sampling::FromLogits(row, plain).KeyedSample(plain.seed, prompt.size() + out.size());
    out.push_back(last);
    ++count[size_t(last)];
  }
  return out;
}

static void PenalizedRuns() {
  Engine engine;
  Metrics metrics;
  std::vector<float> stacks((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t n) { std::memcpy(dst, src, n * sizeof(float)); };
  const std::vector<int> prompt{0, 1, 0, 1};
  for (const double temperature : {0.0, 0.7}) {
    SampledGenerationOptions options;
    options.sampling.temperature = temperature;
    options.sampling.seed = 5150;
    options.sampling.repetition_penalty = 1.3;
    options.sampling.presence_penalty = 0.4;
    options.sampling.frequency_penalty = 0.2;
    options.n = 20; options.chunk = 2; options.draft_q = 0.3;
    const auto expected = PenaltyReference(prompt, options.sampling, options.n);
    // Without penalties the fake model gives other IDs, so the penalties take effect.
    sampling::Options neutral;
    neutral.temperature = temperature; neutral.seed = options.sampling.seed;
    assert(PenaltyReference(prompt, neutral, options.n) != expected);
    // The draft depth, the draft head subset and prompt lookup change only speed, never the IDs.
    for (int spec : {0, 1, 2, 7}) {
      for (bool sparse : {false, true}) {
        for (int lookup : {0, 7}) {
          engine.sparse = sparse; options.spec = spec; options.lookup = lookup; options.lookup_min = 1;
          const auto run = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
          assert(run.ids == expected);
        }
      }
    }
  }
}

static void ShortlistRuns() {
  Engine engine;
  Metrics metrics;
  std::vector<float> stacks((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t n) { std::copy_n(src, n, dst); };
  const std::vector<int> prompt{0, 1, 2, 1};
  SampledGenerationOptions o;
  o.n = 48;
  o.sampling.temperature = .8;
  o.sampling.top_k = 2;
  o.sampling.top_p = .95;
  auto run = [&] { return GenerateSampled(engine, prompt, o, stacks.data(), carry.data(), copy, [](int) {}, metrics); };
  for (int seed = 0; seed < 24; ++seed) {
    o.sampling.seed = seed;
    engine.sparse = seed % 2;
    o.spec = 0;
    engine.compact = false;
    const auto expected = run();
    o.spec = 7;
    engine.compact = true;
    assert(run().ids == expected.ids);
    assert(engine.compact_targets > 0 && engine.compact_drafts > 0);
    int rows = 0;
    const int before = engine.compact_targets;
    o.target_trace = [&](std::span<const float> row) { assert(row.size() == 3); ++rows; };
    assert(run().ids == expected.ids && rows == o.n && engine.compact_targets == before);
    o.target_trace = {};
  }
}

// Simulate rejection after each possible prefix of a wide verify. The KV
// pass may overwrite all scratch, including the rows we must retain.
static void RetainWidePrefix() {
  struct Clobber {
    std::vector<float> hidden = std::vector<float>(kWide * kSpecSpanMax);
    std::vector<int> warmed;
    float* H() { return hidden.data(); }
    void Mtp(const float* stacks, const int* tokens, int n, int pos, bool score) {
      assert(pos == 11 && !score && n <= kMaxRows);
      for (int i = 0; i < n; ++i) assert(stacks[i * kWide] == tokens[i]);
      warmed.assign(tokens, tokens + n);
      std::fill(hidden.begin(), hidden.end(), -1.f);
    }
  };
  const auto copy = [](float* dst, const float* src, size_t n) { std::copy_n(src, n, dst); };
  for (int keep = 1; keep <= kSpecSpanMax; ++keep) {
    Clobber engine;
    std::vector<float> stack(kWide * kMaxRows);
    std::vector<int> tokens;
    for (int i = 0; i < keep; ++i) {
      tokens.push_back(91 - i);
      std::fill_n(engine.H() + i * kWide, kWide, float(tokens.back()));
    }
    int pos = 11;
    const int prefix = HoldVerifiedPairs(engine, stack.data(), tokens, pos, copy);
    assert(prefix == std::max(keep - kMaxRows, 0));
    assert(pos == 11 + prefix && engine.warmed == std::vector<int>(tokens.begin(), tokens.begin() + prefix));
    for (int i = prefix; i < keep; ++i) {
      const auto start = stack.begin() + (i - prefix) * kWide;
      assert(std::all_of(start, start + kWide, [&](float x) { return x == tokens[i]; }));
    }
  }
}

static void WideCopies() {
  Engine engine;
  engine.span = 13;
  engine.context = 192;
  Metrics metrics;
  std::vector<float> stack((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t n) { std::copy_n(src, n, dst); };
  // The highest target logit after 0 is always token 0. A forced top-1 draw
  // accepts every copy, so the depth goes 7, 11, 12 (span - 1), and the last step takes the three tokens left.
  // A span past eight rows also exercises the KV-only prefix before the next step.
  const std::vector<int> prompt(32, 0);
  SampledGenerationOptions o;
  o.n = 89;
  o.sampling.temperature = 0.8;
  o.sampling.top_k = 1;
  o.spec = o.lookup = 7;
  auto run = [&] { return GenerateSampled(engine, prompt, o, stack.data(), carry.data(), copy, [](int) {}, metrics); };
  const auto wide = run();
  assert(wide.forwards == 8 && wide.lookup_accepted == 80);
  o.spec = 0;
  assert(run().ids == wide.ids);
}

static void NativeHeadRuns() {
  struct ScreenEngine : Engine {
    int packets = 0;
    bool reject = false;
    rabitq::Request* rabitq_request = nullptr;
    rabitq::Packet bad{};
    std::vector<int> Forward(const int* tokens, int rows, int replay, int commit, const std::string& dump = "") {
      if (reject && rabitq_request) rabitq_request->packet = &bad;
      return Engine::Forward(tokens, rows, replay, commit, dump);
    }
    HeadScreenHint hint = HeadScreenHint::kExact;
    HeadScreenHint SetHeadScreenHint(HeadScreenHint value) {
      assert(value == HeadScreenHint::kExact);
      return std::exchange(hint, value);
    }
    std::vector<sampling::HeadSupport> TargetHeadSupport(int rows, int first, double temp) {
      std::vector<sampling::HeadSupport> out;
      for (int r = 0; r < rows; ++r) {
        out.push_back(sampling::ScreenHostHead(CopyLogits(1, first + r), temp));
        out.back().invalid = ++packets % 3 == 0;
      }
      return out;
    }
  } engine;
  Metrics metrics;
  std::vector<float> stacks((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t n) { std::copy_n(src, n, dst); };
  const std::vector<int> prompt{0, 1, 2, 1};
  SampledGenerationOptions o;
  o.n = 24;
  o.sampling = {.temperature = .8, .top_k = 2, .top_p = .95, .repetition_penalty = 1.1};
  for (int k : {2, 0}) {
    o.sampling.top_k = k;
    o.spec = 0;
    const auto run = [&] { return GenerateSampled(engine, prompt, o, stacks.data(), carry.data(), copy, [](int) {}, metrics); };
    const auto expected = run().ids;
    const int before = engine.packets;
    // A rejected RaBitQ packet requires the full row, not a second screen.
    engine.reject = true;
    assert(run().ids == expected);
    assert(engine.packets == before);
    engine.reject = false;
    o.spec = 4;
    assert(run().ids == expected);
    if (!k && HeadScreenFromEnv()) assert(before > 0 && engine.packets > before);
    else assert(!before && !engine.packets);
  }
}

int main() {
  NativeHeadRuns();
  RetainWidePrefix();
  WideCopies();
  ShortlistRuns();
  PenalizedRuns();
  assert(SampledRawMargin(std::array<float, 3>{2, 2, -1}) == 0);
  assert(SampledRawMargin(std::array<float, 3>{-INFINITY, 2, -1}) == 3);
  assert(std::isinf(SampledRawMargin(std::array<float, 1>{2})));
  Engine engine;
  Metrics metrics;
  std::vector<float> stacks((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t n) { std::memcpy(dst, src, n * sizeof(float)); };
  SampledGenerationOptions options;
  options.sampling.temperature = 0.7;
  options.sampling.seed = 87326;
  options.n = 24; options.chunk = 2;
  const std::vector<int> prompt{0, 1, 2, 0, 1, 2};
  std::vector<int> emitted;
  auto emit = [&](int token) { emitted.push_back(token); };
  // Keyed law: the depth, spec=0, the draft head, and draft_q change only speed, never the sampled IDs.
  std::vector<int> keyed_reference;
  for (int spec : {0, 1, 2, 7}) {
    for (bool sparse : {false, true}) {
      engine.sparse = sparse; options.spec = spec;
      emitted.clear();
      const auto first = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, emit, metrics);
      assert(first.ids == emitted && first.ids.size() == size_t(options.n));
      if (keyed_reference.empty()) keyed_reference = first.ids;
      assert(first.ids == keyed_reference);
      const auto second = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
      assert(first.ids == second.ids);
    }
  }
  options.spec = 7; options.draft_q = 0.3; engine.sparse = false;
  engine.stale_margin = -100;
  const auto low_stale = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  engine.stale_margin = 100;
  const auto high_stale = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(low_stale.ids == high_stale.ids && low_stale.attempted == high_stale.attempted);
  assert(low_stale.ids == keyed_reference);
  for (const float q : {0.f, 0.1f, 0.9f}) {
    options.draft_q = q; options.draft_margin = q ? 0 : 0.5f;
    assert(GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics).ids == keyed_reference);
  }
  options.draft_q = 0.3; options.draft_margin = 0;
  options.draft_q = 0;
  options.lookup = 7; options.lookup_min = 1; options.spec = 7; options.n = 50;
  const auto lookup = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(lookup.lookup_steps > 0);
  options.stop_ids = {lookup.ids[0]}; emitted.clear();
  const auto stop = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, emit, metrics);
  assert(stop.stopped && stop.ids.size() == 1 && emitted == stop.ids);
  options.stop_ids.clear();
  {
    // Draft stop (draft_stop.h): no verify row follows a stop ID or needs a token past the limit, and the IDs equal
    // the run without the stop for as long as it lasts. Copies (lookup) and MTP chains both pass here.
    for (const int stop_id : {0, 1, 2}) {
      for (const int n : {2, 3, 5, 9, 50}) {
        options.n = n; options.lookup = 7; options.spec = 7; options.stop_ids = {};
        const auto plain = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        options.stop_ids = {stop_id};
        engine.verifies.clear();
        const auto cut = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        size_t keep = plain.ids.size();
        for (size_t i = 0; i < plain.ids.size(); ++i) if (plain.ids[i] == stop_id) { keep = i + 1; break; }
        assert(cut.ids == std::vector<int>(plain.ids.begin(), plain.ids.begin() + keep));
        for (const auto& [before, rows] : engine.verifies) {
          if (before < prompt.size()) continue;  // prompt prefill
          const size_t committed = before - prompt.size() + 1;
          assert(rows.size() <= size_t(n) - committed);
          for (size_t i = 0; i + 1 < rows.size(); ++i) assert(rows[i] != stop_id);
        }
      }
    }
    options.stop_ids.clear();
  }
  std::vector<std::vector<float>> trace;
  options.n = 24;
  options.target_trace = [&](std::span<const float> logits) { trace.emplace_back(logits.begin(), logits.end()); };
  const auto audited = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(trace.size() == audited.ids.size());
  engine.Reset();
  int last_rows = 0;
  for (size_t i = 0; i < prompt.size(); i += options.chunk) {
    last_rows = int(std::min<size_t>(options.chunk, prompt.size() - i));
    engine.Forward(prompt.data() + i, last_rows, 0, last_rows);
  }
  assert(engine.CopyLogits(1, last_rows - 1) == trace[0]);
  for (size_t i = 1; i < audited.ids.size(); ++i) {
    engine.Forward(&audited.ids[i - 1], 1, 0, 1);
    assert(engine.CopyLogits(1) == trace[i]);
  }
  options.target_trace = {};
  engine.context = 9; options.n = 4;
  const auto boundary = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(boundary.ids.size() == 4);
  const int resets = engine.resets;
  try { GenerateSampled(engine, {}, options, stacks.data(), carry.data(), copy, [](int) {}, metrics); assert(false); }
  catch (const std::runtime_error&) { assert(engine.resets == resets); }
  engine.context = 64;
  options.lookup = 0; options.spec = 2; options.n = 9; options.stop_ids.clear();
  struct Snapshot { Engine engine; ConversationResume resume; std::vector<float> stacks, carry; };
  std::optional<Snapshot> saved;
  ConversationHooks hooks;
  hooks.boundary = 4;
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    if (state.length == 4)
      saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  options.conversation = &hooks;
  GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(saved && saved->resume.length == 4 && saved->resume.mpos == 3);
  const std::vector<int> appended{0,1,2,0,1,2,1,0};
  hooks.save = {};
  const auto reference = GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine;
    copy(s, saved->stacks.data(), saved->stacks.size());
    copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  const auto restored = GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(reference.ids == restored.ids);
  // Exact prompt reuse must sample saved target logits with a fresh request RNG.
  hooks.restore = {};
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    if (state.length == prompt.size())
      saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  const auto same_reference = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  hooks.save = {};
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine;
    copy(s, saved->stacks.data(), saved->stacks.size());
    copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  const auto same_restored = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(same_reference.ids == same_restored.ids);
  hooks.restore = {};
  engine.identical = true; engine.sparse = false; options.n = 3;
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    if (state.length > prompt.size())
      saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(saved->resume.length > prompt.size());
  std::vector<int> next = saved->engine.history;
  next.insert(next.end(), {1,2,0,1});
  hooks.save = {};
  hooks.restore = [&](float*, float*) { return saved->resume; };
  const auto continued_tail = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine;
    copy(s, saved->stacks.data(), saved->stacks.size());
    copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  const auto restored_tail = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(continued_tail.ids == restored_tail.ids);
  // Session replay (G15): when the warm-up window reaches into the restored tail, a generated-tail restore is refused unless the hooks mark it
  // as a continued tail. Then the MTP state continues, and the IDs equal the unbounded continuation (drafts change
  // only speed).
  const int saved_prefix = options.mtp_prefix;
  options.mtp_prefix = 6;  // longer than the 4-token suffix, so the tail overlaps the warm-up window
  try { GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics); assert(false); }
  catch (const std::runtime_error&) {}
  hooks.continue_tail = true;
  const auto replayed_tail = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(replayed_tail.ids == restored_tail.ids);
  // A tail without MTP state (saved by a spec 0 turn, or by batch serve) restarts the MTP warm-up at the restored
  // length: a reset, no overlap error, the same IDs.
  {
    const auto plain_restore = hooks.restore;
    hooks.restore = [&](float* s, float* c) {
      const auto state = ConversationTargetResume(plain_restore(s, c));
      engine.mtp_base = int(state.length);  // MTP position 0 pairs the first restored-suffix row
      return state;
    };
    const int resets = engine.mtp_resets;
    const auto plain_tail = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
    assert(plain_tail.ids == restored_tail.ids && engine.mtp_resets == resets + 1);
    hooks.restore = plain_restore;
    engine.mtp_base = 0;
  }
  // A suffix longer than the window takes the usual fresh MTP warm-up, with the same IDs.
  options.mtp_prefix = 2;
  assert(GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics).ids ==
         restored_tail.ids);
  hooks.continue_tail = false;
  options.mtp_prefix = saved_prefix;
  hooks.restore = {}; hooks.save = {};
  options.n = 7;
  std::vector<int> stop_reference;
  for (uint64_t seed = 1; seed < 64; ++seed) {
    options.sampling.seed = seed;
    stop_reference = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics).ids;
    if (stop_reference[1] != stop_reference[0]) break;
  }
  assert(stop_reference[1] != stop_reference[0]);
  options.stop_ids = {stop_reference[1]};
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    if (state.length > prompt.size())
      saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  const auto middle_stop = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(middle_stop.stopped && middle_stop.ids.size() == 2);
  assert(saved->resume.length == prompt.size() + 1 && saved->resume.replay == 0);
  assert(saved->resume.pending_tokens.size() == 1 && saved->resume.next_id == middle_stop.ids.back());
  next = saved->engine.history;
  next.insert(next.end(), {middle_stop.ids.back(), 2, 0});
  options.stop_ids.clear(); hooks.save = {};
  hooks.restore = [&](float*, float*) { return saved->resume; };
  const auto stop_continued = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine;
    copy(s, saved->stacks.data(), saved->stacks.size());
    copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  const auto stop_restored = GenerateSampled(engine, next, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(stop_continued.ids == stop_restored.ids);
  hooks.restore = {};
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  engine.identical = false; options.n = 9;
  for (uint64_t seed = 0; seed < 8; ++seed) {
    options.sampling.seed = seed;
    GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
    assert(saved->resume.length == engine.Length());
    assert(saved->resume.length == prompt.size() + options.n - 1);
    assert(saved->resume.mpos + saved->resume.pending_tokens.size() == saved->resume.length);
  }
  hooks.restore = {}; hooks.boundary = 4;
  options.mtp_prefix = 2; options.n = 9;
  engine.mtp_base = int(prompt.size()) - 2;
  hooks.save = [&](const ConversationResume& state, float* s, float* c) {
    if (state.length == 4)
      saved = Snapshot{engine, state, {s, s + stacks.size()}, {c, c + carry.size()}};
  };
  GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(saved->resume.length == 4 && saved->resume.mpos == 0);
  hooks.save = {};
  engine.mtp_base = int(appended.size()) - 2;
  const auto capped_ref = GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  // Old proposal metadata must not survive a new relative window.
  saved->resume.mpos = 3; saved->resume.have_carry = true; saved->resume.pending_tokens = {1, 2};
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine; engine.mtp_base = int(appended.size()) - 2;
    copy(s, saved->stacks.data(), saved->stacks.size()); copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  for (uint64_t seed = 0; seed < 32; ++seed) {
    options.sampling.seed = seed;
    hooks.restore = {};
    engine.mtp_base = int(appended.size()) - 2;
    const auto fresh = GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
    hooks.restore = [&](float* s, float* c) {
      engine = saved->engine; engine.mtp_base = int(appended.size()) - 2;
      copy(s, saved->stacks.data(), saved->stacks.size()); copy(c, saved->carry.data(), saved->carry.size());
      return saved->resume;
    };
    const auto hit = GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
    assert(fresh.ids == hit.ids && engine.mtp_resets == saved->engine.mtp_resets + 1);
  }
  saved->resume.length = appended.size() - 1;
  try { GenerateSampled(engine, appended, options, stacks.data(), carry.data(), copy, [](int) {}, metrics); assert(false); }
  catch (const std::runtime_error&) {}
  hooks.restore = {}; hooks.boundary = 4;
  hooks.defer_prompt_end_save = true; hooks.skip_prompt_interior_save = true;
  options.n = 9; options.spec = 2; options.mtp_prefix = 0;
  const auto streamed_fresh = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  engine.mtp_base = 0;
  int writes = 0;
  hooks.save_generated_tail = false;
  bool token_sent = false;
  hooks.save = [&](const ConversationResume& state, float*, float*) {
    assert(state.prompt_only);
    assert(token_sent && state.length == prompt.size());
    assert(engine.Length() == prompt.size());
    assert(state.mpos == int(prompt.size()) - 1 && state.replay == 0 && state.have_carry && state.pending_tokens.empty());
    const auto expected = Engine::Logits(prompt.back(), false);
    assert(state.prompt_boundary == 4 && state.logits == std::vector<float>(expected.begin(), expected.end()));
    ++writes;
    saved = Snapshot{engine, state, {stacks.begin(), stacks.end()}, {carry.begin(), carry.end()}};
  };
  const auto delayed = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy,
      [&](int) { if (!token_sent) assert(writes == 0); else assert(writes == 1); token_sent = true; }, metrics);
  assert(writes == 1 && delayed.ids.size() == 9 && delayed.ids == streamed_fresh.ids);
  hooks.save = {};
  hooks.restore = [&](float* s, float* c) {
    engine = saved->engine;
    copy(s, saved->stacks.data(), saved->stacks.size());
    copy(c, saved->carry.data(), saved->carry.size());
    return saved->resume;
  };
  const auto delayed_hit = GenerateSampled(engine, prompt, options, stacks.data(), carry.data(), copy, [](int) {}, metrics);
  assert(delayed.ids == delayed_hit.ids);
  assert(!hooks.deferred_prompt);
  // DFlash2 + prompt lookup: exact token-ID parity, skips dflash_draft on lookup hits, keeps dflash_commit in sync.
  {
    const std::vector<int> rep_prompt{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
    for (const double temp : {0.0, 0.7}) {
      SampledGenerationOptions base_o;
      base_o.sampling.temperature = temp; base_o.sampling.seed = 42;
      if (temp == 0.0) base_o.sampling.repetition_penalty = 1.05;  // HostDraw() requires sampling or penalty
      base_o.n = 24; base_o.chunk = 4; base_o.spec = 0; base_o.lookup = 0;
      const auto ref = GenerateSampled(engine, rep_prompt, base_o, stacks.data(), carry.data(), copy, [](int) {}, metrics);

      int dflash_calls_no_lu = 0, dflash_calls_lu = 0;
      engine.dflash_active = true;
      auto make_opts = [&](int lu, int& call_count) {
        SampledGenerationOptions o = base_o;
        o.spec = 7; o.lookup = lu; o.lookup_min = 2;
        o.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
          assert(cur_pos == int(engine.dflash_committed));
          ++call_count;
          std::vector<int> out;
          for (int k = 0; k < limit; ++k) {
            out.push_back((anchor + k + 1) % 3);
            if (margins) margins->push_back(4.5f - 0.5f * float(k));
          }
          return out;
        };
        o.dflash_commit = [&](int pos0, int count) {
          assert(pos0 == int(engine.dflash_committed));
          assert(count >= 1);
          engine.dflash_committed += size_t(count);
        };
        return o;
      };

      struct DFlashStepMetrics {
        enum Kind { kVerify, kMtpFirst, kMtpChain };
        int draft_calls = 0, margin_calls = 0;
        void Begin() {}
        void End(Kind kind, int rows) {
          if (kind == kMtpFirst) {
            assert(rows == 8);
            ++draft_calls;
          }
        }
        void Margin(int k, float m) {
          assert(k >= 0 && m >= 0.f);
          ++margin_calls;
        }
        void Accepted(int, int) {}
        void StepDone() {}
      };
      DFlashStepMetrics df_metrics;
      const auto df_only = GenerateSampled(engine, rep_prompt, make_opts(0, dflash_calls_no_lu),
                                           stacks.data(), carry.data(), copy, [](int) {}, df_metrics);
      assert(df_only.ids == ref.ids && df_only.lookup_steps == 0 && dflash_calls_no_lu > 0);
      assert(df_metrics.draft_calls == dflash_calls_no_lu && df_metrics.margin_calls > 0);

      const auto df_lu = GenerateSampled(engine, rep_prompt, make_opts(7, dflash_calls_lu),
                                         stacks.data(), carry.data(), copy, [](int) {}, metrics);
      assert(df_lu.ids == ref.ids);
      assert(df_lu.lookup_steps > 0 && df_lu.lookup_accepted > 0);
      assert(dflash_calls_lu < dflash_calls_no_lu);

      // Edge cases: spec < lookup, spec > lookup, lookup == 1, spec == 0 with lookup > 0, and tight context boundary.
      for (const auto [sp, lu] : std::array<std::pair<int, int>, 4>{{{2, 7}, {7, 2}, {7, 1}, {0, 7}}}) {
        int calls = 0;
        auto eo = make_opts(lu, calls);
        eo.spec = sp;
        const auto r = GenerateSampled(engine, rep_prompt, eo, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        assert(r.ids == ref.ids);
        if (sp == 0) assert(calls == 0 && r.lookup_steps > 0);
        else if (lu == 1) assert(r.lookup_steps == 0 && calls > 0);
        else assert(r.lookup_steps > 0);
      }
      {
        const int saved_ctx = engine.context;
        engine.context = int(rep_prompt.size()) + 8;
        int calls = 0;
        auto co = make_opts(7, calls);
        co.n = 8;
        const auto r = GenerateSampled(engine, rep_prompt, co, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        assert(r.ids == std::vector<int>(ref.ids.begin(), ref.ids.begin() + 8));
        engine.context = saved_ctx;
      }

      // Stop IDs trim lookup drafts under DFlash2 identically to serial, with no verify row past stop_id.
      // With stop_prompt ending in {0, 0} -> LookupIndex drafts {1, 2, 0, 0, 1, 2}, which TrimDrafts trims
      // to {1, 2} (size 2 -> lookup fires, stop 2 only at tail). Removing TrimDrafts (Mutant S4) fails below.
      if (temp == 0.0) {
        const std::vector<int> stop_prompt{0, 0, 1, 2, 0, 0, 1, 2, 0};
        auto base_stop = base_o;
        base_stop.stop_ids = {2};
        const auto sref = GenerateSampled(engine, stop_prompt, base_stop, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        auto stop_o = make_opts(7, dflash_calls_lu);
        stop_o.stop_ids = {2};
        engine.verifies.clear();
        const auto stopped = GenerateSampled(engine, stop_prompt, stop_o, stacks.data(), carry.data(), copy, [](int) {}, metrics);
        assert(stopped.ids == sref.ids && stopped.lookup_steps > 0);
        for (const auto& [before, rows] : engine.verifies) {
          if (before < stop_prompt.size()) continue;
          for (size_t i = 0; i + 1 < rows.size(); ++i) assert(rows[i] != 2);
        }
      }
      engine.dflash_active = false;
    }
  }
  std::puts("PASS: sampled restore, pending replay, streamed saves, stops, DFlash+lookup, and 32 seeded bounded-MTP comparisons");
}
