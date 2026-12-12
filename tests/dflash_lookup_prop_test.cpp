// Seeded property test of the DFlash2 + prompt lookup state machine for both the greedy loop
// (engine/runtime/dflash_lookup_greedy.h) and the sampled loop (engine/runtime/sampling_generation.h).
// Verifies exact parity with no-draft generation, drafter/target/lookup state sync after every step,
// and stop-token trim invariants under RequestFitsContext (ctx >= plen + n - 1, where DraftRoom binds
// before the defensive ctx_room guard; tdlk-review M1, tdelta-review F4).
#include "../engine/runtime/dflash_lookup_greedy.h"
#include "../engine/runtime/retained_prefix.h"
#include "../engine/runtime/sampling_generation.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace crucible;

unsigned long long g_seed = 0;
#define PROP_CHECK(cond)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "PROP_CHECK failed at line %d: %s (seed %llu)\n", __LINE__, #cond,      \
                   g_seed);                                                                        \
      std::exit(3);                                                                                \
    }                                                                                              \
  } while (0)

constexpr int kGreedyV = 4;
constexpr int kSampledV = 5;

int GreedyTarget(int prev, int tok, int pos) {
  uint64_t h = (uint64_t)(prev + 7) * 1000003u ^ (uint64_t)(tok + 3) * 7919u ^
               (uint64_t)(pos / 5) * 104729u;
  h ^= h >> 13;
  h *= 0x9E3779B97F4A7C15ull;
  h ^= h >> 29;
  if (h % 10 < 8) return int(((uint64_t)(prev + 1) * 3 + tok * 5) % kGreedyV);
  return int(h % kGreedyV);
}

struct StubSteps {
  enum Kind { kMtpFirst, kMtpChain, kVerify };
  void Begin() {}
  void End(Kind, int) {}
  void Margin(int, float) {}
  void Accepted(int, int) {}
  void StepDone() {}
};

struct GreedyFakeEngine {
  int context = 0;
  bool decoding = false;
  size_t prompt_len = 0;
  int n_limit = 0;
  std::vector<int> hist, stops;
  RetainedPrefix retained;
  std::vector<std::pair<int, int>> aux, drafter_ctx;
  const std::vector<int>* oracle = nullptr;
  std::mt19937_64* rng = nullptr;
  long df_calls = 0;

  size_t Length() const { return hist.size(); }
  std::vector<int> Forward(const int* t, int R, int replay, int commit) {
    PROP_CHECK(retained.Forward(R, replay, commit).empty());
    PROP_CHECK(hist.size() + R <= size_t(context));
    if (decoding) {
      for (int r = 1; r + 1 < R; ++r)
        for (int s : stops) PROP_CHECK(t[r] != s);
      PROP_CHECK(hist.size() + R <= prompt_len + size_t(n_limit) - 1);
    }
    const int pos0 = int(hist.size());
    std::vector<int> ys(R);
    aux.clear();
    for (int r = 0; r < R; ++r) {
      PROP_CHECK(t[r] >= 0);
      hist.push_back(t[r]);
      const int p = pos0 + r;
      ys[r] = GreedyTarget(p ? hist[p - 1] : -1, t[r], p);
      aux.emplace_back(p, t[r]);
    }
    if (commit == R) Commit(pos0, R, 0);
    return ys;
  }
  void Truncate(size_t n) {
    PROP_CHECK(retained.Truncate(n).empty());
    hist.resize(n);
  }
  void Commit(int pos0, int count, int off) {
    PROP_CHECK(count >= 1 && off + count <= int(aux.size()));
    PROP_CHECK(pos0 == int(drafter_ctx.size()));
    for (int i = 0; i < count; ++i) {
      PROP_CHECK(aux[off + i].first == pos0 + i);
      drafter_ctx.push_back(aux[off + i]);
    }
  }
  void DFlashCommit(int pos0, int count, int off) { Commit(pos0, count, off); }
  void CheckDrafter() const {
    PROP_CHECK(drafter_ctx.size() == hist.size());
    for (size_t i = 0; i < hist.size(); ++i)
      PROP_CHECK(drafter_ctx[i].first == int(i) && drafter_ctx[i].second == hist[i]);
  }
  std::array<int, 7> DFlashDraft(int anchor, int cur_pos, bool) {
    PROP_CHECK(cur_pos == int(hist.size()));
    CheckDrafter();
    ++df_calls;
    PROP_CHECK(size_t(cur_pos) < oracle->size() && (*oracle)[cur_pos] == anchor);
    std::array<int, 7> out{};
    if (neg_at >= 0) {
      for (int k = 0; k < 7; ++k) {
        const size_t at = size_t(cur_pos) + 1 + k;
        out[k] = (k == neg_at) ? -1 : (at < oracle->size() ? (*oracle)[at] : 0);
      }
      return out;
    }
    const int bad = int((*rng)() % 9);
    for (int k = 0; k < 7; ++k) {
      const size_t at = size_t(cur_pos) + 1 + k;
      out[k] = (k < bad && at < oracle->size()) ? (*oracle)[at] : int((*rng)() % kGreedyV);
    }
    return out;
  }
  int neg_at = -1;
  void ObserveDraft(const int*, int) {}
};

struct GreedyOpts {
  std::vector<int> stop_ids;
  std::string draft_head = "full";
  int n = 0;
};
struct GreedyRes {
  std::vector<int> gen;
  long proposed = 0, lookup_steps = 0, lookup_accepted = 0;
  bool stopped = false;
};

void RunGreedyProperty(int cases) {
  long lookup_steps = 0, lookup_accepted = 0, stops = 0, df_calls = 0;
  for (int c = 0; c < cases; ++c) {
    g_seed = 1000 + c;
    std::mt19937_64 rng(g_seed);
    const int plen = 2 + int(rng() % 30);
    std::vector<int> prompt(plen);
    for (int& x : prompt) x = int(rng() % kGreedyV);
    const int n = 2 + int(rng() % 40);
    const int slack = rng() % 3 == 0 ? 0 : int(rng() % 12);
    const int ctx = plen + n - 1 + slack;
    const int spec = 1 + int(rng() % 7);
    const int lookup = int(rng() % 8);
    const int lookup_min = 1 + int(rng() % 4);
    const int chunk = 1 + int(rng() % 8);
    std::vector<int> stop_ids;
    if (rng() % 3 == 0) stop_ids.push_back(int(rng() % kGreedyV));

    std::vector<int> seq = prompt, ref;
    for (int i = 0; i < n; ++i) {
      const int p = int(seq.size()) - 1;
      const int t = GreedyTarget(p ? seq[p - 1] : -1, seq[p], p);
      ref.push_back(t);
      seq.push_back(t);
      if (!stop_ids.empty() && t == stop_ids[0]) break;
    }
    std::vector<int> oracle = prompt;
    oracle.insert(oracle.end(), ref.begin(), ref.end());

    GreedyFakeEngine eng;
    eng.context = ctx;
    eng.prompt_len = prompt.size();
    eng.n_limit = n;
    eng.stops = stop_ids;
    eng.oracle = &oracle;
    eng.rng = &rng;
    std::vector<int> last;
    int initial_replay = 0;
    for (size_t at = 0; at < prompt.size(); at += chunk) {
      const int R = int(std::min<size_t>(chunk, prompt.size() - at));
      // An exact prompt hit can restore the last verified block with unsettled target rows.
      if (at + R == prompt.size()) initial_replay = int(rng() % R);
      last = eng.Forward(prompt.data() + at, R, 0, R - initial_replay);
      if (initial_replay) eng.DFlashCommit(int(at), R, 0);
    }

    GreedyOpts o{stop_ids, "full", n};
    GreedyRes res;
    res.gen = {last.back()};
    eng.decoding = true;
    StubSteps st;
    LookupIndex history(lookup_min);
    if (lookup) {
      history.Append(prompt);
      history.Append(std::span<const int>(&res.gen.back(), 1));
    }
    auto publish = [&](const GreedyOpts& oo, GreedyRes& r, size_t first) {
      PROP_CHECK(eng.hist.size() == prompt.size() + r.gen.size() - 1);
      eng.CheckDrafter();
      if (lookup)
        PROP_CHECK(history.Size() == prompt.size() + r.gen.size() && history.Back() == r.gen.back());
      if (oo.stop_ids.empty()) return false;
      const size_t end = std::min(r.gen.size(), size_t(oo.n));
      for (size_t i = first; i < end; ++i) {
        if (r.gen[i] == oo.stop_ids[0]) {
          r.gen.resize(i + 1);
          r.stopped = true;
          return true;
        }
      }
      return false;
    };
    publish(o, res, 0);
    long forwards = 0, accepted = 0;
    if (!res.stopped) {
      const int replay = RunGreedyDFlashLookupLoop(eng, o, res, st, history, ctx, spec, lookup, 7, 8,
                                                   forwards, accepted, publish, initial_replay);
      const auto tail = ConversationTailState(eng.Length(), prompt.size(), res.gen.size(), replay);
      PROP_CHECK(tail.has_value());
      PROP_CHECK(eng.retained.Truncate(tail->length).empty());
      PROP_CHECK(eng.retained.Forward(1, tail->replay, 1).empty());
    }
    PROP_CHECK(res.gen == ref);
    lookup_steps += res.lookup_steps;
    lookup_accepted += res.lookup_accepted;
    stops += res.stopped;
    df_calls += eng.df_calls;
  }
  PROP_CHECK(lookup_steps > 0 && df_calls > 0 && stops > 0);
  // Regression check: spec == 0 with lookup > 0 must not call DFlashDraft on lookup misses.
  {
    std::mt19937_64 rng(7);
    std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4};
    std::vector<int> seq = prompt, ref;
    for (int i = 0; i < 20; ++i) {
      const int p = int(seq.size()) - 1;
      const int t = GreedyTarget(p ? seq[p - 1] : -1, seq[p], p);
      ref.push_back(t);
      seq.push_back(t);
    }
    std::vector<int> oracle = prompt;
    oracle.insert(oracle.end(), ref.begin(), ref.end());
    GreedyFakeEngine eng;
    eng.context = 64;
    eng.prompt_len = prompt.size();
    eng.n_limit = 20;
    eng.oracle = &oracle;
    eng.rng = &rng;
    const auto last = eng.Forward(prompt.data(), int(prompt.size()), 0, int(prompt.size()));
    GreedyOpts o{{}, "full", 20};
    GreedyRes res;
    res.gen = {last.back()};
    eng.decoding = true;
    StubSteps st;
    LookupIndex history(2);
    history.Append(prompt);
    history.Append(std::span<const int>(&res.gen.back(), 1));
    auto publish = [&](const GreedyOpts&, GreedyRes&, size_t) { return false; };
    long forwards = 0, accepted = 0;
    RunGreedyDFlashLookupLoop(eng, o, res, st, history, 64, 0, 4, 7, 8, forwards, accepted, publish);
    PROP_CHECK(res.gen == ref && eng.df_calls == 0);
  }
  // Regression check (L1): negative proposal IDs (NaN drafter row) must cut drafts at the first negative entry.
  for (int cut : {0, 2, 6}) {
    std::mt19937_64 rng(17 + cut);
    std::vector<int> prompt{0, 3, 5, 2, 7, 1};
    std::vector<int> seq = prompt, ref;
    for (int i = 0; i < 16; ++i) {
      const int p = int(seq.size()) - 1;
      const int t = GreedyTarget(p ? seq[p - 1] : -1, seq[p], p);
      ref.push_back(t);
      seq.push_back(t);
    }
    std::vector<int> oracle = prompt;
    oracle.insert(oracle.end(), ref.begin(), ref.end());
    GreedyFakeEngine eng;
    eng.context = 64;
    eng.prompt_len = prompt.size();
    eng.n_limit = 16;
    eng.oracle = &oracle;
    eng.rng = &rng;
    eng.neg_at = cut;
    const auto last = eng.Forward(prompt.data(), int(prompt.size()), 0, int(prompt.size()));
    GreedyOpts o{{}, "full", 16};
    GreedyRes res;
    res.gen = {last.back()};
    eng.decoding = true;
    StubSteps st;
    LookupIndex history(2);
    auto publish = [&](const GreedyOpts&, GreedyRes&, size_t) { return false; };
    long forwards = 0, accepted = 0;
    RunGreedyDFlashLookupLoop(eng, o, res, st, history, 64, 7, 0, 7, 8, forwards, accepted, publish);
    PROP_CHECK(res.gen == ref && eng.df_calls > 0);
    if (cut == 0) PROP_CHECK(res.proposed == 0);
    else PROP_CHECK(res.proposed > 0 && res.proposed <= eng.df_calls * cut);
  }
  std::printf("dflash_lookup_prop_test greedy: %d cases PASS (lookup_steps=%ld, lookup_acc=%ld, dflash=%ld)\n",
              cases, lookup_steps, lookup_accepted, df_calls);
}

std::array<float, kSampledV> SampledRow(int prev, int tok, int pos) {
  std::array<float, kSampledV> out{};
  const int fav = int(((uint64_t)(prev + 1) * 3 + tok * 5) % kSampledV);
  for (int v = 0; v < kSampledV; ++v) {
    uint64_t h = (uint64_t)(prev + 7) * 1000003u ^ (uint64_t)(tok + 3) * 7919u ^
                 (uint64_t)(pos / 5) * 104729u ^ (uint64_t)v * 31337u;
    h ^= h >> 13;
    h *= 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    out[v] = float(h % 1000) / 500.f - 1.f + (v == fav ? 3.f : 0.f);
  }
  return out;
}

struct SampledFakeEngine {
  int context = 64;
  bool decoding = false;
  std::vector<int> history, stops;
  std::vector<float> hidden = std::vector<float>((kMaxRows + 1) * kWide);
  std::vector<float> target;
  std::vector<std::pair<int, int>> aux, drafter;
  RetainedPrefix retained;
  size_t prompt = 0;
  int n = 0;

  void ResetMtp() {}
  int Context() const { return context; }
  int Vocabulary() const { return kSampledV; }
  size_t Length() const { return history.size(); }
  float* H() { return hidden.data(); }
  float DraftMargin() const { return 0; }
  void ClearExpertCounts() {}
  void EnableProfile() {}
  void ObserveDraft(const int*, int) {}
  void Synchronize() {}
  void Reset() {
    history.clear();
    retained.Reset();
    drafter.clear();
    aux.clear();
  }
  void Truncate(size_t k) {
    PROP_CHECK(retained.Truncate(k).empty());
    history.resize(k);
  }
  void Commit(int pos0, int count) {
    PROP_CHECK(count >= 1 && count <= int(aux.size()));
    PROP_CHECK(pos0 == int(drafter.size()));
    for (int i = 0; i < count; ++i) {
      PROP_CHECK(aux[i].first == pos0 + i);
      drafter.push_back(aux[i]);
    }
  }
  void CheckDrafter() const {
    PROP_CHECK(drafter.size() == history.size());
    for (size_t i = 0; i < history.size(); ++i)
      PROP_CHECK(drafter[i].first == int(i) && drafter[i].second == history[i]);
  }
  std::vector<int> Forward(const int* t, int R, int replay, int commit, const std::string& = "") {
    PROP_CHECK(retained.Forward(R, replay, commit).empty());
    PROP_CHECK(history.size() + R <= size_t(context));
    if (decoding) {
      for (int r = 1; r + 1 < R; ++r)
        for (int s : stops) PROP_CHECK(t[r] != s);
      const size_t committed = history.size() - prompt + 1;
      PROP_CHECK(size_t(R) <= size_t(n) - committed);
    }
    const int pos0 = int(history.size());
    target.clear();
    aux.clear();
    for (int r = 0; r < R; ++r) {
      history.push_back(t[r]);
      const int p = pos0 + r;
      const auto row = SampledRow(p ? history[p - 1] : -1, t[r], p);
      target.insert(target.end(), row.begin(), row.end());
      aux.emplace_back(p, t[r]);
    }
    if (commit == R) Commit(pos0, R);
    return std::vector<int>(R, 0);
  }
  std::vector<int> Mtp(const float*, const int*, int rows, int, bool = true) {
    return std::vector<int>(rows, 0);
  }
  std::vector<float> CopyLogits(int rows, int first = 0) const {
    PROP_CHECK(target.size() >= size_t(rows + first) * kSampledV);
    return {target.begin() + first * kSampledV, target.begin() + (first + rows) * kSampledV};
  }
  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int) const {
    return {std::vector<float>(kSampledV, 0.f), {}};
  }
};

void RunSampledProperty(int cases) {
  StubSteps metrics;
  std::vector<float> stacks((kMaxRows + 1) * kWide), carry(kWide);
  const auto copy = [](float* dst, const float* src, size_t k) {
    std::memcpy(dst, src, k * sizeof(float));
  };
  long lookup_steps = 0, lookup_acc = 0, df_calls = 0;
  for (int c = 0; c < cases; ++c) {
    g_seed = 5000 + c;
    std::mt19937_64 rng(g_seed);
    const int plen = 2 + int(rng() % 30);
    std::vector<int> prompt(plen);
    for (int& x : prompt) x = int(rng() % kSampledV);
    SampledGenerationOptions base;
    const int mode = int(rng() % 3);
    if (mode == 0) {
      base.sampling.temperature = 0;
      base.sampling.repetition_penalty = 1.05;
    } else if (mode == 1) {
      base.sampling.temperature = 0.7;
    } else {
      base.sampling.temperature = 1.0;
      base.sampling.top_k = 3;
    }
    base.sampling.seed = rng();
    base.n = 2 + int(rng() % 40);
    base.chunk = 1 + int(rng() % 8);
    if (rng() % 3 == 0) base.stop_ids = {int(rng() % kSampledV)};
    const int slack = rng() % 3 == 0 ? 0 : int(rng() % 12);

    SampledFakeEngine eng;
    eng.context = plen + base.n - 1 + slack;
    eng.prompt = prompt.size();
    eng.n = base.n;
    eng.stops = base.stop_ids;
    SampledGenerationOptions ro = base;
    ro.spec = 0;
    ro.lookup = 0;
    const auto ref =
        GenerateSampled(eng, prompt, ro, stacks.data(), carry.data(), copy, [](int) {}, metrics);
    std::vector<int> oracle = prompt;
    oracle.insert(oracle.end(), ref.ids.begin(), ref.ids.end());

    SampledGenerationOptions o = base;
    o.spec = 1 + int(rng() % 7);
    o.lookup = int(rng() % 8);
    o.lookup_min = 1 + int(rng() % 4);
    o.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
      PROP_CHECK(cur_pos == int(eng.history.size()));
      eng.CheckDrafter();
      ++df_calls;
      PROP_CHECK(size_t(cur_pos) < oracle.size() && oracle[cur_pos] == anchor);
      const int kk = std::min(limit, 7), bad = int(rng() % 9);
      std::vector<int> out;
      for (int j = 0; j < kk; ++j) {
        const size_t at = size_t(cur_pos) + 1 + j;
        out.push_back(j < bad && at < oracle.size() ? oracle[at] : int(rng() % kSampledV));
        if (margins) margins->push_back(j < bad ? 6.0f : 0.5f);
      }
      return out;
    };
    o.dflash_commit = [&](int pos0, int count) { eng.Commit(pos0, count); };
    eng.decoding = false;
    bool first = true;
    auto emit = [&](int) {
      if (first) {
        eng.decoding = true;
        first = false;
      }
    };
    const auto got =
        GenerateSampled(eng, prompt, o, stacks.data(), carry.data(), copy, emit, metrics);
    eng.CheckDrafter();
    PROP_CHECK(got.ids == ref.ids && got.stopped == ref.stopped);
    lookup_steps += got.lookup_steps;
    lookup_acc += got.lookup_accepted;
  }
  PROP_CHECK(lookup_steps > 0 && df_calls > 0);
  std::printf("dflash_lookup_prop_test sampled: %d cases PASS (lookup_steps=%ld, lookup_acc=%ld, dflash=%ld)\n",
              cases, lookup_steps, lookup_acc, df_calls);
}

// Adaptive greedy DFlashSelection property test: verifies RunGreedyDFlashLookupLoop with per-slot
// selector margins trims low-confidence tail proposals while staying 100% bit-exact to serial oracle.
struct AdaptiveGreedyOpts {
  std::vector<int> stop_ids;
  std::string draft_head = "full";
  int n = 0;
  bool draft_q_set = false;
  float draft_q = 0.f;
  float draft_margin = 0.f;
};
struct AdaptiveSelection {
  std::array<int, 7> tokens{};
  std::array<float, 7> margins{};
};
struct AdaptiveGreedyEngine : GreedyFakeEngine {
  long verified_rows = 0;
  int max_verify_R = 0;
  bool force_nan_margin = false;
  std::vector<int> Forward(const int* toks, int R, int replay, int commit) {
    if (decoding) {
      verified_rows += R;
      if (R > max_verify_R) max_verify_R = R;
    }
    return GreedyFakeEngine::Forward(toks, R, replay, commit);
  }
  AdaptiveSelection DFlashDraft(int anchor, int cur_pos, bool full_head) {
    AdaptiveSelection sel{};
    sel.tokens = GreedyFakeEngine::DFlashDraft(anchor, cur_pos, full_head);
    for (int k = 0; k < 7; ++k) {
      if (force_nan_margin) {
        sel.margins[size_t(k)] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      const size_t at = size_t(cur_pos) + 1 + k;
      const bool matches = sel.tokens[size_t(k)] >= 0 && at < oracle->size() &&
                           sel.tokens[size_t(k)] == (*oracle)[at];
      sel.margins[size_t(k)] = matches ? 7.0f : 0.4f;
    }
    return sel;
  }
};
void RunAdaptiveGreedyProperty(int cases) {
  long total_fixed_rows = 0, total_adap_rows = 0;
  for (int c = 0; c < cases; ++c) {
    g_seed = 0xD5A50000ull + uint64_t(c);
    std::mt19937_64 rng_base(g_seed);
    const int prompt_len = 8 + int(rng_base() % 24);
    const int gen_n = 16 + int(rng_base() % 32);
    const int ctx = prompt_len + gen_n + 16;
    std::vector<int> prompt(prompt_len);
    for (int& t : prompt) t = int(rng_base() % kGreedyV);
    std::vector<int> seq = prompt, ref;
    for (int i = 0; i < gen_n; ++i) {
      const int p = int(seq.size()) - 1;
      const int t = GreedyTarget(p ? seq[p - 1] : -1, seq[p], p);
      ref.push_back(t);
      seq.push_back(t);
    }
    std::vector<int> oracle = prompt;
    oracle.insert(oracle.end(), ref.begin(), ref.end());

    auto run_one = [&](bool dq_set, float dq, float dmargin, bool nan_margins, uint64_t seed) {
      std::mt19937_64 r(seed);
      AdaptiveGreedyEngine eng;
      eng.context = ctx;
      eng.prompt_len = prompt.size();
      eng.n_limit = gen_n;
      eng.oracle = &oracle;
      eng.rng = &r;
      eng.force_nan_margin = nan_margins;
      const auto last = eng.Forward(prompt.data(), int(prompt.size()), 0, int(prompt.size()));
      eng.decoding = true;
      AdaptiveGreedyOpts opts;
      opts.n = gen_n;
      opts.draft_q_set = dq_set;
      opts.draft_q = dq;
      opts.draft_margin = dmargin;
      GreedyRes res;
      res.gen = {last.back()};
      StubSteps st;
      LookupIndex hist(8);
      long fwds = 0, acc = 0;
      RunGreedyDFlashLookupLoop(eng, opts, res, st, hist, ctx, 7, 0, 7, 8, fwds, acc,
                                [](const AdaptiveGreedyOpts&, GreedyRes&, size_t) { return false; });
      eng.CheckDrafter();
      PROP_CHECK(res.gen == ref);
      return std::pair<long, int>(eng.verified_rows, eng.max_verify_R);
    };
    // Opt-in guard: draft_q=0.30 with draft_q_set=false must behave identically to fixed R=8 baseline.
    const auto [fixed_r, fixed_max] = run_one(false, 0.f, 0.f, false, 0xCAFE0000ull + uint64_t(c));
    const auto [optout_r, optout_max] = run_one(false, 0.30f, 0.f, false, 0xCAFE0000ull + uint64_t(c));
    PROP_CHECK(optout_r == fixed_r && optout_max == fixed_max);
    const auto [adap_r, adap_max] = run_one(true, 0.30f, 0.f, false, 0xCAFE0000ull + uint64_t(c));
    (void)adap_max;
    if (c < 10) {
      // NaN margins under explicit draft_q (even tiny 0.01) must fail closed to 1 proposal (R <= 2) and stay exact.
      const auto [nan_r, nan_max] = run_one(true, 0.01f, 0.f, true, 0xCAFE0000ull + uint64_t(c));
      (void)nan_r;
      PROP_CHECK(nan_max <= 2);
      // Explicit draft_margin trims without requiring draft_q_set.
      const auto [m_r, m_max] = run_one(false, 0.30f, 3.0f, false, 0xCAFE0000ull + uint64_t(c));
      (void)m_max;
      PROP_CHECK(m_r <= fixed_r);
    }
    total_fixed_rows += fixed_r;
    total_adap_rows += adap_r;
  }
  PROP_CHECK(total_adap_rows < total_fixed_rows);
  std::printf("dflash_lookup_prop_test adaptive greedy: %d cases PASS (fixed_rows=%ld, adap_rows=%ld)\n",
              cases, total_fixed_rows, total_adap_rows);
}

}  // namespace

int main(int argc, char** argv) {
  const int greedy_cases = argc > 1 ? std::atoi(argv[1]) : 2000;
  const int sampled_cases = argc > 2 ? std::atoi(argv[2]) : 1000;
  RunGreedyProperty(greedy_cases);
  RunSampledProperty(sampled_cases);
  RunAdaptiveGreedyProperty(400);
  return 0;
}
