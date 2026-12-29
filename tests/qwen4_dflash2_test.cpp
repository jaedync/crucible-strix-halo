// CPU unit tests for Qwen4 DFlash2 helpers (layer tap mapping, BF16 rounding, 2-tap grouped conv, bigram selector,
// lossless sampled verification parity, and serve --dflash settings validation).
#include "../engine/runtime/draft_vocab.h"
#include "../engine/runtime/fatal.h"
#include "../engine/runtime/qwen4_dflash2.h"
#include "../engine/runtime/sampling_generation.h"
#include "../engine/serve/serve_settings.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <random>
#include <string>
#include <vector>

using namespace crucible::qwen4;

namespace {

std::filesystem::path FindDFlashHeader(const char* rel_path = "engine/runtime/qwen4_dflash2.h") {
  namespace fs = std::filesystem;
  const fs::path rel(rel_path);
#ifdef CRUCIBLE_REPO_ROOT
  if (const fs::path p = fs::path(CRUCIBLE_REPO_ROOT) / rel; fs::exists(p)) return p;
#endif
  if (const fs::path p = fs::path(__FILE__).parent_path().parent_path() / rel; fs::exists(p)) return p;
  std::error_code ec;
  fs::path dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
  for (int up = 0; !ec && up < 5 && !dir.empty(); ++up, dir = dir.parent_path()) {
    if (fs::exists(dir / rel)) return dir / rel;
  }
  return rel;
}

// Minimal mock engine for testing GenerateSampled with DFlash2 callbacks vs serial decode.
struct MockDFlashEngine {
  static constexpr int kV = 32;
  std::vector<int> hist;
  std::vector<float> last_logits;
  std::vector<float> h_buf;
  int ctx = 128;

  MockDFlashEngine() : h_buf(crucible::kWide * 16, 0.f) {}
  void Reset() { hist.clear(); }
  void ResetMtp() {}
  void ClearExpertCounts() {}
  void EnableProfile() {}
  void Synchronize() {}
  void ObserveDraft(const int*, int) {}
  int Vocabulary() const { return kV; }
  int Context() const { return ctx; }
  size_t Length() const { return hist.size(); }
  float* H() { return h_buf.data(); }
  void Truncate(size_t n) { hist.resize(n); }

  std::vector<int> Forward(const int* tokens, int R, int /*replay*/, int /*commit*/, const std::string& = "") {
    last_logits.assign(size_t(R) * kV, 0.f);
    std::vector<int> greedy(R, 0);
    for (int r = 0; r < R; ++r) {
      assert(tokens[r] >= 0 && tokens[r] < kV);  // Engine::Forward exits on an invalid id.
      hist.push_back(tokens[r]);
      // Deterministic position+history-dependent logits
      const uint32_t state = uint32_t(hist.size()) * 2654435761u ^ uint32_t(tokens[r]) * 2246822519u;
      int best = 0;
      float bv = -1e9f;
      for (int v = 0; v < kV; ++v) {
        const uint32_t h = (state ^ uint32_t(v * 374761393u)) >> 16;
        const float lv = float(int(h & 255u) - 128) * 0.04f;
        last_logits[size_t(r) * kV + v] = lv;
        if (lv > bv) { bv = lv; best = v; }
      }
      greedy[r] = best;
    }
    return greedy;
  }

  std::vector<float> CopyLogits(int rows, int first = 0) const {
    return std::vector<float>(last_logits.begin() + size_t(first) * kV,
                              last_logits.begin() + size_t(first + rows) * kV);
  }

  std::vector<int> Mtp(const float*, const int*, int, int, bool = true) { std::abort(); }
  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int) { std::abort(); }
};

struct NoopMetrics {
  static constexpr int kVerify = 0, kMtpFirst = 1, kMtpChain = 2;
  void Begin() {}
  void End(int, int) {}
  void Margin(int, float) {}
  void Accepted(int, int) {}
  void StepDone() {}
};

void TestSampledDFlashParity() {
  using namespace crucible;
  std::vector<int> prompt{3, 7, 11, 5};
  std::vector<float> stk(kWide * 16, 0.f), carry(kWide, 0.f);
  auto copy = [](float* d, const float* s, size_t n) { std::copy(s, s + n, d); };

  SampledGenerationOptions base;
  base.sampling.temperature = 1.0;
  base.sampling.top_p = 0.95;
  base.sampling.top_k = 20;
  base.sampling.seed = 42;
  base.n = 24;

  // 1. Serial reference
  MockDFlashEngine ref_eng;
  NoopMetrics m0;
  std::vector<int> ref_emitted;
  SampledGenerationOptions serial_opt = base;
  serial_opt.spec = 0;
  auto r_serial = GenerateSampled(ref_eng, prompt, serial_opt, stk.data(), carry.data(), copy,
                                  [&](int t) { ref_emitted.push_back(t); }, m0);

  // 2. DFlash2 sampled verification (proposes a mix of matching and mismatching tokens!)
  MockDFlashEngine df_eng;
  NoopMetrics m1;
  std::vector<int> df_emitted;
  int committed_end = int(prompt.size());
  SampledGenerationOptions df_opt = base;
  df_opt.spec = 7;
  df_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
    // Propose up to 7 tokens (deliberately match some positions from ref_emitted to exercise partial & full accept)
    std::vector<int> out;
    const int k = std::min(limit, 7);
    const int gen_idx = cur_pos - int(prompt.size());
    for (int i = 0; i < k; ++i) {
      if (i < 3 && gen_idx + 1 + i < int(ref_emitted.size()))
        out.push_back(ref_emitted[size_t(gen_idx + 1 + i)]);
      else
        out.push_back((anchor + i + 1) % MockDFlashEngine::kV);
      if (margins) margins->push_back(i < 3 ? 4.5f : 0.4f);
    }
    return out;
  };
  df_opt.dflash_commit = [&](int pos0, int count) {
    assert(pos0 == committed_end);
    assert(count >= 1);
    committed_end = pos0 + count;
  };
  auto r_df = GenerateSampled(df_eng, prompt, df_opt, stk.data(), carry.data(), copy,
                              [&](int t) { df_emitted.push_back(t); }, m1);

  assert(r_df.ids == r_serial.ids);
  assert(df_emitted == ref_emitted);
  assert(committed_end == int(df_eng.Length()));
  assert(r_df.accepted > 0);
  assert(r_df.forwards < r_serial.forwards);

  // A final, one-row sampled step must never run MTP catch-up on an empty pair list.
  MockDFlashEngine tail_eng;
  ConversationHooks hooks;
  ConversationResume saved;
  hooks.save = [&](const ConversationResume& state, float*, float*) { saved = state; };
  auto tail_opt = df_opt;
  tail_opt.conversation = &hooks;
  tail_opt.n = 2;
  const auto tail = GenerateSampled(tail_eng, prompt, tail_opt, stk.data(), carry.data(), copy, [](int) {}, m1);
  assert(tail.ids == std::vector<int>(r_serial.ids.begin(), r_serial.ids.begin() + 2));
  assert(saved.length == prompt.size() + 1 && !saved.prompt_only && saved.replay == 0);
  assert(saved.mpos == 0 && !saved.have_carry && saved.pending_tokens.empty());

  // 3. A NaN drafter row cuts the proposals to zero on some steps. Each such step is a plain verify step
  // (the engine commits that one row itself), and the output stays equal to serial decode.
  MockDFlashEngine cut_eng;
  NoopMetrics m2;
  std::vector<int> cut_emitted;
  int calls = 0, empty_calls = 0, commit_calls = 0, last_draft_depth = -1;
  SampledGenerationOptions cut_opt = df_opt;
  cut_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
    if (++calls % 2 == 0) {
      ++empty_calls;
      last_draft_depth = 0;
      return std::vector<int>{};
    }
    auto out = df_opt.dflash_draft(anchor, cur_pos, limit, margins);
    last_draft_depth = int(out.size());
    return out;
  };
  int cut_committed = int(prompt.size());
  cut_opt.dflash_commit = [&](int pos0, int count) {
    // Must not fire when depth == 0 (a plain verify step commits its single row inside Engine::Forward).
    assert(last_draft_depth > 0);
    assert(pos0 >= cut_committed);
    assert(count >= 1);
    ++commit_calls;
    cut_committed = pos0 + count;
  };
  auto r_cut = GenerateSampled(cut_eng, prompt, cut_opt, stk.data(), carry.data(), copy,
                               [&](int t) { cut_emitted.push_back(t); }, m2);
  assert(empty_calls > 0);
  assert(commit_calls == calls - empty_calls);
  assert(r_cut.ids == r_serial.ids);
  assert(cut_emitted == ref_emitted);

  // 4. Adaptive confidence trimming (variable depth 1..7) preserves exact sampled token stream and reduces verified rows.
  MockDFlashEngine adap_eng;
  NoopMetrics m3;
  std::vector<int> adap_emitted;
  int adap_committed = int(prompt.size());
  long fixed_attempted = 0, adap_attempted = 0;
  SampledGenerationOptions adap_opt = df_opt;
  adap_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* out_margins) {
    auto full = df_opt.dflash_draft(anchor, cur_pos, limit, nullptr);
    fixed_attempted += int(full.size());
    std::array<int, kDFlashProposals> toks{};
    std::array<float, kDFlashProposals> margins{};
    for (int i = 0; i < kDFlashProposals; ++i) {
      toks[size_t(i)] = i < int(full.size()) ? full[size_t(i)] : -1;
      margins[size_t(i)] = (i < 3) ? 4.5f : 0.4f;  // high confidence on first 3, low confidence on tail
    }
    const int keep = std::min(limit, DFlashAdaptiveProposalCount(toks.data(), margins.data(), kDFlashProposals, 0.30f));
    adap_attempted += keep;
    if (out_margins) out_margins->assign(margins.begin(), margins.begin() + keep);
    return std::vector<int>(toks.begin(), toks.begin() + keep);
  };
  adap_opt.dflash_commit = [&](int pos0, int count) {
    assert(pos0 == adap_committed);
    assert(count >= 1);
    adap_committed = pos0 + count;
  };
  auto r_adap = GenerateSampled(adap_eng, prompt, adap_opt, stk.data(), carry.data(), copy,
                                [&](int t) { adap_emitted.push_back(t); }, m3);
  assert(r_adap.ids == r_serial.ids);
  assert(adap_emitted == ref_emitted);
  assert(adap_committed == int(adap_eng.Length()));
  assert(adap_attempted < fixed_attempted);
}

void TestServeDFlashSettings() {
  using namespace crucible;
  std::vector<std::string_view> ok_args{"--dflash", "/tmp/dflash2"};
  auto s = ParseServeSettings(ok_args);
  assert(s.dflash == "/tmp/dflash2");
  assert(!s.draft_q_set);
  assert(std::fabs(s.policy.draft_q - static_cast<double>(kDFlashDefaultDraftQ)) < 1e-6);

  // Explicit --draft-q 0 disables DFlash2 adaptive trimming.
  std::vector<std::string_view> opt_out{"--dflash", "/tmp/dflash2", "--draft-q", "0"};
  auto s0 = ParseServeSettings(opt_out);
  assert(s0.draft_q_set);
  assert(s0.policy.draft_q == 0.0);

  // Non-DFlash2 MTP keeps its existing 0.30 default.
  std::vector<std::string_view> mtp_args{};
  auto sm = ParseServeSettings(mtp_args);
  assert(sm.dflash.empty());
  assert(!sm.draft_q_set);
  assert(std::fabs(sm.policy.draft_q - 0.30) < 1e-6);

  std::vector<std::string_view> cached{"--dflash", "/tmp/dflash2", "--conversation-cache-mib", "1024",
                                       "--session-replay", "1"};
  const auto sc = ParseServeSettings(cached);
  assert(sc.cache_mib == 1024 && sc.session_replay && sc.dflash == "/tmp/dflash2");

  bool threw_replay = false;
  try {
    std::vector<std::string_view> bad2{"--dflash", "/tmp/dflash2", "--session-replay", "1", "--conversation-cache-mib", "0"};
    (void)ParseServeSettings(bad2);
  } catch (const std::runtime_error&) { threw_replay = true; }
  assert(threw_replay);
}

}  // namespace

// The saved target carries no draft KV. A slot may resume at any offset or reuse a ring.
static void TestDraftWindows() {
  std::array<DFlashWindow, 4> slots{};
  std::array<int, 4> end{};
  uint32_t seed = 39;
  for (int i = 0; i < 10000; ++i) {
    seed = 1664525u * seed + 1013904223u;
    const int s = int(seed >> 30);
    const int pos = seed % 13 ? end[s] : int(seed % 131072);
    auto& w = slots[s];
    const bool reset = seed % 17 == 0;
    if (reset) w = {};
    const int live = reset || pos != end[s] ? 0 : w.Rows(pos);
    const int n = 1 + int(seed % 3151);
    w.Commit(pos, n);
    end[s] = pos + n;
    assert(w.Rows(end[s]) == std::min(kDFlashWindow, live + n));
    assert(w.Rows(end[s] + 1) == 0);
    assert(w.Rows(end[s] - 1) == 0);
  }
  assert(DFlashPromptSkip(0, 4096, 43008) == 4096);
  assert(DFlashPromptSkip(4096, 4096, 9000) == 2856);
  assert(DFlashPromptSkip(4096, 4096, 0) == 0);

  // qwen4-fn-06: DFlashWindow::ExtendWindow preserves valid KV only when end == live and valid > 0.
  DFlashWindow ext{};
  assert(!ext.CanExtend(0) && !ext.CanExtend(64));
  ext.Commit(0, 128);
  assert(ext.CanExtend(128) && !ext.CanExtend(127) && !ext.CanExtend(129));
  ext.Commit(128, 3000);
  assert(ext.end == 3128 && ext.valid == kDFlashWindow);
  assert(ext.CanExtend(3128) && !ext.CanExtend(2048));
}

static void TestDraftGraphEviction() {
  DFlashGraphCache<int> cache;
  std::vector<std::pair<DFlashGraphKey, int>> recent;
  std::mt19937 rng(819);
  for (int i = 1; i <= 4000; ++i) {
    if (rng() % 101 == 0) {
      cache.Clear();
      recent.clear();
    }
    const DFlashGraphKey key{int(rng() % 4), 1 << (rng() % 2), 128 * int(1 + rng() % 3)};
    auto it = std::find_if(recent.begin(), recent.end(), [&](const auto& e) { return e.first == key; });
    const int expected = it == recent.end() ? i : it->second;
    if (it != recent.end()) recent.erase(it);
    recent.emplace_back(key, expected);
    if (recent.size() > 8) recent.erase(recent.begin());
    int& entry = cache.Get(key);
    if (!entry) entry = i;
    assert(entry == expected);
  }
}

void TestCommitRuns() {
  std::mt19937 rng(9601);
  for (int trial = 0; trial < 4096; ++trial) {
    std::vector<DFlashCommitSpan> spans;
    for (int row = 0, slot = 0; row < 32 && slot < 16; ++slot) {
      const int n = std::min(32 - row, 1 + int(rng() % 8));
      spans.push_back({slot, 2000 + slot, row, 1 + int(rng() % n)});
      row += n;
    }
    size_t next = 0;
    ForDFlashCommitRuns(spans, [&](auto run, int n) {
      assert(n >= 1 && n <= 8);
      int row = run.front().first;
      for (const auto& span : run) {
        assert(&span == &spans.at(next++));
        assert(span.first == row);
        row += span.count;
      }
      assert(row == run.front().first + n);
    });
    assert(next == spans.size());
  }
  std::vector<DFlashCommitSpan> full;
  for (int i = 0; i < 8; ++i) full.push_back({i, 3182, 2 * i, 2});
  int calls = 0;
  ForDFlashCommitRuns(full, [&](auto run, int rows) { ++calls; assert(run.size() == 4 && rows == 8); });
  assert(calls == 2);
}

int main() {
  TestCommitRuns();
  TestDraftGraphEviction();
  TestDraftWindows();
  // A pair shares the row-parallel projections. The unused anchor row must not escape
  // into either chain, even if the first request stops at a missing candidate.
  DFlashSelection packed{{8, -1, -1, 999, 3, 4, 5}, {8, 7, 6, 5, 4, 3, 2}};
  const auto pair = DFlashUnpack<2>(packed);
  assert(pair[0].tokens[0] == 8 && pair[0].tokens[1] == -1);
  assert(pair[1].tokens[0] == 3 && pair[1].tokens[2] == 5);
  assert(pair[1].margins[0] == 4 && pair[1].margins[2] == 2);
  for (const auto& chain : pair) assert(chain.tokens[kDFlashHalf - 1] == -1);
  assert(DFlashHasPrevious(4, 16) && !DFlashHasPrevious(4, 4));
  assert(!DFlashHasPrevious(0, 4) && DFlashHasPrevious(5, 4));
  const auto four = DFlashUnpack<4>(packed);
  for (int i = 0; i < 4; ++i) {
    assert(four[i].tokens[0] == packed.tokens[2 * i]);
    assert(four[i].margins[0] == packed.margins[2 * i]);
    assert(four[i].tokens[1] == -1);
  }
  for (int width : {2, 4, 16}) {
    for (int row = 0; row < (width == 16 ? 16 : 8); ++row)
      assert(DFlashHasPrevious(row, width) == (row % width != 0));
  }
  for (int mask = 0; mask < 256; ++mask) {
    std::vector<int> caps;
    for (int i = 0; i < 8; ++i) caps.push_back(mask & (1 << i) ? 1 : 3);
    int blocks = 0;
    for (size_t i = 0; i < caps.size(); ++blocks) {
      const int n = DFlashGroupSize(std::span(caps).subspan(i));
      assert(n == 2 || n == 4);
      assert(i + n <= caps.size());
      for (int j = 0; j < n; ++j) assert(caps[i + j] < kDFlashBlock / n);
      i += n;
    }
    if (mask == 255) assert(blocks == 2);
    if (!mask) assert(blocks == 4);
  }
  // 1. Target layer tap mapping
  assert(DFlashAuxSlot(19) == 0);
  assert(DFlashAuxSlot(23) == 1);
  assert(DFlashAuxSlot(27) == 2);
  assert(DFlashAuxSlot(31) == 3);
  assert(DFlashAuxSlot(35) == 4);
  assert(DFlashAuxSlot(0) == -1);
  assert(DFlashAuxSlot(39) == -1);

  // 2. BF16 round-trip
  const float f = 1.5f;
  assert(DFlashBf16ToFloat(DFlashFloatToBf16(f)) == f);
  assert(DFlashRoundBf16(-2.25f) == -2.25f);

  // 3. 2-tap grouped dynamic conv (causal inside block: t=0 sees tap 0 only, t=1 sees tap 0 + tap 1)
  constexpr int B = 2;
  std::vector<float> proj(B * kDFlashConvProjOut, 0.f);
  std::vector<float> x(B * kDFlashHidden, 0.f);
  std::vector<uint16_t> base0(2 * kDFlashHidden, DFlashFloatToBf16(0.f));
  for (int c = 0; c < kDFlashHidden; ++c) base0[c] = DFlashFloatToBf16(1.f);  // tap 0 = 1.0
  base0[kDFlashHidden + 5] = DFlashFloatToBf16(0.5f);  // tap 1 channel 5 = 0.5
  x[0 * kDFlashHidden + 5] = 2.0f;
  x[1 * kDFlashHidden + 5] = 4.0f;
  // group 0 (channels 0..15): add delta0 tap0=+0.25 at t=0, tap1=+0.5 at t=1, and side-1 delta=+0.75
  proj[0 * kDFlashConvProjOut + 0] = 0.25f;
  proj[1 * kDFlashConvProjOut + kDFlashConvGroups + 0] = 0.5f;
  proj[1 * kDFlashConvProjOut + 2 * kDFlashConvGroups + 0] = 0.75f;
  std::vector<float> y(B * kDFlashHidden, 0.f);
  std::vector<float> d1(B * 2 * kDFlashConvGroups, 0.f);
  DFlashConvPrepareRef(proj.data(), x.data(), base0.data(), y.data(), d1.data(), B);
  // t=0, c=5: (1.0 + 0.25) * 2.0 = 2.5
  assert(std::fabs(y[0 * kDFlashHidden + 5] - 2.5f) < 1e-6f);
  // t=1, c=5: (1.0 + 0.0) * 4.0 + (0.5 + 0.5) * 2.0 = 6.0
  assert(std::fabs(y[1 * kDFlashHidden + 5] - 6.0f) < 1e-6f);
  assert(std::fabs(d1[(1 * 2 + 0) * kDFlashConvGroups + 0] - 0.75f) < 1e-6f);

  // 4. CandidateSelector left-to-right greedy Markov walk
  constexpr int P = 2, K = 3, R = 4, V = 10;
  int cand_ids[P * K] = {2, 3, 4, 5, 6, 7};
  float unary[P * K] = {1.0f, 0.9f, 0.5f, 1.0f, 0.8f, 0.2f};
  float hproj[P * R] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
  std::vector<uint16_t> pred_cb(V * R, DFlashFloatToBf16(0.f));
  std::vector<uint16_t> succ_cb(V * R, DFlashFloatToBf16(0.f));
  // Anchor=1 prefers successor 3 on dim 0 (+2.0 -> total 2.9 vs 1.0)
  pred_cb[1 * R + 0] = DFlashFloatToBf16(2.0f);
  succ_cb[3 * R + 0] = DFlashFloatToBf16(1.0f);
  // Token 3 prefers successor 6 on dim 1 (+3.0 -> total 3.8 vs 1.0)
  pred_cb[3 * R + 1] = DFlashFloatToBf16(3.0f);
  succ_cb[6 * R + 1] = DFlashFloatToBf16(1.0f);
  int out[P] = {};
  DFlashSelectorGreedyWalkRef(cand_ids, unary, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out);
  assert(out[0] == 3);
  assert(out[1] == 6);

  // 4b. A NaN drafter row gives no candidates (all ids -1). The walk must stop there and never propose -1.
  {
    std::vector<float> nan_row(4096, std::nanf(""));
    int nan_ids[kDFlashSelTopK] = {};
    float nan_vals[kDFlashSelTopK] = {};
    DFlashTopK16TwoStageRef(nan_row.data(), int(nan_row.size()), nullptr, nan_ids, nan_vals);
    for (int k = 0; k < kDFlashSelTopK; ++k) assert(nan_ids[k] == -1);
    // Slot 0 normal, slot 1 all -1 (NaN row), slot 2 normal: the walk proposes slot 0 only.
    constexpr int P3 = 3;
    int ids3[P3 * K] = {2, 3, 4, nan_ids[0], nan_ids[1], nan_ids[2], 5, 6, 7};
    float unary3[P3 * K] = {1.0f, 0.9f, 0.5f, -INFINITY, -INFINITY, -INFINITY, 1.0f, 0.8f, 0.2f};
    float hproj3[P3 * R] = {};
    int out3[P3] = {7, 7, 7};
    DFlashSelectorGreedyWalkRef(ids3, unary3, hproj3, pred_cb.data(), succ_cb.data(), 1, P3, K, R, out3);
    assert(out3[0] == 2);
    assert(out3[1] == -1 && out3[2] == -1);
    assert(DFlashProposalCount(out3, P3) == 1);
    // Slot 0 all -1: zero proposals, so the caller runs a plain verify step.
    int ids0[P * K] = {-1, -1, -1, 5, 6, 7};
    float unary0[P * K] = {-INFINITY, -INFINITY, -INFINITY, 1.0f, 0.8f, 0.2f};
    int out0[P] = {7, 7};
    DFlashSelectorGreedyWalkRef(ids0, unary0, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out0);
    assert(out0[0] == -1 && out0[1] == -1);
    assert(DFlashProposalCount(out0, P) == 0);
    // Rows with some -1 candidates (small V, partial NaN): skip the -1 entries even if their unary score is huge.
    // Pad succ_cb with one row before index 0 so reading cid == -1 stays inside valid storage if the guard were absent.
    // Place valid candidate first and -1 second so a higher score on -1 would overwrite best_id if cid < 0 were not skipped.
    std::vector<uint16_t> succ_padded((V + 1) * R, DFlashFloatToBf16(0.f));
    for (int r = 0; r < R; ++r) succ_padded[r] = DFlashFloatToBf16(100.f);  // poisoned row at index -1
    std::copy(succ_cb.begin(), succ_cb.end(), succ_padded.begin() + R);
    int idsp[P * K] = {3, -1, -1, 6, -1, -1};
    float unaryp[P * K] = {1.0f, 100.0f, -INFINITY, 0.8f, 100.0f, -INFINITY};
    int outp[P] = {};
    DFlashSelectorGreedyWalkRef(idsp, unaryp, hproj, pred_cb.data(), succ_padded.data() + R, 1, P, K, R, outp);
    assert(outp[0] == 3 && outp[1] == 6);
    assert(DFlashProposalCount(outp, P) == 2);
    // Also cover -1 in slot 0 followed by a valid candidate.
    int idsp2[P * K] = {-1, 3, -1, -1, 6, -1};
    float unaryp2[P * K] = {-INFINITY, 1.0f, -INFINITY, -INFINITY, 0.8f, -INFINITY};
    int outp2[P] = {};
    DFlashSelectorGreedyWalkRef(idsp2, unaryp2, hproj, pred_cb.data(), succ_padded.data() + R, 1, P, K, R, outp2);
    assert(outp2[0] == 3 && outp2[1] == 6);
    assert(DFlashProposalCount(outp2, P) == 2);
    // Normal rows: the count is the full list.
    assert(DFlashProposalCount(out, P) == P);
  }

  // 5. Two-stage parallel top-16 exact parity (including ties and block_ids mapping)
  {
    constexpr int kV = 4097;
    std::vector<float> logits(kV);
    for (int i = 0; i < kV; ++i) logits[i] = std::sin(float(i) * 0.137f) * 10.f;
    // Inject exact ties across different chunks to verify deterministic lowest-index tie-breaking
    logits[17] = 25.0f;
    logits[2049] = 25.0f;
    logits[4095] = 25.0f;
    int ids_two[kDFlashSelTopK] = {};
    float vals_two[kDFlashSelTopK] = {};
    DFlashTopK16TwoStageRef(logits.data(), kV, nullptr, ids_two, vals_two);
    std::vector<int> order(kV);
    for (int i = 0; i < kV; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < kDFlashSelTopK; ++k) {
      assert(ids_two[k] == order[k]);
      assert(vals_two[k] == logits[order[k]]);
    }
    assert(ids_two[0] == 17 && ids_two[1] == 2049 && ids_two[2] == 4095);
    // Verify non-null block_ids mapping and small V < 32 edge case
    const int blocks[2] = {10, 30};
    std::vector<float> small_logits(256, -1.f);
    small_logits[5] = 9.0f;
    small_logits[130] = 12.0f;
    DFlashTopK16TwoStageRef(small_logits.data(), 256, blocks, ids_two, vals_two);
    assert(ids_two[0] == 30 * 128 + 2 && vals_two[0] == 12.0f);
    assert(ids_two[1] == 10 * 128 + 5 && vals_two[1] == 9.0f);
    std::vector<float> tiny_logits(20, 0.f);
    tiny_logits[19] = 5.0f;
    DFlashTopK16TwoStageRef(tiny_logits.data(), 20, nullptr, ids_two, vals_two);
    assert(ids_two[0] == 19 && vals_two[0] == 5.0f);
  }

  // 6. Sampled DFlash2 keyed-sampling parity + Serve --dflash settings validation
  TestSampledDFlashParity();
  TestServeDFlashSettings();

  // 7. DFlash2 fixed-R=8 square q_proj and o_proj keep the single-pass fp16-R8 opt-in path (D-M1).
  {
    static_assert(kDFlashBlock == 8, "DFlash2 ForwardBlock must run fixed R=8 rows");
    static_assert(kDFlashSquareUseFp16R8, "DFlash2 q_proj/o_proj must opt into Bf16SquareSplit4R8Kernel");
    const auto hdr_path = FindDFlashHeader();
    std::ifstream in(hdr_path);
    assert(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    const auto has_opt_in = [&](const std::string& weight_expr) {
      const size_t pos = src.find("LaunchBf16Linear(" + weight_expr);
      assert(pos != std::string::npos);
      const size_t semi = src.find(';', pos);
      assert(semi != std::string::npos);
      const std::string call = src.substr(pos, semi - pos);
      return call.find("kDFlashBlock") != std::string::npos &&
             call.find("kDFlashSquareUseFp16R8") != std::string::npos;
    };
    assert(has_opt_in("L.q_proj"));
    assert(has_opt_in("L.o_proj"));

    // 8. Overhead removal structural checks:
    //    (a) Last layer writes directly to proposal_hidden_out (no 56 KB D2D hipMemcpyAsync).
    assert(src.find("hipMemcpyAsync(proposal_hidden_out") == std::string::npos);
    //    (b) DFlashCtxKvWriteKernel / DFlashBlockQkNormRopeKernel use precomputed rope_inv_freq + cosf/sinf, not FP64 pow/cos/sin.
    const size_t kv_pos = src.find("DFlashCtxKvWriteKernel(");
    const size_t attn_pos = src.find("DFlashSlidingAttnGqaKernel(");
    assert(kv_pos != std::string::npos && attn_pos != std::string::npos && kv_pos < attn_pos);
    const std::string rope_kernels = src.substr(kv_pos, attn_pos - kv_pos);
    assert(rope_kernels.find("pow(") == std::string::npos);
    assert(rope_kernels.find("cos(ang)") == std::string::npos);
    assert(rope_kernels.find("sin(ang)") == std::string::npos);
    assert(rope_kernels.find("DFlashRopeCosSin(") != std::string::npos);
    //    (c) DFlashDraft passes nullptr for choice to skip unused DraftQChoiceKernel / Bf16DraftQChoiceKernel.
    const auto engine_path = hdr_path.parent_path().parent_path() / "engine.hip";
    std::ifstream ein(engine_path);
    assert(ein.good());
    std::ostringstream ess;
    ess << ein.rdbuf();
    const std::string esrc = ess.str();
    const size_t df_pos = esrc.find("DFlashDraft(");
    assert(df_pos != std::string::npos);
    const size_t df_end = esrc.find("Mark(\"dflash_head\")", df_pos);
    assert(df_end != std::string::npos);
    const std::string df_body = esrc.substr(df_pos, df_end - df_pos);
    assert(df_body.find("bf16_draft_q_->Score(x_, xh_, proposals, logits_, draft_blocks_, nullptr)") !=
           std::string::npos);
    assert(df_body.find("draft_q_->Score(hg.jobs[0].xh, proposals, logits_, draft_blocks_, nullptr)") !=
           std::string::npos);
    // Regression check: PersistentGdnSide fast path must also capture %next_mixed before BlockMoe.
    const size_t pg_pos = esrc.find("PersistentGdnSide(li, L, G, pos0);");
    assert(pg_pos != std::string::npos);
    const size_t pg_end = esrc.find("BlockMoe(li, L, G, R);", pg_pos);
    assert(pg_end != std::string::npos);
    assert(esrc.substr(pg_pos, pg_end - pg_pos).find("CaptureMixed(li - 1, x_, 1") != std::string::npos);
  }

  // 9. Selector per-slot margins and adaptive verify depth trimming (lossless for greedy & sampled).
  {
    int out_m[P] = {};
    float margins_m[P] = {};
    DFlashSelectorGreedyWalkRef(cand_ids, unary, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out_m, margins_m);
    assert(out_m[0] == 3 && out_m[1] == 6);
    // Slot 0: scores are cand 2 -> 1.0, cand 3 -> 2.9, cand 4 -> 0.5 => margin = 2.9 - 1.0 = 1.9
    assert(std::fabs(margins_m[0] - 1.9f) < 1e-5f);
    // Slot 1: scores are cand 5 -> 1.0, cand 6 -> 3.8, cand 7 -> 0.2 => margin = 3.8 - 1.0 = 2.8
    assert(std::fabs(margins_m[1] - 2.8f) < 1e-5f);

    // Tie (best == second) gives 0.f margin; single valid candidate gives +INF; NaN candidate gives 0.f.
    int tie_id[1 * K] = {2, 4, -1};
    float tie_u[1 * K] = {2.0f, 2.0f, -INFINITY};
    int one_out[1] = {};
    float one_m[1] = {};
    DFlashSelectorGreedyWalkRef(tie_id, tie_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 2 && one_m[0] == 0.f);
    assert(DFlashComputeMargin(3.0f, 3.0f) == 0.f);
    assert(std::isinf(DFlashComputeMargin(3.0f, -INFINITY)) && DFlashComputeMargin(3.0f, -INFINITY) > 0.f);
    assert(DFlashComputeMargin(-INFINITY, -INFINITY) == 0.f);

    int one_id[1 * K] = {3, -1, -1};
    float one_u[1 * K] = {1.0f, -INFINITY, -INFINITY};
    DFlashSelectorGreedyWalkRef(one_id, one_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 3 && std::isinf(one_m[0]) && one_m[0] > 0.f);
    int nan_cid[1 * K] = {3, 4, -1};
    float nan_u[1 * K] = {1.0f, std::nanf(""), -INFINITY};
    DFlashSelectorGreedyWalkRef(nan_cid, nan_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 3 && one_m[0] == 0.f);

    const std::array<int, kDFlashProposals> toks{10, 11, 12, 13, 14, 15, 16};
    const std::array<float, kDFlashProposals> hi_m{9.f, 9.f, 9.f, 9.f, 9.f, 9.f, 9.f};
    const std::array<float, kDFlashProposals> inf_m{INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    const std::array<float, kDFlashProposals> ninf_m{5.f, 4.f, -INFINITY, 5.f, 5.f, 5.f, 5.f};
    const std::array<float, kDFlashProposals> med_m{3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f};
    const std::array<float, kDFlashProposals> lo_m{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    // Explicit 0 disables cutoff (baseline R=8).
    assert(DFlashAdaptiveProposalCount(toks.data(), lo_m.data(), kDFlashProposals, 0.f, 0.f) == 7);
    // High confidence and +INFINITY (0.99f bucket) keep all 7 at draft_q=0.30.
    assert(DFlashAdaptiveProposalCount(toks.data(), hi_m.data(), kDFlashProposals, 0.30f, 0.f) == 7);
    assert(DFlashAdaptiveProposalCount(toks.data(), inf_m.data(), kDFlashProposals, 0.30f, 0.f) == 7);
    // -INFINITY fails closed under both draft_q and draft_margin.
    assert(DFlashAdaptiveProposalCount(toks.data(), ninf_m.data(), kDFlashProposals, 0.01f, 0.f) == 2);
    assert(DFlashAdaptiveProposalCount(toks.data(), ninf_m.data(), kDFlashProposals, 0.f, 2.0f) == 2);
    // Medium confidence (p=0.75): 0.75^4=0.316 >= 0.30, 0.75^5=0.237 < 0.30 -> trims to 4.
    assert(DFlashAdaptiveProposalCount(toks.data(), med_m.data(), kDFlashProposals, 0.30f, 0.f) == 4);
    // Low confidence (p=0.35): keeps slot 0 only (R=2 instead of R=8).
    assert(DFlashAdaptiveProposalCount(toks.data(), lo_m.data(), kDFlashProposals, 0.30f, 0.f) == 1);
    // Explicit margin threshold trims at first tail slot below threshold, keeps all when above, and NaN fails closed.
    const std::array<float, kDFlashProposals> mix_m{5.f, 4.f, 3.f, 1.5f, 5.f, 5.f, 5.f};
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 2.0f) == 3);
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 1.0f) == 7);
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 4.5f) == 1);
    const std::array<float, kDFlashProposals> nan_m{5.f, 4.f, std::nanf(""), 5.f, 5.f, 5.f, 5.f};
    assert(DFlashAdaptiveProposalCount(toks.data(), nan_m.data(), kDFlashProposals, 0.f, 2.0f) == 2);
    assert(DFlashAdaptiveProposalCount(toks.data(), nan_m.data(), kDFlashProposals, 0.01f, 0.f) == 2);
    // NaN row (token[0] == -1) always returns 0.
    const std::array<int, kDFlashProposals> empty_t{-1, -1, -1, -1, -1, -1, -1};
    assert(DFlashAdaptiveProposalCount(empty_t.data(), hi_m.data(), kDFlashProposals, 0.30f, 0.f) == 0);
  }

  // 10. Precomputed DFlash2 RoPE inverse-frequency table parity against FP64 reference.
  {
    float rope_inv[kDFlashRopePairs] = {};
    DFlashFillRopeInvFreqHost(rope_inv);
    for (int pos : {0, 1, 17, 512, 2047, 4096}) {
      for (int i = 0; i < kDFlashRopePairs; ++i) {
        float cs = 0.f, sn = 0.f;
        DFlashRopeCosSin(rope_inv, pos, i, cs, sn);
        const double inv_ref = std::pow(kDFlashRopeTheta, -2.0 * double(i) / double(kDFlashHeadDim));
        const double ang_ref = double(pos) * inv_ref;
        const float cs_ref = static_cast<float>(std::cos(ang_ref));
        const float sn_ref = static_cast<float>(std::sin(ang_ref));
        assert(std::fabs(cs - cs_ref) < 2e-4f);
        assert(std::fabs(sn - sn_ref) < 2e-4f);
      }
    }
  }

  // 11. Block-64 symmetric INT8 (Q8_64) pack/unpack exactness, edge cases, single-layer and 5-layer cascaded accuracy.
  {
    // 11a. Exhaustive bit-exact round-trip across all 256 unsigned byte values u in [0..255].
    for (int base = 0; base < 256; base += 4) {
      const uint32_t word = DFlashQ8PackWord(uint8_t(base), uint8_t(base + 1), uint8_t(base + 2), uint8_t(base + 3));
      float q4[4] = {};
      DFlashQ8UnpackWordHost(word, q4);
      for (int j = 0; j < 4; ++j) {
        assert(q4[j] == float(base + j - kDFlashQ8Bias));
      }
    }

    // 11b. Edge cases: zeros, single spike, NaN/Inf sanitization.
    {
      float zeros[kDFlashQ8GroupSize] = {};
      uint32_t w16[16] = {};
      uint16_t sc = 0;
      float dq[kDFlashQ8GroupSize] = {};
      DFlashQ8QuantizeGroupHost(zeros, w16, &sc);
      assert(sc == 0);
      DFlashQ8DequantizeGroupHost(w16, sc, dq);
      for (float v : dq) assert(v == 0.f);

      float bad[kDFlashQ8GroupSize] = {};
      bad[7] = 1.25f;
      bad[41] = std::nanf("");
      DFlashQ8QuantizeGroupHost(bad, w16, &sc);
      assert(sc == 0);
      DFlashQ8DequantizeGroupHost(w16, sc, dq);
      for (float v : dq) assert(v == 0.f);

      float inf_g[kDFlashQ8GroupSize] = {};
      inf_g[3] = INFINITY;
      DFlashQ8QuantizeGroupHost(inf_g, w16, &sc);
      assert(sc == 0);
    }

    auto det_f = [](uint64_t s) -> float {
      s = s * 2862933555777941757ULL + 3037000493ULL;
      return (float((s >> 40) & 0xFFFFu) / 32767.5f - 1.f);
    };
    auto bf16_matvec = [](const std::vector<uint16_t>& w, const std::vector<float>& x,
                          int O, int I, int R) -> std::vector<float> {
      std::vector<float> y(size_t(R) * O, 0.f);
      for (int r = 0; r < R; ++r)
        for (int o = 0; o < O; ++o) {
          float acc = 0.f;
          for (int i = 0; i < I; ++i) acc += DFlashBf16ToFloat(w[size_t(o) * I + i]) * x[size_t(r) * I + i];
          y[size_t(r) * O + o] = acc;
        }
      return y;
    };

    // 11c. Multi-scale fc-like projection [64, 512] across 4 distinct slice scales (0.02, 0.2, 1.5, 8.0).
    {
      constexpr int O = 64, I = 512, R = 8;
      std::vector<uint16_t> w_bf16(size_t(O) * I);
      std::vector<float> x(size_t(R) * I);
      const float slice_sc[4] = {0.02f, 0.2f, 1.5f, 8.0f};
      for (int o = 0; o < O; ++o)
        for (int i = 0; i < I; ++i)
          w_bf16[size_t(o) * I + i] = DFlashFloatToBf16(det_f(size_t(o) * I + i + 17u) * slice_sc[i / 128]);
      for (int r = 0; r < R; ++r)
        for (int i = 0; i < I; ++i)
          x[size_t(r) * I + i] = det_f(size_t(r) * I + i + 90001u);

      std::vector<uint32_t> words;
      std::vector<uint16_t> scales;
      DFlashQ8QuantizeMatrixHost(w_bf16.data(), O, I, words, scales);
      const std::vector<float> y_bf16 = bf16_matvec(w_bf16, x, O, I, R);
      std::vector<float> y_q8(size_t(R) * O, 0.f);
      DFlashQ8GemvRefHost(words.data(), scales.data(), x.data(), I, y_q8.data(), O, I, R, false);

      double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
      int top1_agree = 0;
      for (int r = 0; r < R; ++r) {
        int b_ref = 0, b_q8 = 0;
        for (int o = 0; o < O; ++o) {
          const double a = y_bf16[size_t(r) * O + o], b = y_q8[size_t(r) * O + o];
          dot += a * b;
          na += a * a;
          nb += b * b;
          err2 += (a - b) * (a - b);
          if (a > y_bf16[size_t(r) * O + b_ref]) b_ref = o;
          if (b > y_q8[size_t(r) * O + b_q8]) b_q8 = o;
        }
        if (b_ref == b_q8) ++top1_agree;
      }
      assert(dot / std::sqrt(na * nb) > 0.9999);
      assert(std::sqrt(err2 / na) < 0.012);
      assert(top1_agree == R);
    }

    // 11d. Fused Gate+Up SwiGLU accuracy [128, 512] at R=8 (must achieve >0.9995 cosine and 8/8 top-1).
    {
      constexpr int O = 128, I = 512, R = 8;
      std::vector<uint16_t> wg(size_t(O) * I), wu(size_t(O) * I);
      std::vector<float> x(size_t(R) * I);
      for (size_t k = 0; k < wg.size(); ++k) {
        wg[k] = DFlashFloatToBf16(det_f(k + 300001u) * 0.25f);
        wu[k] = DFlashFloatToBf16(det_f(k + 500001u) * 0.25f);
      }
      for (size_t k = 0; k < x.size(); ++k) x[k] = det_f(k + 700001u);

      std::vector<uint32_t> wg_w, wu_w;
      std::vector<uint16_t> wg_s, wu_s;
      DFlashQ8QuantizeMatrixHost(wg.data(), O, I, wg_w, wg_s);
      DFlashQ8QuantizeMatrixHost(wu.data(), O, I, wu_w, wu_s);
      const std::vector<float> g_ref = bf16_matvec(wg, x, O, I, R);
      const std::vector<float> u_ref = bf16_matvec(wu, x, O, I, R);
      std::vector<float> g_q8(size_t(R) * O), u_q8(size_t(R) * O);
      DFlashQ8GemvRefHost(wg_w.data(), wg_s.data(), x.data(), I, g_q8.data(), O, I, R, false);
      DFlashQ8GemvRefHost(wu_w.data(), wu_s.data(), x.data(), I, u_q8.data(), O, I, R, false);

      double dot = 0.0, na = 0.0, nb = 0.0;
      int top1_agree = 0;
      for (int r = 0; r < R; ++r) {
        int b_ref = 0, b_q8 = 0;
        float best_ref = -INFINITY, best_q8 = -INFINITY;
        for (int o = 0; o < O; ++o) {
          const size_t idx = size_t(r) * O + o;
          const float gr = g_ref[idx], gq = g_q8[idx];
          const float a = (gr / (1.f + std::exp(-gr))) * u_ref[idx];
          const float b = (gq / (1.f + std::exp(-gq))) * u_q8[idx];
          dot += double(a) * double(b);
          na += double(a) * double(a);
          nb += double(b) * double(b);
          if (a > best_ref) { best_ref = a; b_ref = o; }
          if (b > best_q8) { best_q8 = b; b_q8 = o; }
        }
        if (b_ref == b_q8) ++top1_agree;
      }
      assert(dot / std::sqrt(na * nb) > 0.9999);
      assert(top1_agree >= R - 1);
    }

    // 11e. 5-layer cascaded residual MLP (5 x 2 projections = 10 cascaded Q8 matmuls): cosine must stay > 0.999.
    {
      constexpr int D = 128, R = 8;
      std::vector<float> h_ref(size_t(R) * D), h_q8(size_t(R) * D);
      for (size_t k = 0; k < h_ref.size(); ++k) h_ref[k] = h_q8[k] = det_f(k + 12345u);
      for (int l = 0; l < 5; ++l) {
        std::vector<uint16_t> w1(size_t(D) * D), w2(size_t(D) * D);
        for (size_t k = 0; k < w1.size(); ++k) {
          w1[k] = DFlashFloatToBf16(det_f(size_t(l) * 100000u + k + 1u) * 0.12f);
          w2[k] = DFlashFloatToBf16(det_f(size_t(l) * 100000u + k + 50001u) * 0.12f);
        }
        std::vector<uint32_t> w1_w, w2_w;
        std::vector<uint16_t> w1_s, w2_s;
        DFlashQ8QuantizeMatrixHost(w1.data(), D, D, w1_w, w1_s);
        DFlashQ8QuantizeMatrixHost(w2.data(), D, D, w2_w, w2_s);

        auto m_ref = bf16_matvec(w1, h_ref, D, D, R);
        std::vector<float> m_q8(size_t(R) * D);
        DFlashQ8GemvRefHost(w1_w.data(), w1_s.data(), h_q8.data(), D, m_q8.data(), D, D, R, false);
        for (float& v : m_ref) v = v / (1.f + std::exp(-v));
        for (float& v : m_q8) v = DFlashRoundBf16(v / (1.f + std::exp(-v)));

        auto d_ref = bf16_matvec(w2, m_ref, D, D, R);
        std::vector<float> d_q8(size_t(R) * D);
        DFlashQ8GemvRefHost(w2_w.data(), w2_s.data(), m_q8.data(), D, d_q8.data(), D, D, R, false);
        for (size_t k = 0; k < h_ref.size(); ++k) {
          h_ref[k] += d_ref[k];
          h_q8[k] += d_q8[k];
        }
      }
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (size_t k = 0; k < h_ref.size(); ++k) {
        dot += double(h_ref[k]) * double(h_q8[k]);
        na += double(h_ref[k]) * double(h_ref[k]);
        nb += double(h_q8[k]) * double(h_q8[k]);
      }
      assert(dot / std::sqrt(na * nb) > 0.999);
    }

    // 11f. Footprint math check on Qwen4 DFlash2 dimensions (546.3 MB BF16 -> 276.3 MB Q8_64, 1.98x smaller).
    {
      auto add_sz = [](int O, int I) { return DFlashQ8WordsBytes(O, I) + DFlashQ8ScalesBytes(O, I); };
      const size_t q8_body = add_sz(2048, 10240) + add_sz(256, 2048) +
                             5 * (add_sz(512, 2048) + add_sz(512, 2048) + add_sz(2048, 2048) +
                                  add_sz(256, 2048) + add_sz(256, 2048) + add_sz(2048, 2048) +
                                  add_sz(6144, 2048) + add_sz(6144, 2048) + add_sz(2048, 6144));
      assert(q8_body == 276283392ULL);
    }
  }

  // 12. Vectorized split-K DFlashSlidingAttn parity vs exact scalar reference across window edge cases + NaN propagation.
  {
    auto det_f = [](uint64_t s) -> float {
      s = s * 2862933555777941757ULL + 3037000493ULL;
      return (float((s >> 40) & 0xFFFFu) / 32767.5f - 1.f);
    };
    std::vector<float> Q(size_t(kDFlashBlock) * kDFlashHidden);
    std::vector<float> K_blk(size_t(kDFlashBlock) * kDFlashKvWidth);
    std::vector<float> V_blk(size_t(kDFlashBlock) * kDFlashKvWidth);
    std::vector<uint16_t> K_ctx(size_t(kDFlashWindow) * kDFlashKvWidth);
    std::vector<uint16_t> V_ctx(size_t(kDFlashWindow) * kDFlashKvWidth);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = det_f(i + 1u) * 2.5f;
    for (size_t i = 0; i < K_blk.size(); ++i) K_blk[i] = det_f(i + 100000u) * 2.5f;
    for (size_t i = 0; i < V_blk.size(); ++i) V_blk[i] = det_f(i + 200000u) * 1.5f;
    for (size_t i = 0; i < K_ctx.size(); ++i) K_ctx[i] = DFlashFloatToBf16(det_f(i + 300000u) * 2.5f);
    for (size_t i = 0; i < V_ctx.size(); ++i) V_ctx[i] = DFlashFloatToBf16(det_f(i + 900000u) * 1.5f);
    // Inject a sharp high-score peak to stress online softmax rescaling across splits
    for (int d = 0; d < kDFlashHeadDim; ++d) {
      K_ctx[(size_t(123) * kDFlashKvHeads + 0) * kDFlashHeadDim + d] =
          DFlashFloatToBf16(Q[0 * kDFlashHidden + 0 * kDFlashHeadDim + d] * 2.0f);
    }

    for (auto [cur_pos, ctx_len] : std::array<std::pair<int, int>, 6>{
             {{0, 0}, {1, 1}, {17, 17}, {300, 300}, {2048, 2048}, {3500, 3500}}}) {
      std::vector<float> out_ref(size_t(kDFlashBlock) * kDFlashHidden, 0.f);
      std::vector<float> out_sk(size_t(kDFlashBlock) * kDFlashHidden, 0.f);
      DFlashSlidingAttnRef(Q.data(), K_ctx.data(), V_ctx.data(), K_blk.data(), V_blk.data(),
                           out_ref.data(), cur_pos, ctx_len);
      DFlashSlidingAttnSplitKRef(Q.data(), K_ctx.data(), V_ctx.data(), K_blk.data(), V_blk.data(),
                                 out_sk.data(), cur_pos, ctx_len, kDFlashAttnSplits);
      float max_abs = 0.f;
      for (size_t i = 0; i < out_ref.size(); ++i) {
        assert(std::isfinite(out_sk[i]));
        max_abs = std::max(max_abs, std::fabs(out_ref[i] - out_sk[i]));
      }
      assert(max_abs <= 0.02f);
    }

    // 12b. NaN in any split must propagate through Split-K reduction (ls != 0.f, never silently skipped).
    {
      std::vector<uint16_t> K_nan = K_ctx;
      K_nan[(size_t(50) * kDFlashKvHeads + 0) * kDFlashHeadDim + 0] = 0x7FC0u;  // BF16 quiet NaN
      std::vector<float> out_nan(size_t(kDFlashBlock) * kDFlashHidden, 0.f);
      DFlashSlidingAttnSplitKRef(Q.data(), K_nan.data(), V_ctx.data(), K_blk.data(), V_blk.data(),
                                 out_nan.data(), 300, 300, kDFlashAttnSplits);
      assert(std::isnan(out_nan[0]));
    }
  }

  // 13. Structural verification: Q8_64 default, bank-conflict-free double-buffered LDS, WMMA prefill, Split-K attn.
  {
    const auto read_src = [](const char* rel) {
      std::ifstream in(FindDFlashHeader(rel));
      assert(in.good());
      std::ostringstream ss;
      ss << in.rdbuf();
      return ss.str();
    };
    const std::string src = read_src("engine/runtime/qwen4_dflash2.h");
    const std::string qsrc = read_src("engine/runtime/qwen4_dflash2_quant.h");
    assert(src.find("#include \"qwen4_dflash2_quant.h\"") != std::string::npos);
    assert(src.find("bool quantize = true") != std::string::npos);
    assert(src.find("LaunchDFlashQ8Linear<false>(q8_fc_") != std::string::npos);
    assert(src.find("LaunchDFlashQ8FusedKvCtx(") != std::string::npos);
    assert(src.find("LaunchDFlashQ8FusedQkvR8(") != std::string::npos);
    assert(src.find("LaunchDFlashQ8GateUpSwigluR8(") != std::string::npos);
    assert(src.find("LaunchDFlashQ8Linear<false>(q8_sel_proj_") != std::string::npos);
    assert(src.find("DFlashSlidingAttnReduceKernel<<<") != std::string::npos);
    assert(qsrc.find("__shared__ uint4 xs_lo[2][NR][32]") != std::string::npos);
    assert(qsrc.find("__shared__ uint4 xs_hi[2][NR][32]") != std::string::npos);
    assert(qsrc.find("__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32") != std::string::npos);
    const size_t a0 = src.find("DFlashSlidingAttnGqaKernel(");
    const size_t a1 = src.find("DFlashSlidingAttnReduceKernel(", a0);
    assert(a0 != std::string::npos && a1 != std::string::npos && a0 < a1);
    const std::string attn_src = src.substr(a0, a1 - a0);
    assert(attn_src.find("float4") != std::string::npos);
    assert(attn_src.find("uint2") != std::string::npos);
    assert(attn_src.find("exp2f(") != std::string::npos);
    assert(attn_src.find("expf(") == std::string::npos);
    assert(src.find("DFlashCaptureMixedKernel") != std::string::npos);
    assert(src.find("LaunchDFlashQ4GateUpSwiglu(") != std::string::npos);
    assert(qsrc.find("DFlashQ4WmmaKernel") != std::string::npos);
    assert(qsrc.find("DFlashQ4WmmaGateUpSwigluKernel") != std::string::npos);
    // Regression check (review C1): kDraftQMaxRows=16 requires both DraftQuantHead and Bf16DraftQuantHead
    // to chunk DraftQGemvKernel (NR <= 8) in steps of 8 rows so rows 8..15 never read uninitialized wave_max LDS.
    const std::string dq_src = read_src("engine/runtime/draft_quant.h");
    const std::string bq_src = read_src("engine/runtime/qwen4_draft_quant.h");
    assert(dq_src.find("for (int r0 = 0; r0 < n; r0 += kDraftQMaxRows)") != std::string::npos);
    assert(dq_src.find("for (int r0 = 0; r0 < n; r0 += 8)") != std::string::npos);
    assert(bq_src.find("for (int r0 = 0; r0 < n; r0 += 8)") != std::string::npos);
  }

  // 14. Calibrated 16-slot Logistic Dinkelbach verify-width selector & burst-gating hysteresis.
  {
    using namespace crucible;
    std::array<int, 15> t15{};
    for (int i = 0; i < 15; ++i) t15[size_t(i)] = 100 + i;
    // Strong margins keep all 12..15 slots.
    std::array<float, 15> hi15{};
    hi15.fill(8.0f);
    assert(DFlashLogisticDinkelbachCount(t15.data(), hi15.data(), 15) == 15);
    assert(DFlashLogisticDinkelbachCount(t15.data(), hi15.data(), 12) == 12);
    // Low tail after 3 confident slots stops near 3..4 (never wastes 15 verify rows).
    std::array<float, 15> drop15{};
    for (int i = 0; i < 15; ++i) drop15[size_t(i)] = (i < 3) ? 7.0f : 0.1f;
    const int k_drop = DFlashLogisticDinkelbachCount(t15.data(), drop15.data(), 15);
    assert(k_drop >= 3 && k_drop <= 5);
    // NaN / negative margin fails closed immediately.
    std::array<float, 15> nan15 = hi15;
    nan15[2] = std::nanf("");
    assert(DFlashLogisticDinkelbachCount(t15.data(), nan15.data(), 15) == 2);
    nan15[0] = -1.f;
    assert(DFlashLogisticDinkelbachCount(t15.data(), nan15.data(), 15) == 1);
    // Default draft_q sentinel routes through Logistic Dinkelbach; explicit 0 keeps all usable.
    assert(DFlashAdaptiveProposalCount(t15.data(), drop15.data(), 12, kDFlashDefaultDraftQ, 0.f) == k_drop);
    assert(DFlashAdaptiveProposalCount(t15.data(), drop15.data(), 12, 0.f, 0.f) == 12);

    // Burst gate hysteresis: solo promotes 8 -> 13 only on full B=8 saturation (accepted >= 7),
    // holds burst while accepted >= 7, demotes on accepted < 7, and keeps multi-stream at 8.
    DFlashBurstState burst;
    assert(burst.BlockSize(13, true) == 8);
    burst.Observe(8, 7, 6, true);
    assert(burst.BlockSize(13, true) == 8);
    burst.Observe(8, 7, 7, true);
    assert(burst.BlockSize(13, true) == 13);
    assert(burst.BlockSize(13, false) == 8);  // multi-stream stays B=8
    burst.Observe(13, 12, 9, true);
    assert(burst.BlockSize(13, true) == 13);
    burst.Observe(13, 12, 6, true);
    assert(burst.BlockSize(13, true) == 8);
  }

  // 15. Q4_64 (4.25 bpw) host packing, magic-bias unpack, non-finite sanitization, and GEMV accuracy.
  {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 0.25f);
    constexpr int O = 32, I = 128, R = 4;
    std::vector<uint16_t> w_bf16(size_t(O) * I);
    std::vector<float> w_f32(size_t(O) * I);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
      w_bf16[i] = DFlashFloatToBf16(nd(rng));
      w_f32[i] = DFlashBf16ToFloat(w_bf16[i]);
    }
    std::vector<uint32_t> q4_w;
    std::vector<uint16_t> q4_s;
    DFlashQ4QuantizeMatrixHost(w_bf16.data(), O, I, q4_w, q4_s);
    std::vector<float> x(size_t(R) * I);
    for (float& v : x) v = nd(rng);
    std::vector<float> y_q4(size_t(R) * O, 0.f), y_ref(size_t(R) * O, 0.f);
    DFlashQ4GemvRefHost(q4_w.data(), q4_s.data(), x.data(), I, y_q4.data(), O, I, R, false);
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int r = 0; r < R; ++r) {
      for (int o = 0; o < O; ++o) {
        float acc = 0.f;
        for (int i = 0; i < I; ++i) acc += w_f32[size_t(o) * I + i] * x[size_t(r) * I + i];
        y_ref[size_t(r) * O + o] = acc;
        dot += double(acc) * double(y_q4[size_t(r) * O + o]);
        n1 += double(acc) * double(acc);
        n2 += double(y_q4[size_t(r) * O + o]) * double(y_q4[size_t(r) * O + o]);
      }
    }
    const double cos = dot / std::sqrt(n1 * n2);
    assert(cos > 0.992);
    // Non-finite weight sanitizes group to zero cleanly.
    float bad64[kDFlashQ4GroupSize] = {};
    bad64[7] = std::nanf("");
    uint32_t bw[8] = {};
    uint16_t bs = 1;
    DFlashQ4QuantizeGroupHost(bad64, bw, &bs);
    assert(bs == 0);
  }

  // 16. 98K+control DFlash2 shortlist block table includes Qwen4 control tokens (248044..248077).
  {
    const auto& b = crucible::kDFlashDraftBlocks98k;
    assert(b.size() == 768);
    for (size_t i = 1; i < b.size(); ++i) assert(b[i] > b[i - 1]);
    auto has_tok = [&](int tok) {
      const int blk = tok / 128;
      return std::binary_search(b.begin(), b.end(), blk);
    };
    assert(has_tok(248044));  // <|endoftext|>
    assert(has_tok(248046));  // <|im_end|>
    assert(has_tok(248058));  // <tool_call>
    assert(has_tok(248059));  // </tool_call>
    assert(has_tok(248068));  // <think>
    assert(has_tok(248069));  // </think>
    assert(has_tok(248077));  // <|MASK|>
  }

  // 17. RSC-06: OpenAndParseDFlash2Safetensors enforces non-blocking regular-file checks, header bounds,
  // duplicate-key rejection, rank/entry caps, recover=true error handling, and HF symlink support.
  {
    namespace fs = std::filesystem;
    struct AlarmGuard {
      explicit AlarmGuard(unsigned sec) { ::alarm(sec); }
      ~AlarmGuard() { ::alarm(0); }
    } guard(5);

    const fs::path dir = fs::temp_directory_path() / ("qwen4_dflash2_rsc06." + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    auto write_st = [](const fs::path& p, const std::string& header_json, const std::vector<uint8_t>& payload) {
      const uint64_t hlen = header_json.size();
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      assert(out.good());
      out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
      out.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
      if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
      }
      assert(out.good());
    };
    auto expect_throw = [](const fs::path& p) {
      bool threw = false;
      try {
        (void)OpenAndParseDFlash2Safetensors(p.string());
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
    };

    // Reject FIFO without hanging.
    const fs::path fifo = dir / "fifo.safetensors";
    assert(::mkfifo(fifo.c_str(), 0600) == 0);
    expect_throw(fifo);

    // Reject directory.
    expect_throw(dir);

    // Reject file < 16 bytes.
    {
      const fs::path tiny = dir / "tiny.safetensors";
      std::ofstream(tiny, std::ios::binary) << "short";
      expect_throw(tiny);
    }

    // Reject hdr_len == 0.
    {
      const fs::path zero_hdr = dir / "zero.safetensors";
      const uint64_t z = 0;
      std::ofstream out(zero_hdr, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&z), sizeof(z));
      out.write("0123456789abcdef", 16);
      expect_throw(zero_hdr);
    }

    // Reject hdr_len == 65 MiB (> kDFlashMaxHeaderBytes) even when file size accommodates it.
    {
      const fs::path huge_hdr = dir / "huge_hdr.safetensors";
      const int fd = ::open(huge_hdr.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
      assert(fd >= 0);
      const uint64_t big_len = 65ull << 20;
      assert(::write(fd, &big_len, sizeof(big_len)) == ssize_t(sizeof(big_len)));
      assert(::ftruncate(fd, off_t(big_len + 64)) == 0);
      ::close(fd);
      expect_throw(huge_hdr);
    }

    // Reject duplicate tensor keys.
    {
      const fs::path dup = dir / "dup.safetensors";
      write_st(dup, R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})",
               {1, 2, 3, 4});
      expect_throw(dup);
    }

    // Reject corrupt JSON via std::runtime_error (recover=true, must not exit).
    {
      const fs::path bad = dir / "corrupt.safetensors";
      write_st(bad, "{not valid json", {1, 2, 3, 4});
      expect_throw(bad);
    }

    // Reject tensor rank > 16.
    {
      const fs::path deep = dir / "rank17.safetensors";
      write_st(deep, R"({"w":{"dtype":"BF16","shape":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"data_offsets":[0,2]}})",
               {1, 2});
      expect_throw(deep);
    }

    // Reject > 4096 tensor entries.
    {
      const fs::path many = dir / "many.safetensors";
      std::string json = "{";
      for (int i = 0; i < 4097; ++i) {
        if (i > 0) json += ",";
        json += "\"t" + std::to_string(i) + "\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}";
      }
      json += "}";
      write_st(many, json, {1, 2});
      expect_throw(many);
    }

    // Accept valid safetensors file AND HF-style symlink to it.
    {
      const fs::path blobs = dir / "blobs";
      fs::create_directories(blobs);
      const fs::path blob = blobs / "abc123";
      write_st(blob, R"({"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})",
               {0x11, 0x22, 0x33, 0x44});
      const fs::path link = dir / "model.safetensors";
      fs::create_symlink(blob, link);
      const auto parsed = OpenAndParseDFlash2Safetensors(link.string());
      assert(parsed.data_bytes == 4);
      assert(parsed.entries.size() == 1);
      const auto it = parsed.entries.find("w");
      assert(it != parsed.entries.end());
      assert(it->second.dtype == "BF16" && it->second.shape == std::vector<int64_t>{2});
      assert(it->second.begin == 0 && it->second.end == 4);
      assert(parsed.Payload()[0] == 0x11 && parsed.Payload()[3] == 0x44);
    }

    fs::remove_all(dir);
  }

  // 18. CRU-H5: EnsureDFlashAuxCapacity clears ptr and cap before hipFree and commits both only after hipMalloc succeeds.
  {
    crucible::FatalScope scope(crucible::FatalMode::kThrow);
    float* aux = nullptr;
    int cap = 0;
    int live_allocs = 0;
    bool fail_alloc = false;
    bool dirty_out_on_fail = false;
    bool fail_free = false;
    auto mock_alloc = [&](float** out, size_t bytes) {
      if (fail_alloc) {
        if (dirty_out_on_fail) *out = reinterpret_cast<float*>(uintptr_t(0xDEADBEEF));
        crucible::HipFailed("hipErrorOutOfMemory", __FILE__, __LINE__, "mock hipMalloc");
      }
      *out = static_cast<float*>(std::malloc(bytes));
      assert(*out != nullptr);
      ++live_allocs;
    };
    auto mock_free = [&](float* p) {
      if (p) --live_allocs;
      std::free(p);
      if (fail_free) crucible::HipFailed("hipErrorInvalidValue", __FILE__, __LINE__, "mock hipFree");
    };
    auto free_arenas = [&] {
      float* p = std::exchange(aux, nullptr);
      cap = 0;
      if (p) {
        --live_allocs;
        std::free(p);
      }
    };

    // Initial allocation and no-op reuse within capacity.
    EnsureDFlashAuxCapacity(aux, cap, 256, mock_alloc, mock_free);
    assert(aux != nullptr && cap == 256 && live_allocs == 1);
    float* first_ptr = aux;
    EnsureDFlashAuxCapacity(aux, cap, 128, mock_alloc, mock_free);
    assert(aux == first_ptr && cap == 256 && live_allocs == 1);

    // Growth OOM (even with dirty out-param): old buffer freed once, aux == nullptr, cap == 0, FreeArenas no double-free.
    fail_alloc = true;
    dirty_out_on_fail = true;
    bool threw_oom = false;
    try {
      EnsureDFlashAuxCapacity(aux, cap, 1024, mock_alloc, mock_free);
    } catch (const crucible::FatalError& err) {
      threw_oom = (err.Kind() == crucible::FatalKind::kDevice);
    }
    fail_alloc = false;
    dirty_out_on_fail = false;
    assert(threw_oom && aux == nullptr && cap == 0 && live_allocs == 0);
    free_arenas();
    assert(live_allocs == 0);

    // Recovery after OOM with smaller R=512 (< 1024) must allocate rather than returning early on stale cap.
    EnsureDFlashAuxCapacity(aux, cap, 512, mock_alloc, mock_free);
    assert(aux != nullptr && cap == 512 && live_allocs == 1);

    // Failure during hipFree still leaves aux == nullptr and cap == 0 so FreeArenas cannot double-free.
    fail_free = true;
    bool threw_free = false;
    try {
      EnsureDFlashAuxCapacity(aux, cap, 1024, mock_alloc, mock_free);
    } catch (const crucible::FatalError& err) {
      threw_free = (err.Kind() == crucible::FatalKind::kDevice);
    }
    fail_free = false;
    assert(threw_free && aux == nullptr && cap == 0 && live_allocs == 0);
    free_arenas();
    assert(live_allocs == 0);

    // Structural wiring check: DFlash2Drafter::EnsureAuxCapacity delegates to EnsureDFlashAuxCapacity
    // and FreeArenas resets aux_cap_ = 0.
    std::ifstream in(FindDFlashHeader());
    assert(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    const size_t e0 = src.find("void EnsureAuxCapacity(int R)");
    const size_t e1 = src.find("void Load(", e0);
    assert(e0 != std::string::npos && e1 != std::string::npos && e0 < e1);
    assert(src.substr(e0, e1 - e0).find("EnsureDFlashAuxCapacity(aux_concat_, aux_cap_, R,") != std::string::npos);
    const size_t f0 = src.find("void FreeArenas()");
    const size_t f1 = src.find("bool use_quant_", f0);
    assert(f0 != std::string::npos && f1 != std::string::npos && f0 < f1);
    assert(src.substr(f0, f1 - f0).find("aux_cap_ = 0;") != std::string::npos);
  }

  std::printf("qwen4_dflash2_test: OK\n");
  return 0;
}
