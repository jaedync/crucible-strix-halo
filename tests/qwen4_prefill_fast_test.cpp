// Host unit tests for Qwen4 Prefill Sprint 1 (compiled both with and without -DQWEN4_MODEL_TARGET).
#include "../engine/exl3/prefill_items.h"
#include "../engine/gfx1151/fp16_clamp.h"
#include "../engine/layers/prefill_moe_kset.h"
#include "../engine/model/flashnext/prefill_launch.h"
#include "../engine/runtime/draft_warmup.h"
#include "../engine/runtime/prompt.h"
#include "../engine/runtime/stage_plan.h"
#include "batch_mock_engine.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace crucible;

void TestMoeTileAndPcThresholds() {
#ifdef QWEN4_MODEL_TARGET
  static_assert(kPrefillMoeTileRows == 3072);
  static_assert(!PrefillMoeTileLaunch(1023));
  static_assert(PrefillMoeTileLaunch(1024));
  static_assert(PrefillMoeTileLaunch(2048));
  static_assert(PrefillMoeTileLaunch(3072));
  static_assert(PrefillMoeTileLaunch(3669));
  static_assert(PrefillMoeTileLaunch(4096));
  static_assert(PrefillMoeTileLaunch(5079));
  static_assert(PrefillMoeTileLaunch(16384));
  static_assert(PrefillMoePcKmax(5));
  static_assert(PrefillMoePcKmax(6));
  static_assert(PrefillMoePcKmax(7));
  static_assert(PrefillMoePcKmax(8));
  static_assert(!PrefillMoePcKmax(0) && !PrefillMoePcKmax(4) && !PrefillMoePcKmax(9));
  static_assert(!PrefillMoePcKmax(kPrefillMoeK7Half) && !PrefillMoePcKmax(kPrefillMoeK6Low));
#else
  static_assert(kPrefillMoeTileRows == 1536);
  static_assert(!PrefillMoeTileLaunch(1535));
  static_assert(PrefillMoeTileLaunch(1536));
  static_assert(PrefillMoeTileLaunch(8192));
  static_assert(PrefillMoePcKmax(5));
  static_assert(PrefillMoePcKmax(6));
  static_assert(!PrefillMoePcKmax(7) && !PrefillMoePcKmax(8));
#endif
}

void TestPrefillExpertOrder() {
#ifdef QWEN4_MODEL_TARGET
  std::mt19937 rng(47);
  for (int rows : {1024, 1025, 2048, 3071, 3072, 4096, 5079, 16384, 32768}) {
    for (int top_k : {1, kTopK, 32}) {
      std::vector<int> counts(kExperts);
      std::vector<int> order(kExperts);
      for (int active : {top_k, kExperts / 2, kExperts}) {
        // Concentrated, tied and sparse routes exercise empty experts and partial tiles.
        std::fill(counts.begin(), counts.end(), 0);
        for (int r = 0; r < rows; ++r) {
          const int start = rng() % active;
          for (int i = 0; i < top_k; ++i) ++counts[(start + i) % active];
        }
        std::shuffle(counts.begin(), counts.end(), rng);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return counts[i] > counts[j]; });
        int tiles = (rows + kTileRows - 1) / kTileRows;
        for (int i = 0; i < kExperts; ++i) {
          assert(PrefillMoeRank(counts.data(), order[i], kExperts) == i);
          tiles += (counts[i] + kTileRows - 1) / kTileRows;
        }
        assert(tiles <= PrefillMoeDownTileLimit(rows, top_k, kExperts));
      }
    }
  }
#endif
}

void TestHalfPathAndMoeRowTiles() {
#ifdef QWEN4_MODEL_TARGET
  static_assert(kPrefillHalfMinRows == 1024);
  for (int k : {3, 4, 5, 6, 7, 8}) assert(PrefillHalfWidthSupported(k));
  for (int k : {0, 1, 2, 9, 25, 35}) assert(!PrefillHalfWidthSupported(k));
  assert(PrefillHalfGroupAllowed(true, true, 0));
  assert(PrefillHalfGroupAllowed(true, true, 7));
  assert(PrefillHalfGroupAllowed(true, true, 8));
  assert(!PrefillHalfGroupAllowed(false, true, 7));
  assert(!PrefillHalfGroupAllowed(true, false, 7));
  assert(!PrefillHalfGroupAllowed(true, true, -1));
  assert(PrefillMoeRowTiles(8) == 2);
  assert(PrefillMoeRowTiles(511) == 2);
  assert(PrefillMoeRowTiles(512) == 4);
  assert(PrefillMoeRowTiles(983) == 4);
  assert(PrefillMoeRowTiles(1023) == 4);
  assert(PrefillMoeRowTiles(1024) == 6);
  assert(PrefillMoeRowTiles(4096) == 6);
#else
  static_assert(kPrefillHalfMinRows == 1024);
  for (int k : {3, 4, 5, 6}) assert(PrefillHalfWidthSupported(k));
  for (int k : {0, 1, 2, 7, 8, 9}) assert(!PrefillHalfWidthSupported(k));
  assert(PrefillHalfGroupAllowed(true, true, 0));
  assert(!PrefillHalfGroupAllowed(true, true, 7));
  assert(!PrefillHalfGroupAllowed(true, true, 8));
  assert(PrefillMoeRowTiles(511) == 2);
  assert(PrefillMoeRowTiles(512) == 4);
  assert(PrefillMoeRowTiles(983) == 4);
  assert(PrefillMoeRowTiles(1024) == 6);
#endif
}

void TestStagePlanFitsNewPlainThreshold() {
  StageInputs in;
  in.capacity = in.launch = 16512;
  in.bulk = true;
  in.wcopy_halves = size_t(kHidden) * (kGdnQkvWidth + kGdnValueWidth);
  in.decode_partial = size_t(16) << 20;
  in.moe_all_tile = true;
  const AttentionPlan a = PlanAttention(in);
  const MoePlan m = PlanMoe(in);
  assert(a.wcopy + in.wcopy_halves * kStageHalfBytes <= a.bytes);
  assert(m.plain_slots == size_t(kPrefillMoeTileRows - 1) * kSlots);
  // Tile gate/up: xd, xg, xu disjoint.
  assert(m.xd + m.slots * kMoeInter * kStageHalfBytes <= m.xg);
  assert(m.xg + m.slots * kHidden * kStageHalfBytes <= m.xu);
  assert(m.xu + m.slots * kHidden * kStageHalfBytes <= m.bytes);
  // Plain gate/up (up to plain_slots): xg, xu, pg, pu disjoint.
  assert(m.pg >= m.xu + StageAlignUp(m.plain_slots * kHidden * kStageHalfBytes));
  assert(m.pu >= m.pg + StageAlignUp(m.plain_slots * kMoeInter * sizeof(float)));
  assert(m.bytes >= m.pu + StageAlignUp(m.plain_slots * kMoeInter * sizeof(float)));

  // Phase routing lifts -prime (k=12) chunks to 12,288 at 16K (16,384 Flash-Next at 19,968) with 0 extra arena bytes
  // at 8K+ launches, and reserves plain_slots up to kPhaseTileMaxTopK = 16 so width 13..16 stay on tile/PC MoE.
  for (const size_t launch : {size_t(4096), size_t(8320), size_t(16512)}) {
    StageInputs base = in;
    base.capacity = base.launch = launch;
    StageInputs phased = base;
    phased.phase_capacity = 32;
    const AttentionPlan ap = PlanAttention(phased);
    const MoePlan mp_base = PlanMoe(base);
    const MoePlan mp = PlanMoe(phased);
#ifdef QWEN4_MODEL_TARGET
    if (launch >= 8192) assert(std::max(ap.bytes, mp.bytes) == std::max(ap.bytes, mp_base.bytes));
#else
    assert(std::max(ap.bytes, mp.bytes) == std::max(ap.bytes, mp_base.bytes));
#endif
#ifdef QWEN4_MODEL_TARGET
    // An earlier kernel crossover must not reduce the scratch reservation for wide routes.
    for (int width = 17; width <= 32; ++width) {
      const int rows = PhaseMoePrefillRowLimit(width, int(launch), mp.slots, mp.plain_slots, true,
                                               kPrefillMoeTileRows, 4096);
      assert(rows == 3071 * (kPhaseTileMaxTopK + 1) / (width + 1));
    }
#endif
    const int prime_rows = PhaseMoePrefillRowLimit(12, int(launch), mp.slots, mp.plain_slots, true,
                                                   kPrefillMoeTileRows, 4096);
    if (launch == 4096) assert(prime_rows == 4096);
    else if (launch == 8320) assert(prime_rows == 8192);
    else assert(prime_rows == 12288);
    assert(size_t(prime_rows) * 13 <= mp.slots);
    for (int width = 13; width <= kPhaseTileMaxTopK; ++width) {
      assert(mp.plain_slots >= size_t(kStagePlainRows) * size_t(width + 1));
    }
  }
}

void TestBatchSessionMerges5079AndRespectsCacheFrontiers() {
  // 1. No conversation cache, join_rows = 0, step = 4096, launch = 16384, mtp_prefix = 256:
  //    5,079-token speculative prompt must merge into ONE 5,079-row launch (not 4,096 + 983).
  {
    MockEngine engine;
    engine.prefill_rows = 4096;
    engine.launch_rows = 16384;
    engine.join_rows = 0;
    engine.context = 32768;
    BatchSession<MockEngine> session(engine, 1);
    std::vector<std::pair<size_t, int>> spec_chunks;
    BatchSpecHooks spec;
    spec.check = [](const ServeRequest&) { return std::string(); };
    spec.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    spec.chunk = [&](uint64_t, size_t start, int rows, bool) { spec_chunks.emplace_back(start, rows); };
    spec.stacks = [](uint64_t, size_t start, int rows) { return DraftWarmupRow(start, rows, 5079 - 256); };
    spec.first = [](uint64_t, int) {};
    spec.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{last + 1}; };
    spec.close = [](uint64_t) {};
    session.SetSpecHooks(spec);
    ServeRequest req = Request(1, 4);
    req.spec = 7;
    req.mtp_prefix = 256;
    req.ids.resize(5079);
    std::iota(req.ids.begin(), req.ids.end(), 1);
    session.Open(1, req, true);
    while (session.Prefill(1).empty()) {}
    session.Close(1);
    assert((engine.chunks == std::vector<int>{-5079}));
    assert((spec_chunks == std::vector<std::pair<size_t, int>>{{0, 5079}}));
  }

  // 2. With cache capture frontier at 4,096 and no cut buffer: must still stop at 4,096 to save the frontier.
  {
    MockEngine engine;
    engine.prefill_rows = 4096;
    engine.launch_rows = 16384;
    engine.join_rows = 0;
    engine.context = 32768;
    BatchSession<MockEngine> session(engine, 1);
    std::vector<size_t> captured;
    BatchCacheHooks cache;
    cache.restore = [](const ServeRequest&) { return BatchRestore{}; };
    cache.bytes = [] { return size_t(0); };
    cache.capture = [&](const ServeRequest&, size_t cursor) { captured.push_back(cursor); };
    cache.next_capture = [](const ServeRequest& r, size_t cursor) {
      const size_t own = r.ids.size() / 4096 * 4096;
      return cursor < own ? own : SIZE_MAX;
    };
    session.SetCacheHooks(cache);
    BatchSpecHooks spec;
    spec.check = [](const ServeRequest&) { return std::string(); };
    spec.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    spec.chunk = [](uint64_t, size_t, int, bool) {};
    spec.stacks = [](uint64_t, size_t start, int rows) { return DraftWarmupRow(start, rows, 5079 - 256); };
    spec.first = [](uint64_t, int) {};
    spec.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{last + 1}; };
    spec.close = [](uint64_t) {};
    session.SetSpecHooks(spec);
    ServeRequest req = Request(1, 4);
    req.spec = 7;
    req.mtp_prefix = 256;
    req.ids.resize(5079);
    std::iota(req.ids.begin(), req.ids.end(), 1);
    session.Open(2, req, true);
    while (session.Prefill(2).empty()) {}
    session.Close(2);
    assert((engine.chunks == std::vector<int>{-4096, -983}));
    assert((captured == std::vector<size_t>{4096}));
  }
}

// qwen4-fn-01: a joined launch reports the plan without joins (the ledger and the cut window). That plan uses the same
// warm-up stop as the join plan, so an MTP window of one grid chunk or less adds no launch end to it.
void TestJoinLedgerUsesTheLiftedWarmupStop() {
  // 1. 5,079 rows with join rows: the plan without joins runs one launch, so the ledger starts at row 0.
  // 2. 32,848 rows at launch 8,192 with its frontier at 32,768 and a cut buffer: the plan without joins runs
  //    [24,576, 32,768) as one launch, so the cut window starts at 24,576 (28,672 with the raw warm-up start 32,592).
  for (const bool cut : {false, true}) {
    const size_t prompt = cut ? 32848 : 5079;
    MockEngine engine;
    engine.prefill_rows = 4096;
    engine.launch_rows = cut ? 8192 : 16384;
    engine.join_rows = 1024;
    engine.context = 65536;
    BatchSession<MockEngine> session(engine, 1);
    static float state[4], target[4];
    std::vector<std::pair<size_t, size_t>> prepared;
    std::vector<size_t> cut_captured;
    BatchCacheHooks cache;
    if (cut) {
      cache.restore = [](const ServeRequest&) { return BatchRestore{}; };
      cache.bytes = [] { return size_t(0); };
      cache.capture = [](const ServeRequest&, size_t) {};
      cache.next_capture = [](const ServeRequest&, size_t cursor) { return cursor < 32768 ? size_t(32768) : SIZE_MAX; };
      cache.cut_ready = [](const ServeRequest&) { return true; };
      cache.cut_prepare = [&](size_t position, size_t window) {
        prepared.emplace_back(position, window);
        return std::vector<PrefillCutCopy>{{state, target, sizeof state}};
      };
      cache.cut_capture = [&](const ServeRequest&, size_t position) { cut_captured.push_back(position); };
      session.SetCacheHooks(cache);
    }
    BatchSpecHooks spec;
    spec.check = [](const ServeRequest&) { return std::string(); };
    spec.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    spec.chunk = [](uint64_t, size_t, int, bool) {};
    spec.stacks = [&](uint64_t, size_t start, int rows) { return DraftWarmupRow(start, rows, prompt - 256); };
    spec.first = [](uint64_t, int) {};
    spec.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{last + 1}; };
    spec.close = [](uint64_t) {};
    session.SetSpecHooks(spec);
    ServeRequest req = Request(1, 4);
    req.spec = 7;
    req.mtp_prefix = 256;
    req.ids.resize(prompt);
    std::iota(req.ids.begin(), req.ids.end(), 1);
    session.Open(1, req, true);
    while (session.Prefill(1).empty()) {}
    session.Close(1);
    if (!cut) {
      assert((engine.chunks == std::vector<int>{-5079}));
      assert(engine.joins.size() == 1 && engine.joins[0].ledger == 0 && engine.joins[0].cut == 0);
      continue;
    }
    assert((engine.chunks == std::vector<int>{-8192, -8192, -8192, -8272}));
    assert((prepared == std::vector<std::pair<size_t, size_t>>{{32768, 24576}}));
    assert((cut_captured == std::vector<size_t>{32768}));
    assert(engine.joins.back().cut == 8192 && engine.joins.back().ledger == 8192);
  }
}

void TestWarmupStopAndChunkMergeBoundaries() {
  constexpr int kStep = 4096, kLaunch = 16384;
  auto plan_for = [&](size_t prompt, int mtp_prefix) {
    std::vector<int> chunks;
    const size_t warm = DraftWarmupStart(prompt, mtp_prefix);
    const size_t stop = PrefillWarmupStop(mtp_prefix, kStep, warm);
    for (size_t at = 0; at < prompt;) {
      const int r = PrefillLaunchRows(at, prompt, kStep, kLaunch, stop);
      assert(r > 0);
      chunks.push_back(r);
      at += size_t(r);
    }
    return chunks;
  };

#ifdef QWEN4_MODEL_TARGET
  // Qwen4: RunPrompt and BatchSpecHooks::Chunk warm MTP per PrefillGridPieces(R, step), so PrefillWarmupStop
  // lifts the warm-up stop for every mtp_prefix (including full-prompt 0 and wide windows > step).
  assert(PrefillWarmupStop(256, kStep, DraftWarmupStart(5079, 256)) == SIZE_MAX);
  assert(PrefillWarmupStop(4096, kStep, DraftWarmupStart(5079, 4096)) == SIZE_MAX);
  assert(PrefillWarmupStop(0, kStep, DraftWarmupStart(5079, 0)) == SIZE_MAX);
  assert(PrefillWarmupStop(4097, kStep, DraftWarmupStart(5079, 4097)) == SIZE_MAX);

  assert((plan_for(256, 256) == std::vector<int>{256}));
  assert((plan_for(4096, 256) == std::vector<int>{4096}));
  // Key Sprint 1 win: 5,079 runs as one single launch instead of 4,096 + 983.
  assert((plan_for(5079, 256) == std::vector<int>{5079}));
  // F3 small-row tail (<= 8 rows) still stays a separate small-row launch.
  assert((plan_for(4101, 256) == std::vector<int>{4096, 5}));
  // Multi-chunk 16,384 + 983 splits cleanly at launch cap 16,384.
  assert((plan_for(16384 + 983, 256) == std::vector<int>{16384, 983}));
  // Full-window MTP (mtp_prefix = 0) merges too; RunPrompt warms in <= 4,096-row PrefillGridPieces slices.
  assert((plan_for(5079, 0) == std::vector<int>{5079}));
  assert((plan_for(43441, 0) == std::vector<int>{16384, 16384, 10673}));
#else
  // Flash-Next: a window of 1 to step rows is warmed per grid piece, so it lifts the stop; the full-prompt window (0)
  // and a window wider than one grid chunk keep it.
  assert(PrefillWarmupStop(256, kStep, DraftWarmupStart(5079, 256)) == SIZE_MAX);
  assert(PrefillWarmupStop(4096, kStep, DraftWarmupStart(5079, 4096)) == SIZE_MAX);
  assert(PrefillWarmupStop(0, kStep, DraftWarmupStart(5079, 0)) == 0);
  assert(PrefillWarmupStop(4097, kStep, DraftWarmupStart(5079, 4097)) == 5079 - 4097);
  assert(PrefillWarmupStop(256, 0, 4823) == 4823);
  assert((plan_for(256, 256) == std::vector<int>{256}));
  assert((plan_for(4096, 256) == std::vector<int>{4096}));
  assert((plan_for(5079, 256) == std::vector<int>{5079}));
  assert((plan_for(5079, 0) == std::vector<int>{4096, 983}));
  assert((plan_for(4101, 256) == std::vector<int>{4096, 5}));
  // Flash-Next cut window of the 32,848-token release prompt at launch 8,192: one full launch, [24,576, 32,768).
  const size_t end = 32848, raw_warm = DraftWarmupStart(end, 256);
  const size_t warm = PrefillWarmupStop(256, kStep, raw_warm);
  const auto stop = [&](size_t at) { return std::min(at < 32768 ? size_t(32768) : SIZE_MAX, warm); };
  assert(PrefillPlainStart(24576, 32768, end, kStep, 8192, stop) == 24576);
#endif
}

struct MockPrefillEngine {
  int prefill_rows = 4096;
  int launch_rows = 16384;
  int last_rows = 0;
  std::vector<float> stacks_buf;
  std::vector<float> h_buf;
  std::vector<int> prefill_calls;
  std::vector<int> keep_calls;
  std::vector<std::pair<int, int>> copy_calls;
  std::vector<int> mtp_warm_counts;
  std::vector<int> mtp_warm_first_tokens;

  MockPrefillEngine() : stacks_buf(size_t(4096) * kWide, 0.f), h_buf(size_t(16) * kWide, 0.f) {}
  int PrefillRows() const { return prefill_rows; }
  int PrefillLaunchRows() const { return launch_rows; }
  float* PromptStacks() { return stacks_buf.data(); }
  float* H() { return h_buf.data(); }
  std::vector<int> Prefill(const int* tokens, int R, const std::string&, bool, const void* = nullptr, int keep = 0) {
    assert(R > 0 && R <= launch_rows);
    last_rows = R;
    prefill_calls.push_back(R);
    keep_calls.push_back(keep);
    return {tokens[R - 1] + 1};
  }
  std::vector<int> Forward(const int* tokens, int R, int, int, const std::string& = "") {
    return {tokens[R - 1] + 1};
  }
  void CopyPrefillStacks(float* dst, int first, int rows) {
    assert(dst == stacks_buf.data());
    assert(first >= 0 && rows >= 1 && first + rows <= last_rows);
    assert(rows <= prefill_rows);  // PromptStacks() capacity invariant
    copy_calls.emplace_back(first, rows);
  }
  bool MtpWarm(const float*, const float*, const int* tokens, int count, int) {
    mtp_warm_counts.push_back(count);
    mtp_warm_first_tokens.push_back(tokens[0]);
    return true;
  }
};

void TestRunPromptMerges5079AndPreservesMtpAndDflashInvariants() {
  std::vector<float> stk(size_t(kMaxRows) * kWide, 0.f), carry(size_t(kWide), 0.f);
  const auto noop_copy = [](float*, const float*, size_t) {};
  const auto fail_mtp = [](float*, const int*, int, int) { assert(false); };
  const auto noop_final = [](int) {};

  // 1. 5,079-token prompt with MTP (mtp_prefix = 256): one 5,079-row launch that copies only the 256 window rows.
  {
    MockPrefillEngine eng;
    std::vector<int> ids(5079);
    std::iota(ids.begin(), ids.end(), 10);
    int mpos = 0;
    const auto out = RunPrompt(eng, ids, 8, true, "", stk.data(), carry.data(), mpos, noop_copy, fail_mtp, noop_final, 256);
    assert(out.size() == 1 && out[0] == ids.back() + 1);
    assert((eng.prefill_calls == std::vector<int>{5079}));
    assert((eng.keep_calls == std::vector<int>{4823}));
    assert((eng.copy_calls == std::vector<std::pair<int, int>>{{4823, 256}}));
    assert((eng.mtp_warm_counts == std::vector<int>{255}));
    assert(eng.mtp_warm_first_tokens[0] == ids[4824]);
    assert(mpos == 255);
  }

  // 2. 16,384 + 100 = 16,484-token prompt with MTP (mtp_prefix = 256):
  //    16,384 + 100 (155 + 100 = 255 pairs); the window crosses the launch end.
  {
    MockPrefillEngine eng;
    std::vector<int> ids(16484);
    std::iota(ids.begin(), ids.end(), 100);
    int mpos = 0;
    RunPrompt(eng, ids, 8, true, "", stk.data(), carry.data(), mpos, noop_copy, fail_mtp, noop_final, 256);
    assert((eng.prefill_calls == std::vector<int>{16384, 100}));
    assert((eng.copy_calls == std::vector<std::pair<int, int>>{{16228, 156}, {0, 100}}));
    assert((eng.mtp_warm_counts == std::vector<int>{155, 100}));
    assert(eng.mtp_warm_first_tokens[0] == ids[16229]);
    assert(eng.mtp_warm_first_tokens[1] == ids[16384]);
    assert(mpos == 255);
  }

  // 3. 16,384 + 983 = 17,367-token prompt with MTP (mtp_prefix = 256): 16,384 + 983, only tail warms 255 pairs.
  {
    MockPrefillEngine eng;
    std::vector<int> ids(16384 + 983);
    std::iota(ids.begin(), ids.end(), 1);
    int mpos = 0;
    RunPrompt(eng, ids, 8, true, "", stk.data(), carry.data(), mpos, noop_copy, fail_mtp, noop_final, 256);
    assert((eng.prefill_calls == std::vector<int>{16384, 983}));
    assert((eng.copy_calls == std::vector<std::pair<int, int>>{{727, 256}}));
    assert((eng.mtp_warm_counts == std::vector<int>{255}));
    assert(mpos == 255);
  }

  // 4. Full-window MTP (mtp_prefix = 0) on 5,079: Qwen4 merges to 5,079 and warms in 4,096 + 983 grid pieces
  //    so CopyPrefillStacks stays <= 4,096; Flash-Next keeps 4,096 + 983 launches.
  {
    MockPrefillEngine eng;
    std::vector<int> ids(5079);
    std::iota(ids.begin(), ids.end(), 1);
    int mpos = 0;
    RunPrompt(eng, ids, 8, true, "", stk.data(), carry.data(), mpos, noop_copy, fail_mtp, noop_final, 0);
#ifdef QWEN4_MODEL_TARGET
    assert((eng.prefill_calls == std::vector<int>{5079}));
    assert((eng.copy_calls == std::vector<std::pair<int, int>>{{0, 4096}, {4096, 983}}));
    assert((eng.mtp_warm_counts == std::vector<int>{4095, 983}));
    assert(eng.mtp_warm_first_tokens[0] == ids[1]);
    assert(eng.mtp_warm_first_tokens[1] == ids[4096]);
#else
    assert((eng.prefill_calls == std::vector<int>{4096, 983}));
    assert((eng.copy_calls == std::vector<std::pair<int, int>>{{0, 4096}, {0, 983}}));
#endif
    assert(mpos == 5078);
  }

  // 5. DFlash2 (mtp_on = false) on 5,079: single 5,079-row launch, zero MTP warm-up.
  {
    MockPrefillEngine eng;
    std::vector<int> ids(5079);
    std::iota(ids.begin(), ids.end(), 1);
    int mpos = 0;
    RunPrompt(eng, ids, 8, false, "", stk.data(), carry.data(), mpos, noop_copy, fail_mtp, noop_final, 256);
    assert((eng.prefill_calls == std::vector<int>{5079}));
    assert(eng.copy_calls.empty());
    assert(eng.mtp_warm_counts.empty());
    assert(mpos == 0);
  }
}

void TestClampFp16Range() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float snan = std::numeric_limits<float>::signaling_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  assert(std::isnan(ClampFp16Range(qnan)));
  assert(std::isnan(ClampFp16Range(-qnan)));
  assert(std::isnan(ClampFp16Range(snan)));
  assert(ClampFp16Range(inf) == 65504.f);
  assert(ClampFp16Range(-inf) == -65504.f);
  assert(ClampFp16Range(100000.f) == 65504.f);
  assert(ClampFp16Range(-100000.f) == -65504.f);
  assert(ClampFp16Range(65504.f) == 65504.f);
  assert(ClampFp16Range(-65504.f) == -65504.f);
  const float pz = ClampFp16Range(0.f);
  const float nz = ClampFp16Range(-0.f);
  assert(pz == 0.f && !std::signbit(pz));
  assert(nz == 0.f && std::signbit(nz));
  assert(ClampFp16Range(0.5f) == 0.5f);
  assert(ClampFp16Range(-136.94f) == -136.94f);
}

void TestGdnStreamingBoundaryStore() {
  const int row_counts[] = {
      1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65,
      127, 128, 129, 135, 144, 255, 256, 257,
      1024, 2047, 2048, 2049, 2050, 4096, 5079,
  };
  for (int R : row_counts) {
    // Check standard prefill (cut == 0): every halo tap and every 2,048-row part history row must be stored.
    std::vector<bool> stored(static_cast<size_t>(R), false);
    int stored_count = 0;
    for (int m0 = 0; m0 < R; m0 += 128) {
      const int m1 = std::min(m0 + 128, R);
      for (int row = m0; row < m1; ++row) {
        if (GdnNeedRawQkStore(m0, row, R, 0)) {
          stored[static_cast<size_t>(row)] = true;
          ++stored_count;
        }
      }
    }
    for (int part0 = 0; part0 < R; part0 += 2048) {
      const int part_end = std::min(part0 + 2048, R);
      // 1. Halo blocks at r0 = 0, 128, ... inside this part read [r0 - 3, r0 + 3] clamped to [part0, part_end).
      for (int r0 = part0; r0 < part_end; r0 += 128) {
        for (int tap = -3; tap <= 3; ++tap) {
          const int rr = r0 + tap;
          if (rr >= part0 && rr < part_end) assert(stored[static_cast<size_t>(rr)]);
        }
      }
      // 2. GdnPrefillHistoryKernel at end of each part reads [max(part0, part_end - 16), part_end).
      const int h0 = std::max(part0, part_end - 16);
      for (int rr = h0; rr < part_end; ++rr) assert(stored[static_cast<size_t>(rr)]);
    }
    // 3. Large launches must drop > 92% of dead qkv_[0..4095] stores.
    if (R == 4096) assert(stored_count <= 288);
  }

  // Interior pre-cut (cut > 0): [max(0, cut - 16), cut) must also be stored for GdnPrefillHistoryKernel.
  for (int R : {2050, 4096}) {
    for (int cut : {4, 16, 100, 500, 1024, 1920, 2044}) {
      std::vector<bool> stored(static_cast<size_t>(R), false);
      for (int m0 = 0; m0 < R; m0 += 128) {
        const int m1 = std::min(m0 + 128, R);
        for (int row = m0; row < m1; ++row) {
          if (GdnNeedRawQkStore(m0, row, R, cut)) stored[static_cast<size_t>(row)] = true;
        }
      }
      for (int rr = std::max(0, cut - 16); rr < cut; ++rr) assert(stored[static_cast<size_t>(rr)]);
    }
  }
}

}  // namespace

int main() {
  TestMoeTileAndPcThresholds();
  TestPrefillExpertOrder();
  TestHalfPathAndMoeRowTiles();
  TestStagePlanFitsNewPlainThreshold();
  TestWarmupStopAndChunkMergeBoundaries();
  TestJoinLedgerUsesTheLiftedWarmupStop();
  TestRunPromptMerges5079AndPreservesMtpAndDflashInvariants();
  TestBatchSessionMerges5079AndRespectsCacheFrontiers();
  TestClampFp16Range();
  TestGdnStreamingBoundaryStore();
  std::printf("qwen4_prefill_fast_test: ok\n");
  return 0;
}
