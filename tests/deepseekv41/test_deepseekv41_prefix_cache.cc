// Pure-host C++20 unit & randomized property tests for DeepSeek-V4.1 prefix snapshot & conversation cache:
// 1. ResolveDsv41PrefillPlan & Dsv41SnapshotEligible across Flash 40-layer S<140 / S==140 / S>140 / exact / encoder-only.
// 2. Dsv41PrefixSnapshot compact capture/restore round-trip (ring wrap, ratio=2 partial -INF state, Engram, DSpark).
// 3. DeepseekV41HostSession & DeepseekV41HostServe 0-ULP equivalence across multi-turn, branching, shared/cache prefix
//    tokens, auto/bypass/refresh, spec 0<->5, SetEngramTokenMap invalidation, exact/fast & tenant isolation,
//    budget eviction & host_reserve clamping, mid-prefill Close() safety, and JSON telemetry.
// 4. >= 220 randomized property/fuzz sequences compared against fresh cold execution.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/config.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/prefix_snapshot.h"
#include "synthetic_ckpt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;
using namespace crucible::ffi;
using namespace crucible::ffi::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct ScopedExactEnv {
  std::string prev;
  bool had = false;
  explicit ScopedExactEnv(const char* val) {
    if (const char* cur = std::getenv("CRUCIBLE_EXACT")) {
      had = true;
      prev = cur;
    }
    if (val) ::setenv("CRUCIBLE_EXACT", val, 1);
    else ::unsetenv("CRUCIBLE_EXACT");
  }
  ~ScopedExactEnv() {
    if (had) ::setenv("CRUCIBLE_EXACT", prev.c_str(), 1);
    else ::unsetenv("CRUCIBLE_EXACT");
  }
};

struct RunResult {
  std::vector<int> tokens;
  uint64_t opened_cached = 0;
  uint64_t done_cached = 0;
  size_t cache_bytes = 0;
  double restore_s = 0.0;
  double capture_s = 0.0;
  bool done = false;
};

static RunResult RunRequest(DeepseekV41Session& sess, uint64_t req_id, const OpenRequest& req, bool use_verify) {
  sess.SetDraftConfidenceForTest(0.0f);  // The synthetic confidence head is untrained: verify every draft.
  RunResult out;
  auto open_evs = sess.Open(req_id, req);
  for (const auto& ev : open_evs) {
    if (ev.kind == CRUCIBLE_EVENT_OPENED) out.opened_cached = ev.cached_tokens;
  }
  auto ingest = [&](const Events& evs) {
    for (const auto& ev : evs) {
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(ev.token);
      if (ev.kind == CRUCIBLE_EVENT_DONE) {
        out.done = true;
        out.done_cached = ev.cached_tokens;
        out.cache_bytes = ev.cache_bytes;
        out.restore_s = ev.restore_seconds;
        out.capture_s = ev.capture_seconds;
      }
    }
  };
  size_t cursor = static_cast<size_t>(out.opened_cached);
  int guard = 0;
  while (cursor < req.ids.size() && ++guard < 256) {
    ingest(sess.PrefillChunk(req_id, cursor));
  }
  CHECK(cursor == req.ids.size());
  guard = 0;
  while (!out.done && ++guard < 256) {
    ingest(use_verify ? sess.VerifyStep({req_id}) : sess.Step({req_id}));
  }
  CHECK(out.done);
  CHECK(out.opened_cached == out.done_cached);
  return out;
}

static void TestFlashPrefillPlanAndEligibility() {
  DeepseekV41Config flash;
  // Case 1: Turn 1 = 50,000 (decoder_window_valid = true), Turn 2 adds S = 25 (< 140).
  {
    const auto plan = ResolveDsv41PrefillPlan(flash, 50025, /*exact=*/false, /*full_logits=*/false,
                                              /*compute_logits=*/true, /*start_pos=*/50000,
                                              /*pending_decoder_begin=*/0, /*decoder_window_valid=*/true);
    CHECK(plan.begin == 0);
    CHECK(plan.last_route_limit == 1);
    CHECK(plan.CanAppend(50000, 0));
    CHECK(plan.Skip(50000, 25) == 0);
    CHECK(plan.RoutedRows(39, 25) == 1);
    CHECK(plan.RoutedRows(38, 25) == 25);

    const auto plan_nologits = ResolveDsv41PrefillPlan(flash, 50025, false, false, false, 50000, 0, true);
    CHECK(plan_nologits.begin == 0);
    CHECK(plan_nologits.last_route_limit == 0);
    CHECK(plan_nologits.RoutedRows(39, 25) == 0);

    CHECK(Dsv41SnapshotEligible(flash, 50000, false, true, true, 50025, false, true));
    CHECK(Dsv41SnapshotEligible(flash, 50000, false, true, false, 50025, false, false));
    // spec=0 snapshot (mtp_window_valid=false) cannot serve spec>0 when S=25 < W=128.
    CHECK(!Dsv41SnapshotEligible(flash, 50000, false, true, false, 50025, false, true));
    // spec=0 snapshot CAN serve spec>0 when S=128 >= W=128!
    CHECK(Dsv41SnapshotEligible(flash, 50000, false, true, false, 50128, false, true));
  }

  // Case 2: S == 140 and S == 500 (>= kTail = 140) -> fast prefill skips decoder on [pos, total - 140).
  for (int S : {140, 500}) {
    const int total = 50000 + S;
    const auto plan = ResolveDsv41PrefillPlan(flash, total, false, false, true, 50000, 0, true);
    CHECK(plan.begin == total - Dsv41PrefillPlan::kTail);
    CHECK(plan.begin >= 50000);
    CHECK(plan.CanAppend(50000, 0));
    CHECK(Dsv41SnapshotEligible(flash, 50000, false, true, true, size_t(total), false, true));
    CHECK(Dsv41SnapshotEligible(flash, 50000, false, false, false, size_t(total), false, true));
  }

  // Case 3: Encoder-only snapshot (decoder_window_valid = false) with S < 140 -> rejected!
  {
    const auto plan = ResolveDsv41PrefillPlan(flash, 50139, false, false, true, 50000, 0, false);
    CHECK(plan.begin == 50139 - Dsv41PrefillPlan::kTail);
    CHECK(!plan.CanAppend(50000, 0));
    CHECK(!Dsv41SnapshotEligible(flash, 50000, false, false, false, 50139, false, false));
    CHECK(!Dsv41SnapshotEligible(flash, 50000, false, false, false, 50139, false, true));
  }

  // Mid-prefill chunk with pending_decoder_begin > 0 must NOT drop plan.begin to 0!
  {
    const auto plan = ResolveDsv41PrefillPlan(flash, 500, false, false, false, 384, 360, true);
    CHECK(plan.begin == 360);
    CHECK(plan.CanAppend(384, 360));
  }

  // Case 4: Exact mode isolation & full-stack plan.
  {
    const auto plan = ResolveDsv41PrefillPlan(flash, 50025, true, false, true, 50000, 0, true);
    CHECK(plan.begin == 0);
    CHECK(plan.last_route_limit == std::numeric_limits<int>::max());
    CHECK(!Dsv41SnapshotEligible(flash, 50000, false, true, true, 50025, true, false));
    CHECK(!Dsv41SnapshotEligible(flash, 50000, true, true, true, 50025, false, false));
    CHECK(!Dsv41SnapshotEligible(flash, 50000, true, false, false, 50500, true, false));
    CHECK(Dsv41SnapshotEligible(flash, 50000, true, true, true, 50025, true, true));
    // Exact full match (snap_len == prompt_len) must leave >= 1 token to prefill!
    CHECK(!Dsv41SnapshotEligible(flash, 50000, true, true, true, 50000, true, false));
  }

  // Regression (review High #2): S == kTail (140) sub-chunk starting right at plan.begin == sub_off > 0
  // resets both decoder_contiguous_rows and mtp_contiguous_rows (and gates mtp_valid on dec_valid).
  {
    const auto plan = ResolveDsv41PrefillPlan(flash, 640, false, false, false, 500, 0, true);
    CHECK(plan.begin == 500);
    // First sub-chunk [500, 550): decoder restarts cold at 500, so only 50 contiguous rows (< W=128).
    const auto c1 = Dsv41AdvanceWindowContinuity(plan, /*sub_off=*/500, /*sub_n=*/50, /*W=*/128,
                                                 /*prev_dec_rows=*/128, /*prev_mtp_rows=*/128,
                                                 /*state_dec_valid=*/false, /*use_dspark=*/true,
                                                 /*need_dspark_kv=*/true, /*mtp_pos=*/550);
    CHECK(c1.decoder_rows == 50);
    CHECK(c1.mtp_rows == 50);
    CHECK(!c1.dec_valid);
    CHECK(!c1.mtp_valid);
    // Second sub-chunk [550, 640): accumulates 50 + 90 -> clamped to W=128; both decoder and MTP windows become valid!
    const auto c2 = Dsv41AdvanceWindowContinuity(plan, /*sub_off=*/550, /*sub_n=*/90, /*W=*/128,
                                                 c1.decoder_rows, c1.mtp_rows,
                                                 /*state_dec_valid=*/true, /*use_dspark=*/true,
                                                 /*need_dspark_kv=*/true, /*mtp_pos=*/640);
    CHECK(c2.decoder_rows == 128);
    CHECK(c2.mtp_rows == 128);
    CHECK(c2.dec_valid);
    CHECK(c2.mtp_valid);
    // Even if mtp_rows reached W, mtp_valid MUST stay false whenever state_dec_valid is false.
    const auto c_bad_dec = Dsv41AdvanceWindowContinuity(plan, /*sub_off=*/550, /*sub_n=*/90, /*W=*/128,
                                                        c1.decoder_rows, c1.mtp_rows,
                                                        /*state_dec_valid=*/false, /*use_dspark=*/true,
                                                        /*need_dspark_kv=*/true, /*mtp_pos=*/640);
    CHECK(!c_bad_dec.dec_valid);
    CHECK(!c_bad_dec.mtp_valid);
  }

  std::printf("  [OK] TestFlashPrefillPlanAndEligibility\n");
}

static void TestSnapshotCompactRoundTrip(const std::string& ckpt_dir) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);
  DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  HostDsparkWeights dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  DeepseekV41CpuModel model(std::move(hw), 256);
  DeepseekV41DsparkCpuModel dspark(model, std::move(dw));

  const int V = cfg.geom.vocab_size;
  std::vector<int> full_seq(32);
  for (size_t i = 0; i < full_seq.size(); ++i) full_seq[i] = static_cast<int>((i * 17 + 5) % (V - 4) + 3);

  size_t small_bytes = 0;
  size_t large_bytes = 0;
  // Test odd/even ratio=2 boundaries and pos < W, pos == W, pos > W ring wrap!
  for (int split : {1, 3, 6, 7, 13, 14, 21}) {
    // Cold reference run up to full_seq.
    DeepseekV41CpuState ref_st = model.CreateState();
    DeepseekV41DsparkCpuState ref_mtp = dspark.CreateState();
    std::vector<float> ref_taps;
    const std::vector<float> ref_logits = model.Forward(full_seq, ref_st, false, nullptr, &ref_taps, nullptr);
    dspark.UpdateKvFromTarget(ref_taps, static_cast<int>(full_seq.size()), ref_mtp);
    const auto ref_prop = dspark.ProposeBlock(full_seq.back(), ref_mtp, 5, 0.0f, true);

    // Prefix run up to split -> capture snapshot.
    DeepseekV41CpuState pre_st = model.CreateState();
    DeepseekV41DsparkCpuState pre_mtp = dspark.CreateState();
    std::vector<int> prefix(full_seq.begin(), full_seq.begin() + split);
    std::vector<float> pre_taps;
    (void)model.Forward(prefix, pre_st, false, nullptr, &pre_taps, nullptr);
    dspark.UpdateKvFromTarget(pre_taps, split, pre_mtp);

    Dsv41CpuStateView src_view(cfg, pre_st, &pre_mtp);
    const Dsv41PrefixSnapshot snap = Dsv41PrefixSnapshot::Capture(src_view, /*decoder_window_valid=*/true,
                                                                  /*mtp_window_valid=*/true, /*exact_mode=*/true);
    CHECK(snap.pos == split);
    CHECK(snap.mtp_pos == split);
    CHECK(snap.decoder_window_valid);
    CHECK(snap.mtp_window_valid);
    CHECK(snap.exact_mode);
    CHECK(snap.engram_history.size() == static_cast<size_t>(split));
    if (split == 3) small_bytes = snap.Bytes();
    if (split == 21) large_bytes = snap.Bytes();

    // Verify encoder-only snapshot is strictly smaller than full snapshot when layers > 0.
    const Dsv41PrefixSnapshot enc_snap = Dsv41PrefixSnapshot::Capture(src_view, false, false, false);
    CHECK(!enc_snap.decoder_window_valid);
    CHECK(!enc_snap.mtp_window_valid);
    CHECK(enc_snap.Bytes() < snap.Bytes());

    // Restore into a dirty state filled with sentinel values, then run suffix -> 0-ULP bit-exact!
    DeepseekV41CpuState dst_st = model.CreateState();
    DeepseekV41DsparkCpuState dst_mtp = dspark.CreateState();
    for (auto& v : dst_st.window_kv_cache) std::fill(v.begin(), v.end(), 1234.5f);
    for (auto& v : dst_st.compress_kv_cache) std::fill(v.begin(), v.end(), -999.0f);
    for (auto& v : dst_st.index_k_cache) std::fill(v.begin(), v.end(), 777.0f);
    for (auto& v : dst_st.comp_kv_state) std::fill(v.begin(), v.end(), 42.0f);
    for (auto& v : dst_st.comp_score_state) std::fill(v.begin(), v.end(), 42.0f);
    for (auto& v : dst_mtp.mtp_window_kv_cache) std::fill(v.begin(), v.end(), -555.0f);
    dst_st.pos = 99;
    dst_mtp.pos = 99;

    Dsv41CpuStateView dst_view(cfg, dst_st, &dst_mtp);
    snap.Restore(dst_view);
    CHECK(dst_st.pos == split);
    CHECK(dst_mtp.pos == split);
    CHECK(dst_st.decoder_window_valid);

    // Verify exact -INFINITY preservation in ratio=2 partial score state when split is odd.
    for (size_t s = 0; s < cfg.kv_source_layer_ids.size(); ++s) {
      const int r = cfg.CompressRatio(cfg.kv_source_layer_ids[s]);
      if (r > 1 && (split % r) != 0) {
        CHECK(std::memcmp(dst_st.comp_score_state[s].data(), pre_st.comp_score_state[s].data(),
                          pre_st.comp_score_state[s].size() * sizeof(float)) == 0);
      }
    }

    std::vector<int> suffix(full_seq.begin() + split, full_seq.end());
    std::vector<float> suf_taps;
    const std::vector<float> got_logits = model.Forward(suffix, dst_st, false, nullptr, &suf_taps, nullptr);
    dspark.UpdateKvFromTarget(suf_taps, static_cast<int>(suffix.size()), dst_mtp);
    const auto got_prop = dspark.ProposeBlock(full_seq.back(), dst_mtp, 5, 0.0f, true);

    CHECK(std::memcmp(got_logits.data(), ref_logits.data(), ref_logits.size() * sizeof(float)) == 0);
    CHECK(got_prop.draft_tokens == ref_prop.draft_tokens);
    CHECK(std::memcmp(got_prop.confidences.data(), ref_prop.confidences.data(),
                      ref_prop.confidences.size() * sizeof(float)) == 0);
  }
  CHECK(small_bytes > 0 && large_bytes > small_bytes);
  std::printf("  [OK] TestSnapshotCompactRoundTrip (pos=3: %zu B, pos=21: %zu B)\n", small_bytes, large_bytes);
}

// DSV41-03: a session with Engram layers refuses requests until the server installs the token map, and works after it.
static void TestOpenNeedsEngramTokenMap(const std::string& ckpt_dir) {
  LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 256;
  lc.prefill_rows = 8;
  DeepseekV41HostEngine eng(lc);
  SessionConfig sc;
  sc.slots = 1;
  EngramIdentityMapForTest() = false;
  auto sess = eng.CreateSession(sc);
  EngramIdentityMapForTest() = true;
  auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);
  OpenRequest req;
  req.ids = {5, 9, 13};
  req.max_tokens = 2;
  bool refused = false;
  try {
    (void)dsv.Open(1, req);
  } catch (const Failure& e) {
    refused = std::string(e.what()).find("no Engram token map") != std::string::npos;
  }
  CHECK(refused);
  CHECK(!sess->Poisoned());
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);
  std::vector<int> map(static_cast<size_t>(cfg.geom.vocab_size));
  for (size_t i = 0; i < map.size(); ++i) map[i] = int(i) % cfg.geom.engram_compressed_vocab_size;
  dsv.SetEngramTokenMap(map);
  CHECK(RunRequest(dsv, 2, req, false).tokens.size() == 2);
}

static void TestHostSessionScenarios(const std::string& ckpt_dir) {
  ScopedExactEnv exact_on("1");
  LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 256;
  lc.prefill_rows = 8;
  lc.mtp_window = 64;
  DeepseekV41HostEngine eng(lc);

  auto make_cold = [&](const OpenRequest& req, bool use_verify, const std::vector<int>* engram_map = nullptr) {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 0;
    auto cold = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<DeepseekV41Session&>(*cold);
    if (engram_map) dsv.SetEngramTokenMap(*engram_map);
    return RunRequest(dsv, 1, req, use_verify);
  };

  // 1. Multi-turn continuation (slot_resume=1 AND slot_resume=0) + branching + exact retry.
  for (bool slot_resume : {true, false}) {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 1024;
    sc.slot_resume = slot_resume;
    sc.cache_probation = false;
    auto sess = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);

    // Turn 1: prompt A (14 tokens, with shared_prefix=6 and cache_prefix=12) -> generates 6 tokens with DSpark!
    OpenRequest t1;
    t1.ids = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    t1.shared_prefix_tokens = 6;
    t1.cache_prefix_tokens = 12;
    t1.max_tokens = 6;
    t1.spec = 5;
    t1.default_stop = false;
    t1.temperature = 0.0;
    const auto r1 = RunRequest(dsv, 1, t1, /*use_verify=*/true);
    const auto ref1 = make_cold(t1, true);
    CHECK(r1.opened_cached == 0);
    CHECK(r1.tokens == ref1.tokens);
    CHECK(r1.cache_bytes > 0);

    // Turn 2: Turn 1 prompt + Turn 1 assistant output (first 5 forwarded tokens) + 4 new user tokens!
    OpenRequest t2 = t1;
    t2.ids.insert(t2.ids.end(), r1.tokens.begin(), r1.tokens.end() - 1);
    t2.ids.insert(t2.ids.end(), {59, 61, 67, 71});
    t2.cache_prefix_tokens = static_cast<int>(t2.ids.size() - 2);
    t2.max_tokens = 5;
    const auto r2 = RunRequest(dsv, 2, t2, true);
    const auto ref2 = make_cold(t2, true);
    // Must hit the end-of-Turn-1 snapshot (prompt + 5 forwarded assistant tokens = 19 tokens)!
    CHECK(r2.opened_cached == t1.ids.size() + r1.tokens.size() - 1);
    CHECK(r2.tokens == ref2.tokens);
    if (slot_resume) CHECK(r2.restore_s == 0.0);

    // Turn 3: Thinking-strip style follow-up diverging right after cache_prefix_tokens=12!
    OpenRequest t3 = t1;
    t3.ids.resize(12);
    t3.ids.insert(t3.ids.end(), {73, 79, 83, 89});
    t3.cache_prefix_tokens = 14;
    t3.max_tokens = 4;
    const auto r3 = RunRequest(dsv, 3, t3, true);
    const auto ref3 = make_cold(t3, true);
    CHECK(r3.opened_cached == 12);
    CHECK(r3.tokens == ref3.tokens);

    // Turn 4: Branch from shared_prefix_tokens=6 + different user prompt!
    OpenRequest t4 = t1;
    t4.ids.resize(6);
    t4.ids.insert(t4.ids.end(), {97, 101, 103, 107, 109});
    t4.cache_prefix_tokens = 9;
    t4.max_tokens = 4;
    const auto r4 = RunRequest(dsv, 4, t4, false);
    const auto ref4 = make_cold(t4, false);
    CHECK(r4.opened_cached == 6);
    CHECK(r4.tokens == ref4.tokens);

    // Turn 5: Return to Turn 2 conversation from host RAM cache after Turns 3 and 4 overwrote Slot 0!
    OpenRequest t5 = t2;
    t5.ids.insert(t5.ids.end(), r2.tokens.begin(), r2.tokens.end() - 1);
    t5.ids.insert(t5.ids.end(), {113, 127});
    t5.max_tokens = 4;
    const auto r5 = RunRequest(dsv, 5, t5, true);
    const auto ref5 = make_cold(t5, true);
    CHECK(r5.opened_cached == t2.ids.size() + r2.tokens.size() - 1);
    CHECK(r5.tokens == ref5.tokens);

    // Exact prompt retry of t1: leaves at least 1 token to prefill (cached_tokens <= P - 1).
    const auto r_retry = RunRequest(dsv, 6, t1, true);
    CHECK(r_retry.opened_cached > 0 && r_retry.opened_cached <= t1.ids.size() - 1);
    CHECK(r_retry.tokens == ref1.tokens);
  }

  // 2. cache_control (bypass, refresh), spec 0 <-> 5, exact/fast isolation, tenant isolation, SetEngramTokenMap,
  //    aborted mid-prefill Close() safety.
  {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 1024;
    sc.slot_resume = true;
    sc.cache_probation = false;
    auto sess = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);

    // Aborted mid-prefill Close() MUST NOT pollute cache or in-slot reuse!
    OpenRequest abort_req;
    abort_req.ids = {5, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    abort_req.max_tokens = 3;
    abort_req.default_stop = false;
    abort_req.cache_prefix_tokens = 10;
    (void)dsv.Open(10, abort_req);
    size_t cur = 0;
    (void)dsv.PrefillChunk(10, cur);  // partial chunk (8 of 12 tokens)
    CHECK(cur == 8);
    dsv.Close(10);

    OpenRequest after_abort = abort_req;
    after_abort.ids.push_back(52);
    const auto r_aa = RunRequest(dsv, 11, after_abort, false);
    CHECK(r_aa.opened_cached == 0);
    CHECK(r_aa.tokens == make_cold(after_abort, false).tokens);

    // cache_control="bypass": no hit, no save, invalidates in-slot resident.
    OpenRequest bypass_req = after_abort;
    bypass_req.ids.push_back(56);
    bypass_req.cache_control = "bypass";
    const auto r_byp = RunRequest(dsv, 12, bypass_req, false);
    CHECK(r_byp.opened_cached == 0);
    CHECK(r_byp.tokens == make_cold(bypass_req, false).tokens);

    // Follow-up extending bypass_req must NOT hit bypass_req's tokens (only hits after_abort's cached state!).
    OpenRequest after_byp = bypass_req;
    after_byp.cache_control = "auto";
    after_byp.ids.push_back(60);
    const auto r_ab = RunRequest(dsv, 13, after_byp, false);
    CHECK(r_ab.opened_cached < bypass_req.ids.size());
    CHECK(r_ab.tokens == make_cold(after_byp, false).tokens);

    // cache_control="refresh": skips lookup (cached_tokens == 0) but saves new state!
    OpenRequest ref_req = after_byp;
    ref_req.cache_control = "refresh";
    const auto r_ref = RunRequest(dsv, 14, ref_req, false);
    CHECK(r_ref.opened_cached == 0);
    CHECK(r_ref.tokens == make_cold(ref_req, false).tokens);

    // spec=0 -> spec=5 with S < W (W=8 in synthetic_ckpt) must NOT reuse non-MTP snapshot!
    // Next turn extending r_ref (which ran spec=0!) by 2 tokens (< W=8) with spec=5:
    OpenRequest s0_to_s5_short = ref_req;
    s0_to_s5_short.cache_control = "auto";
    s0_to_s5_short.spec = 5;
    s0_to_s5_short.ids.insert(s0_to_s5_short.ids.end(), {62, 64});
    const auto r_s5_short = RunRequest(dsv, 15, s0_to_s5_short, true);
    CHECK(r_s5_short.opened_cached == 0);
    CHECK(r_s5_short.tokens == make_cold(s0_to_s5_short, true).tokens);

    // spec=0 -> spec=5 with S >= W (add 10 tokens >= W=8) CAN reuse spec=0 snapshot and refill DSpark!
    OpenRequest s0_base;
    s0_base.ids = {9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
    s0_base.max_tokens = 2;
    s0_base.spec = 0;
    s0_base.default_stop = false;
    (void)RunRequest(dsv, 16, s0_base, false);

    OpenRequest s0_to_s5_long = s0_base;
    s0_to_s5_long.spec = 5;
    s0_to_s5_long.max_tokens = 5;
    s0_to_s5_long.ids.insert(s0_to_s5_long.ids.end(), {19, 20, 21, 22, 23, 24, 25, 26, 27, 28});
    const auto r_s5_long = RunRequest(dsv, 17, s0_to_s5_long, true);
    CHECK(r_s5_long.opened_cached >= s0_base.ids.size());
    CHECK(r_s5_long.tokens == make_cold(s0_to_s5_long, true).tokens);

    // spec=5 -> spec=0 CAN reuse MTP-valid snapshot!
    OpenRequest s5_to_s0 = s0_to_s5_long;
    s5_to_s0.spec = 0;
    s5_to_s0.ids.push_back(29);
    const auto r_s0 = RunRequest(dsv, 18, s5_to_s0, false);
    CHECK(r_s0.opened_cached >= s0_to_s5_long.ids.size());
    CHECK(r_s0.tokens == make_cold(s5_to_s0, false).tokens);

    // Exact vs fast mode isolation!
    {
      ScopedExactEnv fast_env("0");
      OpenRequest fast_req = s0_to_s5_long;
      fast_req.ids.push_back(30);
      const auto r_fast = RunRequest(dsv, 19, fast_req, true);
      CHECK(r_fast.opened_cached == 0);
    }

    // Tenant isolation!
    {
      OpenRequest tenant_req = s0_to_s5_long;
      tenant_req.ids.push_back(31);
      tenant_req.tenant[0] = 0xAB;
      const auto r_ten = RunRequest(dsv, 20, tenant_req, true);
      CHECK(r_ten.opened_cached == 0);
      OpenRequest tenant_req2 = tenant_req;
      tenant_req2.ids.push_back(32);
      const auto r_ten2 = RunRequest(dsv, 21, tenant_req2, true);
      CHECK(r_ten2.opened_cached >= tenant_req.ids.size());
      CHECK(r_ten2.tokens == make_cold(tenant_req2, true).tokens);
    }

    // SetEngramTokenMap invalidation!
    {
      const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);
      std::vector<int> new_map(static_cast<size_t>(cfg.geom.vocab_size));
      for (size_t i = 0; i < new_map.size(); ++i) {
        new_map[i] = static_cast<int>((i * 5 + 3) % static_cast<size_t>(cfg.geom.engram_compressed_vocab_size));
      }
      dsv.SetEngramTokenMap(new_map);
      OpenRequest after_map = s0_to_s5_long;
      after_map.ids.push_back(33);
      const auto r_map = RunRequest(dsv, 22, after_map, true);
      CHECK(r_map.opened_cached == 0);
      CHECK(r_map.tokens == make_cold(after_map, true, &new_map).tokens);
    }
  }

  // 3. host_reserve_mib clamping & tiny cache budget eviction.
  {
    SessionConfig sc_tight_host;
    sc_tight_host.slots = 1;
    sc_tight_host.cache_mib = 32;
    sc_tight_host.host_reserve_mib = 131072;  // 128 GiB > host RAM -> refuses host cache saves cleanly
    sc_tight_host.slot_resume = false;
    auto sess = eng.CreateSession(sc_tight_host);
    auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);
    OpenRequest req;
    req.ids = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    req.max_tokens = 3;
    req.default_stop = false;
    const auto r1 = RunRequest(dsv, 1, req, false);
    CHECK(r1.cache_bytes == 0);
    req.ids.push_back(41);
    const auto r2 = RunRequest(dsv, 2, req, false);
    CHECK(r2.opened_cached == 0);
    CHECK(r2.cache_bytes == 0);
  }

  {
    // Tiny budget (1 MiB) with many distinct sequences exercises eviction without exceeding budget.
    SessionConfig sc_evict;
    sc_evict.slots = 1;
    sc_evict.cache_mib = 1;
    sc_evict.host_reserve_mib = 1024;
    sc_evict.slot_resume = false;
    sc_evict.cache_probation = false;
    auto sess = eng.CreateSession(sc_evict);
    auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);
    for (int i = 0; i < 40; ++i) {
      OpenRequest req;
      req.ids.resize(48);
      for (size_t j = 0; j < req.ids.size(); ++j) req.ids[j] = 3 + ((i * 31 + static_cast<int>(j) * 7) % 100);
      req.max_tokens = 2;
      req.default_stop = false;
      const auto r = RunRequest(dsv, static_cast<uint64_t>(i + 1), req, false);
      CHECK(r.cache_bytes <= (1u << 20));
    }
  }

  std::printf("  [OK] TestHostSessionScenarios\n");
}

static void TestServeProtocolTelemetry(const std::string& ckpt_dir) {
  ScopedExactEnv exact_on("1");
  std::vector<std::string> lines;
  ServeConfig sc;
  sc.checkpoint = ckpt_dir;
  sc.args = {"--ctx", "256", "--streams", "1", "--prefill", "16",
             "--conversation-cache-mib", "32", "--host-reserve-mib", "1024",
             "--cache-probation", "0", "--cache-idle-minutes", "15",
             "--slot-resume", "0", "--slot-checkpoints", "0"};
  DeepseekV41HostServe srv(sc, [&](std::string_view l) { lines.emplace_back(l); });
  CHECK(!lines.empty() && lines[0].find("\"event\":\"ready\"") != std::string::npos);

  auto send = [&](const std::string& cmd) -> std::vector<std::string> {
    const size_t before = lines.size();
    (void)srv.Command(cmd);
    return std::vector<std::string>(lines.begin() + static_cast<ptrdiff_t>(before), lines.end());
  };

  // Turn 1: cache miss, saves prefix & end-of-turn.
  const std::string t1_ids = "[5,7,11,13,17,19,23,29,31,37]";
  auto o1 = send(R"({"op":"open","request_id":1,"request":{"ids":)" + t1_ids +
                 R"(,"max_tokens":3,"default_stop":false,"temperature":0.0,"cache_prefix_tokens":8}})");
  CHECK(!o1.empty() && o1[0].find("\"cached_tokens\":0") != std::string::npos);
  (void)send(R"({"op":"prefill","request_id":1})");
  (void)send(R"({"op":"step","request_ids":[1]})");
  auto d1 = send(R"({"op":"step","request_ids":[1]})");
  bool saw_done1 = false;
  for (const auto& l : d1) {
    if (l.find("\"event\":\"done\"") != std::string::npos) {
      saw_done1 = true;
      CHECK(l.find("\"cache_hit\":false") != std::string::npos);
      CHECK(l.find("\"cached_tokens\":0") != std::string::npos);
      CHECK(l.find("\"prefill_tokens\":10") != std::string::npos);
      CHECK(l.find("\"cache_bytes\":") != std::string::npos);
      CHECK(l.find("\"restore_seconds\":") != std::string::npos);
      CHECK(l.find("\"capture_seconds\":") != std::string::npos);
    }
  }
  CHECK(saw_done1);

  // Turn 2: extends Turn 1 prompt (10 tokens + 4 new = 14 tokens) -> cache hit of >= 10 tokens!
  auto o2 = send(R"({"op":"open","request_id":2,"request":{"ids":[5,7,11,13,17,19,23,29,31,37,41,43,47,53],)"
                 R"("max_tokens":1,"default_stop":false,"temperature":0.0}})");
  CHECK(!o2.empty() && o2[0].find("\"cached_tokens\":10") != std::string::npos);
  auto d2 = send(R"({"op":"prefill","request_id":2})");
  bool saw_done2 = false;
  for (const auto& l : d2) {
    if (l.find("\"event\":\"done\"") != std::string::npos) {
      saw_done2 = true;
      CHECK(l.find("\"cache_hit\":true") != std::string::npos);
      CHECK(l.find("\"cached_tokens\":10") != std::string::npos);
      CHECK(l.find("\"prefill_tokens\":4") != std::string::npos);
      CHECK(l.find("\"cache_bytes\":") != std::string::npos);
      CHECK(l.find("\"restore_seconds\":") != std::string::npos);
      CHECK(l.find("\"capture_seconds\":") != std::string::npos);
    }
  }
  CHECK(saw_done2);

  // Invalid tenant must fail closed cleanly (recoverable open error).
  auto bad_ten = send(R"({"op":"open","request_id":3,"request":{"ids":[5,7],"max_tokens":1,"tenant":"not-hex"}})");
  CHECK(!bad_ten.empty() && bad_ten[0].find("\"event\":\"error\"") != std::string::npos &&
        bad_ten[0].find("\"recoverable\":true") != std::string::npos);

  // Distinct valid 64-hex tenant must NOT hit local tenant's cache!
  const std::string ten_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  auto o3 = send(R"({"op":"open","request_id":4,"request":{"ids":[5,7,11,13,17,19,23,29,31,37,41,43,47,53],)"
                 R"("max_tokens":1,"default_stop":false,"temperature":0.0,"tenant":")" + ten_hex + R"("}})");
  CHECK(!o3.empty() && o3[0].find("\"cached_tokens\":0") != std::string::npos);
  (void)send(R"({"op":"close","request_id":4})");

  (void)send(R"({"op":"shutdown"})");
  CHECK(srv.Finish() == 0);
  std::printf("  [OK] TestServeProtocolTelemetry\n");
}

static void TestRandomizedPropertyFuzz(const std::string& ckpt_dir) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);
  LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 192;
  lc.prefill_rows = 6;
  lc.mtp_window = 64;
  DeepseekV41HostEngine eng(lc);

  SessionConfig sc_cached;
  sc_cached.slots = 2;
  sc_cached.cache_mib = 16;
  sc_cached.host_reserve_mib = 1024;
  sc_cached.slot_resume = true;
  sc_cached.cache_probation = true;
  auto cached_sess = eng.CreateSession(sc_cached);
  auto& cached = dynamic_cast<DeepseekV41Session&>(*cached_sess);

  std::mt19937 rng(20261216u);
  const int V = cfg.geom.vocab_size;
  auto rand_tok = [&]() -> int { return 3 + static_cast<int>(rng() % static_cast<uint32_t>(V - 4)); };
  auto rand_vec = [&](size_t n) {
    std::vector<int> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rand_tok();
    return v;
  };

  std::vector<int> cur_map;
  bool custom_map = false;
  std::vector<std::vector<int>> branches;
  branches.push_back(rand_vec(12));
  branches.push_back(rand_vec(16));

  int cache_hits = 0;
  int total_checked = 0;
  uint64_t next_id = 1;

  for (int iter = 0; iter < 220; ++iter) {
    // Occasionally flip CRUCIBLE_EXACT and occasionally rotate engram_token_map.
    const bool exact = (rng() % 5) != 0;  // 80% exact, 20% fast
    ScopedExactEnv exact_env(exact ? "1" : "0");

    if (iter == 90 || iter == 170) {
      cur_map.resize(static_cast<size_t>(V));
      for (int i = 0; i < V; ++i) {
        cur_map[static_cast<size_t>(i)] =
            static_cast<int>((static_cast<uint32_t>(i) * (iter == 90 ? 3u : 11u) + 7u) %
                             static_cast<uint32_t>(cfg.geom.engram_compressed_vocab_size));
      }
      custom_map = true;
      cached.SetEngramTokenMap(cur_map);
    }

    OpenRequest req;
    const uint32_t mode = rng() % 10;
    if (mode < 5 && !branches.empty()) {
      // Extend an existing branch by 1..14 tokens (exercises S < W, S == W, S > W).
      const auto& base = branches[rng() % branches.size()];
      const size_t add = 1 + (rng() % 14);
      req.ids = base;
      auto suf = rand_vec(add);
      req.ids.insert(req.ids.end(), suf.begin(), suf.end());
      if (req.ids.size() > 140) req.ids.resize(140);
      if (base.size() > 4 && (rng() % 2) == 0) req.shared_prefix_tokens = static_cast<int>(base.size() / 2);
      if (req.ids.size() > 3 && (rng() % 2) == 0) req.cache_prefix_tokens = static_cast<int>(req.ids.size() - 2);
    } else if (mode < 7 && !branches.empty()) {
      // Branch from a prefix cut of an existing branch.
      const auto& base = branches[rng() % branches.size()];
      const size_t cut = std::max<size_t>(1, rng() % base.size());
      req.ids.assign(base.begin(), base.begin() + static_cast<ptrdiff_t>(cut));
      auto suf = rand_vec(1 + (rng() % 10));
      req.ids.insert(req.ids.end(), suf.begin(), suf.end());
      if (req.ids.size() > 140) req.ids.resize(140);
      req.shared_prefix_tokens = static_cast<int>(cut);
    } else if (mode == 7 && !branches.empty()) {
      // Exact retry of an existing branch.
      req.ids = branches[rng() % branches.size()];
    } else {
      // Fresh unrelated prompt.
      req.ids = rand_vec(4 + (rng() % 20));
    }

    const uint32_t cc = rng() % 10;
    req.cache_control = (cc == 0) ? "bypass" : (cc == 1 ? "refresh" : "auto");
    req.spec = (rng() % 2 == 0) ? 5 : 0;
    req.max_tokens = 1 + static_cast<int>(rng() % 6);
    req.default_stop = false;
    req.temperature = (rng() % 3 == 0) ? 0.6 : 0.0;
    req.top_k = 8;
    req.seed = 1000u + static_cast<uint64_t>(iter);
    if ((rng() % 6) == 0) req.tenant[0] = 0x5A;

    const uint64_t rid = next_id++;
    const uint32_t abort_roll = rng() % 10;
    if (abort_roll == 0 && req.ids.size() > 6) {
      // Mid-prefill Close() abort!
      auto oe = cached.Open(rid, req);
      size_t cur = oe.empty() ? 0 : static_cast<size_t>(oe[0].cached_tokens);
      if (cur < req.ids.size()) (void)cached.PrefillChunk(rid, cur);
      cached.Close(rid);
      continue;
    }

    const bool use_verify = (req.spec > 0);
    const RunResult got = RunRequest(cached, rid, req, use_verify);
    CHECK(got.opened_cached < req.ids.size());
    if (got.opened_cached > 0) ++cache_hits;

    // Compare against completely fresh cold session!
    SessionConfig sc_cold;
    sc_cold.slots = 1;
    sc_cold.cache_mib = 0;
    auto cold_sess = eng.CreateSession(sc_cold);
    auto& cold = dynamic_cast<DeepseekV41Session&>(*cold_sess);
    if (custom_map) cold.SetEngramTokenMap(cur_map);
    const RunResult ref = RunRequest(cold, 1, req, use_verify);

    if (got.tokens != ref.tokens) {
      std::fprintf(stderr, "FAIL fuzz iter=%d cached=%llu prompt=%zu spec=%d exact=%d cc=%s\n", iter,
                   static_cast<unsigned long long>(got.opened_cached), req.ids.size(), req.spec, exact ? 1 : 0,
                   req.cache_control.c_str());
      ++g_failures;
      break;
    }
    ++total_checked;

    // Save completed conversation history (prompt + forwarded output tokens) into branch pool.
    if (req.cache_control != "bypass" && branches.size() < 24) {
      std::vector<int> full = req.ids;
      if (got.tokens.size() > 1) full.insert(full.end(), got.tokens.begin(), got.tokens.end() - 1);
      if (full.size() <= 120) branches.push_back(std::move(full));
    } else if (req.cache_control != "bypass" && !branches.empty()) {
      std::vector<int> full = req.ids;
      if (got.tokens.size() > 1) full.insert(full.end(), got.tokens.begin(), got.tokens.end() - 1);
      if (full.size() <= 120) branches[rng() % branches.size()] = std::move(full);
    }
  }

  CHECK(total_checked >= 180);
  CHECK(cache_hits >= 30);
  std::printf("  [OK] TestRandomizedPropertyFuzz (%d verified runs, %d cache hits)\n", total_checked, cache_hits);
}

static void TestThinkMoePrefixCacheIsolation(const std::string& ckpt_dir) {
  ScopedExactEnv exact_on("1");
  LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 128;
  lc.prefill_rows = 8;
  lc.mtp_window = 32;
  DeepseekV41HostEngine eng(lc);

  SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 32;
  sc.host_reserve_mib = 1024;  // the 8 GiB default refuses captures on a host with less free memory
  auto sess = eng.CreateSession(sc);
  auto& dsv = dynamic_cast<DeepseekV41Session&>(*sess);

  const std::vector<int> prompt = {5, 11, 19, 23, 29, 31, 37, 41};
  OpenRequest r_stock;
  r_stock.ids = prompt;
  r_stock.max_tokens = 4;
  r_stock.default_stop = false;
  r_stock.temperature = 0.0;
  r_stock.spec = 5;
  r_stock.cache_prefix_tokens = 6;

  OpenRequest r_k4 = r_stock;
  r_k4.phases.in_thinking = true;
  r_k4.phases.think_end_id = 250;
  r_k4.phases.think_moe_top_k = 4;
  r_k4.phases.think_moe_alpha_norm = false;

  OpenRequest r_k4a = r_k4;
  r_k4a.phases.think_moe_alpha_norm = true;

  // Populate stock cache, then verify routed k=4 and k=4+alpha do NOT hit stock cache (tenant isolation).
  const RunResult stock1 = RunRequest(dsv, 1, r_stock, true);
  CHECK(stock1.opened_cached == 0);
  const RunResult k4_1 = RunRequest(dsv, 2, r_k4, true);
  CHECK(k4_1.opened_cached == 0);
  const RunResult k4a_1 = RunRequest(dsv, 3, r_k4a, true);
  CHECK(k4a_1.opened_cached == 0);

  // Follow-up extending k4's prompt with SAME routing parameters hits the prompt-prefix snapshot at pos=6, NOT a
  // generated tail, and matches a fresh cold run bit-for-bit!
  OpenRequest r_k4_branch = r_k4;
  r_k4_branch.ids.push_back(k4_1.tokens[0]);
  r_k4_branch.ids.push_back(k4_1.tokens[1]);
  const RunResult k4_branch = RunRequest(dsv, 4, r_k4_branch, true);
  CHECK(k4_branch.opened_cached == prompt.size());

  SessionConfig sc_cold;
  sc_cold.slots = 1;
  sc_cold.cache_mib = 0;
  auto cold_sess = eng.CreateSession(sc_cold);
  auto& cold = dynamic_cast<DeepseekV41Session&>(*cold_sess);
  const RunResult k4_branch_cold = RunRequest(cold, 1, r_k4_branch, true);
  CHECK(k4_branch.tokens == k4_branch_cold.tokens);
  std::printf("  [OK] TestThinkMoePrefixCacheIsolation\n");
}

int main() {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_pcache_" + std::to_string(::getpid()));
  fs::remove_all(base);

  TestFlashPrefillPlanAndEligibility();

  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = false;
  opt.include_dspark = true;
  opt.include_engram = true;
  test_util::BuildSyntheticCheckpoint(base, opt);

  TestSnapshotCompactRoundTrip(base.string());
  TestOpenNeedsEngramTokenMap(base.string());
  TestHostSessionScenarios(base.string());
  TestServeProtocolTelemetry(base.string());
  TestThinkMoePrefixCacheIsolation(base.string());
  TestRandomizedPropertyFuzz(base.string());

  fs::remove_all(base);
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_prefix_cache_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_prefix_cache_test: ALL PASS\n");
  return 0;
}
