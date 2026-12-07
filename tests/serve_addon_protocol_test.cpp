// Unit tests for live AddonPipeline wiring into engine/serve/ (protocol + BatchSession).
// Covers:
//   - ServeRequest parsing of ablate, ablate_id, loop_passes (0..8), loop_id, lora_ids, steer_ids
//   - 100% backwards compatibility with existing "ablate": 1 JSON and AblatedTenant / LoopedTenant
//   - Tenant isolation across stock, ablated, looped T=2..8, combined, named, LoRA, steer, and YaRN
//   - BatchSession per-slot AddonSet tracking, SetStreamAddons hook, recoverable refusal on stock engines
//   - Resident tail isolation when addons change on a slot
//   - Mixed-batch Step and VerifyStep micro-bucketing via PlanAddonBuckets (strict and masked modes)
#include "batch_mock_engine.h"
#include "../engine/runtime/loop_request.h"
#include "../engine/serve/batched_serve_protocol.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace crucible;

struct AddonAwareMock : MockEngine {
  std::map<int, AddonSet> stream_addons;
  std::map<int, bool> stream_ablate;
  std::map<int, RopeMode> stream_rope;
  std::vector<std::vector<int>> batch_calls_slots;
  std::vector<std::vector<int>> verify_calls_slots;
  int reset_calls = 0;

  void Reset() {
    ++reset_calls;
    MockEngine::Reset();
  }
  void SetStreamAddons(int stream, const AddonSet& addons) { stream_addons[stream] = addons; }
  void SetStreamAblate(int stream, bool on) { stream_ablate[stream] = on; }
  void SetStreamRope(int stream, RopeMode mode) { stream_rope[stream] = mode; }

  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    batch_calls_slots.push_back(slots);
    return MockEngine::ForwardBatch(ids, slots);
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
    std::vector<int> s;
    for (const auto& sp : spans) s.push_back(sp.stream);
    verify_calls_slots.push_back(std::move(s));
    return MockEngine::ForwardVerifySpans(spans);
  }
};

struct AddonOnlyMock : MockEngine {
  std::map<int, AddonSet> stream_addons;
  void SetStreamAddons(int stream, const AddonSet& addons) { stream_addons[stream] = addons; }
};

void ExpectRejected(const std::string& line, const char* needle) {
  try {
    (void)ParseServeRequest(line, 64);
    assert(false);
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find(needle) != std::string::npos);
  }
}

void TestServeProtocolAddonParsingAndTenants() {
  unsetenv("CRUCIBLE_ABLATE_MODE");
  unsetenv("CRUCIBLE_ROPE_MODE");

  // 1. Stock request leaves addons stock and base tenant unmodified.
  const auto stock = ParseServeRequest(R"({"ids":[1,2],"max_tokens":2})", 64);
  assert(stock.addons.IsStock());
  assert(stock.ablate == 0 && stock.loop_passes == 0);
  assert(stock.tenant == kLocalTenant);

  // 2. Backwards-compatible "ablate": 1 still requires CRUCIBLE_ABLATE_MODE=request.
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"ablate":1})", "CRUCIBLE_ABLATE_MODE=request");
  assert(ParseServeRequest(R"({"ids":[1],"max_tokens":1,"ablate":0})", 64).addons.IsStock());

  setenv("CRUCIBLE_ABLATE_MODE", "request", 1);

  const auto abl_default = ParseServeRequest(R"({"ids":[1],"max_tokens":1,"ablate":1})", 64);
  assert(abl_default.ablate == 1 && abl_default.loop_passes == 0);
  assert(abl_default.addons.ablate() && abl_default.addons.ablate_id().empty());
  // Bit-for-bit identical to AblatedTenant.
  assert(abl_default.tenant == AblatedTenant(kLocalTenant));
  assert(abl_default.tenant == DeriveAddonTenant(kLocalTenant, abl_default.addons));

  // 3. Looped T=1..8 parsing and exact tenant isolation.
  std::set<StateTenant> tenants;
  tenants.insert(stock.tenant);
  tenants.insert(abl_default.tenant);

  for (int t = 1; t <= 8; ++t) {
    const std::string line = R"({"ids":[1,2],"max_tokens":2,"loop_passes":)" + std::to_string(t) + "}";
    const auto loop_req = ParseServeRequest(line, 64);
    assert(loop_req.loop_passes == t && loop_req.ablate == 0);
    assert(loop_req.addons.loop_passes() == t && !loop_req.addons.ablate());
    assert(loop_req.tenant == DeriveAddonTenant(kLocalTenant, loop_req.addons));
    assert(tenants.insert(loop_req.tenant).second);

    // Combined looped + ablated request isolates from both plain loop and plain ablate.
    const std::string both_line =
        R"({"ids":[1,2],"max_tokens":2,"ablate":1,"loop_passes":)" + std::to_string(t) + "}";
    const auto both_req = ParseServeRequest(both_line, 64);
    assert(both_req.ablate == 1 && both_req.loop_passes == t);
    assert(both_req.addons.ablate() && both_req.addons.loop_passes() == t);
    assert(both_req.tenant == DeriveAddonTenant(kLocalTenant, both_req.addons));
    assert(tenants.insert(both_req.tenant).second);
  }

  // 4. Optional named ablate_id, loop_id, lora_ids, steer_ids (order-independent canonicalization).
  const auto full_a = ParseServeRequest(
      R"({"ids":[1,2],"max_tokens":2,"ablate":1,"ablate_id":"heretic-4.05","loop_passes":4,"loop_id":"loop-v2",)"
      R"("lora_ids":["math","coding","math"],"steer_ids":["concise","calm"]})",
      64);
  const auto full_b = ParseServeRequest(
      R"({"ids":[1,2],"max_tokens":2,"steer_ids":["calm","concise"],"lora_ids":["coding","math"],)"
      R"("loop_id":"loop-v2","loop_passes":4,"ablate_id":"heretic-4.05","ablate":1})",
      64);
  assert(full_a.addons == full_b.addons);
  assert(full_a.tenant == full_b.tenant);
  assert(full_a.addons.ablate_id() == "heretic-4.05");
  assert(full_a.addons.loop_id() == "loop-v2");
  assert((full_a.addons.lora_ids() == std::vector<std::string>{"coding", "math"}));
  assert((full_a.addons.steer_ids() == std::vector<std::string>{"calm", "concise"}));
  assert(tenants.insert(full_a.tenant).second);

  // 5. Batch command open / stage preserves addons and derived tenant.
  const auto open_cmd = ParseBatchCommand(
      R"({"op":"open","request_id":9,"request":{"ids":[1,2],"max_tokens":2,"spec":0,"ablate":1,"loop_passes":3}})",
      64);
  assert(open_cmd.request.has_value());
  assert(open_cmd.request->addons.ablate() && open_cmd.request->addons.loop_passes() == 3);
  assert(open_cmd.request->tenant == DeriveAddonTenant(kLocalTenant, open_cmd.request->addons));

  // 6. Named base tenant + addons derives in deterministic order regardless of field order.
  const std::string hex(64, 'c');
  const auto t_a = ParseServeRequest(
      R"({"ids":[1],"max_tokens":1,"loop_passes":4,"ablate":1,"tenant":")" + hex + "\"}", 64);
  const auto t_b = ParseServeRequest(
      R"({"ids":[1],"max_tokens":1,"tenant":")" + hex + R"(","ablate":1,"loop_passes":4})", 64);
  assert(t_a.tenant == t_b.tenant);
  assert(t_a.tenant != ParseServeRequest(R"({"ids":[1],"max_tokens":1,"tenant":")" + hex + "\"}", 64).tenant);

  // 7. Validation errors raise std::runtime_error.
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"loop_passes":-1})", "loop_passes");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"loop_passes":9})", "loop_passes");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"loop_id":"loop-v2"})", "loop_id");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"ablate_id":"heretic"})", "ablate_id");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"lora_ids":["bad|id"]})", "lora_ids");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"steer_ids":[""]})", "steer_ids");
  ExpectRejected(R"({"ids":[1],"max_tokens":1,"loop_passes":2,"loop_passes":3})", "duplicate");

  // 8. RequestAddons validation (MEDIUM-3): invalid ablate/loop_passes and modified legacy fields on non-stock requests.
  {
    ServeRequest bad_abl_high;
    bad_abl_high.ablate = 2;
    bool threw = false;
    try { (void)RequestAddons(bad_abl_high); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    ServeRequest bad_abl_neg;
    bad_abl_neg.ablate = -1;
    threw = false;
    try { (void)RequestAddons(bad_abl_neg); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    ServeRequest mut_loop = abl_default;
    mut_loop.loop_passes = 2;  // disagrees with non-stock abl_default.addons (loop_passes == 0)
    threw = false;
    try { (void)RequestAddons(mut_loop); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    ServeRequest mut_abl_off = abl_default;
    mut_abl_off.ablate = 0;  // disagrees with non-stock abl_default.addons (ablate == true)
    threw = false;
    try { (void)RequestAddons(mut_abl_off); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    ServeRequest mut_abl_bad = abl_default;
    mut_abl_bad.ablate = 2;
    threw = false;
    try { (void)RequestAddons(mut_abl_bad); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
  }

  unsetenv("CRUCIBLE_ABLATE_MODE");
}

void TestBatchSessionAddonIsolationAndBucketing() {
  setenv("CRUCIBLE_ABLATE_MODE", "request", 1);

  // 1. Plain MockEngine (no SetStreamAddons/SetStreamAblate/SetStreamLoop) refuses addons recoverably.
  {
    MockEngine plain_engine;
    BatchSession<MockEngine> session(plain_engine, 2);
    auto looped = ParseServeRequest(R"({"ids":[1,2],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
    bool refused = false;
    try {
      session.Open(1, looped);
    } catch (const RecoverableOpenError&) {
      refused = true;
    }
    assert(refused);
    assert(!session.Poisoned());
    assert(session.Active() == 0);

    // Stock request still opens cleanly after recoverable refusal.
    session.Open(2, Request(5, 2));
    assert(session.Active() == 1);
  }

  // 2. AddonAwareMock binds per-slot AddonSet, calls SetStreamAddons, and micro-buckets mixed Step().
  {
    AddonAwareMock engine;
    BatchSession<AddonAwareMock> session(engine, 4);

    auto r_stock_a = ParseServeRequest(R"({"ids":[1],"max_tokens":3,"spec":0})", 64);
    auto r_loop4 = ParseServeRequest(R"({"ids":[2],"max_tokens":3,"spec":0,"loop_passes":4})", 64);
    auto r_ablate = ParseServeRequest(R"({"ids":[3],"max_tokens":3,"spec":0,"ablate":1})", 64);
    auto r_stock_b = ParseServeRequest(R"({"ids":[4],"max_tokens":3,"spec":0})", 64);

    // Open with deferred=true so we exercise Prefill() + Step() + VerifyStep() explicitly.
    session.Open(10, r_stock_a, true);
    const int s_stock_a = engine.selected;
    session.Open(20, r_loop4, true);
    const int s_loop4 = engine.selected;
    session.Open(30, r_ablate, true);
    const int s_ablate = engine.selected;
    session.Open(40, r_stock_b, true);
    const int s_stock_b = engine.selected;

    assert(session.SlotAddons(s_stock_a).IsStock());
    assert(session.SlotAddons(s_loop4).loop_passes() == 4);
    assert(session.SlotAddons(s_ablate).ablate() && session.SlotAddons(s_ablate).loop_passes() == 0);
    assert(session.SlotAddons(s_stock_b).IsStock());

    assert(engine.stream_addons.at(s_loop4).loop_passes() == 4);
    assert(engine.stream_addons.at(s_ablate).ablate());
    assert(engine.stream_ablate.at(s_ablate));
    assert(!engine.stream_ablate.at(s_stock_a));

    // Default on engine with SetStreamAblate enables masked ablate sharing with stock (MEDIUM-1).
    assert(session.AddonBucketOptions().allow_masked_ablate_with_stock);

    // Default on engine without SetStreamAblate keeps strict separation.
    {
      AddonOnlyMock addon_only;
      BatchSession<AddonOnlyMock> strict_session(addon_only, 2);
      assert(!strict_session.AddonBucketOptions().allow_masked_ablate_with_stock);
    }

    // LOW-3: negative max_rows_per_bucket is rejected immediately without mutating options or poisoning.
    {
      const auto saved_opts = session.AddonBucketOptions();
      BucketPlannerOptions bad_opts;
      bad_opts.max_rows_per_bucket = -1;
      bool rejected = false;
      try {
        session.SetAddonBucketOptions(bad_opts);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      assert(rejected);
      assert(!session.Poisoned());
      assert(session.AddonBucketOptions().max_rows_per_bucket == saved_opts.max_rows_per_bucket);
    }

    // Strict mode separates stock, ablate, and loop4 into 3 buckets, with exact derived tenants.
    BucketPlannerOptions strict_opts;
    strict_opts.max_rows_per_bucket = kMaxRows;
    strict_opts.allow_masked_ablate_with_stock = false;
    const auto strict_buckets = session.PlanStepBuckets({10, 20, 30, 40}, strict_opts);
    assert(strict_buckets.size() == 3);
    assert(strict_buckets[0].stock_fast_path && strict_buckets[0].slot_ids.size() == 2);
    assert(strict_buckets[0].derived_tenants[0] == r_stock_a.tenant);
    assert(!strict_buckets[1].stock_fast_path && strict_buckets[1].ablate_row_mask == 1ULL);
    assert(strict_buckets[1].derived_tenants[0] == r_ablate.tenant);
    assert(!strict_buckets[2].stock_fast_path && strict_buckets[2].loop_passes == 4);
    assert(strict_buckets[2].derived_tenants[0] == r_loop4.tenant);

    // Default masked ablate sharing merges stock + plain ablate, while loop4 stays isolated.
    const auto masked_buckets = session.PlanStepBuckets({10, 20, 30, 40});
    assert(masked_buckets.size() == 2);
    assert(masked_buckets[0].slot_ids.size() == 3 && masked_buckets[0].loop_passes == 0);
    assert(masked_buckets[1].slot_ids.size() == 1 && masked_buckets[1].loop_passes == 4);

    // Run prefill on all 4 requests so they are ready for decode Step().
    session.Prefill(10);
    session.Prefill(20);
    session.Prefill(30);
    session.Prefill(40);

    // Explicit strict mode splits Step() into 3 separate ForwardBatch calls and preserves caller order.
    session.SetAddonBucketOptions(strict_opts);
    engine.batch_calls_slots.clear();
    const auto step_events = session.Step({20, 10, 30, 40});
    assert(engine.batch_calls_slots.size() == 3);
    // Bucket 0: stock slots only.
    assert(engine.batch_calls_slots[0].size() == 2);
    for (int s : engine.batch_calls_slots[0]) assert(session.SlotAddons(s).IsStock());
    // Bucket 1: ablate slot only.
    assert(engine.batch_calls_slots[1] == std::vector<int>{s_ablate});
    // Bucket 2: loop4 slot only.
    assert(engine.batch_calls_slots[2] == std::vector<int>{s_loop4});
    // Events preserve caller order: 20, 10, 30, 40.
    assert(step_events.size() == 4);
    assert(step_events[0].request_id == 20);
    assert(step_events[1].request_id == 10);
    assert(step_events[2].request_id == 30);
    assert(step_events[3].request_id == 40);

    // VerifyStep isolates mixed stock + ablate + loop4 AND preserves caller ids order (MEDIUM-2).
    engine.verify_calls_slots.clear();
    const auto verify_events = session.VerifyStep({20, 10, 30, 40});
    assert(engine.verify_calls_slots.size() == 3);
    std::vector<uint64_t> verify_token_order;
    for (const auto& ev : verify_events) {
      if (ev.token) verify_token_order.push_back(ev.request_id);
    }
    assert((verify_token_order == std::vector<uint64_t>{20, 10, 30, 40}));
  }

  // 3. Resident tail isolation: a slot holding a stock tail NEVER resumes into a looped/ablated request
  // even when prompts share a prefix (and even if a caller forged matching tenants!).
  {
    AddonAwareMock engine;
    BatchSession<AddonAwareMock> session(engine, 1);
    BatchCacheHooks hooks;
    hooks.tail = [](const ServeRequest& req, std::span<const int> gen, int replay, BatchTailSource) {
      return std::optional<BatchResident>{BatchResident{req.ids.size() + gen.size(), replay, false}};
    };
    hooks.resume = [](const ServeRequest&, BatchResident res) {
      return BatchRestore{res.length, false, res.replay, true, true, res.guarded};
    };
    hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
    session.SetCacheHooks(hooks);

    // Turn 1: stock request leaves resident tail [1, 2, 3, 4] on slot 0.
    auto turn1 = ParseServeRequest(R"({"ids":[1,2,3],"max_tokens":1,"spec":0})", 64);
    session.Open(1, turn1);
    assert(session.Active() == 0);

    // Turn 2: looped request with extending prompt [1, 2, 3, 4, 5] must NOT resume stock tail; must Reset!
    auto turn2 = ParseServeRequest(R"({"ids":[1,2,3,4,5],"max_tokens":1,"spec":0,"loop_passes":2})", 64);
    const int resets_before = engine.reset_calls;
    const auto open2 = session.Open(2, turn2);
    assert(!open2.empty() && open2[0].cached_tokens == 0 && !open2[0].slot_resume);
    assert(engine.reset_calls == resets_before + 1);
    assert(session.Active() == 0);

    // Turn 3: same looped T=2 request extending [1, 2, 3, 4, 5, 6, 7] DOES resume its own looped tail!
    auto turn3 = ParseServeRequest(R"({"ids":[1,2,3,4,5,6,7],"max_tokens":1,"spec":0,"loop_passes":2})", 64);
    const int resets_before3 = engine.reset_calls;
    const auto open3 = session.Open(3, turn3);
    assert(!open3.empty() && open3[0].cached_tokens == 6 && open3[0].slot_resume);
    assert(engine.reset_calls == resets_before3);
    assert(session.Active() == 0);

    // Turn 4 (HIGH-3): forged tenant equal to turn3's tenant with different addons (loop_passes=3)
    // is refused recoverably in ValidateOpen before mutating slot 0!
    auto turn4 = turn3;
    turn4.ids = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    AddonSet::Spec s3;
    s3.loop_passes = 3;
    turn4.addons = AddonSet::Make(s3);
    turn4.loop_passes = 3;
    const int resets_before4 = engine.reset_calls;
    bool refused4 = false;
    try {
      (void)session.Open(4, turn4);
    } catch (const RecoverableOpenError&) {
      refused4 = true;
    }
    assert(refused4);
    assert(!session.Poisoned());
    assert(engine.reset_calls == resets_before4);

    // Turn 5 (HIGH-3): legacy C++ caller setting loop_passes=2 with default kLocalTenant is refused recoverably.
    ServeRequest legacy_bad = Request(5, 1);
    legacy_bad.loop_passes = 2;
    bool refused5 = false;
    try {
      (void)session.Open(5, legacy_bad);
    } catch (const RecoverableOpenError&) {
      refused5 = true;
    }
    assert(refused5);
    assert(!session.Poisoned());

    // Turn 6 (HIGH-3): stock request forging turn3's looped tenant STILL refuses resident tail resume!
    ServeRequest forged_stock = Request(8, 1);
    forged_stock.ids = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    forged_stock.tenant = turn3.tenant;
    const int resets_before6 = engine.reset_calls;
    const auto open6 = session.Open(6, forged_stock);
    assert(!open6.empty() && open6[0].cached_tokens == 0 && !open6[0].slot_resume);
    assert(engine.reset_calls == resets_before6 + 1);
  }

  // 4. Masked ablate sharing mode in Step() and VerifyStep() (default on SetStreamAblate engines).
  {
    AddonAwareMock engine;
    BatchSession<AddonAwareMock> session(engine, 3);
    assert(session.AddonBucketOptions().allow_masked_ablate_with_stock);

    auto r_stock = ParseServeRequest(R"({"ids":[1],"max_tokens":3,"spec":0})", 64);
    auto r_ablate = ParseServeRequest(R"({"ids":[2],"max_tokens":3,"spec":0,"ablate":1})", 64);
    auto r_loop4 = ParseServeRequest(R"({"ids":[3],"max_tokens":3,"spec":0,"loop_passes":4})", 64);

    session.Open(1, r_stock, true);
    const int s_stock = engine.selected;
    session.Open(2, r_ablate, true);
    const int s_ablate = engine.selected;
    session.Open(3, r_loop4, true);
    const int s_loop4 = engine.selected;

    session.Prefill(1);
    session.Prefill(2);
    session.Prefill(3);

    engine.batch_calls_slots.clear();
    const auto events = session.Step({3, 1, 2});
    assert(engine.batch_calls_slots.size() == 2);
    assert((engine.batch_calls_slots[0] == std::vector<int>{s_stock, s_ablate}));
    assert((engine.batch_calls_slots[1] == std::vector<int>{s_loop4}));
    assert(events.size() == 3);
    assert(events[0].request_id == 3 && events[1].request_id == 1 && events[2].request_id == 2);

    // VerifyStep also merges stock + plain ablate and preserves caller order {3, 1, 2}.
    engine.verify_calls_slots.clear();
    const auto vevents = session.VerifyStep({3, 1, 2});
    assert(engine.verify_calls_slots.size() == 2);
    std::vector<uint64_t> vorder;
    for (const auto& ev : vevents) {
      if (ev.token) vorder.push_back(ev.request_id);
    }
    assert((vorder == std::vector<uint64_t>{3, 1, 2}));
  }

  // 5. Cross-slot checkpoint donor isolation (HIGH-3): Donor, TwinDonor, HeaderDonor, SharedFrontierCopy, BestPoint.
  {
    auto make_hooks = [](int& frontier_copies, int& point_copies, int& checkpoint_loads, bool with_frontier) {
      BatchCacheHooks hooks;
      hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
      hooks.peek = [](const ServeRequest&) { return size_t(0); };
      hooks.capture = [](const ServeRequest&, size_t) {};
      hooks.checkpoint_save = [](int, int) {};
      hooks.checkpoint_load = [&](int, int, const SlotCheckpoint&) { ++checkpoint_loads; };
      if (with_frontier) {
        hooks.frontier = [](const ServeRequest&, size_t cursor, const std::function<bool(const SlotFrontier&)>& keep) {
          return cursor == 4 && keep(SlotFrontier{4, false, true});
        };
        hooks.frontier_fits = [](const ServeRequest& r, const SlotCheckpoint& p) {
          return p.hist.size() < r.ids.size();
        };
        hooks.handover = [](int, int, const SlotCheckpoint&) {};
        hooks.frontier_copy = [&](const ServeRequest&, int, int, const SlotCheckpoint& point) {
          ++frontier_copies;
          return BatchRestore{point.hist.size()};
        };
      }
      hooks.resume = [](const ServeRequest&, BatchResident res) {
        return BatchRestore{res.length, false, res.replay, true, true, res.guarded};
      };
      hooks.resume_host = [](const ServeRequest&, BatchResident) { return false; };
      hooks.point_copy = [&](const ServeRequest&, int, int, const SlotCheckpoint& point) {
        ++point_copies;
        return point.hist.size();
      };
      return hooks;
    };

    const auto r_loop2 = ParseServeRequest(
        R"({"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16],"max_tokens":2,"spec":0,"loop_passes":2,"shared_prefix_tokens":8})",
        128);
    ServeRequest forged_stock = Request(16, 2);
    forged_stock.ids = r_loop2.ids;
    forged_stock.shared_prefix_tokens = 8;
    forged_stock.tenant = r_loop2.tenant;

    // 5a. Donor (Frontier copy at Open)
    {
      AddonAwareMock engine;
      engine.context = 128;
      engine.prefill_rows = 4;
      BatchSession<AddonAwareMock> session(engine, 2);
      int frontier_copies = 0, point_copies = 0, checkpoint_loads = 0;
      session.SetCacheHooks(make_hooks(frontier_copies, point_copies, checkpoint_loads, true));
      session.Open(1, r_loop2, true);
      while (session.Prefill(1).empty()) {}
      const auto open_forged = session.Open(2, forged_stock, true);
      assert(open_forged.size() == 1 && open_forged[0].cached_tokens == 0 && frontier_copies == 0);
      session.Close(2);
      // Control: matching loop2 request DOES copy slot 0's Frontier at Open.
      const auto open_peer = session.Open(3, r_loop2, true);
      assert(open_peer.size() == 1 && open_peer[0].cached_tokens == 4 && frontier_copies == 1);
      session.Close(3);
      session.Close(1);
    }

    // 5b. TwinDonor (End/Pre twin copy at Prefill)
    {
      AddonAwareMock engine;
      engine.context = 128;
      engine.prefill_rows = 16;
      BatchSession<AddonAwareMock> session(engine, 2);
      session.SetExactResume(true);
      session.SetTwin(true);
      session.SetSavePoints(4, 0);
      int frontier_copies = 0, point_copies = 0, checkpoint_loads = 0;
      session.SetCacheHooks(make_hooks(frontier_copies, point_copies, checkpoint_loads, false));
      session.Open(1, r_loop2, true);
      while (session.Prefill(1).empty()) {}
      session.Open(2, forged_stock, true);
      while (session.Prefill(2).empty()) assert(session.PrefillRestored() == 0);
      assert(session.PrefillRestored() == 0 && point_copies == 0);
      session.Close(2);
      // Control: matching loop2 peer on a fresh session DOES trigger TwinCopy.
      AddonAwareMock engine2;
      engine2.context = 128;
      engine2.prefill_rows = 16;
      BatchSession<AddonAwareMock> session2(engine2, 2);
      session2.SetExactResume(true);
      session2.SetTwin(true);
      session2.SetSavePoints(4, 0);
      int fc2 = 0, pc2 = 0, cl2 = 0;
      session2.SetCacheHooks(make_hooks(fc2, pc2, cl2, false));
      session2.Open(1, r_loop2, true);
      while (session2.Prefill(1).empty()) {}
      session2.Open(2, r_loop2, true);
      bool restored = false;
      while (session2.Prefill(2).empty()) restored |= session2.PrefillRestored() > 0;
      restored |= session2.PrefillRestored() > 0;
      assert(restored && pc2 == 1);
    }

    // 5c. HeaderDonor (Header Pre copy at Prefill)
    {
      std::string ids_a = "[";
      std::string ids_b = "[";
      for (int i = 1; i <= 36; ++i) {
        if (i > 1) { ids_a += ","; ids_b += ","; }
        ids_a += std::to_string(i);
        ids_b += std::to_string(i <= 16 ? i : (100 + i));
      }
      ids_a += "]";
      ids_b += "]";
      auto r_hdr_loop2 = ParseServeRequest(
          R"({"ids":)" + ids_a + R"(,"max_tokens":2,"spec":0,"loop_passes":2,"shared_prefix_tokens":16})",
          128);
      auto r_hdr_peer_loop2 = ParseServeRequest(
          R"({"ids":)" + ids_b + R"(,"max_tokens":2,"spec":0,"loop_passes":2,"shared_prefix_tokens":16})",
          128);
      ServeRequest forged_hdr = Request(36, 2);
      forged_hdr.ids = r_hdr_peer_loop2.ids;
      forged_hdr.shared_prefix_tokens = 16;
      forged_hdr.tenant = r_hdr_loop2.tenant;

      AddonAwareMock engine;
      engine.context = 128;
      engine.prefill_rows = 64;
      engine.join_rows = 64;
      BatchSession<AddonAwareMock> session(engine, 2);
      session.SetCoreRows(32);
      session.SetExactResume(true);
      session.SetTwin(false);
      session.SetSavePoints(0, 16);
      int frontier_copies = 0, point_copies = 0, checkpoint_loads = 0, header_saves = 0, header_copies = 0;
      auto hooks = make_hooks(frontier_copies, point_copies, checkpoint_loads, false);
      hooks.cut_ready = [](const ServeRequest&) { return true; };
      int dummy_src = 0, dummy_dst = 0;
      hooks.cut_prepare = [&](size_t, size_t) {
        return std::vector<PrefillCutCopy>{{&dummy_src, &dummy_dst, sizeof(dummy_src)}};
      };
      hooks.cut_save = [](int, int) {};
      hooks.header_saved = [&](int, size_t) { ++header_saves; };
      hooks.header_copied = [&](int, int, size_t) { ++header_copies; };
      session.SetCacheHooks(hooks);
      session.Open(1, r_hdr_loop2, true);
      while (session.Prefill(1).empty()) {}
      assert(header_saves == 1);
      session.Open(2, forged_hdr, true);
      while (session.Prefill(2).empty()) assert(session.PrefillRestored() == 0);
      assert(session.PrefillRestored() == 0 && point_copies == 0 && header_copies == 0);
      session.Close(2);

      // Control: matching loop2 peer on fresh session DOES trigger HeaderCopy.
      AddonAwareMock engine2;
      engine2.context = 128;
      engine2.prefill_rows = 64;
      engine2.join_rows = 64;
      BatchSession<AddonAwareMock> session2(engine2, 2);
      session2.SetCoreRows(32);
      session2.SetExactResume(true);
      session2.SetTwin(false);
      session2.SetSavePoints(0, 16);
      int fc2 = 0, pc2 = 0, cl2 = 0, hs2 = 0, hc2 = 0;
      auto hooks2 = make_hooks(fc2, pc2, cl2, false);
      hooks2.cut_ready = [](const ServeRequest&) { return true; };
      int dummy_src2 = 0, dummy_dst2 = 0;
      hooks2.cut_prepare = [&](size_t, size_t) {
        return std::vector<PrefillCutCopy>{{&dummy_src2, &dummy_dst2, sizeof(dummy_src2)}};
      };
      hooks2.cut_save = [](int, int) {};
      hooks2.header_saved = [&](int, size_t) { ++hs2; };
      hooks2.header_copied = [&](int, int, size_t) { ++hc2; };
      session2.SetCacheHooks(hooks2);
      session2.Open(1, r_hdr_loop2, true);
      while (session2.Prefill(1).empty()) {}
      assert(hs2 == 1);
      session2.Open(2, r_hdr_peer_loop2, true);
      bool restored = false;
      while (session2.Prefill(2).empty()) restored |= session2.PrefillRestored() > 0;
      restored |= session2.PrefillRestored() > 0;
      assert(restored && pc2 == 1 && hc2 == 1);
    }

    // 5d. SharedFrontierCopy (concurrent cold Frontier copy during Prefill)
    {
      auto r_peer_loop2 = ParseServeRequest(
          R"({"ids":[1,2,3,4,50,51,52,53,54,55,56,57,58,59,60,61],"max_tokens":2,"spec":0,"loop_passes":2})",
          128);
      ServeRequest forged_sf = Request(16, 2);
      forged_sf.ids = r_peer_loop2.ids;
      forged_sf.tenant = r_loop2.tenant;

      AddonAwareMock engine;
      engine.context = 128;
      engine.prefill_rows = 4;
      BatchSession<AddonAwareMock> session(engine, 2);
      session.SetExactResume(true);
      session.SetTwin(true);
      session.SetSavePoints(4, 0);
      int frontier_copies = 0, point_copies = 0, checkpoint_loads = 0;
      session.SetCacheHooks(make_hooks(frontier_copies, point_copies, checkpoint_loads, true));
      // Open BOTH before slot 0 prefills so slot 1 has no donor at Open time and exercises SharedFrontierCopy at Prefill.
      session.Open(1, r_loop2, true);
      session.Open(2, forged_sf, true);
      while (session.Prefill(1).empty()) {}
      while (session.Prefill(2).empty()) assert(session.PrefillRestored() == 0);
      assert(session.PrefillRestored() == 0 && frontier_copies == 0 && point_copies == 0);

      // Control: concurrent matching loop2 peer DOES trigger SharedFrontierCopy.
      AddonAwareMock engine2;
      engine2.context = 128;
      engine2.prefill_rows = 4;
      BatchSession<AddonAwareMock> session2(engine2, 2);
      session2.SetExactResume(true);
      session2.SetTwin(true);
      session2.SetSavePoints(4, 0);
      int fc2 = 0, pc2 = 0, cl2 = 0;
      session2.SetCacheHooks(make_hooks(fc2, pc2, cl2, true));
      session2.Open(1, r_loop2, true);
      session2.Open(2, r_peer_loop2, true);
      while (session2.Prefill(1).empty()) {}
      bool restored = false;
      while (session2.Prefill(2).empty()) restored |= session2.PrefillRestored() > 0;
      restored |= session2.PrefillRestored() > 0;
      assert(restored && fc2 == 1);
    }

    // 5e. Same-slot BestPoint: slot 0 holds loop2 checkpoints; stock request forging tenant MUST NOT load them.
    {
      AddonAwareMock engine;
      engine.context = 128;
      engine.prefill_rows = 4;
      BatchSession<AddonAwareMock> single(engine, 1);
      single.SetExactResume(true);
      int frontier_copies = 0, point_copies = 0, checkpoint_loads = 0;
      single.SetCacheHooks(make_hooks(frontier_copies, point_copies, checkpoint_loads, true));
      single.Open(10, r_loop2);
      single.Close(10);
      const auto open_same = single.Open(11, forged_stock, true);
      assert(open_same.size() == 1 && open_same[0].cached_tokens == 0 && checkpoint_loads == 0);
      single.Close(11);
    }
  }

  // 6. PlanStepBuckets under YaRN (MEDIUM-4): derived_tenants includes RopeTenant and matches state.options.tenant.
  {
    setenv("CRUCIBLE_ROPE_MODE", "auto:2", 1);
    AddonAwareMock engine;
    engine.context = 524288;
    BatchSession<AddonAwareMock> session(engine, 2);

    auto yarn_stock = ParseServeRequest(R"({"ids":[1,2,3],"max_tokens":262145,"spec":0})", 524288);
    auto yarn_loop2 = ParseServeRequest(R"({"ids":[4,5,6],"max_tokens":262145,"spec":0,"loop_passes":2})", 524288);
    assert(yarn_stock.rope == RopeMode::Yarn2);
    assert(yarn_loop2.rope == RopeMode::Yarn2);
    assert(yarn_stock.tenant == RopeTenant(kLocalTenant, RopeMode::Yarn2));
    assert(yarn_loop2.tenant == RopeTenant(DeriveAddonTenant(kLocalTenant, yarn_loop2.addons), RopeMode::Yarn2));

    session.Open(1, yarn_stock, true);
    session.Open(2, yarn_loop2, true);
    const auto buckets = session.PlanStepBuckets({1, 2});
    assert(buckets.size() == 2);
    assert(buckets[0].derived_tenants.size() == 1 && buckets[0].derived_tenants[0] == yarn_stock.tenant);
    assert(buckets[1].derived_tenants.size() == 1 && buckets[1].derived_tenants[0] == yarn_loop2.tenant);
    session.Close(1);
    session.Close(2);
    unsetenv("CRUCIBLE_ROPE_MODE");
  }

  unsetenv("CRUCIBLE_ABLATE_MODE");
}

void TestCombinedLoopAndAblateDispatchAndCapabilities() {
  setenv("CRUCIBLE_ABLATE_MODE", "request", 1);

  struct CapableEngineMock : MockEngine {
    EngineAddonCapabilities caps{true, true, 4};
    std::map<int, AddonSet> stream_addons;
    std::map<int, bool> stream_ablate;
    std::map<int, int> stream_loop;
    std::vector<std::vector<int>> batch_calls_slots;
    std::vector<std::vector<int>> verify_calls_slots;
    int reset_calls = 0;

    void Reset() {
      ++reset_calls;
      MockEngine::Reset();
    }
    EngineAddonCapabilities AddonCapabilities() const { return caps; }
    bool SupportsLoopPasses(int passes) const { return caps.SupportsLoopPasses(passes); }
    bool SupportsAddons(const AddonSet& addons) const { return caps.Supports(addons); }
    void SetStreamAddons(int stream, const AddonSet& addons) {
      if (!SupportsAddons(addons)) throw std::invalid_argument("unsupported addons");
      stream_addons[stream] = addons;
      stream_ablate[stream] = addons.ablate();
      stream_loop[stream] = addons.loop_passes();
    }
    void SetStreamAblate(int stream, bool on) { stream_ablate[stream] = on; }
    void SetStreamLoop(int stream, int passes) {
      if (!SupportsLoopPasses(passes)) throw std::invalid_argument("unsupported loop_passes");
      stream_loop[stream] = passes;
    }

    std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
      batch_calls_slots.push_back(slots);
      return MockEngine::ForwardBatch(ids, slots);
    }
    std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
      std::vector<int> s;
      for (const auto& sp : spans) s.push_back(sp.stream);
      verify_calls_slots.push_back(std::move(s));
      return MockEngine::ForwardVerifySpans(spans);
    }
  };

  CapableEngineMock engine;
  BatchSession<CapableEngineMock> session(engine, 4);

  // 1. Out-of-range loop_passes (T=5 > max=4) with ablate=1 is refused recoverably.
  {
    auto r_too_deep = ParseServeRequest(R"({"ids":[1,2],"max_tokens":2,"spec":0,"ablate":1,"loop_passes":5})", 64);
    bool refused = false;
    try {
      (void)session.Open(99, r_too_deep);
    } catch (const RecoverableOpenError&) {
      refused = true;
    }
    assert(refused && !session.Poisoned() && session.Active() == 0);
  }

  // 2. Simultaneous stock, ablate-only, loop4-only, and combined loop4+ablate1 in one BatchSession.
  auto r_stock = ParseServeRequest(R"({"ids":[1],"max_tokens":3,"spec":0})", 64);
  auto r_abl = ParseServeRequest(R"({"ids":[2],"max_tokens":3,"spec":0,"ablate":1})", 64);
  auto r_loop4 = ParseServeRequest(R"({"ids":[3],"max_tokens":3,"spec":0,"loop_passes":4})", 64);
  auto r_both = ParseServeRequest(R"({"ids":[4],"max_tokens":3,"spec":0,"ablate":1,"loop_passes":4})", 64);

  // Tenants are all pairwise distinct.
  const std::set<StateTenant> uniq_tenants{r_stock.tenant, r_abl.tenant, r_loop4.tenant, r_both.tenant};
  assert(uniq_tenants.size() == 4);

  session.Open(1, r_stock, true);
  const int s_stock = engine.selected;
  session.Open(2, r_abl, true);
  const int s_abl = engine.selected;
  session.Open(3, r_loop4, true);
  const int s_loop4 = engine.selected;
  session.Open(4, r_both, true);
  const int s_both = engine.selected;

  // Verify SetStreamAddons, SetStreamAblate, and SetStreamLoop bound every slot accurately.
  assert(engine.stream_addons.at(s_stock).IsStock());
  assert(!engine.stream_ablate.at(s_stock) && engine.stream_loop.at(s_stock) == 0);
  assert(engine.stream_addons.at(s_abl).ablate() && engine.stream_addons.at(s_abl).loop_passes() == 0);
  assert(engine.stream_ablate.at(s_abl) && engine.stream_loop.at(s_abl) == 0);
  assert(!engine.stream_addons.at(s_loop4).ablate() && engine.stream_addons.at(s_loop4).loop_passes() == 4);
  assert(!engine.stream_ablate.at(s_loop4) && engine.stream_loop.at(s_loop4) == 4);
  assert(engine.stream_addons.at(s_both).ablate() && engine.stream_addons.at(s_both).loop_passes() == 4);
  assert(engine.stream_ablate.at(s_both) && engine.stream_loop.at(s_both) == 4);

  // PlanStepBuckets isolates loop4-only and combined loop4+ablate1 into separate buckets, while
  // stock + plain-ablate share a masked T=0 bucket (3 buckets total).
  const auto buckets = session.PlanStepBuckets({4, 3, 2, 1});
  assert(buckets.size() == 3);
  assert(buckets[0].loop_passes == 0 && buckets[0].slot_ids.size() == 2);
  assert(buckets[1].loop_passes == 4 && buckets[1].slot_ids == std::vector<int>{s_loop4} &&
         buckets[1].ablate_row_mask == 0ULL);
  assert(buckets[2].loop_passes == 4 && buckets[2].slot_ids == std::vector<int>{s_both} &&
         buckets[2].ablate_row_mask == 1ULL);

  // Prefill all 4 and verify Step() + VerifyStep() preserve caller order {4, 3, 2, 1}.
  session.Prefill(1);
  session.Prefill(2);
  session.Prefill(3);
  session.Prefill(4);

  engine.batch_calls_slots.clear();
  const auto step_ev = session.Step({4, 3, 2, 1});
  assert(engine.batch_calls_slots.size() == 3);
  assert(step_ev.size() == 4);
  assert(step_ev[0].request_id == 4 && step_ev[1].request_id == 3 &&
         step_ev[2].request_id == 2 && step_ev[3].request_id == 1);

  engine.verify_calls_slots.clear();
  const auto ver_ev = session.VerifyStep({4, 3, 2, 1});
  assert(engine.verify_calls_slots.size() == 3);
  std::vector<uint64_t> vorder;
  for (const auto& ev : ver_ev) {
    if (ev.token) vorder.push_back(ev.request_id);
  }
  assert((vorder == std::vector<uint64_t>{4, 3, 2, 1}));

  // 3. Verify resident tail isolation between loop4-only and combined loop4+ablate1 on the same slot.
  {
    CapableEngineMock single_eng;
    single_eng.caps.loop_max_passes = 8;
    BatchSession<CapableEngineMock> single(single_eng, 1);
    BatchCacheHooks hooks;
    hooks.tail = [](const ServeRequest& req, std::span<const int> gen, int replay, BatchTailSource) {
      return std::optional<BatchResident>{BatchResident{req.ids.size() + gen.size(), replay, false}};
    };
    hooks.resume = [](const ServeRequest&, BatchResident res) {
      return BatchRestore{res.length, false, res.replay, true, true, res.guarded};
    };
    hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
    single.SetCacheHooks(hooks);

    auto t1 = ParseServeRequest(R"({"ids":[1,2,3],"max_tokens":1,"spec":0,"loop_passes":8})", 64);
    single.Open(1, t1);
    assert(single.Active() == 0);

    // Combined loop8 + ablate1 must NOT resume loop8-only tail.
    auto t2 = ParseServeRequest(R"({"ids":[1,2,3,4,5],"max_tokens":1,"spec":0,"ablate":1,"loop_passes":8})", 64);
    const int resets_before = single_eng.reset_calls;
    const auto ev2 = single.Open(2, t2);
    assert(!ev2.empty() && ev2[0].cached_tokens == 0 && !ev2[0].slot_resume);
    assert(single_eng.reset_calls == resets_before + 1);
    assert(single.Active() == 0);

    // Matching combined loop8 + ablate1 DOES resume its own combined tail.
    auto t3 = ParseServeRequest(R"({"ids":[1,2,3,4,5,6,7],"max_tokens":1,"spec":0,"ablate":1,"loop_passes":8})", 64);
    const int resets_before3 = single_eng.reset_calls;
    const auto ev3 = single.Open(3, t3);
    assert(!ev3.empty() && ev3[0].cached_tokens == 6 && ev3[0].slot_resume);
    assert(single_eng.reset_calls == resets_before3);
  }

  unsetenv("CRUCIBLE_ABLATE_MODE");
}

void TestPooledLoopPassBanksInBatchSession() {
  struct PooledMockEngine : MockEngine {
    crucible::EngineAddonCapabilities caps{false, true, 4, 3, 32};
    std::map<int, AddonSet> stream_addons;
    std::map<int, std::vector<int>> bound_banks;
    std::vector<int> detach_calls;
    int bind_calls = 0;

    int LoopPassBanks() const { return caps.loop_pass_banks; }
    int LoopContext() const { return caps.loop_ctx; }
    bool SupportsAddons(const AddonSet& addons) const { return caps.Supports(addons); }
    void SetStreamAddons(int stream, const AddonSet& addons) { stream_addons[stream] = addons; }
    void BindSlotLoopBanks(int stream, const std::vector<int>& banks) {
      bound_banks[stream] = banks;
      ++bind_calls;
    }
    void DetachSlotLoopBanks(int stream) {
      bound_banks[stream].clear();
      detach_calls.push_back(stream);
    }
  };

  PooledMockEngine engine;
  BatchSession<PooledMockEngine> session(engine, 4);
  std::vector<int> released_slots;
  BatchCacheHooks hooks;
  hooks.tail = [](const ServeRequest& req, std::span<const int> gen, int replay, BatchTailSource) {
    return std::optional<BatchResident>{BatchResident{req.ids.size() + gen.size(), replay, false}};
  };
  hooks.resume = [](const ServeRequest&, BatchResident res) {
    return BatchRestore{res.length, false, res.replay, true, true, res.guarded};
  };
  hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
  hooks.release = [&](int slot, bool resumed) {
    if (!resumed) released_slots.push_back(slot);
  };
  session.SetCacheHooks(hooks);

  // 1. loop_ctx=32 rejects a looped request whose prompt+max_tokens exceeds 32, while allowing stock up to 64.
  {
    auto big_loop = ParseServeRequest(R"({"ids":[1,2,3],"max_tokens":31,"spec":0,"loop_passes":2})", 64);
    bool refused = false;
    try {
      session.Open(100, big_loop, true);
    } catch (const RecoverableOpenError& e) {
      refused = std::string(e.what()).find("loop_ctx") != std::string::npos;
    }
    assert(refused);
    assert(session.Active() == 0);
  }

  // 2. Three active T=2 requests consume all 3 banks; a 4th T=2 gets recoverable kLoopBanksBusyMessage,
  //    while a 4th stock request succeeds immediately on the 4th slot!
  auto r_t2_a = ParseServeRequest(R"({"ids":[1,2,3],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
  auto r_t2_b = ParseServeRequest(R"({"ids":[4,5,6],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
  auto r_t2_c = ParseServeRequest(R"({"ids":[7,8,9],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
  auto r_t2_d = ParseServeRequest(R"({"ids":[10,11,12],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
  auto r_stock = ParseServeRequest(R"({"ids":[13,14,15],"max_tokens":40,"spec":0})", 64);

  session.Open(1, r_t2_a, true);
  const int s1 = engine.selected;
  session.Open(2, r_t2_b, true);
  const int s2 = engine.selected;
  session.Open(3, r_t2_c, true);
  const int s3 = engine.selected;
  assert(engine.bound_banks.at(s1).size() == 1);
  assert(engine.bound_banks.at(s2).size() == 1);
  assert(engine.bound_banks.at(s3).size() == 1);

  {
    bool busy = false;
    try {
      session.Open(4, r_t2_d, true);
    } catch (const RecoverableOpenError& e) {
      busy = std::string(e.what()) == crucible::kLoopBanksBusyMessage;
    }
    assert(busy);
    assert(session.Active() == 3);
  }

  // Stock succeeds on slot 4 with 0 banks even while all 3 loop banks are active!
  session.Open(5, r_stock, true);
  const int s5 = engine.selected;
  assert(session.Active() == 4);
  assert(engine.bound_banks[s5].empty());
  session.Close(5);

  // 3. Finish request 1 (normal completion) and request 2 (Close): their banks become idle-resident.
  session.Prefill(1);
  session.Step({1});  // Prefill emitted token 1, Step emits token 2 (max_tokens=2) -> finishes normally!
  assert(session.Active() == 2);
  session.Close(2);

  // 4. Same-conversation T=2 follow-up ([1,2,3] + MockEngine outputs [4,5] + new turn [6,7]) resumes slot s1 in-place!
  const int binds_before = engine.bind_calls;
  auto r_t2_a2 = ParseServeRequest(R"({"ids":[1,2,3,4,5,6,7],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
  session.Open(6, r_t2_a2, true);
  assert(engine.selected == s1);
  assert(engine.bind_calls == binds_before);
  const auto ev_res = session.Prefill(6);
  assert(!ev_res.empty() && ev_res[0].slot_resume);
  session.Close(6);

  // 5. Finish request 3 normally so s3 holds an idle-resident tail; then open T=4 (needs 3 banks):
  //    must reclaim LRU victims cleanly, triggering cache_.release on s3 + DetachSlotLoopBanks!
  session.Prefill(3);
  session.Step({3});
  auto r_t4 = ParseServeRequest(R"({"ids":[20,21,22],"max_tokens":2,"spec":0,"loop_passes":4})", 64);
  session.Open(7, r_t4, true);
  const int s7 = engine.selected;
  assert(engine.bound_banks.at(s7).size() == 3);
  assert(!engine.detach_calls.empty());
  assert(!released_slots.empty());
  session.Close(7);

  // 6. C2 regression: Frontier donor slot that is also an LRU reclaim victim must NOT be passed to CopyFrontier
  //    after ReclaimLoopVictim wipes its checkpoints and detaches its loop banks.
  {
    PooledMockEngine f_eng;
    BatchSession<PooledMockEngine> f_sess(f_eng, 4);
    int frontier_copy_calls = 0;
    uint64_t active_cache_req = 0;
    const ServeRequest* held_req = nullptr;
    std::vector<int> victim_handovers;
    std::vector<int> victim_releases;
    BatchCacheHooks f_hooks;
    f_hooks.request = [&](uint64_t req_id) { active_cache_req = req_id; };
    f_hooks.hold = [&](const ServeRequest* req) { held_req = req; };
    f_hooks.tail = [](const ServeRequest& req, std::span<const int> gen, int replay, BatchTailSource) {
      return std::optional<BatchResident>{BatchResident{req.ids.size() + gen.size(), replay, false}};
    };
    f_hooks.resume = [](const ServeRequest&, BatchResident res) {
      return BatchRestore{res.length, false, res.replay, true, true, res.guarded};
    };
    f_hooks.resume_host = [](const ServeRequest&, BatchResident) { return false; };
    f_hooks.capture = [](const ServeRequest&, size_t) {};
    f_hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
    f_hooks.peek = [](const ServeRequest&) -> size_t { return 0; };
    f_hooks.frontier = [](const ServeRequest&, size_t, const std::function<bool(const crucible::SlotFrontier&)>& keep) {
      return keep({});
    };
    f_hooks.frontier_fits = [](const ServeRequest&, const crucible::SlotCheckpoint&) { return true; };
    f_hooks.checkpoint_save = [](int, int) {};
    f_hooks.checkpoint_load = [](int, int, const crucible::SlotCheckpoint&) {};
    f_hooks.handover = [&](int slot, int, const crucible::SlotCheckpoint&) {
      // H2 regression: victim Frontier handover during reclaim must run while opening request is held.
      assert(held_req != nullptr);
      assert(active_cache_req != 0);
      victim_handovers.push_back(slot);
    };
    f_hooks.release = [&](int slot, bool) {
      // H2 regression: victim tail release during reclaim must run while opening request is held.
      assert(held_req != nullptr);
      assert(active_cache_req != 0);
      victim_releases.push_back(slot);
    };
    f_hooks.frontier_copy = [&](const ServeRequest&, int from, int, const crucible::SlotCheckpoint&) {
      ++frontier_copy_calls;
      assert(!f_eng.bound_banks[from].empty());  // must never copy from a reclaimed victim with detached banks!
      return BatchRestore{4};
    };
    f_sess.SetCacheHooks(f_hooks);
    f_eng.prefill_rows = 4;  // trigger non-final chunk frontier capture on a 6-token prompt

    // Slot 0 runs T=2 with 6 tokens (chunk 4 captures Frontier checkpoint), then finishes (idle-resident bank 0).
    auto f_seed = ParseServeRequest(R"({"ids":[1,2,3,4,5,6],"max_tokens":1,"spec":0,"loop_passes":2})", 64);
    f_sess.Open(1, f_seed, true);
    f_sess.Prefill(1);
    f_sess.Prefill(1);
    // Slots 1 and 2 hold the remaining 2 banks active.
    auto f_b1 = ParseServeRequest(R"({"ids":[10,11,12],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
    auto f_b2 = ParseServeRequest(R"({"ids":[20,21,22],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
    f_sess.Open(2, f_b1, true);
    f_sess.Open(3, f_b2, true);
    // Slot 3 is empty; opening an unrelated T=2 request picks empty slot 3 and must reclaim idle-resident slot 0
    // (handing over slot 0's Frontier checkpoint and releasing its tail while request 4 is held in cache hooks).
    victim_handovers.clear();
    victim_releases.clear();
    auto f_peer = ParseServeRequest(R"({"ids":[90,91,92,93,94,95],"max_tokens":2,"spec":0,"loop_passes":2})", 64);
    f_sess.Open(4, f_peer, true);
    assert(!f_sess.Poisoned());
    assert(f_eng.selected == 3);
    assert(active_cache_req == 4);
    assert(held_req == nullptr);  // RAII Unhold released after Open
    assert(!victim_handovers.empty() && victim_handovers[0] == 0);
    assert(!victim_releases.empty() && victim_releases[0] == 0);
    f_sess.Close(4);
    f_sess.Close(3);
    f_sess.Close(2);
    (void)frontier_copy_calls;
  }
}

}  // namespace

int main() {
  TestServeProtocolAddonParsingAndTenants();
  TestBatchSessionAddonIsolationAndBucketing();
  TestCombinedLoopAndAblateDispatchAndCapabilities();
  TestPooledLoopPassBanksInBatchSession();
  std::printf("serve_addon_protocol_test passed\n");
  return 0;
}
