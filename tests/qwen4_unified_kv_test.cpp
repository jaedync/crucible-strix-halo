// Host C++20 unit tests for Qwen4 Phase 3A Unified Dynamic Shared KV Pool.
// Covers exact FP16-default byte math, dynamic segment expand/shrink/relocation,
// content-addressed 64-token prefix sharing + O(1) GDN checkpoints, tenant/ablation/image/RoPE
// isolation, thermal-safe async SSD spill/reload, LIFO pause & single-session pool_limit,
// and exact schema_version: 1 KvPoolStatusJson contract.
#include "../engine/gfx1151/limits.h"
#include "../engine/layers/cache_storage.h"
#include "../engine/model/flashnext/fixed_state.h"
#include "../engine/runtime/ablate_request.h"
#include "../engine/runtime/kv_page_pool.h"
#include "../engine/runtime/qwen4_kv_pool.h"
#include "../engine/runtime/retained_prefix.h"
#include "../engine/serve/batch_serve_loop.h"
#include "batch_mock_engine.h"

#include "mock_qsa_kv_slab.h"
#include "spill_test_helpers.h"

#include <algorithm>
#include <array>
#include <random>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace crucible;

namespace {

void TestUnchangedLongPageBindings() {
  MockQsaKvSlab slab(64, 0, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.min_segments = opts.max_segments = 32;
  opts.pages_per_segment = 256;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  QsaUnifiedKvController ctrl(slab, opts);
  const auto prompt = MakeTokens(0, 120 * 1024 - 1);
  for (int s = 0; s < 4; ++s)
    CHECK(ctrl.OpenRequest(s + 1, s, 1, kLocalTenant, prompt, {}, "bypass").ok);
  CHECK(slab.bind_bytes == 4 * (1920 + 1) * sizeof(int32_t));
  const size_t initial = slab.bind_bytes;
  for (int s = 0; s < 4; ++s) {
    ctrl.PrepareSlotForDecode(s);
    CHECK(ctrl.CommitDecodeTokens(s, MakeTokens(1, 1)).outcome == QsaCommitOutcome::Ok);
    CheckBinding(ctrl, slab, s);
  }
  CHECK(slab.bind_calls == 4 && slab.bind_bytes == initial);
  std::printf("PASS 4 x 120 Ki tokens: %zu prepare + commit bytes\n", slab.bind_bytes - initial);
}

void TestPageBindingChanges() {
  MockQsaKvSlab slab(64, 0, 5);
  QsaKvPoolOptions opts;
  opts.max_slots = 5;  // Four slots plus one temporary fork to force copy-on-write.
  opts.min_segments = opts.max_segments = 1;
  opts.pages_per_segment = 256;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  QsaUnifiedKvController ctrl(slab, opts);
  auto open = [&](int slot, int length) {
    CHECK(ctrl.OpenRequest(1, slot, 1, kLocalTenant, MakeTokens(0, length), {}, "auto").ok);
    return ctrl.Pool().NewestActiveSequence().value();
  };
  open(0, 64);
  ctrl.CanonicalizeCompleted(0, 64);
  open(1, 63);
  const auto before = ctrl.SlotPages(1);
  const int initial = slab.bind_calls;
  ctrl.PrepareSlotForDecode(1);
  CHECK(slab.bind_calls == initial);
  CHECK(ctrl.CommitDecodeTokens(1, MakeTokens(63, 1)).outcome == QsaCommitOutcome::Ok);
  CHECK(ctrl.SlotPages(1) != before && ctrl.SlotPages(1) == ctrl.SlotPages(0));
  CheckBinding(ctrl, slab, 1);
  CHECK(slab.bind_calls == initial + 1);

  // Simulate a failed upload after growth. The next prepare must retry, even at the same length.
  slab.fail_next_bind_ = true;
  try {
    ctrl.CommitDecodeTokens(1, MakeTokens(64, 1));
    CHECK(false);
  } catch (const std::runtime_error&) {
    CHECK(!slab.fail_next_bind_);
  }
  ctrl.PrepareSlotForDecode(1);
  CHECK(slab.bind_calls == initial + 3);
  CheckBinding(ctrl, slab, 1);
  for (int s : {0, 1}) ctrl.ReleaseSlot(s, 0, false);

  std::mt19937 rng(0x4a531);
  uint64_t ids[4]{};
  int unchanged = 0, changes = 0, forks = 0, remaps = 0;
  for (int i = 0; i < 20000; ++i) {
    const int s = rng() % 4, op = rng() % 10;
    int binds = slab.bind_calls;
    auto pages = ctrl.SlotPages(s);
    const int n = int(ctrl.SlotTokenCount(s));
    if (!ctrl.SlotActive(s)) {
      ids[s] = open(s, 1 + rng() % 192);
    } else if (op == 0 || n >= 512) {
      ctrl.ReleaseSlot(s, 0, false);  // Roll back and reuse even the same request and generation.
    } else if (op <= 2) {
      ctrl.PrepareSlotForDecode(s);
    } else if (op == 3) {
      ctrl.CanonicalizeCompleted(s, n);
    } else {
      const bool fork = op == 4 && n % 64 != 0;
      if (fork) {
        ctrl.CanonicalizeCompleted(s, n);
        binds = slab.bind_calls;
        pages = ctrl.SlotPages(s);
        CHECK(ctrl.Pool().ForkSequence(ids[s], UINT64_MAX, 0));
      }
      const auto tokens = MakeTokens(n, 1 + rng() % 13);
      CHECK(ctrl.CommitDecodeTokens(s, tokens).outcome == QsaCommitOutcome::Ok);
      if (fork) {
        CHECK(ctrl.Pool().ReleaseSequence(UINT64_MAX, false));
        ++forks;
      }
    }
    const auto next = ctrl.SlotPages(s);
    const bool changed = next != pages;
    CHECK(slab.bind_calls == binds + int(changed));
    if (changed && next.size() == pages.size()) ++remaps;
    if (changed) ++changes;
    else ++unchanged;
    for (int slot = 0; slot < 4; ++slot) CheckBinding(ctrl, slab, slot);
  }
  CHECK(forks > 100 && remaps > 100 && unchanged > 5000 && changes > 1000);
  std::printf("PASS page bindings: %d unchanged, %d changed (%d same-size), %d forks\n",
              unchanged, changes, remaps, forks);
}

// 1. Exact Qwen4 byte math (FP16 default MUST remain 2,048 B/pos!).
void TestQwen4ExactByteMath() {
  // Verify QSA default KV quant stays FP16.
  CHECK(ResolveQsaKvQuant(nullptr, false) == kQsaKvLayoutFp16);
  CHECK(ResolveQsaKvQuant("", false) == kQsaKvLayoutFp16);
  CHECK(KvqTotalPositionBytes(kQsaKvLayoutFp16) == 2048);

  // Qwen4-35B-A3B (10 trunk QSA layers):
  CHECK(kQwen4MoeTrunkQsaLayers == 10);
  CHECK(kQwen4ExpTrunkQsaLayers == 12);
  CHECK(kQwen4DenseTrunkQsaLayers == 10);
  CHECK(kQsaPagesPerSegment == 256);
  CHECK((1u << kQsaSegShift) == kQsaPagesPerSegment);

  // FP16 + BF16 pool: 10 * (64*2048 + 16*128*2) = 10 * (131072 + 4096) = 1,351,680 B/page.
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutFp16, /*pool_bf16=*/true) == 1351680ULL);
  // FP16 + FP32 pool: 10 * (64*2048 + 16*128*4) = 10 * (131072 + 8192) = 1,392,640 B/page.
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutFp16, /*pool_bf16=*/false) == 1392640ULL);
  // Flash-Next (12 trunk QSA layers):
  CHECK(QsaPagedPagePayloadBytes(12, kQsaKvLayoutFp16, /*pool_bf16=*/true) == 1622016ULL);
  CHECK(QsaPagedPagePayloadBytes(12, kQsaKvLayoutFp16, /*pool_bf16=*/false) == 1671168ULL);
  // Qwen4-27B dense (10 trunk QSA layers, idx_dim=256):
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutFp16, /*pool_bf16=*/true, /*idx_dim=*/256) == 1392640ULL);
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutFp16, /*pool_bf16=*/false, /*idx_dim=*/256) == 1474560ULL);
  // Opt-in Q8 and Q8-Q4_1 layouts still compute exact paged bytes.
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutQ8, /*pool_bf16=*/true) == 10ULL * (64ULL * 1088ULL + 4096ULL));
  CHECK(QsaPagedPagePayloadBytes(10, kQsaKvLayoutQ8Q4_1, /*pool_bf16=*/true) == 10ULL * (64ULL * 864ULL + 4096ULL));
  std::printf("PASS TestQwen4ExactByteMath\n");
}

// 2. Dynamic segment expand, OOM rollback, host pressure + 45s idle shrink + active page relocation.
void TestDynamicExpandShrinkRelocationAndOomRollback() {
  constexpr size_t kPageBytes = 64 * 128;  // Tiny synthetic payload for fast host test.
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);

  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 64 * kGdnBytes;
  opts.reserve_bytes = 8ULL << 30;
  opts.idle_shrink_seconds = 0.05;  // Fast hysteresis for unit test.

  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.15, true});

  CHECK(ctrl.Pool().AllocatedSegments() == 1);
  CHECK(ctrl.Pool().TotalPages() == 4);

  // Open req 1 (slot 0) with 256 tokens (4 pages) -> triggers low-water expansion to 2 segments!
  const auto p1 = MakeTokens(10, 256);
  auto o1 = ctrl.OpenRequest(1, 0, 1, kLocalTenant, p1, {}, "auto");
  CHECK(o1.ok && o1.matched_tokens == 0);
  CHECK(ctrl.Pool().AllocatedSegments() >= 2);
  ctrl.CanonicalizeCompleted(0, 256);

  // Stamp unique patterns into req 1's pages and verify OOM rollback on expansion!
  const auto p1_pages = ctrl.SlotPages(0);
  CHECK(p1_pages.size() == 4);
  for (size_t i = 0; i < p1_pages.size(); ++i) slab.StampPage(p1_pages[i], uint8_t(10 + i));

  // Open req 2 (slot 1) with 512 tokens (8 pages) -> grows to 4 segments.
  const auto p2 = MakeTokens(1000, 512);
  auto o2 = ctrl.OpenRequest(2, 1, 2, kLocalTenant, p2, {}, "auto");
  CHECK(o2.ok);
  CHECK(ctrl.Pool().AllocatedSegments() >= 3);
  const auto p2_pages_before = ctrl.SlotPages(1);
  for (size_t i = 0; i < p2_pages_before.size(); ++i) slab.StampPage(p2_pages_before[i], uint8_t(50 + i));
  const std::vector<uint8_t> p2_last_bytes = slab.ReadPage(p2_pages_before.back());

  // Release req 1 (keeps its 4 pages in ColdCached) -> req 2's pages are in higher segments.
  ctrl.ReleaseSlot(0, 256, /*keep_in_cache=*/true);

  // Trigger host pressure shrink (PSI >= 10.0) -> shrinks tail segment, relocates active pages,
  // calls Synchronize() BEFORE FreeKvSegment(), and preserves byte-exact page contents!
  const uint32_t segs_before = ctrl.Pool().AllocatedSegments();
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{4ULL << 30, 18.5, true});
  ctrl.TickMaintenance();
  CHECK(ctrl.Pool().AllocatedSegments() < segs_before);
  CHECK(slab.free_calls >= 1);
  CHECK(slab.sync_calls >= 1);
  const auto p2_pages_after = ctrl.SlotPages(1);
  CHECK(p2_pages_after.size() == p2_pages_before.size());
  CHECK(p2_pages_after != p2_pages_before && ctrl.Pool().Stats().page_relocations > 0);
  CheckBinding(ctrl, slab, 1);
  const int binds = slab.bind_calls;
  ctrl.PrepareSlotForDecode(1);
  CHECK(slab.bind_calls == binds);
  CHECK(slab.ReadPage(p2_pages_after.back()) == p2_last_bytes);

  // Release req 2 and test non-fatal OOM rollback on segment expand:
  ctrl.ReleaseSlot(1, 512, /*keep_in_cache=*/false);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  ctrl.TickMaintenance();
  // Shrink down to min_segments=1 via explicit ShrinkTailSegmentNow.
  while (ctrl.Pool().AllocatedSegments() > 1) {
    CHECK(ctrl.ShrinkTailSegmentNow(false));
  }
  CHECK(ctrl.Pool().AllocatedSegments() == 1);

  // Force OOM on next TryAllocateKvSegment: opening 320 tokens (5 pages > 4 in 1 seg) must fail
  // cleanly with kv_pool_busy WITHOUT mutating KvPagePool segment count or poisoning!
  slab.fail_next_alloc_ = true;
  const auto p3 = MakeTokens(5000, 320);
  auto o3 = ctrl.OpenRequest(3, 0, 3, kLocalTenant, p3, {}, "auto");
  CHECK(!o3.ok && o3.busy);
  CHECK(ctrl.Pool().AllocatedSegments() == 1);
  CHECK(ctrl.Pool().TotalPages() == 4);
  const std::string status_json = ctrl.KvPoolStatusJson();
  CHECK(status_json.find("\"pressure_state\":\"ceiling\"") != std::string::npos);
  std::printf("PASS TestDynamicExpandShrinkRelocationAndOomRollback\n");
}

void TestSlotReuseAndSharedOverflow() {
  MockQsaKvSlab slab(64, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 8;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 256;
  QsaUnifiedKvController ctrl(slab, opts);
  const auto a = MakeTokens(1, 64), b = MakeTokens(100, 64);
  for (int slot : {0, 1}) {
    CHECK(ctrl.OpenRequest(slot + 1, slot, 1, kLocalTenant, a, {}, "auto").ok);
    ctrl.CanonicalizeCompleted(slot, 64);
    slab.StampOverflow(slot, slot ? 99 : 77);
    CHECK(ctrl.CommitDecodeTokens(slot, b).outcome == QsaCommitOutcome::Ok);
  }
  const int32_t shared = ctrl.SlotPages(0)[1];
  CHECK(ctrl.SlotPages(1)[1] == shared && slab.ReadPage(shared)[0] == 77);
  ctrl.ReleaseSlot(1, 128, false);
  CHECK(!ctrl.OpenRequest(3, 0, 2, kLocalTenant, b, {}, "auto").ok);
  ctrl.ReleaseSlot(0, 128, false);
  CHECK(ctrl.Pool().ActiveSequenceCount() == 0);
  ctrl.Pool().CheckInvariants();
}

// 3. Content-addressed 64-token prefix sharing, GDN checkpoint restore, and tenant/ablation/image isolation.
void TestPrefixSharingAndTenantIsolation() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);

  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 16;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 64 * kGdnBytes;

  QsaUnifiedKvController ctrl(slab, opts);
  const auto prompt = MakeTokens(100, 192);  // 3 exact 64-token pages.

  auto o1 = ctrl.OpenRequest(1, 0, 1, kLocalTenant, prompt, {}, "auto");
  CHECK(o1.ok && o1.matched_tokens == 0);
  slab.StampGdn(0, 0xA5);
  const auto expected_gdn = slab.ReadGdn(0);
  ctrl.CanonicalizeCompleted(0, 192);
  ctrl.SaveRecurrentCheckpointAt(0, 192);

  // Concurrent request 2 sharing the exact 192-token prefix + 20 new tokens!
  auto prompt2 = prompt;
  for (int i = 0; i < 20; ++i) prompt2.push_back(9000 + i);
  auto o2 = ctrl.OpenRequest(2, 1, 2, kLocalTenant, prompt2, {}, "auto");
  CHECK(o2.ok && o2.matched_tokens == 192);
  ctrl.RestoreSlotRecurrentCheckpoint(1);
  CHECK(slab.ReadGdn(1) == expected_gdn);
  // First 3 physical pages MUST be shared zero-copy with slot 0!
  const auto p0 = ctrl.SlotPages(0);
  const auto p1 = ctrl.SlotPages(1);
  CHECK(p1.size() == 4);
  CHECK(p1[0] == p0[0] && p1[1] == p0[1] && p1[2] == p0[2]);
  CHECK(ctrl.Pool().ActiveSharedPageCount() == 3);
  CHECK(ctrl.Pool().DedupSavedTokens() == 192);

  // Abliterated tenant MUST NOT share pages with stock tenant!
  const StateTenant ablated = AblatedTenant(kLocalTenant);
  auto o3 = ctrl.OpenRequest(3, 2, 3, ablated, prompt2, {}, "auto");
  CHECK(o3.ok && o3.matched_tokens == 0);
  const auto p2 = ctrl.SlotPages(2);
  CHECK(p2[0] != p0[0]);

  // Bypass request MUST NOT share pages and MUST NOT retain cold pages on release!
  auto o4 = ctrl.OpenRequest(4, 3, 4, kLocalTenant, prompt2, {}, "bypass");
  CHECK(o4.ok && o4.matched_tokens == 0);

  ctrl.ReleaseSlot(3, prompt2.size(), /*keep_in_cache=*/false);
  ctrl.ReleaseSlot(2, prompt2.size(), /*keep_in_cache=*/true);
  ctrl.ReleaseSlot(1, prompt2.size(), /*keep_in_cache=*/true);
  ctrl.ReleaseSlot(0, prompt.size(), /*keep_in_cache=*/true);
  std::printf("PASS TestPrefixSharingAndTenantIsolation\n");
}

// 4. Thermal-safe async SSD spill & SHA-256 reload (--state-dir) + 75.0 C fail-closed guard.
void TestThermalSafeSsdSpillAndReload() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_kv_spill_test_" + std::to_string(::getpid()));
  const fs::path state_dir = tmp_dir / "state";
  fs::remove_all(tmp_dir);
  fs::create_directories(state_dir);
  ::chmod(state_dir.c_str(), 0700);

  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);

  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 8;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  opts.state_dir = state_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = -1;
  opts.state_disk_max_temp_c = 75;
  opts.runtime_identity_key = "qwen4_moe|fp16|bf16|exact=0|ablate=off|v1";

  {
    QsaUnifiedKvController ctrl(slab, opts);
    CHECK(ctrl.KvPoolStatusJson().find(R"("daily_budget_bytes":null)") != std::string::npos);
    CHECK(ctrl.KvPoolStatusJson().find(R"("nvme_throttle_c":75.0)") != std::string::npos);
    auto& thermal = ctrl.ThermalReaderForTest();
    fs::create_directories(tmp_dir / "proc/self");
    std::ofstream(tmp_dir / "proc/self/mountinfo") << "1 0 0:42 / / rw - nfs4 server:/state rw\n";
    thermal.Configure(state_dir, tmp_dir / "sys", tmp_dir / "proc");
    thermal.StartSampler();
    CHECK(!thermal.SamplerRunningForTest());
    CHECK(ctrl.KvPoolStatusJson().find(R"("spill":{"enabled":true,"state":"idle","nvme_temp_c":40.0)") != std::string::npos);
    const auto prompt = MakeTokens(300, 128);  // 2 full pages.
    auto o1 = ctrl.OpenRequest(1, 0, 1, kLocalTenant, prompt, {}, "auto");
    CHECK(o1.ok);
    const auto pages = ctrl.SlotPages(0);
    slab.StampPage(pages[0], 0x11);
    slab.StampPage(pages[1], 0x22);
    const auto saved_p0 = slab.ReadPage(pages[0]);
    const auto saved_p1 = slab.ReadPage(pages[1]);
    slab.StampGdn(0, 0x77);
    const auto saved_gdn = slab.ReadGdn(0);

    ctrl.CanonicalizeCompleted(0, 128);
    ctrl.SaveRecurrentCheckpointAt(0, 128);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

    // Spill both cold pages + GDN checkpoint to SSD!
    CHECK(ctrl.SpillColdPages(4) == 2);
    ctrl.FlushSpills();
    CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);
    CHECK(ctrl.Pool().Stats().spills_completed == 2);
    CHECK(ctrl.KvPoolStatusJson().find(R"("pages_spilled_total":2)") != std::string::npos);

    // Reopen continuation (128 cached + 1 new token) -> reloads both pages + GDN checkpoint from SSD!
    auto prompt_ext = prompt;
    prompt_ext.push_back(9999);
    slab.StampGdn(0, 0x00);
    auto o2 = ctrl.OpenRequest(2, 0, 2, kLocalTenant, prompt_ext, {}, "auto");
    CHECK(o2.ok && o2.matched_tokens == 128);
    const auto reloaded = ctrl.SlotPages(0);
    CHECK(slab.ReadPage(reloaded[0]) == saved_p0);
    CHECK(slab.ReadPage(reloaded[1]) == saved_p1);
    ctrl.RestoreSlotRecurrentCheckpoint(0);
    CHECK(slab.ReadGdn(0) == saved_gdn);
    CHECK(ctrl.KvPoolStatusJson().find(R"("pages_reloaded_total":2,"checkpoints_reloaded_total":1,)"
                                       R"("write_failures_total":0,"last_write_error":null,"pages_dropped_total":0,)") !=
          std::string::npos);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

    // Thermal gate at >= 75.0 C MUST fail closed (O(1) DropThermal, zero disk writes)!
    ctrl.SetNvmeTempOverrideForTest(75.0);
    const std::string hot_json = ctrl.KvPoolStatusJson();
    CHECK(hot_json.find("\"state\":\"throttled_thermal\"") != std::string::npos);
    const uint64_t spills_before = ctrl.Pool().Stats().spills_completed;
    CHECK(ctrl.SpillColdPages(4) == 2);
    ctrl.FlushSpills();
    CHECK(ctrl.Pool().Stats().spills_completed == spills_before);
    CHECK(ctrl.Pool().GetSpillBudget().Stats().drop_thermal == 2);
    spill_test::CheckDropCounters(ctrl.KvPoolStatusJson(), ctrl.Pool().GetSpillBudget().Stats());
  }
  // A read-only restart must reuse the same pages, without a sampler or any new writes.
  opts.state_disk_write_gib_per_day = 0;
  opts.state_disk_max_temp_c = 0;
  {
    QsaUnifiedKvController ctrl(slab, opts);
    CHECK(!ctrl.ThermalReaderForTest().SamplerRunningForTest());
    const auto status = ctrl.KvPoolStatusJson();
    CHECK(status.find(R"("daily_budget_bytes":0)") != std::string::npos);
    CHECK(status.find(R"("state":"throttled_cap")") != std::string::npos);
    CHECK(status.find(R"("nvme_temp_c":null)") != std::string::npos);
    auto prompt = MakeTokens(300, 128);
    prompt.push_back(9999);
    auto resumed = ctrl.OpenRequest(3, 0, 3, kLocalTenant, prompt, {}, "auto");
    CHECK(resumed.ok && resumed.matched_tokens == 128);
    ctrl.ReleaseSlot(0, 128, true);
    ctrl.SpillColdPages(4);
    ctrl.FlushSpills();
    CHECK(ctrl.Pool().Stats().spills_completed == 0);
    CHECK(ctrl.Pool().GetSpillBudget().Stats().drop_write_cap > 0);
  }
  fs::remove_all(tmp_dir);
  std::printf("PASS TestThermalSafeSsdSpillAndReload\n");
}

// 5. Mid-generation LIFO pause & single-session pool_limit + speculative overflow promotion.
void TestLifoPauseSingleSessionCeilingAndOverflowPromotion() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);

  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;  // Only 4 pages (256 tokens) total!
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;

  QsaUnifiedKvController ctrl(slab, opts);

  // Open req 1 (older, 128 tokens = 2 pages) and req 2 (newer, 128 tokens = 2 pages). Pool is 4/4 full!
  const auto p1 = MakeTokens(1, 128);
  const auto p2 = MakeTokens(500, 128);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, p1, {}, "auto").ok);
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, p2, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.CanonicalizeCompleted(1, 128);

  // Req 1 decodes 3 tokens crossing into page 3 (currently in overflow buffer) ->
  // MUST pause newer req 2 (LIFO), promote 3 rows from overflow -> new page, and continue req 1!
  slab.StampOverflow(0, 0xCC);
  const auto dec1 = ctrl.CommitDecodeTokens(0, MakeTokens(200, 3));
  CHECK(dec1.outcome == QsaCommitOutcome::Ok);
  CHECK(dec1.paused_slots.size() == 1 && dec1.paused_slots[0].slot == 1 && dec1.paused_slots[0].request_id == 2);
  CHECK(slab.overflow_promote_calls == 1);
  CHECK(ctrl.Pool().Stats().preemptions == 1);

  // Now req 1 is the ONLY active sequence (uses 3 pages = 131 tokens). Grow it to fill page 4 (256 tokens),
  // then try to cross 256 -> MUST trigger SingleSessionCeiling (pool_limit=true, finish_reason="length")!
  CHECK(ctrl.CommitDecodeTokens(0, MakeTokens(300, 61)).outcome == QsaCommitOutcome::Ok);  // 192 tokens = 3 pages
  CHECK(ctrl.CommitDecodeTokens(0, MakeTokens(400, 64)).outcome == QsaCommitOutcome::Ok);  // 256 tokens = 4 pages
  const auto ceil = ctrl.CommitDecodeTokens(0, MakeTokens(500, 1));                        // 257 tokens -> exceeds 4 pages!
  CHECK(ceil.outcome == QsaCommitOutcome::SingleSessionCeiling);
  ctrl.ReleaseSlot(0, 256, /*keep_in_cache=*/false);
  CHECK(ctrl.Pool().Counts().free_pages == 4);
  std::printf("PASS TestLifoPauseSingleSessionCeilingAndOverflowPromotion\n");
}

// 6. Exact schema_version: 1 KvPoolStatusJson contract & zero prompt/path/tenant leak check.
void TestKvPoolStatusJsonSchemaAndSanitization() {
  constexpr size_t kPageBytes = 1351680ULL;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(64 * 64, kGdnBytes, 4);

  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  opts.reserve_bytes = 16ULL << 30;
  opts.runtime_identity_key = "/secret/path/never/leak";

  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.42, true});
  ctrl.SetNvmeTempOverrideForTest(51.3);

  const std::string json = ctrl.KvPoolStatusJson();
  CHECK(json.find("\"object\":\"crucible.kv_pool\"") != std::string::npos);
  CHECK(json.find("\"schema_version\":1") != std::string::npos);
  CHECK(json.find("\"supported\":true") != std::string::npos);
  CHECK(json.find("\"page_tokens\":64") != std::string::npos);
  CHECK(json.find("\"page_bytes\":1351680") != std::string::npos);
  CHECK(json.find("\"pages_shared\":0") != std::string::npos);
  CHECK(json.find("\"psi_some_avg10\":0.42") != std::string::npos);
  CHECK(json.find("\"nvme_throttle_c\":0.0") != std::string::npos);
  CHECK(json.find(R"("daily_budget_bytes":322122547200)") != std::string::npos);
  CHECK(json.find("\"state\":\"disabled\"") != std::string::npos);
  CHECK(json.find("/secret/path") == std::string::npos);
  std::printf("PASS TestKvPoolStatusJsonSchemaAndSanitization\n");
}

// 7. End-to-end BatchSession + BatchCommandLoop integration: kv_pool_status, prefix sharing,
//    recoverable kv_pool_busy, LIFO paused event, single-session pool_limit, and interleaved prefill abort.
void TestBatchSessionAndCommandLoopUnifiedKv() {
  struct PooledMockEngine : MockEngine {
    void EnableProfile(bool) {}
    void Report(int) {}
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  struct VecOutput : BatchServeOutput {
    std::vector<std::string> lines;
    void Line(std::string_view line) override { lines.emplace_back(line); }
    void Flush() override {}
  };

  // Ready line emits "kv_pool":true only when kv_pool == true.
  BatchReadyFields rf;
  rf.context = 512;
  rf.streams = 4;
  rf.prefill_rows = 64;
  rf.slot_contexts = "512,512,512,512";
  rf.line_bytes = 65536;
  rf.model = ReadyModelJson();
  rf.kv_pool = false;
  CHECK(BatchReadyLine(rf).find("\"kv_pool\"") == std::string::npos);
  rf.kv_pool = true;
  CHECK(BatchReadyLine(rf).find("\"kv_pool\":true,\"kv_pool_release\":true") != std::string::npos);

  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;  // Tight 4-page (256-token) pool to exercise LIFO pause & pool_limit!
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSession<PooledMockEngine> session(engine, 4);
  session.SetUnifiedKvPool(&ctrl);

  VecOutput out;
  BatchCommandLoop<PooledMockEngine> loop(engine, session, 512, out);

  // 1) kv_pool_status op emits kv_pool event with schema_version: 1 + batch_end.
  CHECK(loop.Handle(R"({"op":"kv_pool_status"})", false));
  CHECK(out.lines.size() == 2);
  CHECK(out.lines[0].find(R"("event":"kv_pool","data":{"object":"crucible.kv_pool","schema_version":1,"supported":true)") !=
        std::string::npos);
  CHECK(out.lines[1].find(R"("event":"batch_end","op":"kv_pool_status")") != std::string::npos);
  out.lines.clear();

  // #297: kv_pool_release emits its event + batch_end, and requires exactly op and target_segments.
  CHECK(loop.Handle(R"({"op":"kv_pool_release","target_segments":0})", false));
  CHECK(out.lines.size() == 2);
  CHECK(out.lines[0].find(R"({"event":"kv_pool_release","data":{"object":"crucible.kv_pool.release","schema_version":1,"supported":true)") == 0);
  CHECK(out.lines[1].find(R"("event":"batch_end","op":"kv_pool_release")") != std::string::npos);
  out.lines.clear();
  bool threw = false;
  try { ParseBatchCommand(R"({"op":"kv_pool_release"})", 512); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw);

  auto make_open_cmd = [](uint64_t id, const std::vector<int>& ids, int max_tok) {
    std::string s = R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[)";
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i) s += ',';
      s += std::to_string(ids[i]);
    }
    s += R"(],"max_tokens":)" + std::to_string(max_tok) + R"(,"spec":0,"stop_ids":[248044]}})";
    return s;
  };

  // 2) Open req 1 (128 tokens = 2 pages) and prefill -> saves checkpoint at 128.
  const auto p1 = MakeTokens(10, 128);
  CHECK(loop.Handle(make_open_cmd(1, p1, 300), false));
  CHECK(out.lines[0].find(R"("event":"opened","request_id":1)") != std::string::npos);
  CHECK(out.lines[0].find(R"("cached_tokens":0)") != std::string::npos);
  out.lines.clear();

  // Prefill req 1 in 2 chunks of 64 tokens -> publishes first token on chunk 2 and saves GDN checkpoint at 128.
  CHECK(loop.Handle(R"({"op":"prefill","request_id":1})", false));
  CHECK(loop.Handle(R"({"op":"prefill","request_id":1})", false));
  CHECK(ctrl.Pool().Counts().active_unique_pages == 2);
  out.lines.clear();

  // 3) Open req 2 sharing exact 128-token prefix + 16 tokens -> cached_tokens == 128, shares 2 pages!
  auto p2 = p1;
  for (int i = 0; i < 16; ++i) p2.push_back(700 + i);
  CHECK(loop.Handle(make_open_cmd(2, p2, 300), false));
  CHECK(out.lines[0].find(R"("cached_tokens":128)") != std::string::npos);
  CHECK(ctrl.Pool().ActiveSharedPageCount() == 2);
  out.lines.clear();
  CHECK(loop.Handle(R"({"op":"prefill","request_id":2})", false));
  out.lines.clear();

  // 4) Pool now has 3/4 active pages (2 shared + 1 private for req 2). Opening req 3 with 128 disjoint tokens
  //    needs 2 pages (only 1 free) -> recoverable kv_pool_busy error, session NOT poisoned!
  const auto p3 = MakeTokens(2000, 128);
  CHECK(loop.Handle(make_open_cmd(3, p3, 16), false));
  CHECK(!session.Poisoned());
  CHECK(out.lines[0].find(R"("event":"error")") != std::string::npos);
  CHECK(out.lines[0].find("kv_pool_busy:") != std::string::npos);
  CHECK(out.lines[0].find(R"("recoverable":true)") != std::string::npos);
  out.lines.clear();

  // 5) Open req 3 with 64 disjoint tokens (uses the 4th and last free page; 4/4 full!).
  const auto p3_short = MakeTokens(2000, 64);
  CHECK(loop.Handle(make_open_cmd(3, p3_short, 16), false));
  CHECK(ctrl.Pool().Counts().free_pages == 0);
  out.lines.clear();

  // 6) Interleaved prefill of req 3 with older decoder req 1: req 1 steps from 128 -> 129 (needs 1 new page!)
  //    -> LIFO pauses newest req 3 (the prefilling request itself!) and aborts prefill cleanly without UAF!
  CHECK(loop.Handle(R"({"op":"prefill","request_id":3,"request_ids":[1],"every":4})", false));
  CHECK(!session.Poisoned());
  bool saw_paused_3 = false;
  bool saw_tok_1 = false;
  for (const auto& l : out.lines) {
    if (l.find(R"("event":"paused","request_id":3)") != std::string::npos) saw_paused_3 = true;
    if (l.find(R"("event":"token","request_id":1)") != std::string::npos) saw_tok_1 = true;
  }
  CHECK(saw_paused_3 && saw_tok_1);
  out.lines.clear();

  // 7) Close req 2 so only req 1 remains active (3 pages used: 129 tokens). Step req 1 to 256 tokens (4 pages),
  //    then 1 more step crosses 256 -> SingleSessionCeiling emits token + done with pool_limit:true!
  CHECK(loop.Handle(R"({"op":"close","request_id":2})", false));
  out.lines.clear();
  bool saw_pool_limit = false;
  for (int step = 0; step < 140; ++step) {
    out.lines.clear();
    CHECK(loop.Handle(R"({"op":"step","request_ids":[1]})", false));
    for (const auto& l : out.lines) {
      if (l.find(R"("event":"done","request_id":1)") != std::string::npos) {
        CHECK(l.find(R"("finish_reason":"length")") != std::string::npos);
        CHECK(l.find(R"("pool_limit":true)") != std::string::npos);
        saw_pool_limit = true;
      }
    }
    if (saw_pool_limit) break;
  }
  CHECK(saw_pool_limit);
  CHECK(session.Active() == 0);

  // 8) #297: status polls keep the server from sending pings, so they do the maintenance of an idle session.
  //    With an open request, they leave the pool alone.
  for (const bool busy : {true, false}) {
    MockQsaKvSlab idle_slab(kPageBytes, kGdnBytes, 4);
    opts.min_segments = 1;
    opts.max_segments = 3;
    opts.cold_max_idle_seconds = 600.0;
    QsaUnifiedKvController idle_ctrl(idle_slab, opts);
    idle_ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    BatchSession<PooledMockEngine> idle_session(engine, 4);
    idle_session.SetUnifiedKvPool(&idle_ctrl);
    BatchCommandLoop<PooledMockEngine> idle_loop(engine, idle_session, 512, out);
    // The open request takes the first segment, so only the guard keeps the cold tail segment.
    if (busy) CHECK(idle_loop.Handle(make_open_cmd(1, MakeTokens(10, 64), 8), false) && idle_session.Active() == 1);
    CHECK(idle_ctrl.OpenRequest(90, 3, 90, kLocalTenant, MakeTokens(3000, 384), {}, "auto").ok);
    idle_ctrl.CanonicalizeCompleted(3, 384);
    idle_ctrl.ReleaseSlot(3, 384, /*keep_in_cache=*/true);
    CHECK(idle_ctrl.Pool().AllocatedSegments() == 2);
    idle_ctrl.AdvanceTimeForTest(std::chrono::seconds(2));  // The open request scanned less than a second ago.
    idle_ctrl.TickMaintenance();  // The age starts here.
    idle_ctrl.AdvanceTimeForTest(std::chrono::seconds(660));
    out.lines.clear();
    CHECK(idle_loop.Handle(R"({"op":"kv_pool_status"})", false));
    CHECK(out.lines.size() == 2);
    CHECK(idle_ctrl.Pool().AllocatedSegments() == (busy ? 2u : 1u));
  }

  // 9) #334: maintenance can move pages, so an exception in it leaves the state uncertain and stops the loop.
  for (const char* op : {"ping", "kv_pool_status"}) {
    MockQsaKvSlab slab2(kPageBytes, kGdnBytes, 4);
    QsaUnifiedKvController fail_ctrl(slab2, opts);
    fail_ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    BatchSession<PooledMockEngine> fail_session(engine, 4);
    fail_session.SetUnifiedKvPool(&fail_ctrl);
    BatchCommandLoop<PooledMockEngine> fail_loop(engine, fail_session, 512, out);
    CHECK(fail_ctrl.OpenRequest(90, 3, 90, kLocalTenant, MakeTokens(3000, 384), {}, "auto").ok);
    fail_ctrl.ReleaseSlot(3, 384, /*keep_in_cache=*/false);
    CHECK(fail_ctrl.Pool().AllocatedSegments() == 2);
    int probes = 0;
    fail_ctrl.SetHostPressureOverrideForTest(std::nullopt);
    fail_ctrl.SetHostPressureProbeForTest([&]() -> nemochonk::HostPressureSample {
      ++probes;
      throw std::runtime_error("injected maintenance failure");
    });
    out.lines.clear();
    CHECK(!fail_loop.Handle(std::string(R"({"op":")") + op + R"("})", false));
    CHECK(probes == 1 && fail_session.Poisoned());
    CHECK(out.lines.size() == 2);
    CHECK(out.lines[0].find("injected maintenance failure") != std::string::npos);
    CHECK(out.lines[0].find(R"("recoverable":false)") != std::string::npos);
    // A poisoned session leaves the pool alone and reports no pool.
    fail_session.TickMaintenance();
    CHECK(fail_session.KvPoolStatusJson().find(R"("supported":false)") != std::string::npos);
    CHECK(probes == 1);
  }
  CHECK(ctrl.Pool().Counts().active_unique_pages == 0);
  std::printf("PASS TestBatchSessionAndCommandLoopUnifiedKv\n");
}

// A held request grows its page table for the appended prompt. A full pool refuses with no change to the slot or a peer.
void TestAppendGrowsTheHeldSlot() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  };
  MockQsaKvSlab slab(64 * 128, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64 * 128;
  opts.recurrent_checkpoint_bytes = 256;
  opts.cache_budget_bytes = 16 * 256;
  QsaUnifiedKvController ctrl(slab, opts);
  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&ctrl);
  ServeRequest first = Request(0, 40);
  first.ids = MakeTokens(10, 60);
  first.pause_at = 3;
  session.Open(1, first, true);
  std::vector<BatchEvent> events;
  while (events.empty()) events = session.Prefill(1);
  auto next = first;
  next.pause_at = 0;
  for (;;) {
    for (const auto& event : events) if (event.token) next.ids.push_back(*event.token);
    if (events.back().held) break;
    events = session.Step({1});
  }
  CHECK(next.ids.size() == 63 && ctrl.SlotTokenCount(0) == 62 && ctrl.Pool().Counts().active_unique_pages == 1);
  session.Open(2, [] { auto r = Request(0, 40); r.ids = MakeTokens(5000, 120); return r; }(), true);
  // The pool has one free page. 150 more tokens need two, and the peer must not pause for them.
  auto large = next;
  for (int id : MakeTokens(900, 150)) large.ids.push_back(id);
  bool busy = false;
  try { session.Append(1, large); } catch (const RecoverableOpenError& error) {
    busy = std::string(error.what()).starts_with("kv_pool_busy:");
  }
  CHECK(busy && !session.Poisoned() && session.Active() == 2 && ctrl.SlotTokenCount(0) == 62);
  CHECK(ctrl.Pool().Counts().active_unique_pages == 3);
  // The 64-token block fills with rows that no kernel has written, so it is not shared before its prefill.
  for (int id : MakeTokens(900, 10)) next.ids.push_back(id);
  // The rows of a held slot are all in its pages. The overflow page has nothing for the new page.
  const auto promoted = slab.overflow_promote_calls;
  CHECK(session.Append(1, next)[0].cached_tokens == 62);
  CHECK(slab.overflow_promote_calls == promoted);
  CHECK(ctrl.SlotTokenCount(0) == 73 && ctrl.Pool().Counts().active_unique_pages == 4);
  CheckBinding(ctrl, slab, 0);
  session.Close(1);
  ServeRequest again = next;
  again.ids.resize(66);
  session.Close(2);
  CHECK(session.Open(3, again, true)[0].cached_tokens == 0);
  session.Close(3);
  // The appended rows run, and the finished blocks serve a later prompt.
  session.Open(4, first, true);
  for (events.clear(); events.empty() || !events.back().held;) events = events.empty() ? session.Prefill(4) : session.Step({4});
  session.Append(4, next);
  const int slot = engine.selected;
  for (events.clear(); events.empty();) events = session.Prefill(4);
  CHECK(std::equal(next.ids.begin(), next.ids.end(), engine.histories[slot].end() - 73));
  while (!events.back().done) events = session.Step({4});
  CHECK(session.Active() == 0 && ctrl.Pool().Counts().active_unique_pages == 0);
  std::printf("PASS TestAppendGrowsTheHeldSlot\n");
}

// The answer after a routed thought runs with other experts. Its pages must not serve the tenant of the thought, when the
// server closes the thought (an append) and when the model does.
void TestTheAnswerOfARoutedThoughtKeepsItsPagesPrivate() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  };
  for (const auto [experts, appended] : {std::pair(0, true), {12, true}, {0, false}, {12, false}}) {
    MockQsaKvSlab slab(64 * 128, 256, 1);
    QsaKvPoolOptions opts;
    opts.max_slots = 1;
    opts.pages_per_segment = 8;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64 * 128;
    opts.recurrent_checkpoint_bytes = 256;
    opts.cache_budget_bytes = 16 * 256;
    QsaUnifiedKvController ctrl(slab, opts);
    PooledMockEngine engine;
    engine.context = 512;
    engine.prefill_rows = 64;
    BatchSession<PooledMockEngine> session(engine, 1);
    session.SetUnifiedKvPool(&ctrl);
    session.SetDecodeCheckpointInterval(kKvPageTokens);
    const auto phases = [&](ServeRequest request, bool thinking, int end) {
      request.think_moe_top_k = experts;
      request.in_thinking = thinking;
      request.think_end_id = 9;
      request.think_moe_end = experts ? end : -1;
      request.tenant = request.base_tenant = request.plain_tenant = PhaseTenant(kLocalTenant, request);
      return request;
    };
    ServeRequest first = Request(0, 100);
    first.ids = MakeTokens(10, 70);
    first.pause_at = appended ? 3 : 0;  // the model writes token 9 itself after 9 more tokens
    first = phases(first, true, -1);
    session.Open(1, first, true);
    auto ids = first.ids;
    const auto run = [&] {
      std::vector<BatchEvent> events;
      while (events.empty()) events = session.Prefill(1);
      for (;; events = session.Step({1})) {
        for (const auto& event : events) if (event.token) ids.push_back(*event.token);
        if (events.back().held || events.back().done) break;
      }
    };
    run();
    if (appended) {
      ServeRequest next = Request(0, 100);
      next.ids = ids;
      next.ids.push_back(9);
      session.Append(1, phases(next, false, int(ids.size())));
      ids = next.ids;
      run();
    }
    // Without a route all finished blocks serve the next turn. With one, only the blocks of the prompt and the thought do.
    CHECK(ids.size() > 140);
    ServeRequest turn = Request(0, 4);
    turn.ids = ids;
    const size_t cached = session.Open(2, phases(turn, true, -1), true)[0].cached_tokens;
    std::printf("experts %d, appended %d: %zu cached\n", experts, appended, cached);
    CHECK(cached == (experts ? 64u : 128u));
    session.Close(2);
  }
  std::printf("PASS TestTheAnswerOfARoutedThoughtKeepsItsPagesPrivate\n");
}

// 8. C1 regression: mid-prefill LIFO pause MUST NOT canonicalize unwritten or half-prefilled GPU pages.
void TestC1MidPrefillLifoPauseNeverCanonicalizesUnwrittenPages() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  const auto p1 = MakeTokens(1, 128);
  const auto p2 = MakeTokens(500, 128);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, p1, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);

  // Open req 2 (2 pages) and prefill ONLY the first 64 tokens (page 1 remains unwritten!).
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, p2, {}, "auto").ok);
  const auto p2_pages = ctrl.SlotPages(1);
  slab.StampPage(p2_pages[0], 0x33);
  slab.StampGdn(1, 0x44);
  ctrl.CanonicalizeCompleted(1, 64);
  ctrl.SaveRecurrentCheckpointAt(1, 64);

  // Req 1 grows by 1 token -> LIFO pauses req 2. Only block 0 (64 tokens) may stay cold; block 1 MUST go Free!
  const auto cr = ctrl.CommitDecodeTokens(0, MakeTokens(200, 1));
  CHECK(cr.outcome == QsaCommitOutcome::Ok);
  CHECK(cr.paused_slots.size() == 1 && cr.paused_slots[0].request_id == 2);
  // Active: 3 pages for req 1. Remaining 1 page holds req 2's written block 0 (cold); unwritten block 1 was freed!
  CHECK(ctrl.Pool().Counts().active_unique_pages == 3);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 1);
  CHECK(ctrl.Pool().Counts().free_pages == 0);

  // Release req 1 without caching and reopen a 129-token prompt with p2's prefix -> MUST match 64, NEVER 128!
  ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/false);
  auto p2_ext = p2;
  p2_ext.push_back(9001);
  auto re = ctrl.OpenRequest(3, 0, 3, kLocalTenant, p2_ext, {}, "auto");
  CHECK(re.ok && re.matched_tokens == 64);
  ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/false);

  // Also test pause at written_tokens == 0: ALL unwritten pages return directly to Free!
  CHECK(ctrl.OpenRequest(4, 0, 4, kLocalTenant, p1, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  const auto p3 = MakeTokens(1500, 128);
  CHECK(ctrl.OpenRequest(5, 1, 5, kLocalTenant, p3, {}, "auto").ok);  // written_tokens == 0!
  const auto cr2 = ctrl.CommitDecodeTokens(0, MakeTokens(201, 1));
  CHECK(cr2.outcome == QsaCommitOutcome::Ok && cr2.paused_slots.size() == 1);
  // Neither unwritten block of req 5 may enter cold cache -> 3 active + 1 free + 0 cold!
  CHECK(ctrl.Pool().Counts().active_unique_pages == 3);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);
  CHECK(ctrl.Pool().Counts().free_pages == 1);
  ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/false);
  std::printf("PASS TestC1MidPrefillLifoPauseNeverCanonicalizesUnwrittenPages\n");
}

// 9. C2 regression: exact 64-token-multiple prompt repeat MUST leave at least 1 token for Prefill (R > 0).
void TestC2ExactMultiplePromptMatchNeverCrashesPrefill() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 8;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&ctrl);

  ServeRequest req;
  req.ids = MakeTokens(100, 128);  // Exact 2 * 64 tokens.
  req.max_tokens = 8;
  req.spec = 0;
  req.stop_ids = {248044};

  auto open1 = session.Open(1, req, /*deferred=*/true);
  CHECK(open1.size() == 1 && open1[0].cached_tokens == 0);
  CHECK(session.Prefill(1).empty());          // First 64 tokens -> saves checkpoint at 64.
  auto first1 = session.Prefill(1);           // Second 64 tokens -> saves checkpoint at 128 + emits token!
  CHECK(!first1.empty() && first1[0].token.has_value());
  session.Close(1);

  // Exact mode omits the intermediate checkpoint. Otherwise leave one page for prediction.
  auto open2 = session.Open(2, req, /*deferred=*/true);
  CHECK(open2.size() == 1 && open2[0].cached_tokens == (NumericsExact() ? 0u : 64u));
  if (NumericsExact()) CHECK(session.Prefill(2).empty());
  auto first2 = session.Prefill(2);
  CHECK(!first2.empty() && first2[0].token.has_value());
  CHECK(*first2[0].token == *first1[0].token);
  session.Close(2);

  // Reopen an exact 64-token prompt whose 64-token prefix is cached -> MUST clamp match to 0 (prefill all 64)!
  ServeRequest req64 = req;
  req64.ids = MakeTokens(100, 64);
  auto open3 = session.Open(3, req64, /*deferred=*/true);
  CHECK(open3.size() == 1 && open3[0].cached_tokens == 0);
  auto first3 = session.Prefill(3);
  CHECK(!first3.empty() && first3[0].token.has_value());
  session.Close(3);
  std::printf("PASS TestC2ExactMultiplePromptMatchNeverCrashesPrefill\n");
}

// 10. C3 regression: speculative decode with replay > 0 (unfolded gpend) MUST skip SaveRecurrentCheckpointAt,
//     and slab returning false on SaveRecurrentCheckpoint MUST NOT attach a checkpoint.
void TestC3SpeculativeReplaySkipsRecurrentCheckpointSave() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 8;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  int fake_replay = 2;
  BatchSpecHooks hooks;
  hooks.check = [](const ServeRequest&) { return std::string{}; };
  hooks.open = [](uint64_t, int, const ServeRequest&, size_t) {};
  hooks.chunk = [](uint64_t, size_t, int, bool) {};
  hooks.first = [](uint64_t, int) {};
  hooks.step = [](uint64_t, int, size_t, uint64_t) -> std::vector<int> { return {701, 702}; };  // 2 tokens -> lands on 64!
  hooks.counts = [](uint64_t) { return BatchDraftCounts{1, 1, 1}; };
  hooks.replay = [&](uint64_t) -> int { return fake_replay; };
  hooks.close = [](uint64_t) {};

  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetSpecHooks(hooks);
  session.SetUnifiedKvPool(&ctrl);
  session.SetDecodeCheckpointInterval(kKvPageTokens);

  ServeRequest req;
  req.ids = MakeTokens(10, 62);  // 62 tokens; 2 accepted tokens in SpecStep land right on 64!
  req.max_tokens = 16;
  req.spec = 1;
  req.stop_ids = {248044};

  auto open1 = session.Open(1, req, /*deferred=*/false);
  CHECK(!open1.empty());
  CHECK(slab.save_gdn_calls == 0);

  // SpecStep lands on token 64 with replay == 2 -> MUST skip SaveRecurrentCheckpointAt!
  fake_replay = 2;
  auto ev1 = session.SpecStep(1);
  CHECK(!ev1.empty());
  CHECK(ctrl.SlotTokenCount(0) == 64);
  CHECK(slab.save_gdn_calls == 0);
  session.Close(1);

  // Now test replay == 0 -> SaveRecurrentCheckpointAt succeeds on 64-token boundary!
  fake_replay = 0;
  auto open2 = session.Open(2, req, /*deferred=*/false);
  CHECK(!open2.empty());
  auto ev2 = session.SpecStep(2);
  CHECK(!ev2.empty());
  CHECK(ctrl.SlotTokenCount(0) == 64);
  CHECK(slab.save_gdn_calls == 1);
  session.Close(2);

  // Defense-in-depth: slab returning false on SaveRecurrentCheckpoint MUST NOT attach a checkpoint!
  const auto p3 = MakeTokens(800, 64);
  CHECK(ctrl.OpenRequest(3, 0, 3, kLocalTenant, p3, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 64);
  slab.refuse_next_save_gdn_ = true;
  const int before = slab.save_gdn_calls;
  ctrl.SaveRecurrentCheckpointAt(0, 64);
  CHECK(slab.save_gdn_calls == before);
  const auto plan = ctrl.Pool().PlanPrefix(kLocalTenant, p3, {});
  CHECK(plan.matched_nodes.size() == 1);
  CHECK(!ctrl.Pool().GetNodeGdpCheckpoint(plan.matched_nodes[0]).has_value());
  ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/false);
  std::printf("PASS TestC3SpeculativeReplaySkipsRecurrentCheckpointSave\n");
}

// 11. C4 regression: BatchSession::Step where spec_.commit LIFO-pauses a peer in BOTH [A, B] and [B, A] orders.
void TestC4StepSpecCommitLifoPauseBothOrders() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  for (bool reverse_order : {false, true}) {
    constexpr size_t kPageBytes = 64 * 128;
    constexpr size_t kGdnBytes = 256;
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 4;  // Tight 4-page pool: A=2 pages (128), B=2 pages (128) -> full!
    opts.min_segments = 1;
    opts.max_segments = 1;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.cache_budget_bytes = 16 * kGdnBytes;
    QsaUnifiedKvController ctrl(slab, opts);

    PooledMockEngine engine;
    engine.context = 512;
    engine.prefill_rows = 64;
    BatchSpecHooks hooks;
    hooks.check = [](const ServeRequest&) { return std::string{}; };
    hooks.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    hooks.chunk = [](uint64_t, size_t, int, bool) {};
    hooks.first = [](uint64_t, int) {};
    hooks.commit = [](uint64_t, int last) -> std::optional<int> { return (last + 1) % 1000; };
    hooks.packed = [](const std::vector<uint64_t>&, const std::vector<int>&, const std::vector<int>&) {};
    hooks.counts = [](uint64_t) { return BatchDraftCounts{}; };
    hooks.replay = [](uint64_t) -> int { return 0; };
    hooks.close = [](uint64_t) {};

    BatchSession<PooledMockEngine> session(engine, 2);
    session.SetSpecHooks(hooks);
    session.SetUnifiedKvPool(&ctrl);

    ServeRequest reqA;
    reqA.ids = MakeTokens(10, 128);
    reqA.max_tokens = 16;
    reqA.spec = 1;
    reqA.stop_ids = {248044};
    CHECK(!session.Open(1, reqA, /*deferred=*/false).empty());

    ServeRequest reqB;
    reqB.ids = MakeTokens(1000, 128);
    reqB.max_tokens = 16;
    reqB.spec = 0;
    reqB.stop_ids = {248044};
    CHECK(!session.Open(2, reqB, /*deferred=*/false).empty());

    // Step in [A, B] or [B, A] order: A's spec_.commit crosses 128 -> 129, LIFO-pausing B!
    const std::vector<uint64_t> step_ids = reverse_order ? std::vector<uint64_t>{2, 1} : std::vector<uint64_t>{1, 2};
    const auto ev = session.Step(step_ids);
    bool saw_paused_b = false;
    bool saw_token_a = false;
    for (const auto& e : ev) {
      if (e.request_id == 2 && e.paused) saw_paused_b = true;
      if (e.request_id == 1 && e.token.has_value()) saw_token_a = true;
    }
    CHECK(saw_paused_b && saw_token_a);
    CHECK(!session.Poisoned());
    CHECK(session.Active() == 1);
    session.Close(1);
  }
  std::printf("PASS TestC4StepSpecCommitLifoPauseBothOrders\n");
}

// 12. H1 & H2 regressions: CommitDecodeTokens drains in-flight SSD spills before ceiling/preemption,
//     and ExecuteShrinkTailSegment(allow_spill_cold=true) spills attached GDN checkpoints so reload hits!
void TestH1H2CommitDrainsSpillingPagesAndIdleShrinkSpillsGdp() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_kv_h1h2_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  ::chmod(tmp_dir.c_str(), 0700);

  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;

  // H1: in-flight spilling page is flushed & reclaimed by CommitDecodeTokens instead of hitting SingleSessionCeiling.
  {
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 2;  // 2 pages total!
    opts.min_segments = 1;
    opts.max_segments = 1;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.cache_budget_bytes = 16 * kGdnBytes;
    opts.state_dir = (tmp_dir / "h1").string();
    fs::create_directories(opts.state_dir);
    ::chmod(opts.state_dir.c_str(), 0700);
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.state_disk_write_delay_ms = 30;
    opts.runtime_identity_key = "qwen4_h1_test";

    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(45.0);
    // Create 1 cold page and start async spill (still in-flight for 30ms!).
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1, 64), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 64);
    ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/true);
    CHECK(ctrl.SpillColdPages(1) == 1);
    CHECK(ctrl.Pool().Counts().spilling_pages == 1);

    // Open req 2 on the remaining 1 free page (64 tokens) -> 0 free, 0 cold, 1 spilling!
    CHECK(ctrl.OpenRequest(2, 0, 2, kLocalTenant, MakeTokens(200, 64), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 64);
    CHECK(ctrl.Pool().Counts().free_pages == 0);
    CHECK(ctrl.Pool().Counts().spilling_pages == 1);

    // Decode 1 token crossing page boundary -> MUST flush & drain the spilling page and succeed!
    const auto cr = ctrl.CommitDecodeTokens(0, MakeTokens(300, 1));
    CHECK(cr.outcome == QsaCommitOutcome::Ok);
    CHECK(ctrl.Pool().Counts().spilling_pages == 0);
    ctrl.ReleaseSlot(0, 65, /*keep_in_cache=*/false);

    // A new prompt also needs to reclaim a page that is still in the writer.
    CHECK(ctrl.OpenRequest(3, 0, 3, kLocalTenant, MakeTokens(400, 64), {}, "auto").ok);
    ctrl.ReleaseSlot(0, 64, true);
    CHECK(ctrl.SpillColdPages(1) == 1);
    CHECK(ctrl.OpenRequest(4, 0, 4, kLocalTenant, MakeTokens(500, 64), {}, "auto").ok);
    CHECK(ctrl.Pool().Counts().spilling_pages == 1);
    CHECK(ctrl.OpenRequest(5, 1, 5, kLocalTenant, MakeTokens(600, 64), {}, "auto").ok);
    CHECK(ctrl.Pool().ActiveSequenceCount() == 2 && !ctrl.Pool().Counts().spilling_pages);
    ctrl.ReleaseSlot(1, 0, false);
    ctrl.ReleaseSlot(0, 0, false);
    ctrl.Pool().CheckInvariants();
  }

  // H2: ExecuteShrinkTailSegment(allow_spill_cold=true) spills BOTH KV pages AND GDN checkpoints!
  {
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
    QsaKvPoolOptions opts;
    opts.max_slots = 4;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.max_segments = 2;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.cache_budget_bytes = 16 * kGdnBytes;
    opts.reserve_bytes = 1ULL << 30;
    opts.state_dir = (tmp_dir / "h2").string();
    fs::create_directories(opts.state_dir);
    ::chmod(opts.state_dir.c_str(), 0700);
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.runtime_identity_key = "qwen4_h2_test";

    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(45.0);
    ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});

    // Req 1 fills segment 0 (pages 0, 1); Req 2 expands to segment 1 (pages 2, 3)!
    const auto p1 = MakeTokens(1, 128);
    const auto p2 = MakeTokens(500, 128);
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, p1, {}, "auto").ok);
    CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, p2, {}, "auto").ok);
    CHECK(ctrl.Pool().AllocatedSegments() == 2);

    const auto pages2 = ctrl.SlotPages(1);
    slab.StampPage(pages2[0], 0xA1);
    slab.StampPage(pages2[1], 0xB2);
    const auto saved_p0 = slab.ReadPage(pages2[0]);
    const auto saved_p1 = slab.ReadPage(pages2[1]);
    slab.StampGdn(1, 0xC3);
    const auto saved_gdn = slab.ReadGdn(1);
    ctrl.CanonicalizeCompleted(1, 128);
    ctrl.SaveRecurrentCheckpointAt(1, 128);

    // Release req 2 to cold cache (in tail segment 1) and release req 1 without caching.
    ctrl.ReleaseSlot(1, 128, /*keep_in_cache=*/true);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);

    // Idle shrink tail segment 1 with allow_spill_cold=true -> spills pages2 + GDN checkpoint to SSD!
    ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    ctrl.FlushSpills();
    CHECK(ctrl.Pool().AllocatedSegments() == 1);
    CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);

    // Reopen p2 + 1 token -> MUST reload BOTH KV pages AND GDN checkpoint spilled during idle shrink!
    auto p2_ext = p2;
    p2_ext.push_back(7777);
    slab.StampGdn(0, 0x00);
    auto re = ctrl.OpenRequest(3, 0, 3, kLocalTenant, p2_ext, {}, "auto");
    CHECK(re.ok && re.matched_tokens == 128);
    const auto rel = ctrl.SlotPages(0);
    CHECK(slab.ReadPage(rel[0]) == saved_p0);
    CHECK(slab.ReadPage(rel[1]) == saved_p1);
    ctrl.RestoreSlotRecurrentCheckpoint(0);
    CHECK(slab.ReadGdn(0) == saved_gdn);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
  }

  fs::remove_all(tmp_dir);
  std::printf("PASS TestH1H2CommitDrainsSpillingPagesAndIdleShrinkSpillsGdp\n");
}

// 13. H3 regression: BatchSession::Open throwing after kv_pool_->OpenRequest MUST release slot and pages.
void TestH3OpenThrowRollsBackKvPoolSlot() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSpecHooks hooks;
  hooks.check = [](const ServeRequest&) { return std::string{}; };
  hooks.open = [](uint64_t, int, const ServeRequest&, size_t) { throw std::runtime_error("injected open failure"); };
  hooks.chunk = [](uint64_t, size_t, int, bool) {};
  hooks.first = [](uint64_t, int) {};
  hooks.step = [](uint64_t, int, size_t, uint64_t) -> std::vector<int> { return {1}; };
  hooks.close = [](uint64_t) {};

  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetSpecHooks(hooks);
  session.SetUnifiedKvPool(&ctrl);

  ServeRequest req;
  req.ids = MakeTokens(10, 128);
  req.max_tokens = 8;
  req.spec = 1;

  bool threw = false;
  try {
    (void)session.Open(1, req, /*deferred=*/true);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(!ctrl.SlotActive(0));
  CHECK(ctrl.Pool().Counts().active_unique_pages == 0);
  CHECK(ctrl.Pool().Counts().free_pages == 4);
  CheckBinding(ctrl, slab, 0);
  // The session guard is armed only after OpenRequest returns. An upload
  // failure inside OpenRequest must also leave the slot reusable.
  slab.fail_next_bind_ = true;
  try {
    (void)ctrl.OpenRequest(1, 0, 1, kLocalTenant, req.ids, {}, "auto");
    CHECK(false);
  } catch (const std::runtime_error&) {
    CHECK(!slab.fail_next_bind_);
  }
  CHECK(!ctrl.SlotActive(0) && ctrl.Pool().Counts().free_pages == 4);
  CheckBinding(ctrl, slab, 0);
  const int binds = slab.bind_calls;
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, req.ids, {}, "auto").ok);
  CHECK(slab.bind_calls == binds + 1);
  CheckBinding(ctrl, slab, 0);
  ctrl.ReleaseSlot(0, 0, false);
  std::printf("PASS TestH3OpenThrowRollsBackKvPoolSlot\n");
}

// 14. M2, M3, L1, L3 regressions: refresh skips D2H GDN save, SingleSessionCeiling sets ceiling pressure_state,
//     ckpt_lru_ stays bounded on evictions, and absent PSI emits null.
void TestM2M3L1L3RefreshCeilingLruAndNullPsi() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 2;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 64 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  // L3: absent PSI emits null (not 0.00).
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, std::nullopt, true});
  CHECK(ctrl.KvPoolStatusJson().find("\"psi_some_avg10\":null") != std::string::npos);

  // M2: cache_control == "refresh" skips synchronous D2H GDN checkpoint copy.
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1, 64), {}, "refresh").ok);
  ctrl.CanonicalizeCompleted(0, 64);
  ctrl.SaveRecurrentCheckpointAt(0, 64);
  CHECK(slab.save_gdn_calls == 0);
  ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/false);

  // L1: repeatedly creating & evicting checkpoints keeps ckpt_lru_.size() == ckpt_store_.size()!
  for (int i = 0; i < 12; ++i) {
    CHECK(ctrl.OpenRequest(uint64_t(10 + i), 0, uint64_t(10 + i), kLocalTenant, MakeTokens(1000 + i * 100, 64), {},
                           "auto")
              .ok);
    ctrl.CanonicalizeCompleted(0, 64);
    ctrl.SaveRecurrentCheckpointAt(0, 64);
    ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/true);
  }
  CHECK(ctrl.CheckpointLruSizeForTest() == ctrl.CheckpointStoreSizeForTest());
  CHECK(ctrl.CheckpointLruSizeForTest() <= 2);

  // M3: SingleSessionCeiling sets pressure_ceiling_ = true -> pressure_state == "ceiling",
  //     and releasing the slot restores pressure_state to "normal".
  CHECK(ctrl.OpenRequest(99, 0, 99, kLocalTenant, MakeTokens(5000, 128), {}, "auto").ok);
  const auto ceil = ctrl.CommitDecodeTokens(0, MakeTokens(6000, 1));
  CHECK(ceil.outcome == QsaCommitOutcome::SingleSessionCeiling);
  CHECK(ctrl.KvPoolStatusJson().find("\"pressure_state\":\"ceiling\"") != std::string::npos);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
  CHECK(ctrl.KvPoolStatusJson().find("\"pressure_state\":\"normal\"") != std::string::npos);
  std::printf("PASS TestM2M3L1L3RefreshCeilingLruAndNullPsi\n");
}

// 15. Round 2 regressions (H-R2-1 & L-R2-1):
//     (A) Multi-bucket VerifyStep({1, 2}) where Bucket 0 LIFO-pauses Bucket 1 (id=2) without throwing std::out_of_range.
//     (B) Multi-bucket VerifyStep({1, 2}) while a 3rd active request (id=3, not in ids) is LIFO-paused and its
//         paused=true event is preserved in the returned vector.
//     (C) Non-finite psi_some_avg10 (NaN, +Inf, -Inf) emits valid JSON null.
void TestHR21MultiBucketVerifyLifoPauseAndLR21NonFinitePsi() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;

  // (A) 4-page pool: id=1 (2 pages, stock route -> Bucket 0) and id=2 (2 pages, think_moe_top_k=4 -> Bucket 1).
  //     Bucket 0 grows 128 -> 129 and LIFO-pauses id=2 before Bucket 1 runs.
  {
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 4;
    opts.min_segments = 1;
    opts.max_segments = 1;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.cache_budget_bytes = 16 * kGdnBytes;
    QsaUnifiedKvController ctrl(slab, opts);

    // L-R2-1: NaN, +Inf, -Inf PSI values must emit JSON null.
    for (double bad_psi : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
      ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, bad_psi, true});
      CHECK(ctrl.KvPoolStatusJson().find("\"psi_some_avg10\":null") != std::string::npos);
    }

    PooledMockEngine engine;
    engine.context = 512;
    engine.prefill_rows = 64;
    BatchSession<PooledMockEngine> session(engine, 2);
    session.SetUnifiedKvPool(&ctrl);

    ServeRequest req1;
    req1.ids = MakeTokens(10, 128);
    req1.max_tokens = 16;
    req1.spec = 0;
    req1.stop_ids = {248044};
    CHECK(!session.Open(1, req1, /*deferred=*/false).empty());

    ServeRequest req2;
    req2.ids = MakeTokens(1000, 128);
    req2.max_tokens = 16;
    req2.spec = 0;
    req2.think_moe_top_k = 4;  // Distinct route -> Bucket 1!
    req2.stop_ids = {248044};
    CHECK(!session.Open(2, req2, /*deferred=*/false).empty());

    const auto ev = session.VerifyStep({1, 2});
    bool saw_tok_1 = false;
    bool saw_paused_2 = false;
    for (const auto& e : ev) {
      if (e.request_id == 1 && e.token.has_value()) saw_tok_1 = true;
      if (e.request_id == 2 && e.paused) saw_paused_2 = true;
    }
    CHECK(saw_tok_1 && saw_paused_2);
    CHECK(!session.Poisoned());
    CHECK(session.Active() == 1);
    session.Close(1);
  }

  // (B) 6-page pool: id=1 (2 pages, Bucket 0), id=2 (2 pages, Bucket 1), id=3 (2 pages, newest admit_order, NOT in ids).
  //     VerifyStep({1, 2}) grows id=1 (128 -> 129), LIFO-pausing id=3. id=3's paused=true event MUST be returned!
  {
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 3);
    QsaKvPoolOptions opts;
    opts.max_slots = 3;
    opts.pages_per_segment = 6;
    opts.min_segments = 1;
    opts.max_segments = 1;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.cache_budget_bytes = 16 * kGdnBytes;
    QsaUnifiedKvController ctrl(slab, opts);

    PooledMockEngine engine;
    engine.context = 512;
    engine.prefill_rows = 64;
    BatchSession<PooledMockEngine> session(engine, 3);
    session.SetUnifiedKvPool(&ctrl);

    ServeRequest req1;
    req1.ids = MakeTokens(10, 128);
    req1.max_tokens = 16;
    req1.spec = 0;
    req1.stop_ids = {248044};
    CHECK(!session.Open(1, req1, /*deferred=*/false).empty());

    ServeRequest req2;
    req2.ids = MakeTokens(1000, 128);
    req2.max_tokens = 16;
    req2.spec = 0;
    req2.think_moe_top_k = 4;  // Distinct route -> Bucket 1!
    req2.stop_ids = {248044};
    CHECK(!session.Open(2, req2, /*deferred=*/false).empty());

    ServeRequest req3;
    req3.ids = MakeTokens(2000, 128);
    req3.max_tokens = 16;
    req3.spec = 0;
    req3.stop_ids = {248044};
    CHECK(!session.Open(3, req3, /*deferred=*/false).empty());

    const auto ev = session.VerifyStep({1, 2});
    bool saw_tok_1 = false;
    bool saw_tok_2 = false;
    bool saw_paused_3 = false;
    for (const auto& e : ev) {
      if (e.request_id == 1 && e.token.has_value()) saw_tok_1 = true;
      if (e.request_id == 2 && e.token.has_value()) saw_tok_2 = true;
      if (e.request_id == 3 && e.paused) saw_paused_3 = true;
    }
    CHECK(saw_tok_1 && saw_tok_2 && saw_paused_3);
    CHECK(!session.Poisoned());
    CHECK(session.Active() == 2);
    session.Close(1);
    session.Close(2);
  }
  std::printf("PASS TestHR21MultiBucketVerifyLifoPauseAndLR21NonFinitePsi\n");
}

// A request that ends in one route bucket gives its pages to the newest request of another bucket. The buckets publish
// together, so the newest request does not pause for pages that are free at the end of the pass.
void TestAnEndInOneBucketServesTheOthers() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  };
  MockQsaKvSlab slab(64 * 128, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;  // two pages for each prompt
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64 * 128;
  opts.recurrent_checkpoint_bytes = 256;
  opts.cache_budget_bytes = 16 * 256;
  QsaUnifiedKvController ctrl(slab, opts);
  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&ctrl);
  ServeRequest ends = Request(0, 2);
  ends.ids = MakeTokens(10, 128);
  ends.think_moe_top_k = 4;  // its bucket runs after the stock one
  ServeRequest grows = Request(0, 16);
  grows.ids = MakeTokens(1000, 128);
  session.Open(1, ends, /*deferred=*/false);
  session.Open(2, grows, /*deferred=*/false);
  const auto events = session.VerifyStep({1, 2});
  CHECK(std::ranges::any_of(events, [](const BatchEvent& e) { return e.request_id == 1 && e.done && !e.pool_limit; }));
  CHECK(std::ranges::any_of(events, [](const BatchEvent& e) { return e.request_id == 2 && e.token; }));
  CHECK(std::ranges::none_of(events, [](const BatchEvent& e) { return e.paused; }));
  CHECK(session.Active() == 1 && ctrl.SlotTokenCount(1) == 129);
  session.Close(2);
  std::printf("PASS TestAnEndInOneBucketServesTheOthers\n");
}

// 16. Eager async write-through for proven (shared-prefix) pages + 73.0 C thermal gate.
void TestEagerWriteThroughSharedPrefixAndThermalGate() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_wt_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  ::chmod(tmp_dir.c_str(), 0700);
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;

  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.state_dir = tmp_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen4-test-wt";

  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetNvmeTempOverrideForTest(40.0);

  const auto shared_prefix = MakeTokens(1000, 128);
  // Request 1: cold probation pages -> NOT eagerly written through on release.
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, shared_prefix, {}, "auto").ok);
  const auto p1 = ctrl.SlotPages(0);
  slab.StampPage(p1[0], 0x31);
  slab.StampPage(p1[1], 0x32);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  ctrl.SpillStore()->Flush();
  CHECK(ctrl.SpillStore()->SpilledPagesOnDisk() == 0);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 2);

  // Request 2 hits shared_prefix -> promotes pages to proven -> eager async write-through on release
  // WITHOUT calling FlushSpills() (so shared prefix survives SIGKILL while staying ColdCached in RAM).
  auto req2 = shared_prefix;
  req2.push_back(9999);
  auto r2 = ctrl.OpenRequest(2, 0, 2, kLocalTenant, req2, {}, "auto");
  CHECK(r2.ok && r2.matched_tokens == 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  ctrl.SpillStore()->Flush();
  CHECK(ctrl.SpillStore()->SpilledPagesOnDisk() == 2);
  CHECK(ctrl.SpillStore()->ProtectedBytesOnDisk() > 0);
  // Pages MUST remain ColdCached in RAM (write-through does not evict).
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 2);

  // Thermal gate (>= 73.0 C) must block eager write-through for a new shared prefix.
  ctrl.SetNvmeTempOverrideForTest(75.0);
  const auto hot_prefix = MakeTokens(2000, 128);
  CHECK(ctrl.OpenRequest(3, 0, 3, kLocalTenant, hot_prefix, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  auto req4 = hot_prefix;
  req4.push_back(8888);
  CHECK(ctrl.OpenRequest(4, 0, 4, kLocalTenant, req4, {}, "auto").ok);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  ctrl.SpillStore()->Flush();
  CHECK(ctrl.SpillStore()->SpilledPagesOnDisk() == 2);  // Blocked by 73.0 C thermal gate.

  // Transient thermal recovery: cooling below 73.0 C must drain ALL queued nodes (including the first one
  // that tripped budget_stopped) without dropping any page.
  ctrl.SetNvmeTempOverrideForTest(40.0);
  CHECK(ctrl.EnqueueProvenWriteThroughs() == 2);
  ctrl.SpillStore()->Flush();
  CHECK(ctrl.SpillStore()->SpilledPagesOnDisk() == 4);
  CHECK(ctrl.Pool().Counts().cold_cached_pages >= 2);

  fs::remove_all(tmp_dir);
  std::printf("PASS TestEagerWriteThroughSharedPrefixAndThermalGate\n");
}

// 17. Bounded protected class in KvPageSpillStore::EnforceDiskCapLocked + restart flag persistence.
void TestBoundedProtectedDiskCapAndRestartPersistence() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_prot_cap_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  ::chmod(tmp_dir.c_str(), 0700);
  constexpr size_t kPayloadBytes = 4096;
  constexpr size_t kFileBytes = 144 + kPayloadBytes + 32;  // Header + payload + digest.

  crucible::nemochonk::SpillStoreConfig scfg;
  scfg.state_dir = tmp_dir.string();
  scfg.max_disk_bytes = 4 * kFileBytes;  // Fits 4 files total; protected cap = 2 files (50%).
  scfg.page_payload_bytes = kPayloadBytes;
  scfg.runtime_identity = crucible::nemochonk::KvPageSpillStore::ComputeRuntimeIdentity("prot-cap-test");

  auto make_key = [](uint8_t tag) {
    crucible::PageKey k{};
    k.prefix_block_hash[0] = tag;
    return k;
  };
  const std::vector<uint8_t> payload(kPayloadBytes, 0xAB);

  {
    crucible::nemochonk::KvPageSpillStore store(scfg);
    // Write 2 protected pages (fills 50% protected cap).
    store.EnqueueSpill(0, make_key(1), payload, 1, /*is_protected=*/true);
    store.EnqueueSpill(1, make_key(2), payload, 1, /*is_protected=*/true);
    store.Flush();
    CHECK(store.HasPage(make_key(1)) && store.HasPage(make_key(2)));

    // Burst 6 probation pages -> MUST evict only probation pages; protected keys 1 and 2 MUST survive.
    for (uint8_t i = 10; i < 16; ++i) {
      store.EnqueueSpill(i, make_key(i), payload, 1, /*is_protected=*/false);
    }
    store.Flush();
    CHECK(store.HasPage(make_key(1)) && store.HasPage(make_key(2)));
    CHECK(store.SpilledPagesOnDisk() <= 4);
  }

  // Reopen store (simulating restart) -> kFlagProtected must persist across ScanExistingFiles.
  {
    crucible::nemochonk::KvPageSpillStore store(scfg);
    CHECK(store.HasPage(make_key(1)) && store.HasPage(make_key(2)));
    for (uint8_t i = 20; i < 26; ++i) {
      store.EnqueueSpill(i, make_key(i), payload, 1, /*is_protected=*/false);
    }
    store.Flush();
    CHECK(store.HasPage(make_key(1)) && store.HasPage(make_key(2)));

    // Writing 4 NEW protected pages must demote stale protected keys 1 and 2 so they age out cleanly.
    for (uint8_t i = 30; i < 34; ++i) {
      store.EnqueueSpill(i, make_key(i), payload, 1, /*is_protected=*/true);
    }
    store.Flush();
    CHECK(!store.HasPage(make_key(1)) && !store.HasPage(make_key(2)));
    CHECK(store.HasPage(make_key(32)) && store.HasPage(make_key(33)));
  }

  fs::remove_all(tmp_dir);
  std::printf("PASS TestBoundedProtectedDiskCapAndRestartPersistence\n");
}

}  // namespace

// Issue #168: with --state-dir, every decode command read NVMe hwmon sysfs (a SMART admin command
// per temp*_input) and /proc pressure files on the GPU submission thread. Decode commands must do
// neither; the thermal sampler thread and the maintenance commands (open, close, ping) do them.
void TestDecodeCommandsDoNoHostProbes() {
  struct PooledMockEngine : MockEngine {
    void EnableProfile(bool) {}
    void Report(int) {}
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
    }
  };
  struct VecOutput : BatchServeOutput {
    std::vector<std::string> lines;
    void Line(std::string_view line) override { lines.emplace_back(line); }
    void Flush() override {}
  };
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / ("qwen4_hotpath_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "hwmon/hwmon0");
  fs::create_directories(root / "state");
  ::chmod((root / "state").c_str(), 0700);
  auto write_file = [](const fs::path& p, const char* s) {
    std::FILE* fp = std::fopen(p.c_str(), "w");
    CHECK(fp != nullptr);
    std::fputs(s, fp);
    std::fclose(fp);
  };
  write_file(root / "hwmon/hwmon0/name", "nvme\n");
  write_file(root / "hwmon/hwmon0/temp1_input", "41000\n");

  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  opts.state_dir = (root / "state").string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen4-test-hotpath";
  {
    QsaUnifiedKvController ctrl(slab, opts);
    int pressure_probes = 0;
    ctrl.SetHostPressureProbeForTest([&] {
      ++pressure_probes;
      return nemochonk::HostPressureSample{64ULL << 30, 0.0, true};
    });
    auto& thermal = ctrl.ThermalReaderForTest();
    thermal.SetHwmonRootForTest(root / "hwmon");
    thermal.SetSamplePeriodForTest(std::chrono::milliseconds(0));
    CHECK(thermal.RefreshNow() == 41.0);

    PooledMockEngine engine;
    engine.context = 512;
    engine.prefill_rows = 64;
    BatchSession<PooledMockEngine> session(engine, 2);
    session.SetUnifiedKvPool(&ctrl);
    VecOutput out;
    BatchCommandLoop<PooledMockEngine> loop(engine, session, 512, out);
    auto open_cmd = [](uint64_t id, const std::vector<int32_t>& ids, int max_tok) {
      std::string s = R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[)";
      for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ',';
        s += std::to_string(ids[i]);
      }
      s += R"(],"max_tokens":)" + std::to_string(max_tok) + R"(,"spec":0,"stop_ids":[248044]}})";
      return s;
    };

    // Leave 2 segments with cold pages so a contraction check is possible after every command.
    CHECK(loop.Handle(open_cmd(1, MakeTokens(3000, 320), 2), false));
    for (int chunk = 0; chunk < 5; ++chunk) CHECK(loop.Handle(R"({"op":"prefill","request_id":1})", false));
    CHECK(loop.Handle(R"({"op":"close","request_id":1})", false));
    CHECK(ctrl.Pool().AllocatedSegments() == 2);
    CHECK(ctrl.Pool().CanShrinkTailSegment());

    CHECK(loop.Handle(open_cmd(2, MakeTokens(500, 60), 40), false));
    CHECK(loop.Handle(R"({"op":"prefill","request_id":2})", false));
    out.lines.clear();

    const uint64_t thread_probes = nemochonk::NvmeThermalReader::SysfsProbesOnThisThread();
    const int pressure_before = pressure_probes;
    const uint64_t expands_before = ctrl.Pool().Stats().segment_expands;
    for (int step = 0; step < 30; ++step) CHECK(loop.Handle(R"({"op":"step","request_ids":[2]})", false));
    for (const auto& l : out.lines) CHECK(l.find(R"("event":"done")") == std::string::npos);
    CHECK(ctrl.Pool().Stats().segment_expands == expands_before);
    CHECK(pressure_probes == pressure_before);
    CHECK(nemochonk::NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);
    out.lines.clear();
    CHECK(loop.Handle(R"({"op":"kv_pool_status"})", false));
    CHECK(out.lines[0].find(R"("nvme_temp_c":41.0)") != std::string::npos);
    CHECK(nemochonk::NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);

    // The idle ping still runs maintenance (contraction checks).
    CHECK(loop.Handle(R"({"op":"ping"})", false));
    CHECK(pressure_probes > pressure_before);
    CHECK(loop.Handle(R"({"op":"close","request_id":2})", false));
  }
  fs::remove_all(root);
  std::printf("PASS TestDecodeCommandsDoNoHostProbes\n");
}

// Live traffic showed cold_evictions 168 with segment_expands 0 and 64 GiB free RAM. The pool must
// grow a segment while host headroom permits, and evict cold pages only at the ceiling.
void TestExpandBeforeEvictingColdPages() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  auto run = [&](nemochonk::HostPressureSample sample) {
    MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 4;
    opts.min_segments = 1;
    opts.max_segments = 4;
    opts.page_payload_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kGdnBytes;
    opts.reserve_bytes = 8ULL << 30;
    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetHostPressureOverrideForTest(sample);
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1000, 192), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 192);
    ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/true);
    CHECK(ctrl.Pool().Counts().cold_cached_pages == 3);
    CHECK(ctrl.OpenRequest(2, 0, 2, kLocalTenant, MakeTokens(5000, 192), {}, "auto").ok);
    ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/false);
    ctrl.Pool().CheckInvariants();
    return std::pair{ctrl.Pool().Stats().segment_expands, ctrl.Pool().Stats().cold_evictions};
  };
  const auto [roomy_expands, roomy_evictions] = run(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  CHECK(roomy_expands >= 1);
  CHECK(roomy_evictions == 0);
  const auto [tight_expands, tight_evictions] = run(nemochonk::HostPressureSample{4ULL << 30, 0.0, true});
  CHECK(tight_expands == 0);
  CHECK(tight_evictions >= 1);
  // LXC: MemAvailable shows the host total, but GTT is nearly full. No expand.
  nemochonk::HostPressureSample lxc{120ULL << 30, 0.0, true};
  lxc.gpu = nemochonk::GpuMemCounters{99ULL << 30, 100ULL << 30, 0, 0, 0};
  const auto [gtt_expands, gtt_evictions] = run(lxc);
  CHECK(gtt_expands == 0);
  CHECK(gtt_evictions >= 1);
  std::printf("PASS TestExpandBeforeEvictingColdPages\n");
}

// Review: an SSD reload allocated each page with urgent allocation, which evicts cold pages of
// other conversations at once, before the open path checked expansion. With headroom, the pool
// must grow a segment for the reload instead.
void TestSsdReloadExpandsBeforeEvicting() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_kv_reload_expand_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  ::chmod(tmp_dir.c_str(), 0700);
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 16 * kGdnBytes;
  opts.reserve_bytes = 8ULL << 30;
  opts.state_dir = tmp_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen4_moe|fp16|bf16|exact=0|ablate=off|v1";
  {
    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(48.0);
    ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    const auto a = MakeTokens(300, 192);
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, a, {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 192);
    ctrl.SaveRecurrentCheckpointAt(0, 192);
    ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/true);
    CHECK(ctrl.SpillColdPages(4) == 3);
    ctrl.FlushSpills();
    CHECK(ctrl.OpenRequest(2, 0, 2, kLocalTenant, MakeTokens(5000, 192), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 192);
    ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/true);
    CHECK(ctrl.Pool().AllocatedSegments() == 1);
    CHECK(ctrl.Pool().Counts().cold_cached_pages == 3);
    const uint64_t evictions_before = ctrl.Pool().Stats().cold_evictions;
    auto a_ext = a;
    a_ext.push_back(9999);
    const auto o = ctrl.OpenRequest(3, 0, 3, kLocalTenant, a_ext, {}, "auto");
    CHECK(o.ok && o.matched_tokens == 192);
    CHECK(ctrl.Pool().AllocatedSegments() == 2);
    CHECK(ctrl.Pool().Stats().cold_evictions == evictions_before);
    ctrl.ReleaseSlot(0, 193, /*keep_in_cache=*/true);
    ctrl.Pool().CheckInvariants();
  }
  fs::remove_all(tmp_dir);
  std::printf("PASS TestSsdReloadExpandsBeforeEvicting\n");
}

// #207: the two-page prefix spans the last two segments and fits exactly at the idle cap.
static void CheckIdleContraction(double seconds, bool cache) {
  MockQsaKvSlab slab(8192, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 2;
  opts.min_segments = 2;
  opts.max_segments = 3;
  opts.page_payload_bytes = 8192;
  opts.recurrent_checkpoint_bytes = 256;
  opts.cache_budget_bytes = 8192;
  opts.idle_shrink_seconds = seconds;
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  auto prefix = MakeTokens(500, 128);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(10, 192), {}, "auto").ok);
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, prefix, {}, "auto").ok);
  if (cache) {
    ctrl.CanonicalizeCompleted(1, 128);
    ctrl.SaveRecurrentCheckpointAt(1, 128);
  }
  ctrl.ReleaseSlot(1, 128, cache);
  ctrl.ReleaseSlot(0, 192, false);
  const auto& pool = ctrl.Pool();
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(pool.Counts().cold_cached_pages == (cache ? 2u : 0u));
  CHECK(pool.SegmentSnapshots().back().pages_cold == (cache ? 1u : 0u));
  ctrl.AdvanceTimeForTest(std::chrono::seconds(3600));
  ctrl.TickMaintenance();
  CHECK(pool.AllocatedSegments() == (seconds == 0.0 ? 3u : 2u));  // A usable cold page of the tail moves.
  CHECK(pool.Stats().cold_evictions == 0);
  if (cache) {
    prefix.push_back(42);
    const auto hit = ctrl.OpenRequest(3, 1, 3, kLocalTenant, prefix, {}, "auto");
    CHECK(hit.ok && hit.matched_tokens == 128);
    ctrl.ReleaseSlot(1, 129, true);
  }
  CHECK(ctrl.OpenRequest(4, 0, 4, kLocalTenant, MakeTokens(900, 1), {}, "auto").ok);
  ctrl.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{opts.reserve_bytes, 10.0, true});
  ctrl.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.Counts().active_unique_pages == 1);
  CHECK(pool.Stats().cold_evictions == 0);  // Each page has room in the other segments.
  const auto json = ctrl.KvPoolStatusJson();
  CHECK(json.find(R"("idle_shrink_evicted_pages":0)") != std::string::npos);
  CHECK(json.find(R"("pressure_shrink_evicted_pages":0)") != std::string::npos);
  ctrl.ReleaseSlot(0, 1, false);
  pool.CheckInvariants();
}

// #297: with an age limit, one tick releases every segment that only expired cold pages keep.
static void CheckColdMaxIdle(double limit, bool busy = false) {
  MockQsaKvSlab slab(8192, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 2;
  opts.min_segments = 1;
  opts.max_segments = 3;
  opts.page_payload_bytes = 8192;
  opts.recurrent_checkpoint_bytes = 256;
  opts.cache_budget_bytes = 8192;
  opts.idle_shrink_seconds = 45.0;
  opts.cold_max_idle_seconds = limit;
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  auto prefix = MakeTokens(500, 192);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(10, 192), {}, "auto").ok);
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, prefix, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(1, 192);
  ctrl.SaveRecurrentCheckpointAt(1, 192);
  ctrl.ReleaseSlot(1, 192, true);
  ctrl.ReleaseSlot(0, 192, false);
  const auto& pool = ctrl.Pool();
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(pool.Counts().cold_cached_pages == 3u);
  CHECK(pool.SegmentSnapshots().back().pages_cold == 2u);
  ctrl.TickMaintenance();
  ctrl.AdvanceTimeForTest(std::chrono::seconds(590));
  ctrl.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  // A hit restarts the age.
  prefix.push_back(42);
  const auto hit = ctrl.OpenRequest(3, 1, 3, kLocalTenant, prefix, {}, "auto");
  CHECK(hit.ok && hit.matched_tokens == 192);
  ctrl.ReleaseSlot(1, 193, true);
  ctrl.AdvanceTimeForTest(std::chrono::seconds(2));
  ctrl.TickMaintenance();
  ctrl.AdvanceTimeForTest(std::chrono::seconds(590));
  ctrl.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  if (busy) CHECK(ctrl.OpenRequest(4, 0, 4, kLocalTenant, MakeTokens(900, 1), {}, "auto").ok);
  ctrl.AdvanceTimeForTest(std::chrono::seconds(46));  // The usable pages above the cap restarted the idle delay.
  ctrl.TickMaintenance();
  if (busy) {
    // An active request must not wait for the release of all segments, so one goes per delay.
    CHECK(pool.AllocatedSegments() == 2);
    ctrl.AdvanceTimeForTest(std::chrono::seconds(46));
    ctrl.TickMaintenance();
    ctrl.ReleaseSlot(0, 1, false);
  }
  CHECK(pool.AllocatedSegments() == (limit > 0.0 ? 1u : 3u));
  CHECK(pool.Stats().idle_shrink_evicted_pages == (limit > 0.0 ? 3u : 0u));
  CHECK(pool.Stats().pressure_shrink_evicted_pages == 0);
  pool.CheckInvariants();
}

// #176: a turn whose active pages sit between the shrink cap (half of the remaining segments) and
// the old 3/4 high-usage threshold did not reset the idle timer, so the tail segment shrank and
// evicted its cache right after Close.
void TestIdleTimerResetsAboveShrinkCap() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1000, 192), {}, "auto").ok);
  CHECK(ctrl.OpenRequest(2, 1, 1, kLocalTenant, MakeTokens(5000, 192), {}, "auto").ok);
  CHECK(ctrl.Pool().AllocatedSegments() == 2);
  // Leave no cold pages behind, so only the timer can block retirement after the commit.
  ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/false);
  // Three active pages exceed the two-page idle threshold. Decode commands skip TickMaintenance,
  // so the commit itself must restart the idle timer.
  ctrl.AdvanceTimeForTest(std::chrono::seconds(46));
  const std::vector<int32_t> tok{7};
  CHECK(ctrl.CommitDecodeTokens(1, tok).outcome == QsaCommitOutcome::Ok);
  ctrl.ReleaseSlot(1, 193, /*keep_in_cache=*/false);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);
  CHECK(ctrl.Pool().AllocatedSegments() == 2);
  ctrl.AdvanceTimeForTest(std::chrono::seconds(46));
  ctrl.TickMaintenance();
  CHECK(ctrl.Pool().AllocatedSegments() == 1);
  std::printf("PASS TestIdleTimerResetsAboveShrinkCap\n");
}

// #297: a release evicts cold tail pages at normal headroom, keeps active pages and stops at the floor.
void TestReleaseSegments() {
  constexpr size_t kPageBytes = 64 * 128;
  MockQsaKvSlab slab(kPageBytes, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = 256;
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  const auto& pool = ctrl.Pool();
  for (int i = 0; i < 3; ++i) {
    CHECK(ctrl.OpenRequest(1 + i, 0, 1 + i, kLocalTenant, MakeTokens(1000 * (i + 1), 192), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 192);
    ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/true);
  }
  CHECK(ctrl.OpenRequest(9, 1, 9, kLocalTenant, MakeTokens(9000, 320), {}, "auto").ok);  // 5 active pages
  CHECK(pool.AllocatedSegments() == 4);
  ctrl.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 4);

  // A target at or above the allocation changes nothing.
  auto json = ctrl.ReleaseSegmentsJson(4);
  CHECK(json.find(R"("released_segments":0,"released_bytes":0,"evicted_pages":0)") != std::string::npos);
  CHECK(pool.Counts().cold_cached_pages == 9);

  json = ctrl.ReleaseSegmentsJson(3);
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(json.find(R"("target_segments":3,"allocated_segments":3,"min_segments":1,"released_segments":1,"released_bytes":32768)") !=
        std::string::npos);

  // Five active pages need two segments, so target 0 stops there and the active pages survive.
  json = ctrl.ReleaseSegmentsJson(0);
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.Counts().active_unique_pages == 5);
  CHECK(json.find(R"("target_segments":1,"allocated_segments":2)") != std::string::npos);
  pool.CheckInvariants();
  ctrl.ReleaseSlot(1, 320, /*keep_in_cache=*/false);
  ctrl.ReleaseSegmentsJson(0);
  CHECK(pool.AllocatedSegments() == 1);
  CHECK(pool.Stats().pressure_shrink_evicted_pages == 0 && pool.Stats().idle_shrink_evicted_pages == 0);
  pool.CheckInvariants();
  std::printf("PASS TestReleaseSegments\n");
}

// #297: a tail segment that already waits for disk writes counts as the one released segment.
void TestReleaseFinalizesPendingSpillOnce() {
  namespace fs = std::filesystem;
  constexpr size_t kPageBytes = 64 * 128;
  const fs::path dir = fs::temp_directory_path() / ("qwen4_kv_release_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  ::chmod(dir.c_str(), 0700);
  {
    MockQsaKvSlab slab(kPageBytes, 256, 2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.max_segments = 3;
    opts.page_payload_bytes = kPageBytes;
    opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = 256;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.runtime_identity_key = "qwen4_release_test";
    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(45.0);
    ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1, 384), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 384);
    // Hold async spill writes so ReleaseSlot -> ShrinkTailSegmentNow deterministically leaves
    // the retiring tail segment waiting on pending disk writes (no race with fast worker completion).
    ctrl.SpillStore()->SetWorkerPausedForTest(true);
    ctrl.ReleaseSlot(0, 384, /*keep_in_cache=*/true);
    CHECK(ctrl.Pool().AllocatedSegments() == 3);
    ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    CHECK(ctrl.Pool().HasRetiringSegment());
    ctrl.SpillStore()->SetWorkerPausedForTest(false);
    ctrl.SpillStore()->Flush();  // The writes are complete, but the controller did not collect them.
    const auto json = ctrl.ReleaseSegmentsJson(2);
    CHECK(ctrl.Pool().AllocatedSegments() == 2);
    CHECK(json.find(R"("allocated_segments":2,"min_segments":1,"released_segments":1)") != std::string::npos);
    ctrl.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
  std::printf("PASS TestReleaseFinalizesPendingSpillOnce\n");
}

// #297: a device failure during the relocation leaves the page tables uncertain.
void TestReleaseFailurePoisonsSession() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int, std::span<const int>) {}
  };
  constexpr size_t kPageBytes = 64 * 128;
  MockQsaKvSlab slab(kPageBytes, 256, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 2;
  opts.min_segments = 1;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = 256;
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  PooledMockEngine engine;
  engine.context = 512;
  engine.prefill_rows = 64;
  BatchSession<PooledMockEngine> session(engine, 2);
  session.SetUnifiedKvPool(&ctrl);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1, 128), {}, "auto").ok);
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, MakeTokens(500, 128), {}, "auto").ok);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
  CHECK(ctrl.Pool().AllocatedSegments() == 2);
  slab.fail_next_bind_ = true;
  bool threw = false;
  try {
    (void)session.KvPoolReleaseJson(0);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw && session.Poisoned());
  // Maintenance would finish the release and free the segment that the old page table still names.
  session.TickMaintenance();
  CHECK(ctrl.Pool().AllocatedSegments() == 2);
  std::printf("PASS TestReleaseFailurePoisonsSession\n");
}

void TestBackoffSuppressesLowWaterProbesWithZeroColdPages() {
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 8;  // low_water = 2
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.reserve_bytes = 8ULL << 30;
  opts.page_payload_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);
  int probes = 0;
  ctrl.SetHostPressureProbeForTest([&]() {
    ++probes;
    return nemochonk::HostPressureSample{4ULL << 30, 0.0, true};
  });
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1000, 384), {}, "auto").ok);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);
  CHECK(probes == 0);
  CHECK(ctrl.OpenRequest(2, 1, 2, kLocalTenant, MakeTokens(5000, 64), {}, "auto").ok);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 0);
  const int probes_after_second = probes;
  CHECK(probes_after_second == 1);
  CHECK(ctrl.OpenRequest(3, 2, 3, kLocalTenant, MakeTokens(9000, 64), {}, "bypass").ok);
  CHECK(probes == probes_after_second);
  ctrl.ReleaseSlot(2, 64, /*keep_in_cache=*/false);
  ctrl.AdvanceTimeForTest(std::chrono::seconds(6));
  CHECK(ctrl.OpenRequest(4, 2, 4, kLocalTenant, MakeTokens(13000, 64), {}, "bypass").ok);
  CHECK(probes > probes_after_second);
  ctrl.ReleaseSlot(2, 64, /*keep_in_cache=*/false);
  ctrl.ReleaseSlot(1, 64, /*keep_in_cache=*/false);
  ctrl.ReleaseSlot(0, 384, /*keep_in_cache=*/false);
  // H1 regression: successful expansion clears expand_backoff_until_s_ immediately so a multi-segment
  // request after host-RAM recovery grows without evicting cold cache.
  {
    MockQsaKvSlab rslab(kPageBytes, kGdnBytes, 4);
    QsaUnifiedKvController rctrl(rslab, opts);
    uint64_t avail_ram = 4ULL << 30;  // Below 8 GiB reserve
    rctrl.SetHostPressureProbeForTest([&]() { return nemochonk::HostPressureSample{avail_ram, 0.0, true}; });
    CHECK(rctrl.OpenRequest(10, 0, 10, kLocalTenant, MakeTokens(100, 256), {}, "auto").ok);
    rctrl.ReleaseSlot(0, 256, /*keep_in_cache=*/true);  // 4 cold pages, 4 free
    CHECK(rctrl.Pool().Counts().cold_cached_pages == 4);
    // Trigger ceiling backoff with a 4-page request (free=4 < 4+2 -> ceiling hit, backoff set).
    CHECK(rctrl.OpenRequest(11, 1, 11, kLocalTenant, MakeTokens(2000, 256), {}, "bypass").ok);
    CHECK(rctrl.Pool().AllocatedSegments() == 1);
    // Host RAM recovers immediately (still inside 5s window). Request needing 10 pages must expand 1->2->3
    // without evicting the 4 cold pages!
    avail_ram = 64ULL << 30;
    const uint64_t evicts_before = rctrl.Pool().Stats().cold_evictions;
    CHECK(rctrl.OpenRequest(12, 2, 12, kLocalTenant, MakeTokens(6000, 640), {}, "bypass").ok);
    CHECK(rctrl.Pool().AllocatedSegments() >= 3);
    CHECK(rctrl.Pool().Stats().cold_evictions == evicts_before);
    rctrl.ReleaseSlot(2, 640, /*keep_in_cache=*/false);
    rctrl.ReleaseSlot(1, 256, /*keep_in_cache=*/false);
  }
  std::printf("PASS TestBackoffSuppressesLowWaterProbesWithZeroColdPages\n");
}

static void TestRetryMissingCheckpointAtShutdown() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("qwen4-stop-" + std::to_string(::getpid()));
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 8;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 8192;
  opts.recurrent_checkpoint_bytes = 256;
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen4-stop";
  auto ids = MakeTokens(500, 128);
  {
    MockQsaKvSlab slab(8192, 256, 2);
    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(40);
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, ids, {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 128);
    slab.StampGdn(0, 0x67);
    ctrl.SaveRecurrentCheckpointAt(0, 128);
    ctrl.ReleaseSlot(0, 128, true);
    const auto key = spill_test::BlockKey(ids, 2);
    ctrl.SpillStore()->EnqueueSpill(1, key, std::vector<uint8_t>(8192));
    ctrl.SpillStore()->Flush();
    ids.push_back(21);
    CHECK(ctrl.OpenRequest(2, 0, 2, kLocalTenant, ids, {}, "auto").matched_tokens == 128);
    ctrl.SetNvmeTempOverrideForTest(75);
    ctrl.ReleaseSlot(0, 128, true);
    ctrl.SetNvmeTempOverrideForTest(40);
    SpillTicket held;
    const auto& budget = ctrl.Pool().GetSpillBudget();
    CHECK(ctrl.Pool().TryReserveAuxiliarySpill(budget.Config().max_pending_aux_bytes,
                                              PoolClock{0, budget.CurrentDayId(), 40}, held) == SpillDecision::Enqueue);
    CHECK(ctrl.EnqueueProvenWriteThroughs() == 1);
    CHECK(budget.Stats().drop_queue_full == 1);
    ctrl.SpillStore()->Flush();
    CHECK(ctrl.SpillStore()->HasPage(key) && !ctrl.SpillStore()->HasGdpCheckpoint(key));
    CHECK(ctrl.Pool().CompleteAuxiliarySpill(held, false));
    CHECK(ctrl.EnqueueProvenWriteThroughs() == 1);
    ctrl.FlushSpills();
    CHECK(ctrl.SpillStore()->HasGdpCheckpoint(key));
    CHECK(ctrl.SpillStore()->DiskFileCount() == 3);
    CHECK(ctrl.Pool().GetSpillBudget().Stats().completed == 2);
  }
  {
    MockQsaKvSlab slab(8192, 256, 2);
    QsaUnifiedKvController ctrl(slab, opts);
    CHECK(ctrl.OpenRequest(3, 0, 3, kLocalTenant, ids, {}, "auto").matched_tokens == 128);
    ctrl.RestoreSlotRecurrentCheckpoint(0);
    CHECK(slab.ReadGdn(0)[0] == 0x67);
    ctrl.ReleaseSlot(0, 128, false);
  }
  fs::remove_all(dir);
}

// The checkpoint can be absent, on disk with its pages, or on disk while the pages stay resident.
static void TestPartialDiskSnapshot() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("qwen-reload-" + std::to_string(::getpid()));
  const auto ids = MakeTokens(700, 257);
  QsaKvPoolOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 3;
  opts.max_slots = 2;
  opts.page_payload_bytes = opts.page_budget_bytes = 8192;
  opts.recurrent_checkpoint_bytes = 256;
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen-reload";
  enum class Snapshot { Missing, Disk, Resident, Expand };
  for (auto mode : {Snapshot::Missing, Snapshot::Disk, Snapshot::Resident, Snapshot::Expand}) {
    opts.state_dir = (dir / std::to_string(int(mode))).string();
    MockQsaKvSlab slab(8192, 256, 2);
    QsaUnifiedKvController ctrl(slab, opts);
    spill_test::SeedFourPages(*ctrl.SpillStore(), ids, 8192, mode != Snapshot::Missing ? 256 : 0);
    if (mode == Snapshot::Resident) {
      CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, std::span(ids).first(128), {}, "auto", 0).ok);
      ctrl.ReleaseSlot(0, 128, true);
    } else if (mode == Snapshot::Expand) {
      ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{0, 0.0, true});
      CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(1, 256), {}, "auto").ok);
      const auto& pool = ctrl.Pool();
      CHECK(pool.Counts().free_pages == 0 && pool.Counts().cold_cached_pages == 0 && pool.CanExpandSegment());
    }
    ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    const auto hit = ctrl.OpenRequest(2, 1, 2, kLocalTenant, ids, {}, "auto");
    CHECK(hit.ok && hit.matched_tokens == (mode != Snapshot::Missing ? 128u : 0u));
    CHECK(ctrl.SpillStore()->PagesReloadedTotal() == (mode == Snapshot::Disk || mode == Snapshot::Expand ? 2u : 0u));
    ctrl.ReleaseSlot(1, hit.matched_tokens, false);
    if (mode == Snapshot::Expand) ctrl.ReleaseSlot(0, 0, false);
    ctrl.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
}

// Repeated exact-length prompts recompute the last block and replace its checkpoint.
static void TestRepeatedCheckpointCharge() {
  MockQsaKvSlab slab(64, 32, 2);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.min_segments = opts.max_segments = 1;
  opts.pages_per_segment = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 128;
  QsaUnifiedKvController ctrl(slab, opts);
  const auto ids = MakeTokens(10, 64);
  for (int i = 1; i <= 6; ++i) {
    CHECK(ctrl.OpenRequest(i, 0, i, kLocalTenant, ids, {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, 64);
    slab.StampGdn(0, uint8_t(i));
    ctrl.SaveRecurrentCheckpointAt(0, 64);
    ctrl.ReleaseSlot(0, 64, true);
    CHECK(ctrl.Pool().GdpCheckpointCount() == 1);
    CHECK(ctrl.CheckpointStoreSizeForTest() == 1 && ctrl.CachedBytes() == 96);
  }
  CHECK(ctrl.OpenRequest(7, 0, 7, kLocalTenant, MakeTokens(10, 65), {}, "auto").matched_tokens == 64);
  ctrl.RestoreSlotRecurrentCheckpoint(0);
  CHECK(slab.ReadGdn(0)[0] == 6);
  ctrl.ReleaseSlot(0, 64, false);
  CHECK(ctrl.CachedBytes() == 0);
}

// Use one byte per token so each row can be checked after a page move or a disk restore.
struct TraceSlot {
  std::vector<int32_t> ids;
  uint64_t lease = 0;
  bool at_prompt_end = false;
};
using TraceSlots = std::array<TraceSlot, 4>;

static void CheckBindings(QsaUnifiedKvController& ctrl, MockQsaKvSlab& slab, const TraceSlots& slots) {
  const auto json = ctrl.KvPoolStatusJson();
  const auto& pool = ctrl.Pool();
  pool.CheckInvariants();
  std::vector<uint32_t> refs(pool.TotalPages());
  size_t active = 0;
  for (int i = 0; i < int(slots.size()); ++i) {
    const auto& s = slots[i];
    CHECK(ctrl.SlotActive(i) == (s.lease != 0));
    const auto& bound = slab.BoundPages(i);
    if (!s.lease) {
      CHECK(bound.empty());
      continue;
    }
    ++active;
    const auto pages = ctrl.SlotPages(i);
    CHECK(ctrl.SlotTokenCount(i) == s.ids.size());
    CHECK(pages.size() == (s.ids.size() + 63) / 64);
    CHECK(bound.size() == pages.size() + 1 && std::equal(pages.begin(), pages.end(), bound.begin()));
    for (int32_t p : pages) ++refs.at(p);
    for (size_t pos = 0; pos < s.ids.size(); ++pos) {
      CHECK(slab.ReadPage(bound[pos / 64])[pos % 64] == uint8_t(s.ids[pos]));
    }
  }
  CHECK(active == pool.ActiveSequenceCount());
  for (size_t p = 0; p < refs.size(); ++p) CHECK(pool.GetPageActiveRef(int(p)) == refs[p]);
  CHECK(ctrl.CheckpointLruSizeForTest() == ctrl.CheckpointStoreSizeForTest());
  CHECK(ctrl.CheckpointStoreSizeForTest() <= 4);
  CHECK(ctrl.CheckpointStoreSizeForTest() <= pool.GdpCheckpointCount());
  CHECK(ctrl.CachedBytes() == 64 * pool.Counts().cold_cached_pages + 32 * ctrl.CheckpointStoreSizeForTest());
  spill_test::CheckResidentCounters(json, pool);
}

static bool OpenTraceSlot(QsaUnifiedKvController& ctrl, MockQsaKvSlab& slab, TraceSlot& s, int i, uint64_t lease) {
  const auto result = ctrl.OpenRequest(lease, i, lease, kLocalTenant, s.ids, {}, "auto");
  if (!result.ok) {
    CHECK(result.busy || result.exceeds_pool);
    return false;
  }
  s.lease = lease;
  CHECK(result.matched_tokens < s.ids.size() && result.matched_tokens % 64 == 0);
  for (size_t pos = 0; pos < result.matched_tokens; ++pos) {
    CHECK(slab.ReadPage(slab.BoundPages(i)[pos / 64])[pos % 64] == uint8_t(s.ids[pos]));
  }
  ctrl.RestoreSlotRecurrentCheckpoint(i);
  if (result.matched_tokens) CHECK(slab.ReadGdn(i)[0] == uint8_t(s.ids[result.matched_tokens - 1]));
  for (size_t pos = result.matched_tokens; pos < s.ids.size(); ++pos) {
    slab.WriteRow(i, pos, uint8_t(s.ids[pos]));
    if ((pos + 1) % 64 == 0) {
      ctrl.CanonicalizeCompleted(i, pos + 1);
      slab.StampGdn(i, uint8_t(s.ids[pos]));
      ctrl.SaveRecurrentCheckpointAt(i, pos + 1);
    }
  }
  ctrl.CanonicalizeCompleted(i, s.ids.size());
  slab.StampGdn(i, uint8_t(lease));
  return s.at_prompt_end = true;
}

// CheckBindings then reads the rows of both slots after each later write.
static bool ForkTraceSlot(QsaUnifiedKvController& ctrl, MockQsaKvSlab& slab, TraceSlot& s, const TraceSlot& from,
                          int i, int src, uint64_t lease) {
  if (!ctrl.ForkSlot(lease, src, i, lease)) return false;
  CHECK(from.lease && from.at_prompt_end && slab.ReadGdn(i) == slab.ReadGdn(src));
  s = {from.ids, lease, true};
  const auto mine = ctrl.SlotPages(i), theirs = ctrl.SlotPages(src);
  for (size_t p = 0; p < mine.size(); ++p) CHECK((mine[p] == theirs[p]) == ((p + 1) * 64 <= s.ids.size()));
  return true;
}

static void CommitTraceSlot(QsaUnifiedKvController& ctrl, MockQsaKvSlab& slab, TraceSlots& slots,
                            int i, size_t count, bool allow_preempt) {
  auto& s = slots[i];
  const auto extra = MakeTokens(s.ids.back() + 1, count);
  for (size_t j = 0; j < count; ++j) slab.WriteRow(i, s.ids.size() + j, uint8_t(extra[j]));
  const auto result = ctrl.CommitDecodeTokens(i, extra, allow_preempt);
  for (const auto& victim : result.paused_slots) {
    const auto last = std::max_element(slots.begin(), slots.end(), [](auto& a, auto& b) { return a.lease < b.lease; });
    CHECK(allow_preempt && last->lease == victim.request_id && last == slots.begin() + victim.slot);
    last->lease = 0;
  }
  if (result.outcome == QsaCommitOutcome::Ok) {
    s.ids.insert(s.ids.end(), extra.begin(), extra.end());
    s.at_prompt_end = false;
    if (s.ids.size() % 64 == 0) {
      slab.StampGdn(i, uint8_t(s.ids.back()));
      ctrl.SaveRecurrentCheckpointAt(i, s.ids.size());
    }
  } else {
    CHECK((result.outcome == QsaCommitOutcome::SelfPaused) == !s.lease);
  }
}

static void TestControllerTransitions() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("qwen-transitions-" + std::to_string(::getpid()));
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 3;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 128;
  opts.state_dir = dir.string();
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
  opts.runtime_identity_key = "qwen-trace";
  std::mt19937 rng(0x51a17);
  uint64_t day = 0, written = 0, pauses = 0, moves = 0, reads = 0, resumes = 0, forks = 0;
  for (int epoch = 0; epoch < 5; ++epoch) {
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    const auto& budget = ctrl.Pool().GetSpillBudget();
    CHECK(budget.DayWrittenBytes() == (day == budget.CurrentDayId() ? written : 0));
    TraceSlots slots;
    ctrl.SetNvmeTempOverrideForTest(40);
    ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    for (uint64_t step = 1; step <= 10000; ++step) {
      const auto op = rng() % 100;
      const int i = int(rng() % slots.size());
      auto& s = slots[i];
      if (op < 8) {
        const bool pressure = op < 4;
        const uint64_t available = pressure ? 0 : 64ULL << 30;
        ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{available, 0.0, true});
        const auto evictions = ctrl.Pool().Stats().cold_evictions;
        ctrl.AdvanceTimeForTest(std::chrono::seconds(60));
        ctrl.TickMaintenance();
        if (!pressure) CHECK(ctrl.Pool().Stats().cold_evictions == evictions);
        ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
      } else if (op < 12) {
        ctrl.SetNvmeTempOverrideForTest(op == 8 ? 74 : 40);
        ctrl.SpillColdPages(1 + rng() % 3);
      } else if (op == 12) {
        ctrl.FlushSpills();
        CHECK(budget.PendingBytes() == 0);
      } else if (const int src = int(step % slots.size()); s.ids.empty() && op < 60 &&
                 ForkTraceSlot(ctrl, slab, s, slots[src], i, src, step)) {
        ++forks;
      } else if (!s.lease) {
        const bool resume = !s.ids.empty();
        if (!resume) s.ids = MakeTokens(1 + int(rng() % 6) * 101, 64 + rng() % 150);
        slab.fail_next_alloc_ = op == 13;
        if (OpenTraceSlot(ctrl, slab, s, i, step)) resumes += resume;
        else s = {};
      } else if (op < 38) {
        ctrl.ReleaseSlot(i, s.ids.size(), op >= 20);
        s = {};
      } else {
        CommitTraceSlot(ctrl, slab, slots, i, 1 + rng() % 64, op < 95);
      }
      CheckBindings(ctrl, slab, slots);
    }
    for (int i = 0; i < int(slots.size()); ++i) ctrl.ReleaseSlot(i, slots[i].ids.size(), true);
    ctrl.SetNvmeTempOverrideForTest(40);
    ctrl.FlushSpills();
    CheckBindings(ctrl, slab, {});
    CHECK(!budget.PendingBytes() && !budget.DayReservedBytes());
    day = budget.CurrentDayId();
    written = budget.DayWrittenBytes();
    pauses += ctrl.Pool().Stats().preemptions;
    moves += ctrl.Pool().Stats().page_relocations;
    reads += ctrl.SpillStore()->PagesReloadedTotal();
  }
  fs::remove_all(dir);
  CHECK(pauses > 100 && moves > 100 && reads > 100 && resumes > 100 && forks > 100);
  std::printf("controller: 50000 steps, %zu pauses, %zu resumes, %zu moves, %zu reads, %zu forks\n",
              size_t(pauses), size_t(resumes), size_t(moves), size_t(reads), size_t(forks));
}

static void TestForkSlotRefusesWithoutATrace() {
  QsaKvPoolOptions opts;
  opts.max_slots = 3;
  opts.pages_per_segment = 4;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 128;
  for (const size_t prompt : {100, 128}) {
    MockQsaKvSlab slab(64, 32, 3);
    QsaUnifiedKvController ctrl(slab, opts);
    CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakeTokens(5, prompt), {}, "auto").ok);
    const auto refused = [&](int src, int dst) {
      const auto pages = ctrl.Pool().AllocatableFreePages();
      const bool active = dst >= 0 && dst < 3 && ctrl.SlotActive(dst);
      CHECK(!ctrl.ForkSlot(2, src, dst, 2));
      ctrl.Pool().CheckInvariants();
      CHECK(ctrl.Pool().ActiveSequenceCount() == 1 && ctrl.Pool().AllocatableFreePages() == pages);
      if (dst > 0 && dst < 3) CHECK(ctrl.SlotActive(dst) == active && slab.BoundPages(dst).empty());
    };
    refused(0, 1);  // the prompt has rows that no pass wrote
    ctrl.CanonicalizeCompleted(0, prompt);
    slab.StampGdn(0, 9);
    refused(1, 2), refused(0, 0), refused(0, 3), refused(0, -1), refused(7, 1);
    slab.refuse_state_copy = true;
    refused(0, 1);
    slab.refuse_state_copy = false;
    for (bool* const fault : {&slab.fail_next_bind_, &slab.fail_state_copy}) {
      *fault = true;
      bool threw = false;
      try { ctrl.ForkSlot(2, 0, 1, 2); } catch (const std::runtime_error&) { threw = true; }
      *fault = false;
      CHECK(threw && !ctrl.SlotActive(1) && slab.BoundPages(1).empty() && ctrl.Pool().ActiveSequenceCount() == 1);
      ctrl.Pool().CheckInvariants();
    }
    CHECK(ctrl.ForkSlot(2, 0, 1, 2) && ctrl.SlotTokenCount(1) == prompt && slab.ReadGdn(1) == slab.ReadGdn(0));
    CheckBinding(ctrl, slab, 1);
    CHECK(ctrl.CommitDecodeTokens(0, std::vector<int32_t>{7}, true).outcome == QsaCommitOutcome::Ok);
    CHECK(!ctrl.ForkSlot(3, 0, 2, 3) && !ctrl.SlotActive(2));  // the source has decoded
    CHECK(ctrl.ForkSlot(3, 1, 2, 3));                          // its sibling has not
    ctrl.Pool().CheckInvariants();
  }
  std::printf("PASS TestForkSlotRefusesWithoutATrace\n");
}

static void TestRestoreFailureRollsBack() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("qwen-restore-fault-" + std::to_string(::getpid()));
  const auto ids = MakeTokens(70, 129);
  for (bool page : {true, false}) {
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = page ? 3 : 8;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    opts.recurrent_checkpoint_bytes = 32;
    opts.state_dir = (dir / (page ? "page" : "checkpoint")).string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.runtime_identity_key = "qwen-restore-fault";
    MockQsaKvSlab slab(64, 32, 2);
    QsaUnifiedKvController ctrl(slab, opts);
    const auto prefix = MakeTokens(70, 256);
    spill_test::SeedFourPages(*ctrl.SpillStore(), prefix, 64, 32);
    if (page) {
      // The failed copy needs the last page of an unrelated prefix. Its checkpoint
      // must leave the host LRU even though the reload exits through an exception.
      CHECK(ctrl.OpenRequest(9, 0, 9, kLocalTenant, MakeTokens(4000, 128), {}, "auto").ok);
      ctrl.CanonicalizeCompleted(0, 128);
      ctrl.SaveRecurrentCheckpointAt(0, 128);
      ctrl.ReleaseSlot(0, 128, true);
      CHECK(ctrl.CheckpointStoreSizeForTest() == 1);
    }
    slab.fail_second_restore = page;
    slab.fail_checkpoint_restore = !page;
    bool threw = false;
    try {
      ctrl.OpenRequest(1, 0, 1, kLocalTenant, ids, {}, "auto");
      CHECK(!page);
      ctrl.RestoreSlotRecurrentCheckpoint(0);
    } catch (const std::runtime_error&) {
      threw = true;
      if (!page) ctrl.ReleaseSlot(0, 0, /*keep_in_cache=*/true);  // the caller gives up the slot after a failed load
    }
    CHECK(threw && !ctrl.SlotActive(0) && slab.BoundPages(0).empty());
    CHECK(ctrl.CheckpointStoreSizeForTest() == ctrl.Pool().GdpCheckpointCount());
    CHECK(ctrl.Pool().ActiveSequenceCount() == 0);
    CHECK(ctrl.Pool().PlanPrefix(kLocalTenant, ids).matched_nodes.size() == (page ? 1u : 2u));
    ctrl.Pool().CheckInvariants();
    slab.fail_second_restore = slab.fail_checkpoint_restore = false;
    const auto retry = ctrl.OpenRequest(2, 0, 2, kLocalTenant, ids, {}, "auto");
    CHECK(retry.ok && retry.matched_tokens == 128);
    CHECK(slab.ReadPage(ctrl.SlotPages(0).at(1)).front() == 0x57);
    ctrl.ReleaseSlot(0, 128, false);
  }
  fs::remove_all(dir);
}

static void TestPagedPrefillCutAndNearEndReuse() {
  // Pure boundary checks on PagedPrefillCut:
  // 1. Exact page multiples never split.
  CHECK(PagedPrefillCut(0, 4096, 4096, 0) == 4096);
  CHECK(PagedPrefillCut(0, 16384, 32768, 0) == 16384);
  // 2. Non-page-aligned long prompt splits before the final partial page (>= 1024 new tokens)
  //    while always leaving > kMaxRows (8) trailing rows on bulk prefill kernels.
  CHECK(PagedPrefillCut(16384, 13547, 29931, 0) == 13504);
  CHECK(PagedPrefillCut(29888, 43, 29931, 0) == 43);
  // When prompt_len % 64 is in 1..8 (e.g. 29956 % 64 == 4), step back 1 page so tail is 68 > 8 rows.
  CHECK(PagedPrefillCut(16384, 13572, 29956, 0) == 13504);
  CHECK(PagedPrefillCut(29888, 68, 29956, 0) == 68);
  // 3. Short prompts <= 1024 tokens never split on tail_cut (preserving PrefillBatch & C=1==C=2+ parity).
  CHECK(PagedPrefillCut(0, 100, 100, 0) == 100);
  CHECK(PagedPrefillCut(0, 700, 700, 0) == 700);
  CHECK(PagedPrefillCut(0, 1024, 1024, 0) == 1024);
  CHECK(PagedPrefillCut(0, 1050, 1050, 0) == 1024);
  CHECK(PagedPrefillCut(29888, 112, 30000, 0) == 112);
  // 4. Shared prefix cut requires >= 256 tokens (L3) and > kMaxRows (8) trailing tokens (H2).
  CHECK(PagedPrefillCut(0, 300, 300, 64) == 300);
  CHECK(PagedPrefillCut(0, 300, 300, 192) == 300);
  CHECK(PagedPrefillCut(16384, 13547, 29931, 29440) == 13056);
  // Shared cut within 1..8 tokens of prompt_len steps back 1 page to match Rust plan_prefix (M1).
  CHECK(PagedPrefillCut(0, 324, 324, 320) == 256);  // 320 steps back to 256 (68 trailing > 8)
  CHECK(PagedPrefillCut(0, 260, 260, 256) == 260);  // 256 steps back to 192 (< 256 floor) -> no cut
  CHECK(PagedPrefillCut(0, 329, 329, 320) == 320);  // 9 trailing > 8 -> cuts at 320
  CHECK(PagedPrefillCut(0, 64, 64, 64) == 64);
  // 5. Never cuts inside an image span (Tokens = (height/32) * (width/32)).
  ImageInput img;
  img.offset = 250;
  img.height = 128;  // 4 vision units
  img.width = 160;   // 5 vision units -> 20 tokens, End() = 270 (straddles 256)
  CHECK(img.End() == 270);
  CHECK(PagedPrefillCut(0, 300, 300, 256, std::span<const ImageInput>(&img, 1)) == 300);

  // End-to-end BatchSession + QsaUnifiedKvController check:
  // Request 1 prefills a 1,100-token non-page-aligned prompt in a 4096-row bulk window.
  // Pre-tail split must checkpoint at 1,088 (leaving 12 > 8 rows), so Request 2 hits 1,088!
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 64;
  opts.min_segments = 2;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  MockQsaKvSlab slab(64, 32, 4);
  QsaUnifiedKvController ctrl(slab, opts);

  MockEngine engine;
  engine.context = 4096;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 4);
  session.SetUnifiedKvPool(&ctrl);

  ServeRequest req1;
  req1.ids = MakeTokens(10, 1100);
  req1.max_tokens = 2;
  req1.spec = 0;
  req1.cache_control = "auto";
  auto ev1 = session.Open(1, req1, true);
  CHECK(ev1.size() == 1 && ev1[0].cached_tokens == 0);
  // Chunk 1 cuts at 1088 (1100 - 1088 = 12 > 8, saves recurrent checkpoint), chunk 2 finishes 1088..1100.
  auto p1a = session.Prefill(1);
  CHECK(p1a.empty() && session.PrefillCursor() == size_t(1088));
  auto p1b = session.Prefill(1);
  CHECK(!p1b.empty() && session.PrefillCursor() == size_t(1100));
  session.Close(1);

  // Request 2 with the same 1,100-token prompt restores 1,088 tokens (98.9%) from the pre-tail checkpoint.
  ServeRequest req2 = req1;
  auto ev2 = session.Open(2, req2, true);
  CHECK(ev2.size() == 1 && ev2[0].cached_tokens == 1088);
  session.Close(2);

  // Request 3 has shared_prefix_tokens = 320 and 80 trailing tokens (400 total <= 1024).
  // qwen4-fn-03: PrefillBatch batches Request 3's 320-token cut span (predict = false) alongside
  // Request 5 (400 tokens, predict = true), persists the 320-token checkpoint, and finishes
  // Request 3's remaining 80-token tail via fallback so sibling Request 4 hits 320.
  ServeRequest req3;
  req3.ids = MakeTokens(5000, 400);
  req3.max_tokens = 2;
  req3.spec = 0;
  req3.cache_control = "auto";
  req3.shared_prefix_tokens = 320;
  ServeRequest req_other;
  req_other.ids = MakeTokens(9000, 400);
  req_other.max_tokens = 2;
  req_other.spec = 0;
  req_other.cache_control = "auto";
  auto ev3 = session.Open(3, req3, true);
  auto ev_other = session.Open(5, req_other, true);
  CHECK(ev3.size() == 1 && ev_other.size() == 1);
  const int batch_before = engine.prefill_batch_calls;
  auto pb = session.PrefillBatch({3, 5});
  CHECK(pb.size() == 2 && engine.prefill_batch_calls == batch_before + 1);
  CHECK(engine.prefill_batch_widths.back() == 720);
  CHECK((engine.prefill_batch_predicts.back() == std::vector<bool>{false, true}));
  // Sibling diverging after the 320-token shared prefix hits the 320-token checkpoint persisted
  // by PrefillBatch; a sibling diverging at the last token also hits the 384-token solo tail_cut
  // checkpoint persisted by req3's 80-token fallback.
  ServeRequest req4 = req3;
  req4.ids[320] = 9999;
  auto ev4 = session.Open(4, req4, true);
  CHECK(ev4.size() == 1 && ev4[0].cached_tokens == 320);
  session.Close(4);
  ServeRequest req4_tail = req3;
  req4_tail.ids.back() = 9999;
  auto ev4_tail = session.Open(6, req4_tail, true);
  CHECK(ev4_tail.size() == 1 && ev4_tail[0].cached_tokens == 384);
  session.Close(6);
  session.Close(5);
  session.Close(3);
}

static void TestPdAdmissionAndPromotePrefixReuse() {
  // 1. CanAdmitRequest checks capacity without evicting cold cached prefix pages.
  constexpr size_t kPageBytes = 64 * 128;
  constexpr size_t kGdnBytes = 256;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 64 * kGdnBytes;
  QsaUnifiedKvController ctrl(slab, opts);

  const auto prompt = MakeTokens(100, 128);  // 2 pages
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, prompt, {}, "auto").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 2);

  // CanAdmitRequest for a 4-page prompt succeeds (2 free + 2 cold) WITHOUT evicting cold pages.
  const auto admit = ctrl.CanAdmitRequest(0, 256);
  CHECK(admit.ok);
  CHECK(ctrl.Pool().Counts().cold_cached_pages == 2);

  // CanAdmitRequest rejection paths: invalid slot, empty prompt, exceeds pool, active slot, busy.
  CHECK(!ctrl.CanAdmitRequest(-1, 64).ok);
  CHECK(!ctrl.CanAdmitRequest(4, 64).ok);
  CHECK(!ctrl.CanAdmitRequest(0, 0).ok);
  const auto too_big = ctrl.CanAdmitRequest(0, 512);  // 8 pages > 4 max pages
  CHECK(!too_big.ok && too_big.exceeds_pool);

  // Subsequent "auto" open (e.g. missing-snapshot fallback) still matches all 128 cached tokens.
  const auto fallback = ctrl.OpenRequest(2, 0, 2, kLocalTenant, MakeTokens(100, 129), {}, "auto", 128);
  CHECK(fallback.ok && fallback.matched_tokens == 128);
  CHECK(!ctrl.CanAdmitRequest(0, 64).ok);  // slot 0 is currently active
  const auto busy = ctrl.CanAdmitRequest(1, 192);  // needs 3 pages, only 1 free while slot 0 holds 3 active
  CHECK(!busy.ok && busy.busy);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

  // 2. Non-promoted "refresh" slot must NOT seed cross-turn prefix reuse.
  const auto unpromoted_prompt = MakeTokens(300, 128);
  CHECK(ctrl.OpenRequest(3, 0, 3, kLocalTenant, unpromoted_prompt, {}, "refresh").ok);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  const auto miss_turn = ctrl.OpenRequest(4, 0, 4, kLocalTenant, MakeTokens(300, 129), {}, "auto", 128);
  CHECK(miss_turn.ok && miss_turn.matched_tokens == 0);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);

  // 3. PromotePdRestoredSlot allows PD-restored "refresh" slots to seed cross-turn prefix reuse.
  const auto pd_prompt = MakeTokens(500, 128);
  CHECK(ctrl.OpenRequest(5, 0, 5, kLocalTenant, pd_prompt, {}, "refresh").ok);
  ctrl.PromotePdRestoredSlot(0);
  ctrl.CanonicalizeCompleted(0, 128);
  ctrl.SaveRecurrentCheckpointAt(0, 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

  const auto next_turn = ctrl.OpenRequest(6, 0, 6, kLocalTenant, MakeTokens(500, 129), {}, "auto", 128);
  CHECK(next_turn.ok && next_turn.matched_tokens == 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
}

static void TestPrefillCheckpointsBreakpointsPeriodicAndExactMode() {
  // 1. PagedPrefillCut merges cache_breakpoints and periodic_interval on 64-token grid with > kMaxRows tail.
  const std::vector<int> bps{150, 420};
  CHECK(PagedPrefillCut(0, 500, 500, 0, {}, bps, 0, "auto", false) == 128);
  CHECK(PagedPrefillCut(128, 372, 500, 0, {}, bps, 0, "auto", false) == 256);  // 384 - 128
  CHECK(PagedPrefillCut(384, 116, 500, 0, {}, bps, 0, "auto", false) == 116);

  // Breakpoint inside image span [250, 270) clamps down to 192.
  ImageInput img;
  img.offset = 250;
  img.height = 128;
  img.width = 160;  // End() == 270
  const std::vector<int> img_bp{260};
  CHECK(PagedPrefillCut(0, 320, 320, 0, std::span<const ImageInput>(&img, 1), img_bp, 0, "auto", false) == 192);

  // Breakpoint within 8 rows of prompt end steps back one page.
  const std::vector<int> tail_bp{320};
  CHECK(PagedPrefillCut(0, 324, 324, 0, {}, tail_bp, 0, "auto", false) == 256);

  // Periodic interval 128 on 400-token prompt yields cuts at 128, 256, 384.
  CHECK(PagedPrefillCut(0, 400, 400, 0, {}, {}, 128, "auto", false) == 128);
  CHECK(PagedPrefillCut(128, 272, 400, 0, {}, {}, 128, "auto", false) == 128);
  CHECK(PagedPrefillCut(256, 144, 400, 0, {}, {}, 128, "auto", false) == 128);
  CHECK(PagedPrefillCut(384, 16, 400, 0, {}, {}, 128, "auto", false) == 16);

  // Exact mode and bypass suppress all cuts.
  CHECK(PagedPrefillCut(0, 500, 500, 256, {}, bps, 128, "auto", true) == 500);
  CHECK(PagedPrefillCut(0, 500, 500, 256, {}, bps, 128, "bypass", false) == 500);

  // 2. End-to-end BatchSession + QsaUnifiedKvController: combined breakpoint + periodic checkpoints.
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 64;
  opts.min_segments = 2;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 32 * 64;
  MockQsaKvSlab slab(64, 32, 4);
  QsaUnifiedKvController ctrl(slab, opts);

  MockEngine engine;
  engine.context = 4096;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 4);
  session.SetUnifiedKvPool(&ctrl);
  session.SetPrefillCheckpointInterval(128);

  ServeRequest req1;
  req1.ids = MakeTokens(1000, 400);
  req1.max_tokens = 2;
  req1.spec = 0;
  req1.cache_control = "auto";
  req1.cache_breakpoints = {70};
  CHECK(session.Open(1, req1, true)[0].cached_tokens == 0);
  CHECK(session.Prefill(1).empty() && session.PrefillCursor() == size_t(64));
  CHECK(session.Prefill(1).empty() && session.PrefillCursor() == size_t(128));
  CHECK(session.Prefill(1).empty() && session.PrefillCursor() == size_t(256));
  CHECK(session.Prefill(1).empty() && session.PrefillCursor() == size_t(384));
  CHECK(!session.Prefill(1).empty() && session.PrefillCursor() == size_t(400));
  session.Close(1);

  // Sibling requests diverging after 64, 128, 256, 384 each reuse the exact checkpoint.
  uint64_t next_id = 10;
  for (const size_t cut : {size_t(64), size_t(128), size_t(256), size_t(384)}) {
    ServeRequest sib = req1;
    sib.cache_breakpoints.clear();
    sib.ids[cut] = 77777 + int(cut);
    auto ev = session.Open(next_id, sib, true);
    CHECK(ev.size() == 1 && ev[0].cached_tokens == cut);
    session.Close(next_id++);
  }

  // Bypass request makes zero mid-prefill splits and zero checkpoint saves.
  const int saves_before_bypass = slab.save_gdn_calls;
  ServeRequest byp = req1;
  byp.ids = MakeTokens(4000, 400);
  byp.cache_control = "bypass";
  CHECK(session.Open(20, byp, true)[0].cached_tokens == 0);
  CHECK(!session.Prefill(20).empty() && session.PrefillCursor() == size_t(400));
  CHECK(slab.save_gdn_calls == saves_before_bypass);
  session.Close(20);

  // 3. Exact mode (CRUCIBLE_EXACT=1): rejects positive interval, allows cache_breakpoints with zero
  //    forced mid-prefill splits and zero mid-prefill SaveRecurrentCheckpointAt calls.
  setenv("CRUCIBLE_EXACT", "1", 1);
  {
    bool threw = false;
    try { session.SetPrefillCheckpointInterval(128); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    session.SetPrefillCheckpointInterval(0);
    auto held = Request(0, 4);
    held.ids = MakeTokens(10, 60);
    held.pause_at = 3;
    bool refused = false;
    try { session.Open(29, held, true); } catch (const RecoverableOpenError& error) {
      refused = std::string(error.what()) == "pause_at needs the default numerics";
    }
    CHECK(refused);

    // Large prefill window: cache_breakpoints produces zero forced splits.
    ServeRequest exact_wide;
    exact_wide.ids = MakeTokens(6000, 300);
    exact_wide.max_tokens = 2;
    exact_wide.spec = 0;
    exact_wide.cache_control = "auto";
    exact_wide.cache_breakpoints = {128, 256};
    const int saves_before_wide = slab.save_gdn_calls;
    CHECK(session.Open(30, exact_wide, true)[0].cached_tokens == 0);
    CHECK(!session.Prefill(30).empty() && session.PrefillCursor() == size_t(300));
    CHECK(slab.save_gdn_calls == saves_before_wide);
    session.Close(30);

    // Chunked prefill (128-token chunks): mid-prefill boundaries at 128 and 256 make zero SaveRecurrentCheckpointAt calls.
    MockEngine chunked_engine;
    chunked_engine.context = 4096;
    chunked_engine.prefill_rows = 128;
    MockQsaKvSlab chunked_slab(64, 32, 4);
    QsaUnifiedKvController chunked_ctrl(chunked_slab, opts);
    BatchSession<MockEngine> chunked_session(chunked_engine, 4);
    chunked_session.SetUnifiedKvPool(&chunked_ctrl);
    CHECK(chunked_session.Open(31, exact_wide, true)[0].cached_tokens == 0);
    CHECK(chunked_session.Prefill(31).empty() && chunked_session.PrefillCursor() == size_t(128));
    CHECK(chunked_slab.save_gdn_calls == 0);
    CHECK(chunked_session.Prefill(31).empty() && chunked_session.PrefillCursor() == size_t(256));
    CHECK(chunked_slab.save_gdn_calls == 0);
    CHECK(!chunked_session.Prefill(31).empty() && chunked_session.PrefillCursor() == size_t(300));
    CHECK(chunked_slab.save_gdn_calls == 0);
    chunked_session.Close(31);
  }
  unsetenv("CRUCIBLE_EXACT");
}

static void TestResidentCheckpointLruPromotionUnderBurst() {
  // Host checkpoint store capacity = max(4, cache_budget_bytes / recurrent_checkpoint_bytes) = 4.
  constexpr size_t kPageBytes = 64;
  constexpr size_t kGdnBytes = 32;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 4);
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 64;
  opts.min_segments = 2;
  opts.max_segments = 2;
  opts.page_payload_bytes = kPageBytes;
  opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 4 * kGdnBytes;  // cap = 4 resident checkpoints
  QsaUnifiedKvController ctrl(slab, opts);

  auto seed = [&](uint64_t id, const std::vector<int32_t>& toks) {
    CHECK(ctrl.OpenRequest(id, 0, id, kLocalTenant, toks, {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, toks.size());
    ctrl.SaveRecurrentCheckpointAt(0, toks.size());
    ctrl.ReleaseSlot(0, toks.size(), /*keep_in_cache=*/true);
  };

  const auto shared_a = MakeTokens(100, 128);
  const auto mid_b = MakeTokens(1000, 128);
  const auto mid_c = MakeTokens(2000, 128);
  const auto mid_d = MakeTokens(3000, 128);
  const auto burst_e = MakeTokens(4000, 128);
  const auto burst_f = MakeTokens(5000, 128);

  seed(1, shared_a);  // LRU: [A]
  seed(2, mid_b);     // LRU: [A, B]
  seed(3, mid_c);     // LRU: [A, B, C]
  seed(4, mid_d);     // LRU: [A, B, C, D]

  // Hit shared_a: must promote A to MRU -> [B, C, D, A].
  auto hit_query = shared_a;
  hit_query.push_back(99999);
  const auto hit1 = ctrl.OpenRequest(5, 0, 5, kLocalTenant, hit_query, {}, "auto", 128);
  CHECK(hit1.ok && hit1.matched_tokens == 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

  // Burst 2 new checkpoints: must evict B and C, keeping A resident.
  seed(6, burst_e);   // evicts B -> [C, D, A, E]
  seed(7, burst_f);   // evicts C -> [D, A, E, F]

  // A must still be a resident hit (no eviction).
  const auto hit2 = ctrl.OpenRequest(8, 0, 8, kLocalTenant, hit_query, {}, "auto", 128);
  CHECK(hit2.ok && hit2.matched_tokens == 128);
  ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
}

// A real recurrent checkpoint has 95 MB. When the store is full, a save writes into the buffer of the checkpoint that
// the last save evicted: a new zeroed buffer costs about 23,000 page faults in the middle of a decode step.
static void TestFullCheckpointStoreReusesEvictedBuffers() {
  constexpr size_t kPageBytes = 64;
  constexpr size_t kGdnBytes = 4096;
  MockQsaKvSlab slab(kPageBytes, kGdnBytes, 1);
  QsaKvPoolOptions opts;
  opts.max_slots = 1;
  opts.pages_per_segment = 64;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kGdnBytes;
  opts.cache_budget_bytes = 4 * kGdnBytes;  // 4 resident checkpoints
  QsaUnifiedKvController ctrl(slab, opts);

  // Each text has one page, so each checkpoint saves the same tokens and the oldest one leaves first.
  constexpr int kTexts = 12;
  const auto text = [](int i) { return MakeTokens(1000 * i, int(kKvPageTokens)); };
  std::vector<std::vector<uint8_t>> saved;
  for (int i = 1; i <= kTexts; ++i) {
    CHECK(ctrl.OpenRequest(uint64_t(i), 0, uint64_t(i), kLocalTenant, text(i), {}, "auto").ok);
    ctrl.CanonicalizeCompleted(0, kKvPageTokens);
    slab.StampGdn(0, uint8_t(i));
    saved.push_back(slab.ReadGdn(0));
    ctrl.SaveRecurrentCheckpointAt(0, kKvPageTokens);
    // Saves 1 to 4 fill the store and save 5 makes the first eviction. From save 6 the buffer is the evicted one, which
    // still has the bytes of the checkpoint that was 5 saves older.
    CHECK(slab.last_save_target_byte == (i >= 6 ? i - 5 : 0));
    ctrl.ReleaseSlot(0, kKvPageTokens, /*keep_in_cache=*/true);
  }
  CHECK(ctrl.CheckpointStoreSizeForTest() == 4 && ctrl.CheckpointLruSizeForTest() == 4);

  // The reused buffers hold the state of their own text.
  for (int i = kTexts - 3; i <= kTexts; ++i) {
    auto query = text(i);
    query.push_back(99999);
    const auto hit = ctrl.OpenRequest(uint64_t(20 + i), 0, uint64_t(20 + i), kLocalTenant, query, {}, "auto",
                                      kKvPageTokens);
    CHECK(hit.ok && hit.matched_tokens == kKvPageTokens);
    ctrl.RestoreSlotRecurrentCheckpoint(0);
    CHECK(slab.ReadGdn(0) == saved[size_t(i) - 1]);
    ctrl.ReleaseSlot(0, hit.matched_tokens, /*keep_in_cache=*/true);
  }
  std::printf("PASS TestFullCheckpointStoreReusesEvictedBuffers\n");
}

// x4-tail with paged KV: an engine that copies its state inside a launch (PagedCutCopies) takes the prompt in one
// launch, and the checkpoint of the page boundary holds the state at the cut, not the state at the prompt end.
static void TestPagedCutInsideTheLaunch() {
  struct CutEngine : MockEngine {
    MockQsaKvSlab* slab = nullptr;
    std::vector<uint8_t> cut = std::vector<uint8_t>(32);
    size_t used = 0;
    bool available = true, copies = true, predicts = true;
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
    bool PagedCutAvailable() const { return available; }
    std::vector<PrefillCutCopy> PagedCutCopies(size_t token_pos) {
      if (!copies) return {};
      slab->cut_pos = token_pos;
      return {{slab->ReadGdn(selected).data(), cut.data(), cut.size()}};
    }
    std::vector<int> Prefill(const int* ids, int rows, const std::string& dump, bool predict,
                             const PrefillBetween* between = nullptr, int keep = 0) {
      const PrefillJoinSpec spec = used < joins.size() ? joins[used++] : PrefillJoinSpec{};
      for (int row = 0; row < rows; ++row) {
        slab->StampGdn(selected, uint8_t(ids[row]));
        if (row + 1 != spec.cut) continue;
        for (const auto& copy : spec.copies) std::memcpy(copy.target, copy.source, copy.bytes);
      }
      const std::vector<int> out = MockEngine::Prefill(ids, rows, dump, predict, between, keep);
      return predicts ? out : std::vector<int>{};
    }
  };
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 64;
  opts.min_segments = 2;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 64 * 32;
  const auto request = [](int first, size_t count) {
    ServeRequest req;
    req.ids = MakeTokens(first, count);
    req.max_tokens = 20;
    req.spec = 0;
    req.cache_control = "auto";
    return req;
  };
  {
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    CutEngine engine;
    engine.slab = &slab;
    engine.context = 8192;
    engine.prefill_rows = 4096;
    engine.join_rows = 256;
    slab.cut = engine.cut.data();
    BatchSession<CutEngine> session(engine, 4);
    session.SetUnifiedKvPool(&ctrl);

    // 1,100 rows: one launch, and the checkpoint at 1,088 comes from the copy.
    const ServeRequest req = request(10, 1100);
    session.Open(1, req, true);
    CHECK(!session.Prefill(1).empty() && session.PrefillCursor() == size_t(1100));
    CHECK(engine.chunks == std::vector<int>{-1100});
    CHECK(slab.save_cut_calls == 1 && slab.save_gdn_calls == 0 && slab.cut_pos == 0);
    CHECK(engine.joins.back().cut == 1088 && engine.joins.back().pre && engine.joins.back().start == 0);
    // The copy serves one save: a second one for the same position gets nothing.
    const size_t stores = ctrl.CheckpointStoreSizeForTest();
    ctrl.SaveRecurrentCheckpointAt(0, 1088, /*from_cut=*/true);
    CHECK(slab.save_cut_calls == 1 && ctrl.CheckpointStoreSizeForTest() == stores);
    ServeRequest next = request(10, 3000);
    CHECK(session.Open(2, next, true).at(0).cached_tokens == 1088);
    CHECK(slab.ReadGdn(1)[0] == uint8_t(req.ids[1087]));
    // A decoder works between the layers of a launch, so the launch ends at the cut.
    session.Prefill(2, {1}, 10, [](std::vector<BatchEvent>) {});
    CHECK(session.PrefillCursor() == size_t(2944) && slab.save_cut_calls == 1);
    session.Close(2);
    session.Close(1);
    // A launch ends at the shared prefix, and the next one holds the tail cut.
    engine.chunks.clear();
    next = request(5000, 3000);
    next.shared_prefix_tokens = 640;
    session.Open(3, next, true);
    CHECK(session.Prefill(3).empty() && !session.Prefill(3).empty());
    CHECK((engine.chunks == std::vector<int>{-640, -2360}));
    CHECK(slab.save_cut_calls == 2);
    session.Close(3);
    CHECK(session.Open(4, next, true).at(0).cached_tokens == 2944);
    CHECK(slab.ReadGdn(0)[0] == uint8_t(next.ids[2943]));
    session.Close(4);
    // A cut that PrefillPreCutValid refuses ends its launch: from 1,088 to 2,080 the cut at 2,048 splits a part whose
    // QSA calls pick other kernels on each side (512 blocks).
    engine.chunks.clear();
    session.Open(5, request(10, 2080), true);
    CHECK(session.Prefill(5).empty() && session.PrefillCursor() == size_t(2048));
    CHECK(!session.Prefill(5).empty() && (engine.chunks == std::vector<int>{-960, -32}));
    CHECK(slab.save_cut_calls == 2);
    session.Close(5);
    // An engine without a cut buffer for this stream keeps the stock plan.
    engine.chunks.clear();
    engine.available = false;
    session.Open(6, request(9000, 1100), true);
    CHECK(session.Prefill(6).empty() && !session.Prefill(6).empty());
    CHECK((engine.chunks == std::vector<int>{-1088, -12}) && slab.save_cut_calls == 2);
    session.Close(6);
    // An engine that has no copies when the launch is due runs the launch whole and without a cut. Only the checkpoint
    // is missing.
    engine.chunks.clear();
    engine.available = true;
    engine.copies = false;
    next = request(12000, 1100);
    session.Open(7, next, true);
    CHECK(!session.Prefill(7).empty() && (engine.chunks == std::vector<int>{-1100}) && slab.save_cut_calls == 2);
    CHECK(engine.joins.back().cut == 0 && !engine.joins.back().pre && engine.joins.back().copies.empty());
    session.Close(7);
    CHECK(session.Open(8, next, true).at(0).cached_tokens == 0);
    session.Close(8);
  }
  {
    // An append starts at the live rows of the slot and not on a page boundary. From a multiple of 4 the launch holds
    // the cut, and the engine gets the offset from the cursor; from another row the launch ends at the boundary.
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    CutEngine engine;
    engine.slab = &slab;
    engine.context = 8192;
    engine.prefill_rows = 4096;
    engine.join_rows = 256;
    slab.cut = engine.cut.data();
    BatchSession<CutEngine> session(engine, 4);
    session.SetUnifiedKvPool(&ctrl);
    ServeRequest turn = request(100, 300);
    turn.pause_at = 1;
    session.Open(1, turn, true);
    const auto grow = [&](std::vector<BatchEvent> events, int first, size_t size) {
      CHECK(!events.empty() && events.back().held);
      for (const auto& event : events) if (event.token) turn.ids.push_back(*event.token);
      for (int id : MakeTokens(first, size - turn.ids.size())) turn.ids.push_back(id);
      return session.Append(1, turn).at(0).cached_tokens;
    };
    CHECK(grow(session.Prefill(1), 3000, 701) == 300);  // 4 mod 8
    CHECK(slab.save_cut_calls == 1);
    auto events = session.Prefill(1);
    CHECK((engine.chunks == std::vector<int>{-300, -401}) && slab.save_cut_calls == 2);
    CHECK(engine.joins.back().cut == 340 && engine.joins.back().pre && engine.joins.back().start == 300);
    CHECK(grow(std::move(events), 5000, 1101) == 701);
    CHECK(session.Prefill(1).empty() && !session.Prefill(1).empty());
    CHECK((engine.chunks == std::vector<int>{-300, -401, -387, -13}) && slab.save_cut_calls == 2);
    session.Close(1);
    // The checkpoint at 640 holds the state of row 640.
    ServeRequest sibling = request(100, 300);
    sibling.ids.assign(turn.ids.begin(), turn.ids.begin() + 690);
    sibling.ids[650] = 77777;
    CHECK(session.Open(2, sibling, true).at(0).cached_tokens == 640);
    CHECK(slab.ReadGdn(0)[0] == uint8_t(turn.ids[639]));
    session.Close(2);
  }
  {
    // Short turns take the cut too (the single-stream tail cut starts at 64 new rows), and a first token that ends the
    // request does not lose the checkpoint.
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    CutEngine engine;
    engine.slab = &slab;
    engine.context = 8192;
    engine.prefill_rows = 4096;
    engine.join_rows = 256;
    slab.cut = engine.cut.data();
    BatchSession<CutEngine> session(engine, 4);
    session.SetUnifiedKvPool(&ctrl);
    ServeRequest turn = request(100, 300);
    turn.max_tokens = 1;
    session.Open(1, turn, true);
    CHECK(!session.Prefill(1).empty() && (engine.chunks == std::vector<int>{-300}) && slab.save_cut_calls == 1);
    turn = request(100, 500);  // the first token ended request 1
    CHECK(session.Open(2, turn, true).at(0).cached_tokens == 256);
    CHECK(slab.ReadGdn(0)[0] == uint8_t(turn.ids[255]));
    CHECK(!session.Prefill(2).empty() && (engine.chunks == std::vector<int>{-300, -244}) && slab.save_cut_calls == 2);
    session.Close(2);
    // Bypass saves nothing and cuts nothing.
    engine.chunks.clear();
    turn = request(7000, 300);
    turn.cache_control = "bypass";
    session.Open(3, turn, true);
    CHECK(!session.Prefill(3).empty() && (engine.chunks == std::vector<int>{-300}) && slab.save_cut_calls == 2);
    session.Close(3);
  }
  {
    // Periodic points before the tail end their launches; the last launch holds the tail cut.
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    CutEngine engine;
    engine.slab = &slab;
    engine.context = 8192;
    engine.prefill_rows = 4096;
    engine.join_rows = 256;
    slab.cut = engine.cut.data();
    BatchSession<CutEngine> session(engine, 4);
    session.SetUnifiedKvPool(&ctrl);
    session.SetPrefillCheckpointInterval(128);
    const ServeRequest req = request(1000, 400);
    session.Open(1, req, true);
    CHECK(session.Prefill(1).empty() && session.Prefill(1).empty() && !session.Prefill(1).empty());
    CHECK((engine.chunks == std::vector<int>{-128, -128, -144}) && slab.save_cut_calls == 1 && slab.save_gdn_calls == 2);
    session.Close(1);
    for (const size_t point : {size_t(128), size_t(256), size_t(384)}) {
      ServeRequest sibling = req;
      sibling.ids[point] = 77777;
      const uint64_t id = 10 + point;
      CHECK(session.Open(id, sibling, true).at(0).cached_tokens == point);
      session.Close(id);
    }
  }
  {
    // A last launch that gives no prediction is a fault: it saves no checkpoint and shares no page.
    MockQsaKvSlab slab(64, 32, 4);
    QsaUnifiedKvController ctrl(slab, opts);
    CutEngine engine;
    engine.slab = &slab;
    engine.context = 8192;
    engine.prefill_rows = 4096;
    engine.join_rows = 256;
    engine.predicts = false;
    slab.cut = engine.cut.data();
    BatchSession<CutEngine> session(engine, 4);
    session.SetUnifiedKvPool(&ctrl);
    const ServeRequest req = request(10, 1100);
    session.Open(1, req, true);
    bool threw = false;
    try { session.Prefill(1); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw && engine.joins.back().cut == 1088);
    CHECK(slab.save_cut_calls == 0 && ctrl.CheckpointStoreSizeForTest() == 0);
    CHECK(ctrl.Pool().PlanPrefix(kLocalTenant, req.ids, {}, req.ids.size()).matched_page_ids.empty());
  }
  std::printf("PASS TestPagedCutInsideTheLaunch\n");
}

// A chat takes 30 turns and its client then compacts it. The session gives the shared start of each request to the pool, so
// the compacted prompt finds the checkpoint at the last page boundary of the start. Without the hint it finds nothing.
static void TestCompactedChatKeepsSharedPrefixCheckpoint() {
  struct PooledMockEngine : MockEngine {
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  };
  CHECK(PagedSharedStart(4000, 700) == 640 && PagedSharedStart(4000, 255) == 0 && PagedSharedStart(4000, 0) == 0);
  CHECK(PagedSharedStart(324, 320) == 256 && PagedSharedStart(260, 256) == 0 && PagedSharedStart(329, 320) == 320);
  ImageSpanDesc image;
  image.offset = 600;
  image.end = 660;
  CHECK(PagedSharedStart(4000, 700, std::span<const ImageSpanDesc>(&image, 1)) == 576);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 256;
  opts.min_segments = 2;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 8 * 32;
  for (const bool hint : {true, false}) {
    MockQsaKvSlab slab(64, 32, 2);
    QsaUnifiedKvController ctrl(slab, opts);
    PooledMockEngine engine;
    engine.context = 65536;
    engine.prefill_rows = 4096;
    BatchSession<PooledMockEngine> session(engine, 2);
    session.SetUnifiedKvPool(&ctrl);
    ServeRequest req;
    req.max_tokens = 2;
    req.spec = 0;
    req.cache_control = "auto";
    // Both runs cut the first prompt at 640. Only one says that this is the end of a shared start.
    if (hint) req.shared_prefix_tokens = 700;
    else req.cache_breakpoints = {640};
    uint64_t id = 0;
    const auto ask = [&] {
      const size_t cached = session.Open(++id, req, true).at(0).cached_tokens;
      while (session.Prefill(id).empty()) {}
      session.Close(id);
      CHECK(ctrl.CheckpointStoreSizeForTest() <= 8);
      return cached;
    };
    const auto start = MakeTokens(1, 700);
    req.ids = start;
    const auto add = [&](int first, size_t count) {
      for (const int token : MakeTokens(first, count)) req.ids.push_back(token);
    };
    add(5000, 310);
    CHECK(ask() == 0);
    for (int turn = 0; turn < 30; ++turn) {
      add(10000 + 1000 * turn, 1000);
      CHECK(ask() + 1000 + 2 * kKvPageTokens > req.ids.size());
    }
    req.ids = start;
    add(90000, 500);
    CHECK(ask() == (hint ? 640u : 0u));
  }
  std::printf("PASS TestCompactedChatKeepsSharedPrefixCheckpoint\n");
}

// Solo multi-turn Qwen4 session adding 128..512 tokens per turn saves a recurrent checkpoint at
// each 64-token boundary (< prompt_len with > kMaxRows tail), while multi-request PrefillBatch
// keeps the 1024-token floor so short prompts stay batched in one launch.
static void TestSingleStreamShortTurnTailCutAndMultiTurnReuse() {
  QsaKvPoolOptions opts;
  opts.max_slots = 4;
  opts.pages_per_segment = 64;
  opts.min_segments = 2;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 64 * 32;
  MockQsaKvSlab slab(64, 32, 4);
  QsaUnifiedKvController ctrl(slab, opts);

  MockEngine engine;
  engine.context = 4096;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 4);
  session.SetUnifiedKvPool(&ctrl);

  // Turn 1: 300 tokens -> solo tail_cut at 256 (44 > 8 trailing rows), saves checkpoint at 256.
  ServeRequest t1;
  t1.ids = MakeTokens(100, 300);
  t1.max_tokens = 2;
  t1.spec = 0;
  t1.cache_control = "auto";
  auto o1 = session.Open(1, t1, true);
  CHECK(o1.size() == 1 && o1[0].cached_tokens == 0);
  CHECK(session.Prefill(1).empty() && session.PrefillCursor() == size_t(256));
  CHECK(!session.Prefill(1).empty() && session.PrefillCursor() == size_t(300));
  session.Close(1);

  // Turn 2: +200 tokens (500 total) -> hits 256, cuts at 448 (52 > 8 trailing), saves checkpoint at 448.
  ServeRequest t2 = t1;
  t2.ids = MakeTokens(100, 500);
  auto o2 = session.Open(2, t2, true);
  CHECK(o2.size() == 1 && o2[0].cached_tokens == 256);
  CHECK(session.Prefill(2).empty() && session.PrefillCursor() == size_t(448));
  CHECK(!session.Prefill(2).empty() && session.PrefillCursor() == size_t(500));
  session.Close(2);

  // Turn 3: +300 tokens (800 total = 12*64 + 32) -> hits 448, cuts at 768 (32 > 8), saves checkpoint at 768.
  ServeRequest t3 = t1;
  t3.ids = MakeTokens(100, 800);
  auto o3 = session.Open(3, t3, true);
  CHECK(o3.size() == 1 && o3[0].cached_tokens == 448);
  CHECK(session.Prefill(3).empty() && session.PrefillCursor() == size_t(768));
  CHECK(!session.Prefill(3).empty() && session.PrefillCursor() == size_t(800));
  session.Close(3);

  // Turn 4: +150 tokens (950 total = 14*64 + 54) -> hits 768, cuts at 896 (54 > 8), saves checkpoint at 896.
  ServeRequest t4 = t1;
  t4.ids = MakeTokens(100, 950);
  auto o4 = session.Open(4, t4, true);
  CHECK(o4.size() == 1 && o4[0].cached_tokens == 768);
  CHECK(session.Prefill(4).empty() && session.PrefillCursor() == size_t(896));
  CHECK(!session.Prefill(4).empty() && session.PrefillCursor() == size_t(950));
  session.Close(4);

  // Turn 5: +10 tokens (960 total = 15*64 exact) -> hits 896, runs 64 tokens in one chunk and checkpoints 960.
  ServeRequest t5 = t1;
  t5.ids = MakeTokens(100, 960);
  auto o5 = session.Open(5, t5, true);
  CHECK(o5.size() == 1 && o5[0].cached_tokens == 896);
  CHECK(!session.Prefill(5).empty() && session.PrefillCursor() == size_t(960));
  session.Close(5);

  // Multi-request PrefillBatch keeps the 1024-token floor so short prompts stay batched in one launch.
  ServeRequest ba = t1;
  ba.ids = MakeTokens(5000, 400);
  ServeRequest bb = t1;
  bb.ids = MakeTokens(9000, 420);
  CHECK(session.Open(10, ba, true)[0].cached_tokens == 0);
  CHECK(session.Open(11, bb, true)[0].cached_tokens == 0);
  const int batch_before = engine.prefill_batch_calls;
  auto pb = session.PrefillBatch({10, 11});
  CHECK(pb.size() == 2 && engine.prefill_batch_calls == batch_before + 1);
  CHECK(engine.prefill_batch_widths.back() == 820);
  CHECK((engine.prefill_batch_predicts.back() == std::vector<bool>{true, true}));
  session.Close(10);
  session.Close(11);
  std::printf("PASS TestSingleStreamShortTurnTailCutAndMultiTurnReuse\n");
}

// Bug 3: unit tests for PendingGdnFoldRowsForCheckpoint and FoldFixedSlabPendingGdn (host-side
// pending GDN row folding in FP32 and BF16 across standard 8-row and wide 16-row SpanPendRow layouts).
static void TestFixedSlabPendingGdnHostFoldParity() {
  // 1. PendingGdnFoldRowsForCheckpoint boundary & safety matrix.
  // Exact match (no pending rows): length == committed == 128.
  CHECK(PendingGdnFoldRowsForCheckpoint({128, 128, 64, 0}, 128, 128, 8) == 0);
  CHECK(PendingGdnFoldRowsForCheckpoint({128, 128, 128, 0}, 128, 128, 8) == 0);
  CHECK(PendingGdnFoldRowsForCheckpoint({128, 128, 128, 8}, 128, 128, 8) == -1);  // window_start+8 overwrites ple_ring[7]
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 130, 129, 0}, 130, 128, 8) == -1);  // cannot roll back committed state
  // Speculative crossing 125 -> 130 (R=6, committed=126, pending=5): folds 2 rows (126, 127) to reach 128.
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 130, 128, 8) == 2);
  // Speculative start at 127 -> 131 (R=8, committed=128, pending=7): folds 0 rows, conv ring intact (135 <= 141).
  CHECK(PendingGdnFoldRowsForCheckpoint({131, 128, 127, 7}, 131, 128, 8) == 0);
  // Wide span (R=16) crossing 125 -> 135: ple_written_end = 135 <= 128 + 7 (ple_ring[7] intact) -> safe (folds 2).
  CHECK(PendingGdnFoldRowsForCheckpoint({135, 126, 125, 15}, 135, 128, 16) == 2);
  // Wide span (R=16) crossing 125 -> 136: position 135 overwrites ple_ring[7] (pos 119 = 128 - 9) -> MUST refuse!
  CHECK(PendingGdnFoldRowsForCheckpoint({136, 126, 125, 15}, 136, 128, 16) == -1);
  // Wide span (R=16) start at 127 -> 135 (fold_rows == 0): ple_written_end = 135 <= 135 -> safe!
  CHECK(PendingGdnFoldRowsForCheckpoint({135, 128, 127, 15}, 135, 128, 16) == 0);
  // Wide span (R=16) start at 127 -> 136 (fold_rows == 0): position 135 overwrites ple_ring[7] -> MUST refuse!
  CHECK(PendingGdnFoldRowsForCheckpoint({136, 128, 127, 15}, 136, 128, 16) == -1);
  // Wide span (R=16) crossing 127 -> 142: overwrites both ple_ring[7..12] and ghist[13] -> MUST refuse!
  CHECK(PendingGdnFoldRowsForCheckpoint({142, 128, 127, 15}, 142, 128, 16) == -1);
  // Overflow guard on retained fields -> MUST refuse cleanly without UB!
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, std::numeric_limits<size_t>::max()}, 130, 128, 16) == -1);
  // Out-of-range / non-aligned / hist mismatch -> MUST refuse!
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 130, 192, 8) == -1);
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 130, 64, 8) == -1);
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 129, 128, 8) == -1);
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 130, 127, 8) == -1);
  CHECK(PendingGdnFoldRowsForCheckpoint({130, 126, 125, 5}, 130, 128, 1) == -1);  // fold_rows=2 > max_pend_rows=1

  // 2. Bit-exact FP32 and BF16-rounded parity against scalar reference (both 8-row and 16-row SpanPendRow).
  auto scalar_fold_head = [](std::vector<float>& S, const float* pe, bool round_bf16) {
    const float* k = pe;
    const float* v = pe + kGdnDim;
    const float decay = pe[2 * kGdnDim];
    const float beta = pe[2 * kGdnDim + 1];
    for (int j = 0; j < kGdnDim; ++j) {
      float m0 = 0.0f;
      float m1 = 0.0f;
      for (int ii = 0; ii < kGdnDim / 2; ++ii) {
        S[size_t(ii) * kGdnDim + j] *= decay;
        m0 = std::fmaf(S[size_t(ii) * kGdnDim + j], k[ii], m0);
      }
      for (int ii = kGdnDim / 2; ii < kGdnDim; ++ii) {
        S[size_t(ii) * kGdnDim + j] *= decay;
        m1 = std::fmaf(S[size_t(ii) * kGdnDim + j], k[ii], m1);
      }
      const float delta = beta * (v[j] - (m0 + m1));
      for (int ii = 0; ii < kGdnDim; ++ii) {
        S[size_t(ii) * kGdnDim + j] = std::fmaf(k[ii], delta, S[size_t(ii) * kGdnDim + j]);
      }
    }
    if (round_bf16) {
      for (float& x : S) x = RoundBf16RneHost(x);
    }
  };

  for (const int pend_rows : {kMaxRows, 2 * kMaxRows}) {
    const size_t pend_bytes = sizeof(float) * size_t(kGdnHeads) * size_t(pend_rows) * size_t(kGdnPendFloats);
    const FixedStateSlabPlan plan = PlanFixedStateSlab({0}, pend_bytes);
    for (const bool round_bf16 : {false, true}) {
      std::vector<uint8_t> slab(plan.total_bytes, 0x5A);
      auto* gstate = reinterpret_cast<float*>(slab.data() + plan.layers[0].gstate);
      auto* gpend = reinterpret_cast<float*>(slab.data() + plan.layers[0].gpend);
      std::mt19937 rng(12345u + uint32_t(pend_rows) * 17u + uint32_t(round_bf16));
      std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
      for (size_t i = 0; i < size_t(kGdnStateFloats); ++i) gstate[i] = dist(rng);
      for (int i = 0; i < kGdnScaleFloats; ++i) gstate[size_t(kGdnStateFloats) + i] = 1.0f;
      const int fold_rows = pend_rows == kMaxRows ? 3 : 10;  // exercises SpanPendRow rows >= 8 in wide mode
      for (int h = 0; h < kGdnHeads; ++h) {
        for (int r = 0; r < pend_rows; ++r) {
          float* pe = gpend + SpanPendRow(kGdnHeads, h, r) * size_t(kGdnPendFloats);
          for (int i = 0; i < 2 * kGdnDim; ++i) pe[i] = dist(rng);
          pe[2 * kGdnDim] = 0.92f + 0.001f * float(r);  // decay
          pe[2 * kGdnDim + 1] = 0.15f + 0.01f * float(r);  // beta
        }
      }
      // Snapshot ghist, gpend, ple_ring before fold to verify they stay untouched.
      const std::vector<uint8_t> ghist_before(slab.begin() + std::ptrdiff_t(plan.layers[0].ghist),
                                              slab.begin() + std::ptrdiff_t(plan.layers[0].ghist + kGdnHistBytes));
      const std::vector<uint8_t> gpend_before(slab.begin() + std::ptrdiff_t(plan.layers[0].gpend),
                                              slab.begin() + std::ptrdiff_t(plan.layers[0].gpend + pend_bytes));
      const std::vector<uint8_t> ple_before(slab.begin() + std::ptrdiff_t(plan.ple_ring),
                                            slab.begin() + std::ptrdiff_t(plan.ple_ring + kPleRingBytes));
      // Build reference for heads 0 and kGdnHeads - 1.
      std::vector<float> ref_h0(gstate, gstate + size_t(kGdnDim) * kGdnDim);
      std::vector<float> ref_hl(gstate + size_t(kGdnHeads - 1) * kGdnDim * kGdnDim,
                                gstate + size_t(kGdnHeads) * kGdnDim * kGdnDim);
      for (int r = 0; r < fold_rows; ++r) {
        scalar_fold_head(ref_h0, gpend + SpanPendRow(kGdnHeads, 0, r) * size_t(kGdnPendFloats), round_bf16);
        scalar_fold_head(ref_hl, gpend + SpanPendRow(kGdnHeads, kGdnHeads - 1, r) * size_t(kGdnPendFloats), round_bf16);
      }
      CHECK(FoldFixedSlabPendingGdn(slab.data(), slab.size(), plan, fold_rows, round_bf16));
      CHECK(std::memcmp(gstate, ref_h0.data(), ref_h0.size() * sizeof(float)) == 0);
      CHECK(std::memcmp(gstate + size_t(kGdnHeads - 1) * kGdnDim * kGdnDim, ref_hl.data(),
                        ref_hl.size() * sizeof(float)) == 0);
      for (int i = 0; i < kGdnScaleFloats; ++i) CHECK(gstate[size_t(kGdnStateFloats) + i] == 1.0f);
      CHECK(std::memcmp(slab.data() + plan.layers[0].ghist, ghist_before.data(), ghist_before.size()) == 0);
      CHECK(std::memcmp(slab.data() + plan.layers[0].gpend, gpend_before.data(), gpend_before.size()) == 0);
      CHECK(std::memcmp(slab.data() + plan.ple_ring, ple_before.data(), ple_before.size()) == 0);
    }
  }
  // L1 defensive bounds and alignment guards for caller-built FixedStateSlabPlan inputs.
  {
    const size_t pend_bytes_10 = sizeof(float) * size_t(kGdnHeads) * size_t(10) * size_t(kGdnPendFloats);
    const FixedStateSlabPlan odd_plan = PlanFixedStateSlab({0}, pend_bytes_10);
    std::vector<uint8_t> buf(odd_plan.total_bytes, 0);
    // Row 8 lives at SpanPendRow(kGdnHeads, kGdnHeads - 1, 8) = 2*kGdnHeads*8 - 8 > 10*kGdnHeads -> must refuse!
    CHECK(!FoldFixedSlabPendingGdn(buf.data(), buf.size(), odd_plan, 9, false));
    FixedStateSlabPlan bad_align = odd_plan;
    bad_align.layers[0].gstate += 1;
    CHECK(!FoldFixedSlabPendingGdn(buf.data(), buf.size(), bad_align, 1, false));
  }
  std::printf("PASS TestFixedSlabPendingGdnHostFoldParity\n");
}

// Bug 3 RED -> GREEN: multi-token speculative decode with replay > 0 crossing 64-token boundaries
// and completing a tail page on turn end persists folded recurrent checkpoints (without mutating
// live slot state) that Turn N+1 reuses, while respecting CRUCIBLE_EXACT=1 and cache_control=bypass.
static void TestSpeculativeDecodeBoundaryAndTurnEndCheckpointReuse() {
  const size_t pend_bytes = sizeof(float) * size_t(kGdnHeads) * size_t(kMaxRows) * size_t(kGdnPendFloats);
  const FixedStateSlabPlan plan = PlanFixedStateSlab({0}, pend_bytes);
  constexpr size_t kPageBytes = 64 * 128;

  struct SlotModel {
    RetainedPrefix retained;
    std::vector<int> hist;
    std::vector<uint8_t> slab;
  };

  class FoldingMockQsaKvSlab final : public QsaKvSlabBackend {
   public:
    FoldingMockQsaKvSlab(size_t page_bytes, const FixedStateSlabPlan& plan, int slots)
        : page_bytes_(page_bytes), plan_(plan), slots_(size_t(slots)), bound_(size_t(slots)) {
      for (auto& s : slots_) s.slab.assign(plan.total_bytes, 0);
    }
    void ConfigureDynamic(uint32_t pps, uint32_t init_s, uint32_t max_s, int max_slots) override {
      pps_ = pps;
      max_segs_ = max_s;
      overflow_.assign(size_t(max_slots), std::vector<uint8_t>(page_bytes_, 0));
      segs_.clear();
      for (uint32_t s = 0; s < init_s; ++s) CHECK(TryAllocateKvSegment(s));
    }
    bool TryAllocateKvSegment(uint32_t seg_id) override {
      if (seg_id >= max_segs_ || segs_.contains(seg_id)) return false;
      segs_[seg_id] = std::vector<std::vector<uint8_t>>(pps_, std::vector<uint8_t>(page_bytes_, 0));
      return true;
    }
    void FreeKvSegment(uint32_t seg_id) override { segs_.erase(seg_id); }
    void BindSlotPages(int slot, std::span<const int32_t> pids, bool attach_overflow) override {
      bound_.at(size_t(slot)).assign(pids.begin(), pids.end());
      if (attach_overflow) bound_.at(size_t(slot)).push_back(int32_t((kQsaOverflowSegId << kQsaSegShift) | uint32_t(slot)));
    }
    void CopyPageRows(int32_t dst_pid, int dst_slot, int32_t src_pid, int src_slot, int count) override {
      const size_t row_bytes = page_bytes_ / kKvPageTokens;
      auto& d = Page(dst_pid);
      const auto& s = Page(src_pid);
      std::memcpy(d.data() + size_t(dst_slot) * row_bytes, s.data() + size_t(src_slot) * row_bytes,
                  size_t(count) * row_bytes);
    }
    void CopyFromOverflow(int32_t dst_pid, int slot, int count) override {
      const size_t row_bytes = page_bytes_ / kKvPageTokens;
      std::memcpy(Page(dst_pid).data(), overflow_.at(size_t(slot)).data(), size_t(count) * row_bytes);
    }
    void ExtractKvPage(int32_t pid, uint8_t* dst) override { std::memcpy(dst, Page(pid).data(), page_bytes_); }
    void RestoreKvPage(int32_t pid, const uint8_t* src) override { std::memcpy(Page(pid).data(), src, page_bytes_); }
    bool SupportsPendingCheckpointFold() const noexcept override { return true; }
    bool SaveRecurrentCheckpoint(int slot, uint8_t* dst) override { return SaveRecurrentCheckpointAtPos(slot, dst, 0); }
    bool SaveRecurrentCheckpointAtPos(int slot, uint8_t* dst, size_t token_pos) override {
      const auto& st = slots_.at(size_t(slot));
      const int fold_rows = PendingGdnFoldRowsForCheckpoint(st.retained.Fields(), st.hist.size(), token_pos, kMaxRows);
      if (fold_rows < 0) return false;
      std::memcpy(dst, st.slab.data(), plan_.total_bytes);
      if (fold_rows > 0 && !FoldFixedSlabPendingGdn(dst, plan_.total_bytes, plan_, fold_rows, false)) return false;
      saved_positions.push_back(token_pos);
      saved_fold_rows.push_back(fold_rows);
      saved_slabs[token_pos].assign(dst, dst + plan_.total_bytes);
      return true;
    }
    void RestoreRecurrentCheckpoint(int slot, const uint8_t* src) override {
      auto& st = slots_.at(size_t(slot));
      std::memcpy(st.slab.data(), src, plan_.total_bytes);
      ++restore_calls;
    }
    void Synchronize() override {}

    SlotModel& Slot(int slot) { return slots_.at(size_t(slot)); }
    std::vector<size_t> saved_positions;
    std::vector<int> saved_fold_rows;
    std::map<size_t, std::vector<uint8_t>> saved_slabs;
    int restore_calls = 0;

   private:
    std::vector<uint8_t>& Page(int32_t pid) {
      return segs_.at(uint32_t(pid) / pps_).at(uint32_t(pid) % pps_);
    }
    size_t page_bytes_ = 0;
    FixedStateSlabPlan plan_;
    uint32_t pps_ = 0, max_segs_ = 0;
    std::map<uint32_t, std::vector<std::vector<uint8_t>>> segs_;
    std::vector<std::vector<uint8_t>> overflow_;
    std::vector<SlotModel> slots_;
    std::vector<std::vector<int32_t>> bound_;
  };

  FoldingMockQsaKvSlab slab(kPageBytes, plan, 2);

  // Deterministic per-token pending row generator for slot 0.
  auto fill_pend_row = [&](float* gpend, int row, int tok_seed) {
    for (int h = 0; h < kGdnHeads; ++h) {
      float* pe = gpend + SpanPendRow(kGdnHeads, h, row) * size_t(kGdnPendFloats);
      for (int i = 0; i < kGdnDim; ++i) {
        pe[i] = 0.01f * float(((tok_seed * 7 + h * 3 + i) % 19) - 9);
        pe[kGdnDim + i] = 0.02f * float(((tok_seed * 5 + h * 11 + i) % 17) - 8);
      }
      pe[2 * kGdnDim] = 0.95f;
      pe[2 * kGdnDim + 1] = 0.20f;
    }
  };

  struct FoldingMockEngine : MockEngine {
    FoldingMockQsaKvSlab* slab_ptr = nullptr;
    const FixedStateSlabPlan* plan_ptr = nullptr;
    void Reset() {
      MockEngine::Reset();
      auto& st = slab_ptr->Slot(selected);
      st.retained.Reset();
      st.hist.clear();
      std::fill(st.slab.begin(), st.slab.end(), 0);
    }
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
      auto& st = slab_ptr->Slot(slot);
      st.hist.assign(prefix.begin(), prefix.end());
      CHECK(RetainedPrefix::FromFields({prefix.size(), prefix.size(), prefix.size(), 0}, st.retained));
    }
    std::vector<int> Prefill(const int* ids, int rows, const std::string& dump, bool predict,
                             const PrefillBetween* between = nullptr, int keep = 0) {
      auto& st = slab_ptr->Slot(selected);
      CHECK(st.retained.Forward(rows, 0, rows).empty());
      st.hist.insert(st.hist.end(), ids, ids + rows);
      return MockEngine::Prefill(ids, rows, dump, predict, between, keep);
    }
  };

  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 16;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = plan.total_bytes;
  opts.cache_budget_bytes = 8 * plan.total_bytes;
  QsaUnifiedKvController ctrl(slab, opts);

  FoldingMockEngine engine;
  engine.slab_ptr = &slab;
  engine.plan_ptr = &plan;
  engine.context = 512;
  engine.prefill_rows = 512;

  int step_idx = 0;
  int current_replay = 0;
  std::vector<int> generated;
  std::vector<uint8_t> live_slab_before_step0_save;
  std::vector<uint8_t> expected_128_slab;

  BatchSpecHooks hooks;
  hooks.check = [](const ServeRequest&) { return std::string{}; };
  hooks.open = [&](uint64_t, int, const ServeRequest&, size_t) {
    step_idx = 0;
    current_replay = 0;
  };
  hooks.chunk = [](uint64_t, size_t, int, bool) {};
  hooks.first = [&](uint64_t, int tok) { generated.push_back(tok); };
  hooks.step = [&](uint64_t, int last, size_t, uint64_t) -> std::vector<int> {
    // Simulates a speculative verify step on slot 0:
    // Step 0: pos 125 -> R=6 (commit=1 -> committed=126), accepted=4 (length=130, replay=4), crosses 128!
    // Steps 1..15: 4 accepted-span tokens each (130 -> 190, replay=3).
    // Step 16 (final): pos 190 -> R=3 (commit=1 -> committed=191), returns [1900, 248044] (replay=1, completes 192!).
    auto& st = slab.Slot(engine.selected);
    const int s = step_idx++;
    std::vector<int> emitted;
    int R = 0;
    if (s == 0) {
      emitted = {1001, 1002, 1003, 1004, 1005};  // 5 tokens -> length 130, replay 4
      R = 6;
    } else if (s < 16) {
      emitted = {1100 + s * 4, 1101 + s * 4, 1102 + s * 4, 1103 + s * 4};  // 4 tokens -> replay 3
      R = 5;
    } else {
      emitted = {1900, 248044};  // 2 tokens -> stop at 248044; row 190 (last) and row 191 (1900) complete 192!
      R = 3;
    }
    const size_t base = st.hist.size();
    CHECK(st.retained.Forward(R, current_replay, /*commit=*/1).empty());
    // Fold prior replay rows + row 0 (commit=1) into live gstate, then write pending rows 1..R-1 into gpend.
    if (current_replay > 0) {
      CHECK(FoldFixedSlabPendingGdn(st.slab.data(), st.slab.size(), plan, current_replay, false));
    }
    auto* gpend = reinterpret_cast<float*>(st.slab.data() + plan.layers[0].gpend);
    fill_pend_row(gpend, 0, last);
    CHECK(FoldFixedSlabPendingGdn(st.slab.data(), st.slab.size(), plan, 1, false));
    for (int r = 1; r < R; ++r) {
      const int tok = (size_t(r - 1) < emitted.size()) ? emitted[size_t(r - 1)] : (7000 + r);
      fill_pend_row(gpend, r - 1, tok);
    }
    st.hist.push_back(last);
    for (size_t i = 0; i + 1 < emitted.size(); ++i) st.hist.push_back(emitted[i]);
    while (st.hist.size() < base + size_t(R)) st.hist.push_back(7777);
    const size_t accepted = emitted.size() - 1;
    CHECK(st.retained.Truncate(base + accepted + 1).empty());
    st.hist.resize(base + accepted + 1);
    current_replay = int(accepted);
    if (s == 0) {
      // Snapshot live slab BEFORE CommitRows folds a checkpoint copy at 128.
      live_slab_before_step0_save = st.slab;
      expected_128_slab = st.slab;
      CHECK(FoldFixedSlabPendingGdn(expected_128_slab.data(), expected_128_slab.size(), plan, 2, false));
    }
    return emitted;
  };
  hooks.counts = [](uint64_t) { return BatchDraftCounts{4, 3, 1}; };
  hooks.replay = [&](uint64_t) -> int { return current_replay; };
  hooks.close = [](uint64_t) {};

  BatchSession<FoldingMockEngine> session(engine, 2);
  session.SetSpecHooks(hooks);
  session.SetUnifiedKvPool(&ctrl);
  session.SetDecodeCheckpointInterval(kKvPageTokens);

  ServeRequest turn1;
  turn1.ids = MakeTokens(10, 125);
  turn1.max_tokens = 128;
  turn1.spec = 4;
  turn1.stop_ids = {248044};
  turn1.cache_control = "auto";

  auto open1 = session.Open(1, turn1, /*deferred=*/false);
  CHECK(!open1.empty());
  CHECK(slab.saved_positions == std::vector<size_t>{64});

  // Step 0 crosses 128 with replay == 4 -> saves folded checkpoint at 128 without mutating live slab!
  auto step0 = session.SpecStep(1);
  for (const auto& ev : step0) if (ev.token) generated.push_back(*ev.token);
  CHECK(slab.saved_positions == (std::vector<size_t>{64, 128}));
  CHECK(slab.saved_fold_rows.back() == 2);
  CHECK(slab.Slot(0).slab == live_slab_before_step0_save);  // live device state untouched!
  CHECK(slab.saved_slabs.at(128) == expected_128_slab);     // folded checkpoint is bit-exact!

  // Finish Turn 1: final step completes 192 with replay == 1 before ReleaseSlot.
  bool done = false;
  while (!done) {
    auto evs = session.SpecStep(1);
    for (const auto& ev : evs) {
      if (ev.token) generated.push_back(*ev.token);
      if (ev.done) done = true;
    }
  }
  CHECK(slab.saved_positions == (std::vector<size_t>{64, 128, 192}));
  CHECK(slab.saved_fold_rows.back() == 1);

  // Turn 2 repeats Turn 1's prompt + generated non-stop reply (192 tokens) + 20 new user tokens -> hits 192!
  ServeRequest turn2 = turn1;
  turn2.ids.insert(turn2.ids.end(), generated.begin(), generated.end() - 1);
  CHECK(turn2.ids.size() == 192);
  for (int i = 0; i < 20; ++i) turn2.ids.push_back(9000 + i);
  auto open2 = session.Open(2, turn2, /*deferred=*/true);
  CHECK(open2.size() == 1 && open2[0].cached_tokens == 192);
  CHECK(slab.Slot(0).slab == slab.saved_slabs.at(192));
  session.Close(2);

  // cache_control="bypass" saves zero speculative checkpoints.
  const size_t saves_before_bypass = slab.saved_positions.size();
  ServeRequest byp = turn1;
  byp.ids = MakeTokens(4000, 125);
  byp.cache_control = "bypass";
  CHECK(!session.Open(3, byp, /*deferred=*/false).empty());
  (void)session.SpecStep(3);
  CHECK(slab.saved_positions.size() == saves_before_bypass);
  session.Close(3);

  // CRUCIBLE_EXACT=1 skips speculative-fold boundary checkpoints.
  setenv("CRUCIBLE_EXACT", "1", 1);
  {
    const size_t saves_before_exact = slab.saved_positions.size();
    ServeRequest ex = turn1;
    ex.ids = MakeTokens(6000, 125);
    CHECK(!session.Open(4, ex, /*deferred=*/false).empty());
    (void)session.SpecStep(4);
    CHECK(slab.saved_positions.size() == saves_before_exact);
    session.Close(4);
  }
  unsetenv("CRUCIBLE_EXACT");
  std::printf("PASS TestSpeculativeDecodeBoundaryAndTurnEndCheckpointReuse\n");
}

// Regression: mid-decode recurrent checkpoints must default to a 512-token stride so short and medium
// speculative decode turns do not stall the GPU with synchronous 83 to 145 MiB host copies on every 64-token page,
// while still saving at 512-token decode boundaries and once at turn end when completing a tail page.
static void TestDefaultDecodeCheckpointStrideSkipsIntermediatePages() {
  const size_t pend_bytes = sizeof(float) * size_t(kGdnHeads) * size_t(kMaxRows) * size_t(kGdnPendFloats);
  const FixedStateSlabPlan plan = PlanFixedStateSlab({0}, pend_bytes);
  constexpr size_t kPageBytes = 64 * 128;

  struct SlotModel {
    RetainedPrefix retained;
    std::vector<int> hist;
    std::vector<uint8_t> slab;
  };
  class CountingFoldSlab final : public QsaKvSlabBackend {
   public:
    CountingFoldSlab(size_t page_bytes, const FixedStateSlabPlan& plan)
        : page_bytes_(page_bytes), plan_(plan), slot_{{}, {}, std::vector<uint8_t>(plan.total_bytes, 0)} {}
    void ConfigureDynamic(uint32_t pps, uint32_t init_s, uint32_t max_s, int max_slots) override {
      pps_ = pps;
      max_segs_ = max_s;
      overflow_.assign(size_t(max_slots), std::vector<uint8_t>(page_bytes_, 0));
      segs_.clear();
      for (uint32_t s = 0; s < init_s; ++s) CHECK(TryAllocateKvSegment(s));
    }
    bool TryAllocateKvSegment(uint32_t seg_id) override {
      if (seg_id >= max_segs_ || segs_.contains(seg_id)) return false;
      segs_[seg_id] = std::vector<std::vector<uint8_t>>(pps_, std::vector<uint8_t>(page_bytes_, 0));
      return true;
    }
    void FreeKvSegment(uint32_t seg_id) override { segs_.erase(seg_id); }
    void BindSlotPages(int, std::span<const int32_t>, bool) override {}
    void CopyPageRows(int32_t, int, int32_t, int, int) override {}
    void CopyFromOverflow(int32_t, int, int) override {}
    void ExtractKvPage(int32_t, uint8_t* dst) override { std::memset(dst, 0, page_bytes_); }
    void RestoreKvPage(int32_t, const uint8_t*) override {}
    bool SupportsPendingCheckpointFold() const noexcept override { return true; }
    bool SaveRecurrentCheckpoint(int, uint8_t* dst) override { return SaveRecurrentCheckpointAtPos(0, dst, 0); }
    bool SaveRecurrentCheckpointAtPos(int, uint8_t* dst, size_t token_pos) override {
      const int fold_rows = PendingGdnFoldRowsForCheckpoint(slot_.retained.Fields(), slot_.hist.size(), token_pos, kMaxRows);
      if (fold_rows < 0) return false;
      std::memcpy(dst, slot_.slab.data(), plan_.total_bytes);
      saved_positions.push_back(token_pos);
      return true;
    }
    void RestoreRecurrentCheckpoint(int, const uint8_t*) override {}
    void Synchronize() override {}
    SlotModel slot_;
    std::vector<size_t> saved_positions;
   private:
    size_t page_bytes_ = 0;
    FixedStateSlabPlan plan_;
    uint32_t pps_ = 0, max_segs_ = 0;
    std::map<uint32_t, std::vector<std::vector<uint8_t>>> segs_;
    std::vector<std::vector<uint8_t>> overflow_;
  };

  CountingFoldSlab slab(kPageBytes, plan);
  struct StrideMockEngine : MockEngine {
    CountingFoldSlab* slab_ptr = nullptr;
    void Reset() {
      MockEngine::Reset();
      slab_ptr->slot_.retained.Reset();
      slab_ptr->slot_.hist.clear();
    }
    void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
      histories[slot].assign(prefix.begin(), prefix.end());
      slab_ptr->slot_.hist.assign(prefix.begin(), prefix.end());
      CHECK(RetainedPrefix::FromFields({prefix.size(), prefix.size(), prefix.size(), 0}, slab_ptr->slot_.retained));
    }
    std::vector<int> Prefill(const int* ids, int rows, const std::string& dump, bool predict,
                             const PrefillBetween* between = nullptr, int keep = 0) {
      CHECK(slab_ptr->slot_.retained.Forward(rows, 0, rows).empty());
      slab_ptr->slot_.hist.insert(slab_ptr->slot_.hist.end(), ids, ids + rows);
      return MockEngine::Prefill(ids, rows, dump, predict, between, keep);
    }
  };

  QsaKvPoolOptions opts;
  opts.max_slots = 1;
  opts.pages_per_segment = 64;
  opts.min_segments = 1;
  opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = plan.total_bytes;
  opts.cache_budget_bytes = 32 * plan.total_bytes;
  QsaUnifiedKvController ctrl(slab, opts);

  StrideMockEngine engine;
  engine.slab_ptr = &slab;
  engine.context = 2048;
  engine.prefill_rows = 512;

  int current_replay = 0;
  int step_num = 0;
  BatchSpecHooks hooks;
  hooks.check = [](const ServeRequest&) { return std::string{}; };
  hooks.open = [&](uint64_t, int, const ServeRequest&, size_t) { current_replay = 0; step_num = 0; };
  hooks.chunk = [](uint64_t, size_t, int, bool) {};
  hooks.first = [](uint64_t, int) {};
  hooks.step = [&](uint64_t, int last, size_t, uint64_t) -> std::vector<int> {
    // 4 tokens/step from 74 until base == 574, then final step emits 2 tokens ending in EOS to complete tail page 576.
    ++step_num;
    const size_t base = slab.slot_.hist.size();
    const bool finishing = (base >= 574);
    const std::vector<int> emitted = finishing ? std::vector<int>{998, 248044}
                                               : std::vector<int>{2000 + step_num * 4, 2001 + step_num * 4,
                                                                  2002 + step_num * 4, 2003 + step_num * 4};
    const int R = int(emitted.size()) + 1;
    CHECK(slab.slot_.retained.Forward(R, current_replay, /*commit=*/1).empty());
    slab.slot_.hist.push_back(last);
    for (size_t i = 0; i + 1 < emitted.size(); ++i) slab.slot_.hist.push_back(emitted[i]);
    while (slab.slot_.hist.size() < base + size_t(R)) slab.slot_.hist.push_back(7777);
    const size_t accepted = emitted.size() - 1;
    CHECK(slab.slot_.retained.Truncate(base + accepted + 1).empty());
    slab.slot_.hist.resize(base + accepted + 1);
    current_replay = int(accepted);
    return emitted;
  };
  hooks.counts = [](uint64_t) { return BatchDraftCounts{4, 3, 1}; };
  hooks.replay = [&](uint64_t) -> int { return current_replay; };
  hooks.close = [](uint64_t) {};

  BatchSession<StrideMockEngine> session(engine, 1);
  session.SetSpecHooks(hooks);
  session.SetUnifiedKvPool(&ctrl);

  ServeRequest req;
  req.ids = MakeTokens(10, 74);  // 64+10 (>8 tail): prefill saves 64; decode skips 128..448, saves 512, turn-end 576
  req.max_tokens = 600;
  req.spec = 4;
  req.stop_ids = {248044};
  req.cache_control = "auto";
  CHECK(!session.Open(1, req, /*deferred=*/false).empty());
  bool done = false;
  while (!done) {
    for (const auto& ev : session.SpecStep(1)) if (ev.done) done = true;
  }
  CHECK(slab.saved_positions == (std::vector<size_t>{64, 512, 576}));

  // SetDecodeCheckpointInterval(0) disables mid-decode saves (skips 512) while still saving at turn end (576).
  slab.saved_positions.clear();
  session.SetDecodeCheckpointInterval(0);
  ServeRequest req2 = req;
  req2.ids = MakeTokens(5000, 74);
  CHECK(!session.Open(2, req2, /*deferred=*/false).empty());
  done = false;
  while (!done) {
    for (const auto& ev : session.SpecStep(2)) if (ev.done) done = true;
  }
  CHECK(slab.saved_positions == (std::vector<size_t>{64, 576}));

  // Property check: randomized speculative step widths (1..7 tokens/step) crossing 512 and 1024
  // under default stride must save ONLY at prompt boundary, 512, 1024, and optional turn-end page.
  session.SetDecodeCheckpointInterval(BatchSession<StrideMockEngine>::kDefaultDecodeCheckpointInterval);
  uint64_t rng = 0x5120640123456789ull;
  for (int trial = 0; trial < 8; ++trial) {
    slab.saved_positions.clear();
    const size_t prompt_len = 74 + size_t(trial * 7);
    const size_t target_end = 1090 + size_t(trial * 13);
    hooks.step = [&](uint64_t, int last, size_t, uint64_t) -> std::vector<int> {
      ++step_num;
      const size_t base = slab.slot_.hist.size();
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      const size_t width = 1u + size_t((rng >> 33) % 7u);
      std::vector<int> emitted;
      if (base + width >= target_end) {
        const size_t rem = std::min<size_t>(7u, target_end > base ? (target_end - base) : 1u);
        for (size_t i = 0; i + 1 < rem; ++i) emitted.push_back(3000 + step_num * 8 + int(i));
        emitted.push_back(248044);
      } else {
        for (size_t i = 0; i < width; ++i) emitted.push_back(3000 + step_num * 8 + int(i));
      }
      const int R = int(emitted.size()) + 1;
      CHECK(slab.slot_.retained.Forward(R, current_replay, /*commit=*/1).empty());
      slab.slot_.hist.push_back(last);
      for (size_t i = 0; i + 1 < emitted.size(); ++i) slab.slot_.hist.push_back(emitted[i]);
      while (slab.slot_.hist.size() < base + size_t(R)) slab.slot_.hist.push_back(7777);
      const size_t accepted = emitted.size() - 1;
      CHECK(slab.slot_.retained.Truncate(base + accepted + 1).empty());
      slab.slot_.hist.resize(base + accepted + 1);
      current_replay = int(accepted);
      return emitted;
    };
    session.SetSpecHooks(hooks);
    ServeRequest preq = req;
    preq.ids = MakeTokens(10000 + trial * 2000, prompt_len);
    preq.max_tokens = 1200;
    CHECK(!session.Open(uint64_t(10 + trial), preq, /*deferred=*/false).empty());
    bool pdone = false;
    while (!pdone) {
      for (const auto& ev : session.SpecStep(uint64_t(10 + trial))) if (ev.done) pdone = true;
    }
    const size_t prompt_page = (prompt_len / kKvPageTokens) * kKvPageTokens;
    CHECK(!slab.saved_positions.empty() && slab.saved_positions.front() == prompt_page);
    CHECK(slab.saved_positions.size() <= 4u);
    bool saw_512 = false, saw_1024 = false;
    for (size_t idx = 1; idx < slab.saved_positions.size(); ++idx) {
      const size_t pos = slab.saved_positions[idx];
      CHECK(pos > slab.saved_positions[idx - 1]);
      if (pos == 512u) saw_512 = true;
      if (pos == 1024u) saw_1024 = true;
      CHECK(pos == 512u || pos == 1024u ||
            (idx + 1 == slab.saved_positions.size() && pos > 1024u && (pos % kKvPageTokens) == 0));
    }
    CHECK(saw_512 && saw_1024);
  }

  // Non-multiple of 64 must throw invalid_argument.
  bool threw = false;
  try {
    session.SetDecodeCheckpointInterval(65);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  // Without unified paged KV, interval 0 succeeds and positive intervals throw invalid_argument.
  BatchSession<StrideMockEngine> unpooled_session(engine, 1);
  unpooled_session.SetDecodeCheckpointInterval(0);
  bool threw_unpooled = false;
  try {
    unpooled_session.SetDecodeCheckpointInterval(kKvPageTokens);
  } catch (const std::invalid_argument&) {
    threw_unpooled = true;
  }
  CHECK(threw_unpooled);
  std::printf("PASS TestDefaultDecodeCheckpointStrideSkipsIntermediatePages\n");
}

// Some fixtures exercise features that exact mode rejects. Restore the caller's mode
// even when a fixture changes it to test both checkpoint policies.
static void WithDefaultNumerics(void (*test)()) {
  const bool exact = NumericsExact();
  const bool configured = SwitchText("CRUCIBLE_EXACT") != nullptr;
  if (exact) CHECK(setenv("CRUCIBLE_EXACT", "0", 1) == 0);
  test();
  if (configured) CHECK(setenv("CRUCIBLE_EXACT", exact ? "1" : "0", 1) == 0);
  else CHECK(unsetenv("CRUCIBLE_EXACT") == 0);
  CHECK(NumericsExact() == exact);
}

int main() {
  TestRestoreFailureRollsBack();
  TestPartialDiskSnapshot();
  TestRepeatedCheckpointCharge();
  TestControllerTransitions();
  TestForkSlotRefusesWithoutATrace();
  TestUnchangedLongPageBindings();
  TestPageBindingChanges();
  TestRetryMissingCheckpointAtShutdown();
  TestQwen4ExactByteMath();
  TestDynamicExpandShrinkRelocationAndOomRollback();
  TestSlotReuseAndSharedOverflow();
  TestPrefixSharingAndTenantIsolation();
  TestThermalSafeSsdSpillAndReload();
  TestLifoPauseSingleSessionCeilingAndOverflowPromotion();
  TestKvPoolStatusJsonSchemaAndSanitization();
  TestBatchSessionAndCommandLoopUnifiedKv();
  WithDefaultNumerics(TestAppendGrowsTheHeldSlot);
  WithDefaultNumerics(TestTheAnswerOfARoutedThoughtKeepsItsPagesPrivate);
  TestC1MidPrefillLifoPauseNeverCanonicalizesUnwrittenPages();
  TestC2ExactMultiplePromptMatchNeverCrashesPrefill();
  TestC3SpeculativeReplaySkipsRecurrentCheckpointSave();
  TestC4StepSpecCommitLifoPauseBothOrders();
  TestH1H2CommitDrainsSpillingPagesAndIdleShrinkSpillsGdp();
  TestH3OpenThrowRollsBackKvPoolSlot();
  TestM2M3L1L3RefreshCeilingLruAndNullPsi();
  TestHR21MultiBucketVerifyLifoPauseAndLR21NonFinitePsi();
  TestAnEndInOneBucketServesTheOthers();
  TestEagerWriteThroughSharedPrefixAndThermalGate();
  TestBoundedProtectedDiskCapAndRestartPersistence();
  TestDecodeCommandsDoNoHostProbes();
  TestExpandBeforeEvictingColdPages();
  CheckIdleContraction(45.0, true);
  CheckIdleContraction(45.0, false);
  CheckIdleContraction(0.0, false);
  CheckIdleContraction(0.0, true);
  CheckColdMaxIdle(600.0);
  CheckColdMaxIdle(600.0, /*busy=*/true);
  CheckColdMaxIdle(0.0);
  TestIdleTimerResetsAboveShrinkCap();
  TestReleaseSegments();
  TestReleaseFinalizesPendingSpillOnce();
  TestReleaseFailurePoisonsSession();
  TestSsdReloadExpandsBeforeEvicting();
  TestBackoffSuppressesLowWaterProbesWithZeroColdPages();
  WithDefaultNumerics(TestPagedPrefillCutAndNearEndReuse);
  WithDefaultNumerics(TestPagedCutInsideTheLaunch);
  WithDefaultNumerics(TestCompactedChatKeepsSharedPrefixCheckpoint);
  TestPdAdmissionAndPromotePrefixReuse();
  WithDefaultNumerics(TestPrefillCheckpointsBreakpointsPeriodicAndExactMode);
  TestResidentCheckpointLruPromotionUnderBurst();
  WithDefaultNumerics(TestSingleStreamShortTurnTailCutAndMultiTurnReuse);
  TestFullCheckpointStoreReusesEvictedBuffers();
  // A host with FMA3 and AVX2 uses the vector path. The plain path calls libm for each element: 475 ms for 7 rows of a
  // full slab in place of 42 ms, in the middle of a decode step.
#if defined(__x86_64__)
  CHECK(GdnHostFold::Vectorized() == (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")));
#endif
  TestFixedSlabPendingGdnHostFoldParity();
  GdnHostFold::UseVector() = false;
  CHECK(!GdnHostFold::Vectorized());
  TestFixedSlabPendingGdnHostFoldParity();
  GdnHostFold::UseVector() = true;
  WithDefaultNumerics(TestSpeculativeDecodeBoundaryAndTurnEndCheckpointReuse);
  WithDefaultNumerics(TestDefaultDecodeCheckpointStrideSkipsIntermediatePages);
  std::printf("ALL qwen4_unified_kv_test PASSED\n");
  return 0;
}
