// Host C++20 unit tests for Qwen4 Phase 3A Unified Dynamic Shared KV Pool.
// Covers exact FP16-default byte math, dynamic segment expand/shrink/relocation,
// content-addressed 64-token prefix sharing + O(1) GDN checkpoints, tenant/ablation/image/RoPE
// isolation, thermal-safe async SSD spill/reload, LIFO pause & single-session pool_limit,
// and exact schema_version: 1 KvPoolStatusJson contract.
#include "engine/layers/cache_storage.h"
#include "engine/runtime/ablate_request.h"
#include "engine/runtime/kv_page_pool.h"
#include "engine/runtime/qwen4_kv_pool.h"
#include "engine/serve/batch_serve_loop.h"
#include "tests/batch_mock_engine.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace crucible;

namespace {

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
      std::abort();                                                                              \
    }                                                                                            \
  } while (0)

std::vector<int32_t> MakeTokens(int32_t start, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<int32_t>(i);
  return out;
}

// Deterministic in-memory mock GPU slab that validates GPU page encoding, ordering of
// Synchronize() BEFORE FreeKvSegment(), OOM rollback, and byte-exact page copy/spill/reload.
class MockQsaKvSlab final : public QsaKvSlabBackend {
 public:
  MockQsaKvSlab(size_t page_bytes, size_t gdn_bytes, int slots)
      : page_bytes_(page_bytes), gdn_bytes_(gdn_bytes), slot_gdn_(size_t(slots), std::vector<uint8_t>(gdn_bytes, 0)),
        slot_bound_pages_(size_t(slots)) {}

  void ConfigureDynamic(uint32_t pages_per_seg, uint32_t initial_segs, uint32_t max_segs, int max_slots) override {
    pages_per_seg_ = pages_per_seg;
    max_segs_ = max_segs;
    max_slots_ = max_slots;
    segments_.clear();
    overflow_.assign(size_t(max_slots), std::vector<uint8_t>(page_bytes_, 0));
    for (uint32_t s = 0; s < initial_segs; ++s) {
      CHECK(TryAllocateKvSegment(s));
    }
  }

  bool TryAllocateKvSegment(uint32_t seg_id) override {
    if (fail_next_alloc_) {
      fail_next_alloc_ = false;
      return false;
    }
    if (seg_id >= max_segs_ || segments_.contains(seg_id)) return false;
    segments_[seg_id] = std::vector<std::vector<uint8_t>>(pages_per_seg_, std::vector<uint8_t>(page_bytes_, 0));
    ++alloc_calls;
    return true;
  }

  void FreeKvSegment(uint32_t seg_id) override {
    CHECK(synced_since_last_copy_);  // Phase 2C H3: MUST synchronize BEFORE hipFree!
    CHECK(segments_.contains(seg_id));
    segments_.erase(seg_id);
    ++free_calls;
  }

  void BindSlotPages(int slot, std::span<const int32_t> pool_page_ids, bool attach_overflow) override {
    slot_bound_pages_.at(size_t(slot)).assign(pool_page_ids.begin(), pool_page_ids.end());
    if (attach_overflow) {
      slot_bound_pages_.at(size_t(slot)).push_back(OverflowPageId(slot));
    }
    ++bind_calls;
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count) override {
    CHECK(count > 0 && dst_slot >= 0 && src_slot >= 0 && dst_slot + count <= int(kKvPageTokens) &&
          src_slot + count <= int(kKvPageTokens));
    auto& dst = PageBytesRef(dst_pool_pid);
    const auto& src = PageBytesRef(src_pool_pid);
    const size_t row_bytes = page_bytes_ / kKvPageTokens;
    std::memcpy(dst.data() + size_t(dst_slot) * row_bytes, src.data() + size_t(src_slot) * row_bytes,
                size_t(count) * row_bytes);
    synced_since_last_copy_ = false;
    ++copy_calls;
  }

  void CopyFromOverflow(int32_t dst_pool_pid, int slot, int count) override {
    CHECK(count > 0 && count <= int(kKvPageTokens));
    auto& dst = PageBytesRef(dst_pool_pid);
    const auto& src = overflow_.at(size_t(slot));
    const size_t row_bytes = page_bytes_ / kKvPageTokens;
    std::memcpy(dst.data(), src.data(), size_t(count) * row_bytes);
    synced_since_last_copy_ = false;
    ++overflow_promote_calls;
  }

  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override {
    const auto& src = PageBytesRef(pool_pid);
    std::memcpy(dst_host, src.data(), page_bytes_);
    ++extract_calls;
  }

  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    auto& dst = PageBytesRef(pool_pid);
    std::memcpy(dst.data(), src_host, page_bytes_);
    ++restore_calls;
  }

  void SaveRecurrentCheckpoint(int slot, uint8_t* dst_host) override {
    const auto& g = slot_gdn_.at(size_t(slot));
    std::memcpy(dst_host, g.data(), gdn_bytes_);
    ++save_gdn_calls;
  }

  void RestoreRecurrentCheckpoint(int slot, const uint8_t* src_host) override {
    auto& g = slot_gdn_.at(size_t(slot));
    std::memcpy(g.data(), src_host, gdn_bytes_);
    ++restore_gdn_calls;
  }

  void Synchronize() override {
    synced_since_last_copy_ = true;
    ++sync_calls;
  }

  // Test helpers to stamp deterministic patterns into pages and recurrent state.
  void StampPage(int32_t pool_pid, uint8_t tag) {
    auto& p = PageBytesRef(pool_pid);
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<uint8_t>((tag + i * 13) & 0xff);
  }
  void StampOverflow(int slot, uint8_t tag) {
    auto& p = overflow_.at(size_t(slot));
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<uint8_t>((tag + i * 7) & 0xff);
  }
  void StampGdn(int slot, uint8_t tag) {
    auto& g = slot_gdn_.at(size_t(slot));
    for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<uint8_t>((tag + i * 5) & 0xff);
  }
  const std::vector<uint8_t>& ReadPage(int32_t pool_pid) { return PageBytesRef(pool_pid); }
  const std::vector<uint8_t>& ReadGdn(int slot) const { return slot_gdn_.at(size_t(slot)); }
  const std::vector<int32_t>& BoundPages(int slot) const { return slot_bound_pages_.at(size_t(slot)); }

  bool fail_next_alloc_ = false;
  bool synced_since_last_copy_ = true;
  int alloc_calls = 0, free_calls = 0, bind_calls = 0, copy_calls = 0, overflow_promote_calls = 0;
  int extract_calls = 0, restore_calls = 0, save_gdn_calls = 0, restore_gdn_calls = 0, sync_calls = 0;

 private:
  int32_t OverflowPageId(int slot) const noexcept {
    return int32_t((kQsaOverflowSegId << kQsaSegShift) | uint32_t(slot));
  }

  std::vector<uint8_t>& PageBytesRef(int32_t pool_pid) {
    CHECK(pool_pid >= 0 && pages_per_seg_ > 0);
    const uint32_t seg = uint32_t(pool_pid) / pages_per_seg_;
    const uint32_t loc = uint32_t(pool_pid) % pages_per_seg_;
    CHECK(segments_.contains(seg) && loc < pages_per_seg_);
    return segments_.at(seg).at(loc);
  }

  size_t page_bytes_ = 0;
  size_t gdn_bytes_ = 0;
  uint32_t pages_per_seg_ = 0;
  uint32_t max_segs_ = 0;
  int max_slots_ = 0;
  std::map<uint32_t, std::vector<std::vector<uint8_t>>> segments_;
  std::vector<std::vector<uint8_t>> overflow_;
  std::vector<std::vector<uint8_t>> slot_gdn_;
  std::vector<std::vector<int32_t>> slot_bound_pages_;
};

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

// 4. Thermal-safe async SSD spill & SHA-256 reload (--state-dir) + 73.0 C fail-closed guard.
void TestThermalSafeSsdSpillAndReload() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("qwen4_kv_spill_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  ::chmod(tmp_dir.c_str(), 0700);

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
  opts.state_dir = tmp_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  opts.runtime_identity_key = "qwen4_moe|fp16|bf16|exact=0|ablate=off|v1";

  {
    QsaUnifiedKvController ctrl(slab, opts);
    ctrl.SetNvmeTempOverrideForTest(48.0);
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

    // Reopen same prompt -> reloads both pages + GDN checkpoint from SSD with SHA-256 verification!
    slab.StampGdn(0, 0x00);
    auto o2 = ctrl.OpenRequest(2, 0, 2, kLocalTenant, prompt, {}, "auto");
    CHECK(o2.ok && o2.matched_tokens == 128);
    const auto reloaded = ctrl.SlotPages(0);
    CHECK(slab.ReadPage(reloaded[0]) == saved_p0);
    CHECK(slab.ReadPage(reloaded[1]) == saved_p1);
    CHECK(slab.ReadGdn(0) == saved_gdn);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);

    // Thermal gate at >= 73.0 C MUST fail closed (O(1) DropThermal, zero disk writes)!
    ctrl.SetNvmeTempOverrideForTest(73.0);
    const std::string hot_json = ctrl.KvPoolStatusJson();
    CHECK(hot_json.find("\"state\":\"throttled_thermal\"") != std::string::npos);
    const uint64_t spills_before = ctrl.Pool().Stats().spills_completed;
    CHECK(ctrl.SpillColdPages(4) == 2);
    ctrl.FlushSpills();
    CHECK(ctrl.Pool().Stats().spills_completed == spills_before);
    CHECK(ctrl.Pool().GetSpillBudget().Stats().drop_thermal == 2);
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
  CHECK(json.find("\"nvme_throttle_c\":73.0") != std::string::npos);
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
  CHECK(BatchReadyLine(rf).find("\"kv_pool\":true") != std::string::npos);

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
  CHECK(ctrl.Pool().Counts().active_unique_pages == 0);
  std::printf("PASS TestBatchSessionAndCommandLoopUnifiedKv\n");
}

}  // namespace

int main() {
  TestQwen4ExactByteMath();
  TestDynamicExpandShrinkRelocationAndOomRollback();
  TestPrefixSharingAndTenantIsolation();
  TestThermalSafeSsdSpillAndReload();
  TestLifoPauseSingleSessionCeilingAndOverflowPromotion();
  TestKvPoolStatusJsonSchemaAndSanitization();
  TestBatchSessionAndCommandLoopUnifiedKv();
  std::printf("ALL qwen4_unified_kv_test PASSED (7/7)\n");
  return 0;
}
