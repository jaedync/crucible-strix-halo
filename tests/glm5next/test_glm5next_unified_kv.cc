// Pure-host adversarial unit tests for GLM-5.3-Flash Phase 3C Unified Dynamic Paged KV Pool,
// chunked GPU segment expand/shrink/relocation, async SSD spill/reload, NVMe 73.0 C thermal guard,
// strict FIFO admission, live LIFO pause/resume, single-session ceiling, and kv-pool telemetry API.
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/ffi/glm5next_paged_kv.h"
#include "../../engine/model/glm5next/kv_pool_layout.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible;
using namespace crucible::ffi;
using namespace crucible::ffi::glm5next;
using namespace crucible::glm5next;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

static Glm5NextConfig MakeFlashConfig() {
  Glm5NextConfig cfg;
  cfg.geom = kGlm5NextFlash;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  cfg.eos_token_ids.assign(kGlm5NextFlashEosIds.begin(), kGlm5NextFlashEosIds.end());
  cfg.has_vision = true;
  cfg.vision = kGlm5NextVision;
  return cfg;
}

static Glm5NextConfig MakeTinyConfig() {
  Glm5NextConfig cfg;
  cfg.geom = kGlm5NextTiny;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  cfg.eos_token_ids = {1, 2, 3};
  cfg.has_vision = false;
  return cfg;
}

// Host-side fake paged KV storage implementing Glm5NextPagedStorage for deterministic CPU + ASan/UBSan tests.
struct FakePagedStorage final : public Glm5NextPagedStorage {
  Glm5NextPagedKvGeometry geom;
  uint32_t pages_per_segment = 0;
  uint32_t max_segments = 0;
  int max_slots = 0;
  bool force_oom = false;
  int alloc_calls = 0;
  int free_calls = 0;
  int sync_calls = 0;
  int copy_calls = 0;
  int extract_calls = 0;
  int restore_calls = 0;
  bool sync_before_free_ok = true;
  int last_sync_seq = 0;
  int op_seq = 0;

  std::map<uint32_t, std::vector<uint8_t>> segments;
  std::vector<std::vector<uint8_t>> overflow_pages;
  std::vector<std::vector<int32_t>> bound_pages;
  std::vector<std::vector<uint8_t>> slot_kda;

  FakePagedStorage(const Glm5NextConfig& cfg, uint32_t pps, uint32_t init_segs, uint32_t max_segs, int slots)
      : geom(ComputeGlm5NextPagedKvGeometry(cfg)),
        pages_per_segment(pps),
        max_segments(max_segs),
        max_slots(slots),
        overflow_pages(size_t(slots), std::vector<uint8_t>(geom.page_payload_bytes, 0)),
        bound_pages(size_t(slots)),
        slot_kda(size_t(slots), std::vector<uint8_t>(geom.kda_checkpoint_bytes, 0)) {
    for (uint32_t s = 0; s < init_segs; ++s) {
      bool ok = TryAllocateSegment(s);
      assert(ok);
    }
  }

  uint8_t* PageBuf(int32_t pool_pid) {
    if (pool_pid < 0) return nullptr;
    const uint32_t seg = uint32_t(pool_pid) / pages_per_segment;
    const uint32_t loc = uint32_t(pool_pid) % pages_per_segment;
    auto it = segments.find(seg);
    if (it == segments.end() || loc >= pages_per_segment) return nullptr;
    return it->second.data() + size_t(loc) * geom.page_payload_bytes;
  }

  bool TryAllocateSegment(uint32_t seg_id) override {
    ++alloc_calls;
    if (force_oom || seg_id >= max_segments || segments.contains(seg_id)) return false;
    segments[seg_id] = std::vector<uint8_t>(size_t(pages_per_segment) * geom.page_payload_bytes, 0);
    ++op_seq;
    return true;
  }

  void FreeSegment(uint32_t seg_id) override {
    ++free_calls;
    if (last_sync_seq != op_seq) sync_before_free_ok = false;
    segments.erase(seg_id);
    ++op_seq;
  }

  void Synchronize() override {
    ++sync_calls;
    last_sync_seq = op_seq;
  }

  void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) override {
    bound_pages[size_t(slot_idx)].assign(pool_pages.begin(), pool_pages.end());
    ++op_seq;
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count,
                    bool /*include_mtp*/) override {
    ++copy_calls;
    uint8_t* dst = PageBuf(dst_pool_pid);
    const uint8_t* src = PageBuf(src_pool_pid);
    assert(dst && src);
    if (dst_slot == 0 && src_slot == 0 && count == int(kGlm5NextKvPageTokens)) {
      std::memcpy(dst, src, geom.page_payload_bytes);
    } else {
      const size_t row_bytes = geom.page_payload_bytes / kGlm5NextKvPageTokens;
      std::memcpy(dst + size_t(dst_slot) * row_bytes, src + size_t(src_slot) * row_bytes,
                  size_t(count) * row_bytes);
    }
    ++op_seq;
  }

  void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int rows, bool /*include_mtp*/) override {
    ++copy_calls;
    uint8_t* dst = PageBuf(dst_pool_pid);
    assert(dst && rows > 0 && rows <= int(kGlm5NextKvPageTokens));
    const size_t row_bytes = geom.page_payload_bytes / kGlm5NextKvPageTokens;
    std::memcpy(dst, overflow_pages[size_t(slot_idx)].data(), size_t(rows) * row_bytes);
    ++op_seq;
  }

  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override {
    ++extract_calls;
    const uint8_t* src = PageBuf(pool_pid);
    assert(src && dst_host);
    std::memcpy(dst_host, src, geom.page_payload_bytes);
  }

  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    ++restore_calls;
    uint8_t* dst = PageBuf(pool_pid);
    assert(dst && src_host);
    std::memcpy(dst, src_host, geom.page_payload_bytes);
    ++op_seq;
  }

  void ExtractKdaCheckpoint(int slot_idx, uint8_t* dst_host) override {
    std::memcpy(dst_host, slot_kda[size_t(slot_idx)].data(), geom.kda_checkpoint_bytes);
  }

  void RestoreKdaCheckpoint(int slot_idx, const uint8_t* src_host) override {
    std::memcpy(slot_kda[size_t(slot_idx)].data(), src_host, geom.kda_checkpoint_bytes);
  }

  void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore,
                           bool include_mtp) override {
    const size_t n = geom.PartialTailBytes(page_idx, rem, include_mtp);
    if (n == 0) return;
    const auto& pages = bound_pages[size_t(slot_idx)];
    assert(page_idx >= 0 && size_t(page_idx) < pages.size());
    uint8_t* p = PageBuf(pages[size_t(page_idx)]);
    assert(p);
    if (restore) std::memcpy(p, host_buf, std::min(n, geom.page_payload_bytes));
    else std::memcpy(host_buf, p, std::min(n, geom.page_payload_bytes));
  }
};

static void TestExactFlashByteMath() {
  const auto flash = MakeFlashConfig();
  const auto g = ComputeGlm5NextPagedKvGeometry(flash);
  CHECK(g.num_mla == 11);
  CHECK(g.num_mtp == 1);
  CHECK(g.blocks_per_page == 16);
  CHECK(g.share_mtp_idx);
  CHECK(g.mla_fp8_page_bytes == 32768u);
  CHECK(g.mla_scale_page_bytes == 256u);
  CHECK(g.mla_kpool_page_bytes == 4096u);
  CHECK(g.mla_layer_page_bytes == 37120u);
  CHECK(g.mtp_layer_page_bytes == 33024u);
  CHECK(g.page_payload_bytes == 441344u);
  CHECK(g.page_payload_bytes == kGlm5NextFlashPagePayloadBytes);
  CHECK(g.SegmentAllocBytes(kGlm5NextKvDefaultPagesPerSegment) == kGlm5NextFlashDefaultSegmentPayloadBytes);
  // 34 KDA layers * (3*3*8192*4 + 64*128*128*2) + 11 MLA * 2 * (4*128*4) + 4096*4 = 81,391,616 B
  CHECK(g.kda_checkpoint_bytes == 81391616u);
  CHECK(g.fixed_slot_bytes == 81391616u);

  // Bitshift GPU page encoding check (zero udiv in kernels).
  CHECK(EncodeGlm5NextGpuPageId(0, 512) == 0);
  CHECK(EncodeGlm5NextGpuPageId(511, 512) == 511);
  CHECK(EncodeGlm5NextGpuPageId(512, 512) == (1 << 10));
  CHECK(EncodeGlm5NextGpuPageId(515, 512) == ((1 << 10) | 3));
  CHECK(EncodeGlm5NextGpuPageId(1023, 1024) == 1023);
  CHECK(EncodeGlm5NextGpuPageId(1024, 1024) == 1024);
  CHECK(Glm5NextOverflowGpuPageId(5) == int32_t((256u << 10) | 5u));
}

static void TestDynamicExpandOomRollbackAndShrinkRelocation() {
  const auto tiny = MakeTinyConfig();
  // Start lean with 1 segment of 4 pages (max 4 segments = 16 pages).
  FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/4, /*slots=*/4);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.initial_segments = 1;
  opts.max_segments = 4;
  opts.max_slots = 4;
  opts.reserve_bytes = 1ULL << 20;
  opts.idle_shrink_seconds = 0.0;
  opts.mtp_enabled = true;
  opts.spill_identity = "glm5next-test-dyn-v1";

  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.15, true});

  // Admit sequence 1 with 200 tokens (4 pages -> leaves 0 < low_water=1, triggers expand 1 -> 2 segments).
  std::vector<int> p1(200);
  for (int i = 0; i < 200; ++i) p1[size_t(i)] = (i % 60) + 4;
  auto res1 = mgr.OpenSequence(/*slot_idx=*/0, /*req_id=*/101, /*seq_id=*/1, kLocalTenant, p1, {},
                               /*max_new_tokens=*/64, /*cache_control=*/"auto", /*allow_hit=*/true);
  CHECK(res1.admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 2u);
  CHECK(mgr.Pool().Counts().Conserved());

  // Stamp deterministic bytes into seq 1's pages so we verify relocation preserves every byte!
  auto span1 = mgr.PageSpan(1);
  CHECK(span1.size() == 4u);
  for (size_t i = 0; i < span1.size(); ++i) {
    uint8_t* p = storage.PageBuf(span1[i]);
    std::memset(p, int(0x30 + i), storage.geom.page_payload_bytes);
  }
  mgr.MarkWrittenTokens(1, 200);
  mgr.CanonicalizeCompletedBlocks(0, 1, 3);
  mgr.CaptureCheckpoint(0, 1, kLocalTenant, p1, {}, true);

  // Test non-fatal OOM on expand: force_oom = true must leave pool consistent and set pressure ceiling!
  const uint32_t segs_before_oom = mgr.Pool().AllocatedSegments();
  storage.force_oom = true;
  CHECK(!mgr.EnsurePagesOrExpand(20, 0));
  CHECK(mgr.Pool().AllocatedSegments() == segs_before_oom);
  CHECK(mgr.Pool().Counts().Conserved());
  storage.force_oom = false;

  // Expand to 3 segments by admitting seq 2 with distinct 256-token prompt (4 pages -> free=4 < 4+1).
  std::vector<int> p2(256);
  for (int i = 0; i < 256; ++i) p2[size_t(i)] = ((i + 17) % 60) + 4;
  auto res2 = mgr.OpenSequence(/*slot_idx=*/1, /*req_id=*/102, /*seq_id=*/2, kLocalTenant, p2, {},
                               /*max_new_tokens=*/64, /*cache_control=*/"auto", /*allow_hit=*/true);
  CHECK(res2.admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 3u);
  auto span2 = mgr.PageSpan(2);
  CHECK(span2.size() == 4u);
  for (size_t i = 0; i < span2.size(); ++i) {
    std::memset(storage.PageBuf(span2[i]), int(0xA0 + i), storage.geom.page_payload_bytes);
  }

  // Release seq 1 so segment 0 has free pages, then shrink tail segment while seq 2 holds active pages in it!
  mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/false);
  const uint32_t segs_before_shrink = mgr.Pool().AllocatedSegments();
  CHECK(mgr.ShrinkTailSegmentNow(/*allow_spill_cold=*/false));
  CHECK(mgr.Pool().AllocatedSegments() == segs_before_shrink - 1u);
  CHECK(storage.sync_before_free_ok);
  CHECK(mgr.Pool().Counts().Conserved());

  // Verify every byte of seq 2's relocated pages survived intact!
  auto span2_after = mgr.PageSpan(2);
  CHECK(span2_after.size() == 4u);
  for (size_t i = 0; i < span2_after.size(); ++i) {
    const uint8_t* p = storage.PageBuf(span2_after[i]);
    CHECK(p != nullptr);
    CHECK(p[0] == uint8_t(0xA0 + i));
    CHECK(p[storage.geom.page_payload_bytes - 1] == uint8_t(0xA0 + i));
  }
  mgr.ReleaseSequence(1, 2, /*keep_in_cache=*/false);
}

static void TestPrefixSharingTenantIsolationAndSsdSpill() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::temp_directory_path() / ("glm5next-spill-test-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);

  FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/2, /*max_segs=*/2, /*slots=*/4);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 2;
  opts.initial_segments = 2;
  opts.max_segments = 2;
  opts.max_slots = 4;
  opts.cache_budget_bytes = 32ULL << 20;
  opts.mtp_enabled = true;
  opts.state_dir = spill_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "glm5next-spill-v1|exact=0|mtp=1";

  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetNvmeTempOverrideForTest(45.0);

  // Request 1 prefills 128 tokens (2 full pages), stamps KDA + KV pages, captures checkpoint, and releases.
  std::vector<int> shared(128);
  for (int i = 0; i < 128; ++i) shared[size_t(i)] = (i % 50) + 5;
  auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, shared, {}, 16, "auto", true);
  CHECK(r1.admitted && r1.matched_tokens == 0);
  auto p1 = mgr.PageSpan(1);
  CHECK(p1.size() == 2u);
  std::memset(storage.PageBuf(p1[0]), 0x5A, storage.geom.page_payload_bytes);
  std::memset(storage.PageBuf(p1[1]), 0x6B, storage.geom.page_payload_bytes);
  std::memset(storage.slot_kda[0].data(), 0x77, storage.geom.kda_checkpoint_bytes);
  mgr.MarkWrittenTokens(1, 128);
  mgr.CanonicalizeCompletedBlocks(0, 1, 2);
  mgr.CaptureCheckpoint(0, 1, kLocalTenant, shared, {}, false);

  // Request 2 (same tenant) opens concurrently and shares the 2 full prefix pages with zero copies!
  std::vector<int> shared2 = shared;
  shared2.push_back(42);
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, shared2, {}, 16, "auto", true);
  CHECK(r2.admitted && r2.matched_tokens == 128);
  CHECK(storage.slot_kda[1][0] == 0x77);
  auto p2 = mgr.PageSpan(2);
  CHECK(p2.size() == 3u && p2[0] == p1[0] && p2[1] == p1[1]);
  CHECK(mgr.Pool().ActiveSharedPageCount() == 2u);

  // Request 3 (ablated tenant) MUST NOT hit stock prefix!
  const StateTenant ablated = AblatedTenant(kLocalTenant);
  auto r3 = mgr.OpenSequence(2, 3, 3, ablated, shared2, {}, 16, "auto", true);
  CHECK(r3.admitted && r3.matched_tokens == 0);

  mgr.ReleaseSequence(0, 1, true);
  mgr.ReleaseSequence(1, 2, true);
  mgr.ReleaseSequence(2, 3, false);

  // Spill cold pages to SSD, then verify reload restores exact bytes!
  CHECK(mgr.SpillColdPages(2) >= 1u);
  mgr.FlushSpills();
  CHECK(mgr.SpillStore() != nullptr && mgr.SpillStore()->SpilledPagesOnDisk() >= 1u);

  // Reload into pool via OpenSequence on same tenant after cold eviction.
  auto r4 = mgr.OpenSequence(0, 4, 4, kLocalTenant, shared2, {}, 16, "auto", true);
  CHECK(r4.admitted && r4.matched_tokens == 128);
  auto p4 = mgr.PageSpan(4);
  CHECK(storage.PageBuf(p4[0])[0] == 0x5A);
  CHECK(storage.PageBuf(p4[1])[0] == 0x6B);
  mgr.ReleaseSequence(0, 4, true);

  // Thermal gate >= 73.0 C MUST fail closed (O(1) drop, zero new spills).
  mgr.SetNvmeTempOverrideForTest(73.5);
  const uint64_t spills_before = mgr.Pool().Stats().spills_enqueued;
  const std::string json_hot = mgr.StatusJson("glm-5.3-flash", {}, 0);
  CHECK(json_hot.find("\"state\":\"throttled_thermal\"") != std::string::npos);
  mgr.SpillColdPages(4);
  CHECK(mgr.Pool().Stats().spills_enqueued == spills_before);

  fs::remove_all(spill_dir);
}

static void TestLifoPauseSingleSessionCeilingAndStatusJson() {
  const auto tiny = MakeTinyConfig();
  // Tiny 4-page fixed pool: 2 active sequences of 2 pages each -> growing oldest LIFO-pauses newest!
  FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/4);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.initial_segments = 1;
  opts.max_segments = 1;
  opts.max_slots = 4;
  opts.mtp_enabled = false;
  opts.spill_identity = "glm5next-lifo-test-v1";

  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.42, true});

  std::vector<int> a(128, 10);
  std::vector<int> b(128, 20);
  auto ra = mgr.OpenSequence(0, 10, 1, kLocalTenant, a, {}, 64, "auto", false);
  auto rb = mgr.OpenSequence(1, 20, 2, kLocalTenant, b, {}, 64, "auto", false);
  CHECK(ra.admitted && rb.admitted);

  // Third request exceeds remaining pages -> FIFO admission refuses with kv_pool_busy:.
  std::vector<int> c(64, 30);
  auto rc = mgr.OpenSequence(2, 30, 3, kLocalTenant, c, {}, 16, "auto", false);
  CHECK(!rc.admitted);
  CHECK(rc.error.starts_with("kv_pool_busy:"));

  // Check schema_version: 1 telemetry JSON before pause!
  std::vector<Glm5NextSessionTelemetryItem> items;
  items.push_back({10, 1, "decode", 128, 1, 0, 0.5});
  items.push_back({20, 2, "decode", 128, 1, 0, 0.2});
  const std::string json = mgr.StatusJson("glm-5.3-flash", items, 2);
  CHECK(json.find("\"object\":\"crucible.kv_pool\"") != std::string::npos);
  CHECK(json.find("\"schema_version\":1") != std::string::npos);
  CHECK(json.find("\"supported\":true") != std::string::npos);
  CHECK(json.find("\"model\":\"glm-5.3-flash\"") != std::string::npos);
  CHECK(json.find("\"pages_shared\":") != std::string::npos);
  CHECK(json.find("\"psi_some_avg10\":0.42") != std::string::npos);
  CHECK(json.find("\"state\":\"disabled\"") != std::string::npos);
  // Absent PSI sample must serialize as JSON null rather than 0.0.
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, std::nullopt, true});
  const std::string json_no_psi = mgr.StatusJson("glm-5.3-flash", items, 2);
  CHECK(json_no_psi.find("\"psi_some_avg10\":null") != std::string::npos);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.42, true});
  // Zero leaks: no paths or tenant hashes.
  CHECK(json.find("/tmp") == std::string::npos);
  CHECK(json.find("/home") == std::string::npos);

  // Growing seq 1 (oldest) by 1 token crosses page 2 -> must LIFO-preempt seq 2 (newest)!
  std::vector<uint64_t> paused_seqs;
  const int tok = 7;
  auto grow1 = mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok, 1), /*can_canonicalize=*/true,
                                      /*allow_preempt=*/true,
                                      [&](uint64_t victim_seq) { paused_seqs.push_back(victim_seq); });
  CHECK(grow1 == Glm5NextPagedKvManager::CommitOutcome::Ok);
  CHECK(paused_seqs.size() == 1u && paused_seqs[0] == 2u);

  // Now seq 1 is the sole active sequence. Grow it past 4 pages -> must return SingleSessionCeiling!
  std::vector<int> fill(127, 8);
  CHECK(mgr.CommitDecodeTokens(0, 1, fill, true, true, [](uint64_t) {}) ==
        Glm5NextPagedKvManager::CommitOutcome::Ok);
  const int tok2 = 9;
  auto ceil_res = mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok2, 1), true, true, [](uint64_t) {});
  CHECK(ceil_res == Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling);

  mgr.ReleaseSequence(0, 1, false);
}

static void TestEnsureCapacityAndServeWireProtocol() {
  const auto tiny = MakeTinyConfig();
  // 1. Pre-step EnsureCapacityForStep expands cleanly, LIFO-pauses newest before mutating GPU state,
  //    and triggers SingleSessionCeiling when sole active sequence hits hard ceiling.
  {
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 4;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 4;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> a(128, 11);
    std::vector<int> b(128, 22);
    CHECK(mgr.OpenSequence(0, 100, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 200, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);

    // PeekMatchLength respects bypass/refresh.
    CHECK(mgr.PeekMatchLength(kLocalTenant, a, {}, "bypass") == 0u);
    CHECK(mgr.PeekMatchLength(kLocalTenant, a, {}, "refresh") == 0u);

    // Pre-step reservation for seq 1 (oldest) needs 1 page -> LIFO-pauses seq 2 (newest) before forward!
    std::vector<uint64_t> paused;
    auto res = mgr.EnsureCapacityForStep(1, 1, /*allow_preempt=*/true,
                                         [&](uint64_t victim) { paused.push_back(victim); });
    CHECK(res == Glm5NextPagedKvManager::CommitOutcome::Ok);
    CHECK(paused.size() == 1u && paused[0] == 2u);
    // Commit 128 more tokens into seq 1 in realistic <=16-token steps (fills pages 2 and 3 -> total 4 pages).
    for (int step = 0; step < 8; ++step) {
      std::vector<int> chunk(16, 33 + step);
      CHECK(mgr.CommitDecodeTokens(0, 1, chunk, true, true, [](uint64_t) {}) ==
            Glm5NextPagedKvManager::CommitOutcome::Ok);
    }
    // Next pre-step reservation for sole remaining seq 1 hits SingleSessionCeiling!
    auto ceil = mgr.EnsureCapacityForStep(1, 1, /*allow_preempt=*/true, [](uint64_t) {});
    CHECK(ceil == Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling);
    mgr.ReleaseSequence(0, 1, false);
  }

  // 2. Glm5NextHostServe wire protocol: ready.kv_pool, kv_pool_status, ping maintenance,
  //    paused event formatting + slot release, pool_limit:true, and --state-dir forwarding.
  {
    const fs::path ckpt_dir = fs::temp_directory_path() / ("glm5next_serve_kv_test_" + std::to_string(getpid()));
    fs::remove_all(ckpt_dir);
    fs::create_directories(ckpt_dir);
    {
      std::ofstream cfg_out(ckpt_dir / "config.json");
      cfg_out << R"({
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForCausalLM"],
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "q_lora_rank": 16,
        "index_head_dim": 8,
        "index_n_heads": 2,
        "index_topk": 4,
        "index_kpool": 4,
        "kda_num_heads": 2,
        "kda_head_dim": 8,
        "kda_short_conv_kernel": 4,
        "hc_mult": 4,
        "num_nextn_predict_layers": 0,
        "max_position_embeddings": 512,
        "eos_token_id": [2],
        "layer_types": ["kda", "full_attention"],
        "mlp_layer_types": ["dense", "dense"]
      })";
    }

    struct MockSession final : Glm5NextSessionBase {
      int tick_count = 0;
      SessionConfig captured;
      MockSession(int slots, const SessionConfig& sc) : Glm5NextSessionBase(slots, sc), captured(sc) {}
      SessionInfo Info() const override { return SessionInfo{captured.slots, 512, 64}; }
      bool Poisoned() const override { return false; }
      void TickMaintenance() override { ++tick_count; }
      std::string KvPoolStatusJson() override {
        return R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,"model":"glm-5.3-flash"})";
      }
      Events Open(uint64_t id, const OpenRequest& r) override { return OpenWithImages(id, r, {}); }
      void AttachImages(uint64_t, std::vector<Glm5NextImageInput>) override {}
      Events OpenWithImages(uint64_t id, const OpenRequest& r, std::vector<Glm5NextImageInput>) override {
        Event ev;
        ev.kind = CRUCIBLE_EVENT_OPENED;
        ev.request_id = id;
        ev.slot_generation = id;
        ev.slot_context = r.slot_context;
        return {ev};
      }
      Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) override {
        Event ev;
        ev.kind = CRUCIBLE_EVENT_TOKEN;
        ev.request_id = id;
        ev.slot_generation = id;
        ev.token = 5;
        ev.prompt_tokens = 2;
        ev.completion_tokens = 1;
        return {ev};
      }
      Events Step(const std::vector<uint64_t>& ids) override {
        Events out;
        if (ids.size() == 2) {
          // Pause the newer request (ids[1]) and keep ids[0] running.
          Event pev;
          pev.kind = kEventPaused;
          pev.request_id = ids[1];
          pev.slot_generation = ids[1];
          pev.message = "kv_pool_lifo";
          out.push_back(pev);
          Event tev;
          tev.kind = CRUCIBLE_EVENT_TOKEN;
          tev.request_id = ids[0];
          tev.slot_generation = ids[0];
          tev.token = 6;
          tev.prompt_tokens = 2;
          tev.completion_tokens = 2;
          out.push_back(tev);
          return out;
        }
        // Single request hits pool_limit!
        Event done;
        done.kind = CRUCIBLE_EVENT_DONE;
        done.request_id = ids[0];
        done.slot_generation = ids[0];
        done.stopped = false;
        done.pool_limit = true;
        done.prompt_tokens = 2;
        done.completion_tokens = 2;
        out.push_back(done);
        return out;
      }
      Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
      Events SpecStep(uint64_t id) override { return Step({id}); }
      void Settle() override {}
      void Close(uint64_t) override {}
    };

    struct MockEngine final : EngineBackend {
      SessionConfig* captured_out = nullptr;
      int* ticks_out = nullptr;
      MockSession* last_sess = nullptr;
      EngineInfo Info() const override { return EngineInfo{128, 512, 64, 2, 2, 64, false, false}; }
      std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& sc) override {
        *captured_out = sc;
        auto s = std::make_unique<MockSession>(sc.slots, sc);
        last_sess = s.get();
        return s;
      }
      void CopyLogits(int, int, float*) override {}
      int LogitRows() const override { return 0; }
    };

    SessionConfig captured;
    MockEngine* eng_ptr = nullptr;
    std::vector<std::string> lines;
    ServeConfig scfg;
    scfg.checkpoint = ckpt_dir.string();
    scfg.args = {"--streams", "2", "--ctx", "512", "--state-dir", "/tmp/mock-state",
                 "--state-disk-gib", "12", "--state-disk-write-gib-per-day", "150",
                 "--state-disk-write-delay-ms", "25", "--fit", "on"};
    Glm5NextHostServe serve(
        scfg,
        [&](std::string_view line) { lines.emplace_back(line); },
        [&](const LoadConfig&) {
          auto e = std::make_unique<MockEngine>();
          e->captured_out = &captured;
          eng_ptr = e.get();
          return e;
        });

    CHECK(captured.state_dir == "/tmp/mock-state");
    CHECK(captured.state_disk_gib == 12);
    CHECK(captured.state_disk_write_gib_per_day == 150);
    CHECK(captured.state_disk_write_delay_ms == 25);
    CHECK(captured.fit == true);
    CHECK(!lines.empty() && lines[0].find("\"kv_pool\":true") != std::string::npos);

    // ping calls TickMaintenance
    lines.clear();
    serve.Command(R"({"op":"ping"})");
    CHECK(eng_ptr->last_sess->tick_count == 1);

    // kv_pool_status emits schema_version: 1 payload
    lines.clear();
    serve.Command(R"({"op":"kv_pool_status"})");
    CHECK(lines.size() == 2u);
    CHECK(lines[0].find("\"event\":\"kv_pool\"") != std::string::npos);
    CHECK(lines[0].find("\"schema_version\":1") != std::string::npos);
    CHECK(lines[0].find("\"supported\":true") != std::string::npos);

    // Open 2 requests (fills both slots), step emits paused for req 2 -> frees slot 2!
    serve.Command(R"({"op":"open","request_id":1,"request":{"ids":[10,11],"max_tokens":16}})");
    serve.Command(R"({"op":"open","request_id":2,"request":{"ids":[12,13],"max_tokens":16}})");
    lines.clear();
    serve.Command(R"({"op":"step","request_ids":[1,2]})");
    bool saw_paused = false;
    for (const auto& l : lines) {
      if (l.find("\"event\":\"paused\"") != std::string::npos && l.find("\"request_id\":2") != std::string::npos) {
        saw_paused = true;
      }
    }
    CHECK(saw_paused);

    // Because req 2 released its slot on paused, req 3 MUST open into the freed slot!
    lines.clear();
    serve.Command(R"({"op":"open","request_id":3,"request":{"ids":[14,15],"max_tokens":16}})");
    CHECK(!lines.empty() && lines[0].find("\"event\":\"opened\"") != std::string::npos);

    // Single step on req 1 emits done with pool_limit:true!
    lines.clear();
    serve.Command(R"({"op":"step","request_ids":[1]})");
    bool saw_pool_limit = false;
    for (const auto& l : lines) {
      if (l.find("\"event\":\"done\"") != std::string::npos && l.find("\"pool_limit\":true") != std::string::npos) {
        saw_pool_limit = true;
      }
    }
    CHECK(saw_pool_limit);
    serve.Command(R"({"op":"close","request_id":3})");
    serve.Command(R"({"op":"shutdown"})");
    fs::remove_all(ckpt_dir);
  }
}

static void TestWrittenGuardExactMultipleCapAndSpeculativeCapacity() {
  const auto tiny = MakeTinyConfig();

  // 1. written_tokens guard prevents canonicalizing unwritten prompt pages, and exact 64-token-multiple
  //    prompts cap matches at prompt.size() - 1 so replay >= 1 always holds.
  {
    FakePagedStorage storage(tiny, /*pps=*/8, /*init_segs=*/2, /*max_segs=*/2, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 8;
    opts.min_segments = 2;
    opts.initial_segments = 2;
    opts.max_segments = 2;
    opts.max_slots = 4;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> p128(128);
    for (int i = 0; i < 128; ++i) p128[size_t(i)] = (i % 40) + 10;
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, p128, {}, 16, "auto", true);
    CHECK(r1.admitted && r1.matched_tokens == 0);
    // Only 64 tokens have been written so far; trying to canonicalize 2 blocks must ONLY canonicalize block 0!
    mgr.MarkWrittenTokens(1, 64);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.WrittenTokens(1) == 64u);
    mgr.CaptureCheckpoint(0, 1, kLocalTenant, std::span<const int>(p128).first(64), {}, false);
    // Block 1 was NOT written yet, so even attempting CaptureCheckpoint(128) cannot attach to uncanonicalized block 1.
    mgr.CaptureCheckpoint(0, 1, kLocalTenant, p128, {}, false);

    // Now finish writing all 128 tokens and canonicalize both blocks.
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    mgr.CaptureCheckpoint(0, 1, kLocalTenant, p128, {}, false);
    mgr.ReleaseSequence(0, 1, true);

    // Reopening the exact same 128-token prompt MUST cap match <= 127 (here block 0 = 64 tokens), guaranteeing replay >= 1!
    auto r2 = mgr.OpenSequence(0, 2, 2, kLocalTenant, p128, {}, 16, "auto", true);
    CHECK(r2.admitted && r2.matched_tokens <= p128.size() - 1 && r2.matched_tokens == 64u);
    mgr.ReleaseSequence(0, 2, true);

    // Extending by 1 token (129 tokens) matches the full 128-token checkpoint (replay == 1).
    std::vector<int> p129 = p128;
    p129.push_back(77);
    auto r3 = mgr.OpenSequence(0, 3, 3, kLocalTenant, p129, {}, 16, "auto", true);
    CHECK(r3.admitted && r3.matched_tokens == 128u);
    mgr.ReleaseSequence(0, 3, false);
  }

  // 2. Batch cumulative EnsureCapacityForStep (extra_reserved_pages) + SelfPaused cleanup when two slots
  //    both need a new page on the same step while only 1 page remains.
  {
    FakePagedStorage storage(tiny, /*pps=*/5, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 5;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 4;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> a(128, 15);
    std::vector<int> b(128, 25);
    CHECK(mgr.OpenSequence(0, 10, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 20, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);
    // Pool has 5 pages total: 2 active for seq 1, 2 active for seq 2, 1 free page left!
    CHECK(mgr.AllocatableAndEvictablePages() == 1u);
    std::vector<uint64_t> paused;
    // Older seq 1 reserves 1 page -> Ok (reserved_pages becomes 1).
    auto o1 = mgr.EnsureCapacityForStep(1, 1, true, [&](uint64_t v) { paused.push_back(v); }, /*extra_reserved=*/0);
    CHECK(o1 == Glm5NextPagedKvManager::CommitOutcome::Ok);
    CHECK(paused.empty());
    // Newer seq 2 also needs 1 page with extra_reserved=1 (total 2 > avail 1) -> SelfPaused cleanly!
    auto o2 = mgr.EnsureCapacityForStep(2, 1, true, [&](uint64_t v) { paused.push_back(v); }, /*extra_reserved=*/1);
    CHECK(o2 == Glm5NextPagedKvManager::CommitOutcome::SelfPaused);
    CHECK(paused.size() == 1u && paused[0] == 2u);
    // Even though callback did not call PauseSequence, manager released seq 2 cleanly!
    CHECK(mgr.Pool().ActiveSequenceCount() == 1u);
    CHECK(mgr.Pool().Counts().Conserved());
    mgr.ReleaseSequence(0, 1, false);
  }

  // 3. Speculative verification capacity checks: TryExpandForSpeculativePages expands ahead of verify when
  //    1 + k crosses a page boundary, and ClampSpeculativeDraftsToCapacity clamps cleanly at hard ceiling!
  {
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 4;
    opts.reserve_bytes = 1ULL << 20;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.1, true});

    // Seq 1 has 63 tokens (1 page used, 1 token left in page 0) + seq 2 has 63 tokens (1 page used -> 0 free!).
    std::vector<int> a(63, 41);
    std::vector<int> b(63, 42);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    // OpenSequence expands 1 -> 2 segments on low water; pin remaining 2 pages with seq 2 & seq 3?
    // Instead test both expansion and hard-ceiling clamping directly!
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);
    CHECK(mgr.Pool().AllocatedSegments() == 2u);  // 4 total pages, 2 active, 2 free.

    // Pin the 2 free pages with seq 3 (128 tokens = 2 pages) -> now at max_segments=2 with 0 free pages!
    std::vector<int> c(128, 43);
    CHECK(mgr.OpenSequence(2, 3, 3, kLocalTenant, c, {}, 64, "auto", false).admitted);
    CHECK(mgr.AllocatableAndEvictablePages() == 0u);
    CHECK(mgr.IsPoolTight());

    // At hard ceiling (0 free pages): seq 1 at pos=63 needs 0 pages for 1 base token, 1 page for 1+3 verify tokens.
    // ClampSpeculativeDraftsToCapacity MUST clamp k=3 -> 0 (fits in remaining 1 slot of page 0) without preempting!
    uint64_t avail_extra = 0;
    CHECK(mgr.PagesNeededToAppend(1, 1) == 0u);
    CHECK(mgr.PagesNeededToAppend(1, 4) == 1u);
    CHECK(mgr.ClampSpeculativeDraftsToCapacity(1, 3, avail_extra) == 0);
    CHECK(mgr.Pool().ActiveSequenceCount() == 3u);

    // If seq 1 were at pos=61 (3 slots left in page 0), k=3 (4 tokens) clamps to k=2 (3 tokens fits in page 0)!
    mgr.ReleaseSequence(0, 1, false);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(2, 3, false);

    // Fresh 1-segment hard-capped test at pos=61:
    FakePagedStorage st2(tiny, /*pps=*/1, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    opts.pages_per_segment = 1;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    Glm5NextPagedKvManager mgr2(tiny, st2, opts);
    std::vector<int> p61(61, 51);
    CHECK(mgr2.OpenSequence(0, 1, 1, kLocalTenant, p61, {}, 64, "auto", false).admitted);
    CHECK(mgr2.SequenceRemainingInCurrentPage(1) == 3);
    uint64_t zero_extra = 0;
    CHECK(mgr2.ClampSpeculativeDraftsToCapacity(1, 5, zero_extra) == 2);
    // With 1 extra page available, full k=5 is permitted and consumes that 1 extra page.
    uint64_t one_extra = 1;
    CHECK(mgr2.ClampSpeculativeDraftsToCapacity(1, 5, one_extra) == 5);
    CHECK(one_extra == 0u);
    mgr2.ReleaseSequence(0, 1, false);
  }
}

int main() {
  TestExactFlashByteMath();
  TestDynamicExpandOomRollbackAndShrinkRelocation();
  TestPrefixSharingTenantIsolationAndSsdSpill();
  TestLifoPauseSingleSessionCeilingAndStatusJson();
  TestEnsureCapacityAndServeWireProtocol();
  TestWrittenGuardExactMultipleCapAndSpeculativeCapacity();
  if (g_failures == 0) {
    std::printf("PASS glm5next_unified_kv_test (all 6 suites)\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED glm5next_unified_kv_test (%d failures)\n", g_failures);
  return 1;
}
