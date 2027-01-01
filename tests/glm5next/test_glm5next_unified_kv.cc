// Pure-host adversarial unit tests for GLM-5.3-Flash Phase 3C Unified Dynamic Paged KV Pool,
// chunked GPU segment expand/shrink/relocation, async SSD spill/reload, NVMe 73.0 C thermal guard,
// strict FIFO admission, live LIFO pause/resume, single-session ceiling, and kv-pool telemetry API.
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/ffi/glm5next_drafting.h"
#include "../../engine/ffi/glm5next_mtp_state.h"
#include "../../engine/ffi/glm5next_paged_kv.h"
#include "../../engine/model/glm5next/kv_pool_layout.h"
#define GLM5NEXT_SPLITK_SCRATCH_ONLY 1
#include "../../engine/model/glm5next/gpu_model.h"
#undef GLM5NEXT_SPLITK_SCRATCH_ONLY

#include "../spill_test_helpers.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <new>
#include <random>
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
  bool throw_on_bind_nonempty = false;
  int throw_on_bind_nonempty_slot = -1;
  bool throw_on_bind_empty = false;
  bool throw_on_restore_kda = false;
  bool throw_on_extract_kda = false;
  int alloc_calls = 0;
  int free_calls = 0;
  int sync_calls = 0;
  int copy_calls = 0;
  int extract_calls = 0;
  int restore_calls = 0;
  int extract_kda_calls = 0;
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
    if ((throw_on_bind_nonempty || throw_on_bind_nonempty_slot == slot_idx) && !pool_pages.empty()) {
      throw std::runtime_error("injected BindSlotPages failure");
    }
    if (throw_on_bind_empty && pool_pages.empty()) {
      throw std::runtime_error("injected BindSlotPages empty detach failure");
    }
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
    ++extract_kda_calls;
    if (throw_on_extract_kda) {
      throw std::runtime_error("injected ExtractKdaCheckpoint failure");
    }
    std::memcpy(dst_host, slot_kda[size_t(slot_idx)].data(), geom.kda_checkpoint_bytes);
  }

  void RestoreKdaCheckpoint(int slot_idx, const uint8_t* src_host) override {
    if (throw_on_restore_kda) {
      throw std::runtime_error("injected RestoreKdaCheckpoint failure");
    }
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
  mgr.AdvanceTimeForTest(std::chrono::seconds(6));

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
  // #297: a release with cold tail pages at normal headroom stops at the floor and syncs before each free.
  mgr.MarkWrittenTokens(2, 256);
  mgr.CanonicalizeCompletedBlocks(1, 2, 4);
  mgr.ReleaseSequence(1, 2, /*keep_in_cache=*/true);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 4u);
  CHECK(mgr.EnsurePagesOrExpand(8, 0));
  CHECK(mgr.Pool().AllocatedSegments() == 4u);
  const std::string rel = mgr.ReleaseSegmentsJson(0);
  CHECK(mgr.Pool().AllocatedSegments() == 1u);
  CHECK(storage.sync_before_free_ok);
  CHECK(rel.find(R"("target_segments":1,"allocated_segments":1,"min_segments":1,"released_segments":3,"released_bytes":)" +
                 std::to_string(3 * storage.geom.SegmentAllocBytes(4))) != std::string::npos);
  mgr.Pool().CheckInvariants();
}

// #297: a tail segment that already waits for disk writes counts as the one released segment.
static void TestReleaseFinalizesPendingSpillOnce() {
  const auto tiny = MakeTinyConfig();
  const fs::path dir = fs::temp_directory_path() / ("glm5next-release-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  {
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/3, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 3;
    opts.max_slots = 4;
    opts.reserve_bytes = 1ULL << 20;
    opts.mtp_enabled = false;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 100;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40.0);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.1, true});
    std::vector<int> prompt(384);
    for (int i = 0; i < 384; ++i) prompt[size_t(i)] = (i % 97) + 4;
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, prompt, {}, 16, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, 384);
    mgr.CanonicalizeCompletedBlocks(0, 1, 6);
    // Hold async spill writes so ReleaseSequence -> ShrinkTailSegmentNow deterministically leaves
    // the retiring tail segment waiting on pending disk writes (no race with fast worker completion).
    mgr.SpillStore()->SetWorkerPausedForTest(true);
    mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    CHECK(mgr.Pool().AllocatedSegments() == 3u);
    (void)mgr.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    CHECK(mgr.Pool().HasRetiringSegment());
    mgr.SpillStore()->SetWorkerPausedForTest(false);
    mgr.SpillStore()->Flush();  // The writes are complete, but the controller did not collect them.
    const std::string json = mgr.ReleaseSegmentsJson(2);
    CHECK(mgr.Pool().AllocatedSegments() == 2u);
    CHECK(json.find(R"("released_segments":1)") != std::string::npos);
    mgr.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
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
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "glm5next-spill-v2|exact=0|mtp=1";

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
  CHECK(!mgr.Checkpoints().Grid().begin()->second.record.shared_use);
  mgr.CaptureCheckpoint(0, 1, kLocalTenant, shared, {}, false, shared.size());
  CHECK(mgr.Checkpoints().Grid().begin()->second.record.shared_use > 0);

  // Request 2 (same tenant) opens concurrently and shares the 2 full prefix pages with zero copies!
  std::vector<int> shared2 = shared;
  shared2.push_back(42);
  const auto first_hint = mgr.Checkpoints().Grid().begin()->second.record.shared_use;
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, shared2, {}, 16, "auto", true, PrefixUse::Prompt, 128);
  CHECK(mgr.Checkpoints().Grid().begin()->second.record.shared_use > first_hint);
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
  spill_test::CheckDropCounters(mgr.StatusJson("glm", {}, 0), mgr.Pool().GetSpillBudget().Stats());

  fs::remove_all(spill_dir);
}

static void TestSlotReuseAndSharedOverflow() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 8, 1, 1, 3);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 8;
  opts.min_segments = opts.initial_segments = opts.max_segments = 1;
  opts.max_slots = 2;
  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  const std::vector<int> a(64, 11), b(64, 23);
  CHECK(!mgr.OpenSequence(2, 4, 4, kLocalTenant, a, {}, 64, "auto", true).admitted);
  for (int slot : {0, 1}) {
    const uint64_t seq = slot + 1;
    CHECK(mgr.OpenSequence(slot, seq, seq, kLocalTenant, a, {}, 64, "auto", true).admitted);
    mgr.MarkWrittenTokens(seq, 64);
    mgr.CanonicalizeCompletedBlocks(slot, seq, 1);
    storage.overflow_pages[slot][0] = slot ? 99 : 77;
    CHECK(mgr.CommitDecodeTokens(slot, seq, b, true, false, [](uint64_t) {}) ==
          Glm5NextPagedKvManager::CommitOutcome::Ok);
  }
  const int32_t shared = mgr.PageSpan(1)[1];
  CHECK(mgr.PageSpan(2)[1] == shared && storage.PageBuf(shared)[0] == 77);
  mgr.PauseSequence(1, 2, false);
  CHECK(!mgr.OpenSequence(0, 4, 4, kLocalTenant, b, {}, 64, "auto", true).admitted);
  CHECK(mgr.OpenSequence(1, 3, 3, kLocalTenant, b, {}, 64, "auto", true).admitted);
  mgr.ReleaseSequence(1, 2, false);
  CHECK(std::ranges::equal(storage.bound_pages[1], mgr.PageSpan(3)));
  mgr.ReleaseSequence(1, 3, false);
  mgr.ReleaseSequence(0, 1, false);
  mgr.Pool().CheckInvariants();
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
  std::vector<int> fill1(63, 8);
  std::vector<int> fill2(64, 8);
  CHECK(mgr.CommitDecodeTokens(0, 1, fill1, true, true, [](uint64_t) {}) ==
        Glm5NextPagedKvManager::CommitOutcome::Ok);
  CHECK(mgr.CommitDecodeTokens(0, 1, fill2, true, true, [](uint64_t) {}) ==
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
      bool poisoned = false;
      SessionConfig captured;
      MockSession(int slots, const SessionConfig& sc) : Glm5NextSessionBase(slots, sc), captured(sc) {}
      SessionInfo Info() const override { return SessionInfo{captured.slots, 512, 64}; }
      bool Poisoned() const override { return poisoned; }
      void TickMaintenance() override { ++tick_count; }
      std::string KvPoolStatusJson() override {
        return R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,"model":"glm-5.3-flash"})";
      }
      std::string KvPoolReleaseJson(uint32_t target) override {
        if (target == 256) poisoned = true;
        return poisoned ? std::string{} : R"({"target_segments":)" + std::to_string(target) + "}";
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
        // Single request hits pool_limit AFTER emitting its 1-token overflow step (batch-v1 invariant C1)!
        Event tev;
        tev.kind = CRUCIBLE_EVENT_TOKEN;
        tev.request_id = ids[0];
        tev.slot_generation = ids[0];
        tev.token = 7;
        tev.prompt_tokens = 2;
        tev.completion_tokens = 3;
        out.push_back(tev);
        Event done;
        done.kind = CRUCIBLE_EVENT_DONE;
        done.request_id = ids[0];
        done.slot_generation = ids[0];
        done.stopped = false;
        done.pool_limit = true;
        done.prompt_tokens = 2;
        done.completion_tokens = 3;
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
                 "--state-disk-gib", "12", "--state-disk-write-gib-per-day", "UNLIMITED", "--state-disk-max-temp-c", "75",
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
    CHECK(captured.state_disk_write_gib_per_day == -1 && captured.state_disk_max_temp_c == 75);
    CHECK(captured.state_disk_write_delay_ms == 25);
    CHECK(captured.fit == true);
    CHECK(!lines.empty() && lines[0].find("\"kv_pool\":true,\"kv_pool_release\":true") != std::string::npos);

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

    lines.clear();
    serve.Command(R"({"op":"kv_pool_release","target_segments":2})");
    CHECK(lines.size() == 2u);
    CHECK(lines[0] == R"({"event":"kv_pool_release","data":{"target_segments":2}})");
    CHECK(lines[1].find(R"("event":"batch_end","op":"kv_pool_release")") != std::string::npos);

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

    // Single step on req 1 emits BOTH token AND done with pool_limit:true in order (never zero-token done)!
    lines.clear();
    serve.Command(R"({"op":"step","request_ids":[1]})");
    int token_idx = -1;
    int done_idx = -1;
    for (int i = 0; i < int(lines.size()); ++i) {
      if (lines[size_t(i)].find("\"event\":\"token\"") != std::string::npos) token_idx = i;
      if (lines[size_t(i)].find("\"event\":\"done\"") != std::string::npos &&
          lines[size_t(i)].find("\"pool_limit\":true") != std::string::npos) {
        done_idx = i;
      }
    }
    CHECK(token_idx >= 0 && done_idx > token_idx);
    serve.Command(R"({"op":"close","request_id":3})");
    // #297: a release on a poisoned session ends the loop.
    lines.clear();
    CHECK(serve.Command(R"({"op":"kv_pool_release","target_segments":256})") == 1);
    CHECK(lines.size() == 2u && lines[0].find(R"("supported":false)") != std::string::npos);
    CHECK(serve.Finish() == 1);
    // The age limit needs idle contraction, so the parser refuses the pair before it loads an engine.
    scfg.args = {"--streams", "2", "--ctx", "512", "--kv-idle-shrink-seconds", "0", "--kv-cold-max-idle-seconds", "600"};
    bool loaded = false, refused = false;
    try {
      Glm5NextHostServe bad(scfg, [](std::string_view) {}, [&](const LoadConfig&) -> std::unique_ptr<EngineBackend> {
        loaded = true;
        throw std::runtime_error("the parser accepted the pair");
      });
    } catch (const ServeEnded& e) {
      refused = e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2;
    } catch (const std::runtime_error&) {
    }
    CHECK(refused && !loaded);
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

static void TestRound1AuditRegressions() {
  const auto tiny = MakeTinyConfig();

  // C1: Single-session ceiling leaves sole sequence active through EnsureCapacityForStep so 1-token forward
  // can run into the slot's private overflow page and emit a token before CommitDecodeTokens returns ceiling.
  {
    FakePagedStorage storage(tiny, /*pps=*/1, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 1;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> p64(64, 19);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p64, {}, 16, "auto", false).admitted);
    // At pos=64 with 1-page pool, EnsureCapacityForStep returns SingleSessionCeiling without terminating seq 1.
    auto pre = mgr.EnsureCapacityForStep(1, 1, true, [](uint64_t) {});
    CHECK(pre == Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling);
    CHECK(mgr.Pool().ActiveSequenceCount() == 1u);  // Still active for 1-token overflow forward!
    // After 1-token forward emits CRUCIBLE_EVENT_TOKEN, CommitDecodeTokens returns SingleSessionCeiling.
    int next_tok = 99;
    auto post = mgr.CommitDecodeTokens(0, 1, {&next_tok, 1}, true, true, [](uint64_t) {});
    CHECK(post == Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling);
    mgr.ReleaseSequence(0, 1, true);
    CHECK(mgr.Pool().ActiveSequenceCount() == 0u);
    CHECK(mgr.Pool().Counts().Conserved());
  }

  // C2: SplitStepsLive handles BOTH cross-group and in-group LIFO preemption without throwing or OOB reads.
  {
    // Route map: req 1 & 2 share route A (group 0), req 3 has route B (group 1).
    // When group 0 runs: req 2 is preempted in-group before forward (only req 1 produces a logit row!),
    // AND req 3 is preempted cross-group before group 1 runs!
    std::map<uint64_t, StepRoute> routes = {
        {1, {{4, false}, false}},
        {2, {{4, false}, false}},
        {3, {{8, true}, false}},
    };
    std::set<uint64_t> live = {1, 2, 3};
    const size_t vocab = 4;
    std::vector<uint64_t> ids = {1, 2, 3};
    std::vector<float> agg(ids.size() * vocab, -1.0f);
    int run_calls = 0;

    auto events = SplitStepsLive(
        ids, /*single=*/false,
        [&](uint64_t id) { return routes.at(id); },
        [&](uint64_t id) { return live.contains(id); },
        [&](const std::vector<uint64_t>& live_group, auto index) -> Events {
          ++run_calls;
          // Group 0 receives {1, 2}; simulate PrepareDecodeSlots pausing both req 2 (in-group) and req 3 (cross-group)!
          CHECK(live_group.size() == 2u && live_group[0] == 1u && live_group[1] == 2u);
          live.erase(2);
          live.erase(3);
          Events ev;
          Event p2;
          p2.kind = kEventPaused;
          p2.request_id = 2;
          ev.push_back(p2);
          Event p3;
          p3.kind = kEventPaused;
          p3.request_id = 3;
          ev.push_back(p3);
          Event t1;
          t1.kind = CRUCIBLE_EVENT_TOKEN;
          t1.request_id = 1;
          t1.token = 42;
          ev.push_back(t1);
          // Only 1 logit row was produced (for req 1); must NOT touch row 1 or OOB!
          std::vector<float> group_logits = {1.5f, 2.5f, 3.5f, 4.5f};
          std::vector<uint64_t> row_ids = {1};
          const size_t n_rows = group_logits.size() / vocab;
          const size_t count = std::min(n_rows, row_ids.size());
          for (size_t i = 0; i < count; ++i) {
            const size_t dst = index(row_ids[i]);
            if (dst < ids.size()) {
              std::copy_n(group_logits.data() + i * vocab, vocab, agg.data() + dst * vocab);
            }
          }
          return ev;
        });
    CHECK(run_calls == 1);  // Group 1 ({3}) was filtered empty and skipped cleanly!
    CHECK(events.size() == 3u);
    CHECK(events[0].request_id == 1 && events[0].kind == CRUCIBLE_EVENT_TOKEN);
    CHECK(events[1].request_id == 2 && events[1].kind == kEventPaused);
    CHECK(events[2].request_id == 3 && events[2].kind == kEventPaused);
    CHECK(agg[0] == 1.5f && agg[3] == 4.5f);  // Req 1 logits copied to index 0.
    CHECK(agg[4] == -1.0f && agg[8] == -1.0f);  // Preempted slots untouched.
  }

  // H3: Idle tail-segment shrink (`ShrinkTailSegmentNow(true)`) spills BOTH .kvp AND .gdp BEFORE reclaiming KDA
  // checkpoints, so a subsequent OpenSequence reloads from disk and matches the full 64-token prefix!
  {
    const fs::path state_dir = fs::temp_directory_path() / ("glm5_h3_shrink_gdp_" + std::to_string(::getpid()));
    fs::remove_all(state_dir);
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 4;
    opts.reserve_bytes = 1ULL << 20;
    opts.mtp_enabled = false;
    opts.state_dir = state_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 100;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40.0);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.1, true});

    // Pin segment 0 (2 pages) with seq 1 (128 tokens), then open seq 2 (65 tokens -> allocates in segment 1!).
    std::vector<int> pin128(128, 31);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, pin128, {}, 16, "auto", false).admitted);
    std::vector<int> tail65(65);
    for (int i = 0; i < 65; ++i) tail65[size_t(i)] = 100 + (i % 50);
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, tail65, {}, 16, "auto", true).admitted);
    CHECK(mgr.Pool().AllocatedSegments() == 2u);

    // Fill distinctive KV + KDA bytes for seq 2 block 0 (residing in segment 1!) and canonicalize + capture KDA.
    const auto pages2 = mgr.PageSpan(2);
    CHECK(pages2.size() == 2u && pages2[0] >= 2);  // Block 0 of seq 2 is in tail segment 1!
    std::memset(storage.PageBuf(pages2[0]), 0x6D, storage.geom.page_payload_bytes);
    std::memset(storage.slot_kda[1].data(), 0xA5, storage.geom.kda_checkpoint_bytes);
    mgr.MarkWrittenTokens(2, 65);
    mgr.CanonicalizeCompletedBlocks(1, 2, 1);
    mgr.CaptureCheckpoint(1, 2, kLocalTenant, std::span<const int>(tail65).first(64), {}, false);

    // Release seq 2 (keep block 0 ColdCached in tail segment 1) and release seq 1 (frees segment 0).
    mgr.ReleaseSequence(1, 2, true);
    mgr.ReleaseSequence(0, 1, false);

    // Idle-shrink tail segment 1 with allow_spill_cold=true -> MUST spill BOTH .kvp and .gdp to disk!
    (void)mgr.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    mgr.FlushSpills();
    CHECK(mgr.Pool().AllocatedSegments() == 1u);
    CHECK(mgr.KdaStoreSizeForTest() == 0u);

    size_t kvp_files = 0;
    size_t gdp_files = 0;
    for (const auto& entry : fs::recursive_directory_iterator(state_dir)) {
      if (!entry.is_regular_file()) continue;
      if (entry.path().extension() == ".kvp") ++kvp_files;
      if (entry.path().extension() == ".gdp") ++gdp_files;
    }
    CHECK(kvp_files >= 1u);
    CHECK(gdp_files >= 1u);

    // Reopen tail65 -> MUST reload BOTH .kvp AND .gdp from disk and match all 64 prefix tokens!
    std::memset(storage.slot_kda[1].data(), 0x00, storage.geom.kda_checkpoint_bytes);
    auto reopened = mgr.OpenSequence(1, 3, 3, kLocalTenant, tail65, {}, 16, "auto", true);
    CHECK(reopened.admitted);
    CHECK(reopened.matched_tokens == 64u);
    CHECK(storage.slot_kda[1][0] == 0xA5);
    CHECK(storage.PageBuf(mgr.PageSpan(3)[0])[0] == 0x6D);
    mgr.ReleaseSequence(1, 3, false);
    fs::remove_all(state_dir);
  }

  // H4: Storage throw during OpenSequence (BindSlotPages or RestoreKdaCheckpoint) rolls back cleanly with 0 leaks.
  {
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 4;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    // 1. Throw inside BindSlotPages
    std::vector<int> p70(70, 22);
    storage.throw_on_bind_nonempty = true;
    bool caught_bind = false;
    try {
      (void)mgr.OpenSequence(0, 1, 1, kLocalTenant, p70, {}, 16, "auto", true);
    } catch (const std::runtime_error&) {
      caught_bind = true;
    }
    storage.throw_on_bind_nonempty = false;
    CHECK(caught_bind);
    CHECK(mgr.Pool().ActiveSequenceCount() == 0u);
    CHECK(mgr.Pool().Counts().free_pages == 4u);
    CHECK(mgr.Pool().Counts().Conserved());
    CHECK(storage.bound_pages[0].empty());

    // 2. Populate a valid cached checkpoint, then throw inside RestoreKdaCheckpoint on reopen
    auto ok1 = mgr.OpenSequence(0, 2, 2, kLocalTenant, p70, {}, 16, "auto", true);
    CHECK(ok1.admitted);
    mgr.MarkWrittenTokens(2, 70);
    mgr.CanonicalizeCompletedBlocks(0, 2, 1);
    mgr.CaptureCheckpoint(0, 2, kLocalTenant, std::span<const int>(p70).first(64), {}, false);
    mgr.ReleaseSequence(0, 2, true);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 1u);

    storage.throw_on_restore_kda = true;
    bool caught_restore = false;
    try {
      (void)mgr.OpenSequence(0, 3, 3, kLocalTenant, p70, {}, 16, "auto", true);
    } catch (const std::runtime_error&) {
      caught_restore = true;
    }
    storage.throw_on_restore_kda = false;
    CHECK(caught_restore);
    CHECK(mgr.Pool().ActiveSequenceCount() == 0u);
    CHECK(mgr.Pool().Counts().Conserved());
    CHECK(storage.bound_pages[0].empty());
  }

  // H5: ReopenSequence preserves old sequence intact when replacement cannot fit, and fails closed if released.
  {
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    // Seq 1 takes 1 page (60 tokens), seq 2 takes 1 page (60 tokens) -> 0 free pages left.
    std::vector<int> p60(60, 11);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p60, {}, 16, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, p60, {}, 16, "auto", false).admitted);

    // Trying to reopen seq 1 with a 128-token replacement (needs 2 pages, only 1 available after releasing seq 1)
    // MUST refuse WITHOUT releasing seq 1!
    std::vector<int> p128(128, 33);
    bool reset_called = false;
    auto ref = mgr.ReopenSequence(0, 1, 1, 3, kLocalTenant, p128, {}, 16, "auto", true,
                                  [&]() { reset_called = true; });
    CHECK(!ref.admitted);
    CHECK(!ref.old_released);
    CHECK(!reset_called);
    CHECK(mgr.Pool().ActiveSequenceCount() == 2u);
    CHECK(mgr.PageSpan(1).size() == 1u);  // Original sequence still intact and bound!

    // Release seq 2 -> now 2 pages available (1 free + 1 from seq 1) -> reopen succeeds cleanly!
    mgr.ReleaseSequence(1, 2, false);
    auto ok = mgr.ReopenSequence(0, 1, 1, 4, kLocalTenant, p128, {}, 16, "auto", true,
                                 [&]() { reset_called = true; });
    CHECK(ok.admitted);
    CHECK(ok.old_released);
    CHECK(reset_called);
    CHECK(mgr.PageSpan(4).size() == 2u);
    mgr.ReleaseSequence(0, 4, false);
    CHECK(mgr.Pool().Counts().Conserved());
  }

  // H6: Unshared MTP kpool (index_share_for_mtp_iteration == false) shifted block resolution never mutates Page 0.
  {
    auto unshared = tiny;
    unshared.geom.index_share_for_mtp_iteration = false;
    const auto g = ComputeGlm5NextPagedKvGeometry(unshared);
    CHECK(!g.share_mtp_idx);
    CHECK(g.blocks_per_page == 16);
    // Target MLA (blk_shift=0): blk=0..15 -> Page 0 blocks 0..15; blk=16 -> Page 1 block 0.
    CHECK(ResolveGlm5NextKpoolPageLoc(0, 16, 0).page_idx == 0);
    CHECK(ResolveGlm5NextKpoolPageLoc(15, 16, 0).page_idx == 0);
    CHECK(ResolveGlm5NextKpoolPageLoc(15, 16, 0).blk_in_page == 15);
    // Unshared MTP (blk_shift=1): blk=0..14 -> Page 0 blocks 1..15; blk=15 (mpos=60..63) -> Page 1 block 0!
    CHECK(ResolveGlm5NextKpoolPageLoc(0, 16, 1).page_idx == 0);
    CHECK(ResolveGlm5NextKpoolPageLoc(0, 16, 1).blk_in_page == 1);
    CHECK(ResolveGlm5NextKpoolPageLoc(14, 16, 1).page_idx == 0);
    CHECK(ResolveGlm5NextKpoolPageLoc(14, 16, 1).blk_in_page == 15);
    CHECK(ResolveGlm5NextKpoolPageLoc(15, 16, 1).page_idx == 1);
    CHECK(ResolveGlm5NextKpoolPageLoc(15, 16, 1).blk_in_page == 0);
    // PartialTailBytes stays strictly <= page_payload_bytes for all rem in 1..63 and page_idx in {0, 1}.
    for (int pidx = 0; pidx <= 1; ++pidx) {
      for (int rem = 1; rem < int(kGlm5NextKvPageTokens); ++rem) {
        const size_t tb = g.PartialTailBytes(pidx, rem, /*include_mtp=*/true);
        CHECK(tb > 0u && tb <= g.page_payload_bytes);
      }
    }
  }

  // M7 & L9: CommitDecodeTokens rejects committed.size() > 64; kda_lru_ stays O(1)-bounded after reclaims.
  {
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> p64(64, 7);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p64, {}, 128, "auto", false).admitted);
    std::vector<int> too_many(65, 8);
    bool threw_m7 = false;
    try {
      (void)mgr.CommitDecodeTokens(0, 1, too_many, true, false, [](uint64_t) {});
    } catch (const std::invalid_argument&) {
      threw_m7 = true;
    }
    CHECK(threw_m7);
    mgr.ReleaseSequence(0, 1, false);

    // L9: Repeated capture + eviction must keep kda_lru_.size() == kda_store_.size() <= 2 (zero unbounded growth).
    for (int round = 0; round < 10; ++round) {
      std::vector<int> prompt(65, 200 + round);
      CHECK(mgr.OpenSequence(0, uint64_t(10 + round), uint64_t(10 + round), kLocalTenant, prompt, {}, 16, "auto",
                             true)
                .admitted);
      mgr.MarkWrittenTokens(uint64_t(10 + round), 65);
      mgr.CanonicalizeCompletedBlocks(0, uint64_t(10 + round), 1);
      mgr.CaptureCheckpoint(0, uint64_t(10 + round), kLocalTenant, std::span<const int>(prompt).first(64), {}, false);
      mgr.ReleaseSequence(0, uint64_t(10 + round), true);
      CHECK(mgr.KdaStoreSizeForTest() <= 2u);
    }
  }
}

// Issue #168: with --state-dir, every decode commit read NVMe hwmon sysfs (a SMART admin command
// per temp*_input) on the GPU submission thread. Commits and the status poll must read the
// sampler's published value instead.
static void TestDecodeCommitDoesNoThermalSysfsProbes() {
  const auto tiny = MakeTinyConfig();
  const fs::path root = fs::temp_directory_path() / ("glm5next-hotpath-test-" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "hwmon/hwmon0");
  { std::ofstream(root / "hwmon/hwmon0/name") << "nvme\n"; }
  { std::ofstream(root / "hwmon/hwmon0/temp1_input") << "41000\n"; }

  FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/2, /*max_segs=*/2, /*slots=*/2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 2;
  opts.initial_segments = 2;
  opts.max_segments = 2;
  opts.max_slots = 2;
  opts.mtp_enabled = false;
  opts.state_dir = (root / "state").string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "glm5next-hotpath-v1";
  {
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    auto& thermal = mgr.ThermalReaderForTest();
    thermal.SetHwmonRootForTest(root / "hwmon");
    thermal.SetSamplePeriodForTest(std::chrono::milliseconds(0));
    CHECK(thermal.RefreshNow() == 41.0);

    std::vector<int> prompt(60, 11);
    auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, prompt, {}, 64, "auto", false);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, prompt.size());
    const uint64_t thread_probes = crucible::nemochonk::NvmeThermalReader::SysfsProbesOnThisThread();
    for (int i = 0; i < 30; ++i) {  // crosses the 64-token page boundary
      const int tok = 100 + i;
      CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok, 1), true, true, [](uint64_t) {}) ==
            Glm5NextPagedKvManager::CommitOutcome::Ok);
    }
    CHECK(crucible::nemochonk::NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);
    CHECK(mgr.StatusJson("glm-5.3-flash", {}, 1).find("\"nvme_temp_c\":41.0") != std::string::npos);
    CHECK(crucible::nemochonk::NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);
    mgr.ReleaseSequence(0, 1, false);
  }
  fs::remove_all(root);
}

// Live traffic showed cold_evictions 168 with segment_expands 0 and 64 GiB free RAM. The pool must
// grow a segment while host headroom permits, and evict cold pages only at the ceiling.
static void TestExpandBeforeEvictingColdPages() {
  const auto tiny = MakeTinyConfig();
  auto run = [&](crucible::nemochonk::HostPressureSample sample) {
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/4, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 4;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 4;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    opts.reserve_bytes = 8ULL << 30;
    opts.spill_identity = "glm5next-expand-v1";
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetHostPressureOverrideForTest(sample);
    std::vector<int> a(192);
    for (int i = 0; i < 192; ++i) a[size_t(i)] = 100 + i;
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, a, {}, 16, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, 192);
    mgr.CanonicalizeCompletedBlocks(0, 1, 3);
    mgr.ReleaseSequence(0, 1, true);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 3u);
    std::vector<int> b(192);
    for (int i = 0; i < 192; ++i) b[size_t(i)] = 9000 + i;
    CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, b, {}, 16, "auto", false).admitted);
    mgr.ReleaseSequence(0, 2, false);
    mgr.Pool().CheckInvariants();
    return std::pair{mgr.Pool().Stats().segment_expands, mgr.Pool().Stats().cold_evictions};
  };
  const auto [roomy_expands, roomy_evictions] = run(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  CHECK(roomy_expands >= 1u);
  CHECK(roomy_evictions == 0u);
  const auto [tight_expands, tight_evictions] = run(crucible::nemochonk::HostPressureSample{4ULL << 30, 0.0, true});
  CHECK(tight_expands == 0u);
  CHECK(tight_evictions >= 1u);
  // LXC: MemAvailable shows the host total, but GTT is nearly full. No expand.
  crucible::nemochonk::HostPressureSample lxc{120ULL << 30, 0.0, true};
  lxc.gpu = crucible::nemochonk::GpuMemCounters{99ULL << 30, 100ULL << 30, 0, 0, 0};
  const auto [gtt_expands, gtt_evictions] = run(lxc);
  CHECK(gtt_expands == 0u);
  CHECK(gtt_evictions >= 1u);
}

// #207: the two-page prefix spans the last two segments and fits exactly at the idle cap.
static void CheckIdleContraction(double seconds, bool cache) {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 2, 2, 3, 2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 2;
  opts.initial_segments = opts.min_segments = 2;
  opts.max_segments = 3;
  opts.max_slots = 2;
  opts.mtp_enabled = false;
  opts.cache_budget_bytes = 8ULL << 20;
  opts.idle_shrink_seconds = seconds;
  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  std::vector<int> prefix(128, 22);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, std::vector<int>(192, 11), {}, 1, "auto", false).admitted);
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, prefix, {}, 1, "auto", true).admitted);
  if (cache) {
    mgr.MarkWrittenTokens(2, 128);
    mgr.CanonicalizeCompletedBlocks(1, 2, 2);
    mgr.CaptureCheckpoint(1, 2, kLocalTenant, prefix, {}, false);
  }
  mgr.ReleaseSequence(1, 2, cache);
  mgr.ReleaseSequence(0, 1, false);
  const auto& pool = mgr.Pool();
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(pool.Counts().cold_cached_pages == (cache ? 2u : 0u));
  CHECK(pool.SegmentSnapshots().back().pages_cold == (cache ? 1u : 0u));
  mgr.AdvanceTimeForTest(std::chrono::seconds(3600));
  mgr.TickMaintenance();
  CHECK(pool.AllocatedSegments() == (seconds == 0.0 ? 3u : 2u));  // A usable cold page of the tail moves.
  CHECK(pool.Stats().cold_evictions == 0);
  if (cache) {
    prefix.push_back(42);
    const auto hit = mgr.OpenSequence(1, 3, 3, kLocalTenant, prefix, {}, 1, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128);
    mgr.ReleaseSequence(1, 3, true);
  }
  CHECK(mgr.OpenSequence(0, 4, 4, kLocalTenant, std::vector<int>{91}, {}, 1, "auto", false).admitted);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{opts.reserve_bytes, 10.0, true});
  mgr.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.Counts().active_unique_pages == 1);
  CHECK(pool.Stats().cold_evictions == 0);  // Each page has room in the other segments.
  const auto json = mgr.StatusJson("test", {}, 1);
  CHECK(json.find(R"("idle_shrink_evicted_pages":0)") != std::string::npos);
  CHECK(json.find(R"("pressure_shrink_evicted_pages":0)") != std::string::npos);
  mgr.ReleaseSequence(0, 4, false);
  pool.CheckInvariants();
}

// A checkpoint saved before its page entered the prefix tree does not know that page. The page still belongs to it.
static void CheckCheckpointWithoutPageKey() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 2, 1, 3, 2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 2;
  opts.initial_segments = opts.min_segments = 1;
  opts.max_segments = 3;
  opts.max_slots = 2;
  opts.mtp_enabled = false;
  opts.cache_budget_bytes = 8ULL << 20;
  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  std::vector<int> prompt(133, 22);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, prompt, {}, 1, "auto", true).admitted);
  mgr.MarkWrittenTokens(1, 133);
  mgr.CaptureCheckpoint(0, 1, kLocalTenant, prompt, {}, false);
  mgr.CanonicalizeCompletedBlocks(0, 1, 2);
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 2);
  mgr.AdvanceTimeForTest(std::chrono::seconds(2));
  mgr.TickMaintenance();
  CHECK(mgr.Pool().ExpiredColdPages() == 0);
  prompt.push_back(42);
  CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, prompt, {}, 1, "auto", true).matched_tokens == 133);
}

// #297: with an age limit, one tick releases every segment that only expired cold pages keep.
static void CheckColdMaxIdle(double limit) {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 2, 1, 3, 2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 2;
  opts.initial_segments = opts.min_segments = 1;
  opts.max_segments = 3;
  opts.max_slots = 2;
  opts.mtp_enabled = false;
  opts.cache_budget_bytes = 8ULL << 20;
  opts.idle_shrink_seconds = 45.0;
  opts.cold_max_idle_seconds = limit;
  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  std::vector<int> prefix(192, 22);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, std::vector<int>(192, 11), {}, 1, "auto", false).admitted);
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, prefix, {}, 1, "auto", true).admitted);
  mgr.MarkWrittenTokens(2, 192);
  mgr.CanonicalizeCompletedBlocks(1, 2, 3);
  mgr.CaptureCheckpoint(1, 2, kLocalTenant, prefix, {}, false);
  mgr.ReleaseSequence(1, 2, true);
  mgr.ReleaseSequence(0, 1, false);
  const auto& pool = mgr.Pool();
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(pool.Counts().cold_cached_pages == 3u);
  CHECK(pool.SegmentSnapshots().back().pages_cold == 2u);
  mgr.TickMaintenance();
  mgr.AdvanceTimeForTest(std::chrono::seconds(590));
  mgr.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  // A hit restarts the age.
  prefix.push_back(42);
  const auto hit = mgr.OpenSequence(1, 3, 3, kLocalTenant, prefix, {}, 1, "auto", true);
  CHECK(hit.admitted && hit.matched_tokens == 192);
  mgr.ReleaseSequence(1, 3, true);
  mgr.AdvanceTimeForTest(std::chrono::seconds(2));
  mgr.TickMaintenance();
  mgr.AdvanceTimeForTest(std::chrono::seconds(590));
  mgr.TickMaintenance();
  CHECK(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  mgr.AdvanceTimeForTest(std::chrono::seconds(46));
  mgr.TickMaintenance();
  CHECK(pool.AllocatedSegments() == (limit > 0.0 ? 1u : 3u));
  CHECK(pool.Stats().idle_shrink_evicted_pages == (limit > 0.0 ? 3u : 0u));
  CHECK(pool.Stats().pressure_shrink_evicted_pages == 0);
  pool.CheckInvariants();
}

// #176: a turn whose active pages sit between the shrink cap (half of the remaining segments) and
// the old 3/4 high-usage threshold did not reset the idle timer, so the tail segment shrank and
// evicted its cache right after Close.
static void TestIdleTimerResetsAboveShrinkCap() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/4, /*slots=*/2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = 1;
  opts.initial_segments = 1;
  opts.max_segments = 4;
  opts.max_slots = 2;
  opts.mtp_enabled = false;
  opts.spill_identity = "glm5next-idle-v1";
  Glm5NextPagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  std::vector<int> a(192, 10);
  std::vector<int> b(192, 20);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, a, {}, 16, "auto", false).admitted);
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, b, {}, 16, "auto", false).admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 2u);
  mgr.ReleaseSequence(0, 1, true);
  // Three active pages exceed the two-page idle threshold.
  mgr.AdvanceTimeForTest(std::chrono::seconds(46));
  mgr.TickMaintenance();
  mgr.ReleaseSequence(1, 2, true);
  CHECK(mgr.Pool().AllocatedSegments() == 2u);
  mgr.AdvanceTimeForTest(std::chrono::seconds(46));
  mgr.TickMaintenance();
  CHECK(mgr.Pool().AllocatedSegments() == 1u);
}

static void TestBackoffZeroColdAndSharedCheckpointBudget() {
  const auto tiny = MakeTinyConfig();
  // 1) Low-water expand backoff must suppress repeated probes even when cold_cached_pages == 0.
  {
    FakePagedStorage storage(tiny, /*pps=*/8, /*init_segs=*/1, /*max_segs=*/4, /*slots=*/4);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 8;  // low_water = 2
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 4;
    opts.max_slots = 4;
    opts.reserve_bytes = 8ULL << 30;
    opts.mtp_enabled = false;
    opts.spill_identity = "glm5next-backoff-zero-cold-v1";
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    int probes = 0;
    mgr.SetHostPressureProbeForTest([&]() {
      ++probes;
      return crucible::nemochonk::HostPressureSample{4ULL << 30, 0.0, true};
    });
    std::vector<int> p1(384, 11);  // 6 pages -> free=2, cold=0; 8 >= 6 + 2 -> 0 probes
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p1, {}, 16, "auto", false).admitted);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    CHECK(probes == 0);
    std::vector<int> p2(64, 22);  // 1 page; free=2 < 1 + 2 -> 1 probe, enters backoff; leaves free=1
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, p2, {}, 16, "auto", false).admitted);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    const int probes_after_second = probes;
    CHECK(probes_after_second == 1);
    std::vector<int> p3(64, 33);  // 1 page; free=1 >= 1, cold=0 -> must NOT re-probe during backoff
    CHECK(mgr.OpenSequence(2, 3, 3, kLocalTenant, p3, {}, 16, "bypass", false).admitted);
    CHECK(probes == probes_after_second);
    mgr.ReleaseSequence(2, 3, false);
    mgr.AdvanceTimeForTest(std::chrono::seconds(6));
    std::vector<int> p4(64, 44);
    CHECK(mgr.OpenSequence(2, 4, 4, kLocalTenant, p4, {}, 16, "bypass", false).admitted);
    CHECK(probes > probes_after_second);
    mgr.ReleaseSequence(2, 4, false);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(0, 1, false);
  }
  // 2) Combined KDA + off-grid checkpoint bytes must stay within cache_budget_bytes.
  {
    FakePagedStorage storage(tiny, /*pps=*/64, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/2);
    const auto geom = crucible::glm5next::ComputeGlm5NextPagedKvGeometry(tiny);
    const size_t budget = 5 * geom.kda_checkpoint_bytes + 4096;
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 64;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 2;
    opts.cache_budget_bytes = budget;
    opts.mtp_enabled = false;
    opts.spill_identity = "glm5next-shared-budget-v1";
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    for (int i = 0; i < 6; ++i) {
      std::vector<int> g(64);
      for (int t = 0; t < 64; ++t) g[t] = 1000 * (i + 1) + t;
      CHECK(mgr.OpenSequence(0, uint64_t(10 + i), uint64_t(10 + i), kLocalTenant, g, {}, 16, "auto", false).admitted);
      mgr.MarkWrittenTokens(uint64_t(10 + i), g.size());
      mgr.CanonicalizeCompletedBlocks(0, uint64_t(10 + i), g.size() / 64);
      mgr.CaptureCheckpoint(0, uint64_t(10 + i), kLocalTenant, g, {}, true);
      mgr.ReleaseSequence(0, uint64_t(10 + i), true);
      std::vector<int> o(70);
      for (int t = 0; t < 70; ++t) o[t] = 20000 * (i + 1) + t;
      CHECK(mgr.OpenSequence(0, uint64_t(100 + i), uint64_t(100 + i), kLocalTenant, o, {}, 16, "auto", false).admitted);
      mgr.MarkWrittenTokens(uint64_t(100 + i), o.size());
      mgr.CanonicalizeCompletedBlocks(0, uint64_t(100 + i), o.size() / 64);
      mgr.CaptureCheckpoint(0, uint64_t(100 + i), kLocalTenant, o, {}, true);
      mgr.ReleaseSequence(0, uint64_t(100 + i), true);
      CHECK(mgr.HostCheckpointBytesForTest() <= budget);
    }
    CHECK(mgr.KdaStoreSizeForTest() >= 1u);
    CHECK(mgr.OffGridCheckpointCountForTest() >= 1u);
  }
}

static void TestCheckpointBackpressure() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("glm-aux-" + std::to_string(::getpid()));
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 8;
  opts.min_segments = opts.initial_segments = opts.max_segments = 1;
  opts.max_slots = 4;
  opts.cache_budget_bytes = 1;  // Force host checkpoint eviction after four grid snapshots.
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "glm-backpressure";
  std::vector<int> ids(64, 19);
  {
    FakePagedStorage storage(tiny, 8, 1, 1, 4);
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, ids, {}, 16, "auto", true).admitted);
    mgr.MarkWrittenTokens(1, 64);
    mgr.CanonicalizeCompletedBlocks(0, 1, 1);
    mgr.CaptureCheckpoint(0, 1, kLocalTenant, ids, {}, false);
    mgr.ReleaseSequence(0, 1, true);
    const auto& budget = mgr.Pool().GetSpillBudget();
    SpillTicket held;
    CHECK(mgr.Pool().TryReserveAuxiliarySpill(budget.Config().max_pending_aux_bytes,
                                             PoolClock{0, budget.CurrentDayId(), 40}, held) == SpillDecision::Enqueue);
    mgr.SpillColdPages(1);
    CHECK(mgr.Pool().CompleteAuxiliarySpill(held, false));
    mgr.FlushSpills();
    const auto key = spill_test::BlockKey(ids, 1);
    CHECK(mgr.SpillStore()->HasPage(key) && mgr.SpillStore()->HasGdpCheckpoint(key));
    // Evict only the host snapshot. The page stays resident and needs no disk read.
    for (int id = 2; id <= 5; ++id) {
      const std::vector<int> other(64, id);
      CHECK(mgr.OpenSequence(0, id, id, kLocalTenant, other, {}, 1, "auto", false).admitted);
      mgr.MarkWrittenTokens(id, 64);
      mgr.CanonicalizeCompletedBlocks(0, id, 1);
      mgr.CaptureCheckpoint(0, id, kLocalTenant, other, {}, false);
      mgr.ReleaseSequence(0, id, true);
    }
    CHECK(mgr.KdaStoreSizeForTest() == 4 && mgr.Pool().HasPrefixKey(key));
    ids.push_back(6);
    CHECK(mgr.OpenSequence(0, 6, 6, kLocalTenant, ids, {}, 1, "auto", true).matched_tokens == 64);
    CHECK(mgr.SpillStore()->PagesReloadedTotal() == 0);
    mgr.ReleaseSequence(0, 6, false);
    mgr.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
}

static void TestSpillRestart() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("glm-restart-" + std::to_string(::getpid()));
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = opts.initial_segments = opts.max_segments = 2;
  opts.max_slots = 4;
  opts.cache_budget_bytes = 32ULL << 20;
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "glm-restart";
  for (size_t expected : {0, 128, 192}) {
    std::vector<int> ids(expected == 192 ? 200 : 257, 7);
    opts.state_dir = (dir / std::to_string(expected)).string();
    {
      FakePagedStorage storage(tiny, 4, 2, 2, 4);
      Glm5NextPagedKvManager mgr(tiny, storage, opts);
      if (expected != 192) {
        spill_test::SeedFourPages(*mgr.SpillStore(), ids, storage.geom.page_payload_bytes,
                                  expected ? storage.geom.kda_checkpoint_bytes : 0);
      } else {
        mgr.SetNvmeTempOverrideForTest(75);
        CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, ids, {}, 16, "auto", true).admitted);
        CHECK(mgr.NextPrefillCapture(0, 200, 0, 0) == 192);
        CHECK(mgr.NextPrefillCapture(192, 200, 0, 0) == 200);
        CHECK(mgr.NextPrefillCapture(0, 79278, 0, 0) == 79232);
        CHECK(mgr.NextPrefillCapture(0, 500, 270, 201) == 192);
        CHECK(mgr.NextPrefillCapture(192, 500, 270, 201) == 201);
        CHECK(mgr.NextPrefillCapture(201, 500, 270, 201) == 256);
        for (size_t end = 0; end < ids.size();) {
          end = mgr.NextPrefillCapture(end, ids.size(), 0, 0);
          mgr.MarkWrittenTokens(1, end);
          mgr.CanonicalizeCompletedBlocks(0, 1, end / 64);
          storage.slot_kda[0][0] = uint8_t(end);
          mgr.CaptureCheckpoint(0, 1, kLocalTenant, std::span(ids).first(end), {}, false);
        }
        mgr.ReleaseSequence(0, 1, true);
        auto longer = ids;
        longer.push_back(42);
        CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, longer, {}, 16, "auto", true).matched_tokens == 200);
        mgr.ReleaseSequence(0, 2, true);
        CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 0);
        mgr.SetNvmeTempOverrideForTest(40);
        mgr.FlushSpills();
        CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 3);
        CHECK(mgr.SpillStore()->DiskFileCount() == 4);
        CHECK(mgr.SpillStore()->HasGdpCheckpoint(spill_test::BlockKey(ids, 3)));
      }
    }
    FakePagedStorage storage(tiny, 4, 2, 2, 4);
    Glm5NextPagedKvManager restart(tiny, storage, opts);
    const auto hit = restart.OpenSequence(0, 3, 3, kLocalTenant, ids, {}, 16, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == expected);
    CHECK(restart.SpillStore()->PagesReloadedTotal() == expected / 64);
    if (expected == 192) CHECK(storage.slot_kda[0][0] == 192);
    CHECK(!expected || spill_test::RanksGridAt(restart.Checkpoints(), expected));
    restart.ReleaseSequence(0, 3, false);
  }
  fs::remove_all(dir);
}

// With no spare pages under pressure, a later open must consider expansion before skipping disk.
static void TestFullPoolReload() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("glm-expand-reload-" + std::to_string(::getpid()));
  {
    FakePagedStorage storage(tiny, 4, 1, 3, 2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 4;
    opts.min_segments = opts.initial_segments = 1;
    opts.max_segments = 3;
    opts.max_slots = 2;
    opts.cache_budget_bytes = 32ULL << 20;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "glm-expand-reload";
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    const std::vector<int> ids(257, 7), pin(256, 11);
    spill_test::SeedFourPages(*mgr.SpillStore(), ids, storage.geom.page_payload_bytes, storage.geom.kda_checkpoint_bytes);
    mgr.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{0, 0.0, true});
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, pin, {}, 16, "auto", false).admitted);
    const auto& pool = mgr.Pool();
    CHECK(pool.Counts().free_pages == 0 && pool.Counts().cold_cached_pages == 0 && pool.CanExpandSegment());
    mgr.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    const auto hit = mgr.OpenSequence(1, 2, 2, kLocalTenant, ids, {}, 16, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128);
    CHECK(mgr.SpillStore()->PagesReloadedTotal() == 2);
    spill_test::CheckResidentCounters(mgr.StatusJson("glm", {}, 2), pool);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(0, 1, false);
    pool.CheckInvariants();
  }
  fs::remove_all(dir);
}

static void TestPageTableSync() {
  constexpr int capacity = 4098, pages_per_segment = 512;
  const int32_t overflow = Glm5NextOverflowGpuPageId(3);
  std::vector<int32_t> host(capacity, overflow), device = host, pages;
  const auto* fixed = device.data();
  Glm5NextPageSync sync;
  auto bind = [&](bool force_full = false) {
    std::vector<int32_t> expected(capacity, overflow);
    for (size_t i = 0; i < std::min(pages.size(), expected.size()); ++i)
      expected[i] = EncodeGlm5NextGpuPageId(pages[i], pages_per_segment);
    size_t begin = 0, end = capacity;
    if (!force_full) {
      while (begin < end && device[begin] == expected[begin]) ++begin;
      while (end > begin && device[end - 1] == expected[end - 1]) --end;
    }
    int copies = 0;
    sync.Bind(host, pages, pages_per_segment, overflow, [&](size_t offset, size_t count) {
      ++copies;
      CHECK(offset == begin && count == end - begin);
      std::copy_n(host.data() + offset, count, device.data() + offset);
    });
    CHECK(copies == int(begin != end));
    CHECK(device == expected && host == expected && fixed == device.data());
  };
  bind();
  pages = {0, 511, 512, 2049};
  bind();
  bind();
  pages[1] = 3073;  // Same-length tail sharing can change a single physical page.
  bind();
  pages.push_back(9);
  bind();
  pages.resize(2);
  bind();
  pages.clear();
  bind();
  bind();
  pages = {1, 2, 3};
  try {
    sync.Bind(host, pages, pages_per_segment, overflow, [](size_t, size_t) { throw std::runtime_error("copy"); });
    CHECK(false);
  } catch (const std::runtime_error&) {
    bind(true);
  }
  std::mt19937 gen(579);
  for (int i = 0; i < 500; ++i) {
    switch (gen() % 5) {
      case 0: pages.resize(gen() % (capacity + 8), 0); break;
      case 1: pages.push_back(gen() % 8192); break;
      case 2: if (!pages.empty()) pages[gen() % pages.size()] = gen() % 8192; break;
      case 3: std::reverse(pages.begin(), pages.end()); break;
    }
    bind();
  }
}

static void TestPairedKvRows() {
  constexpr int rank = 8, pages_per_segment = 512, segment_rows = 64 * pages_per_segment;
  std::vector<uint8_t> fp8(9 * segment_rows * rank);
  std::vector<float> scales(9 * segment_rows);
  uint8_t* codes[9];
  float* factors[9];
  for (int s = 0; s < 9; ++s) {
    codes[s] = fp8.data() + s * segment_rows * rank;
    factors[s] = scales.data() + s * segment_rows;
  }
  std::vector<int32_t> ids(4097);
  auto page = [](int i) { return (i * 1759 + 511) % 4608; };
  for (int i = 0; i < 4097; ++i) ids[i] = EncodeGlm5NextGpuPageId(page(i), pages_per_segment);
  for (int shift : {0, 1}) {
    for (int t = 0; t < 262144; ++t) {
      const int shifted = t + shift;
      const int row = page(shifted / 64) * 64 + shifted % 64;
      const auto paged = Glm5NextResolveKvRow(fp8.data(), scales.data(), codes, factors, ids.data(), shift, t, rank);
      CHECK(paged.fp8 == fp8.data() + rank * row && paged.scale == scales.data() + row);
      const auto flat = Glm5NextResolveKvRow(fp8.data(), scales.data(), nullptr, nullptr, nullptr, shift, t, rank);
      CHECK(flat.fp8 == fp8.data() + rank * t && flat.scale == scales.data() + t);
    }
  }
}

static Glm5NextPagedKvOptions HostCacheOpts(uint32_t pages, size_t budget) {
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = pages;
  opts.min_segments = opts.initial_segments = opts.max_segments = 1;
  opts.max_slots = 2;
  opts.cache_budget_bytes = budget;
  opts.mtp_enabled = false;
  return opts;
}

static std::vector<int> Tokens(size_t n, int base) {
  std::vector<int> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = base + int(i % 40);
  return ids;
}

// One finished turn: the prompt's pages and its checkpoint stay in the cache.
static void CacheTurn(Glm5NextPagedKvManager& mgr, uint64_t id, const std::vector<int>& ids) {
  CHECK(mgr.OpenSequence(0, id, id, kLocalTenant, ids, {}, 1, "auto", false).admitted);
  mgr.MarkWrittenTokens(id, ids.size());
  mgr.CanonicalizeCompletedBlocks(0, id, ids.size() / 64);
  mgr.CaptureCheckpoint(0, id, kLocalTenant, ids, {}, false);
  mgr.ReleaseSequence(0, id, true);
}

// One turn whose 100 token prompt ends in an open thought. The model closes the thought at row 200 and answers up to row
// 330. The commits follow the GPU session: the tokens of a pass are recorded first, and then its rows are committed.
static void TestRoutedThoughtSharesNoAnswerRows() {
  const auto tiny = MakeTinyConfig();
  constexpr int kClose = 9;
  constexpr size_t kPromptRows = 100, kCloseRow = 200, kRows = 330;
  for (int think_k : {0, 1, tiny.geom.NativeTopK()}) {
    const bool routed = think_k && think_k != tiny.geom.NativeTopK();
    FakePagedStorage storage(tiny, 64, 1, 1, 2);
    Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(64, 32ULL << 20));
    sampling::Phases phases;
    phases.in_thinking = true;
    phases.think_end_id = kClose;
    phases.think_moe_top_k = think_k;
    const StateTenant tenant = PhaseTenant(kLocalTenant, phases);
    SamplingState sampler({}, phases);
    SharedRows shared;
    auto ids = Tokens(kRows, 20);
    ids[kCloseRow] = kClose;
    const std::span<const int> all(ids);

    CHECK(mgr.OpenSequence(0, 1, 1, tenant, all.first(kPromptRows), {}, 256, "auto", true).admitted);
    mgr.MarkWrittenTokens(1, kPromptRows);
    mgr.CanonicalizeCompletedBlocks(0, 1, kPromptRows / 64);
    mgr.CaptureCheckpoint(0, 1, tenant, all.first(kPromptRows), {}, false);
    for (size_t row = kPromptRows; row < kRows; ++row) {
      sampler.Record(ids[row]);
      shared.Note(sampler, tiny.geom, row);
      if (row == kPromptRows) continue;
      CHECK(mgr.CommitDecodeTokens(0, 1, all.subspan(row - 1, 1), shared.Cover(row), true, [](uint64_t) {}) ==
            Glm5NextPagedKvManager::CommitOutcome::Ok);
    }
    const size_t written = kRows - 1;
    mgr.CanonicalizeCompletedBlocks(0, 1, shared.Clamp(written) / 64);
    if (shared.Cover(written)) mgr.CaptureCheckpoint(0, 1, tenant, all.first(written), {}, false);

    const size_t shared_blocks = (routed ? kCloseRow : written) / 64;
    for (size_t block = 0; block < written / 64; ++block) {
      CHECK(mgr.Pool().HasPrefixKey(spill_test::BlockKey(all, block + 1, tenant)) == (block < shared_blocks));
    }
    mgr.ReleaseSequence(0, 1, true);
    auto next = ids;
    next.push_back(77);
    const auto hit = mgr.OpenSequence(1, 2, 2, tenant, next, {}, 8, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == (routed ? kPromptRows : written));
    mgr.ReleaseSequence(1, 2, false);
    mgr.Pool().CheckInvariants();
  }
}

// G5: a hit on a full-grid checkpoint is a use. Every request resumes from the shared prefix, and each one also stores
// a new checkpoint; the prefix must outlive them at the four-entry budget.
static void TestLongerHitPromotesShortTail() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 8, 1, 1, 2);
  Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(8, 32ULL << 20));
  CacheTurn(mgr, 1, Tokens(100, 9));
  CacheTurn(mgr, 2, Tokens(164, 9));
  const auto& tails = mgr.Checkpoints().OffGrid();
  CHECK(tails.size() == 2 && !tails.back().record.shared_use);
  const auto hit = mgr.OpenSequence(0, 3, 3, kLocalTenant, Tokens(165, 9), {}, 1, "auto", true,
                                    PrefixUse::Prompt, 100);
  CHECK(hit.admitted && hit.matched_tokens == 164);
  CHECK(tails.front().TokenCount() == 164 && !tails.front().record.shared_use);
  CHECK(tails.back().TokenCount() == 100 && tails.back().record.shared_use);
  mgr.ReleaseSequence(0, 3, true);
}

static void TestSharedPrefixCheckpointSurvivesBurst() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 64, 1, 1, 2);
  Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(64, 1));
  const auto shared = Tokens(128, 5);
  CacheTurn(mgr, 1, shared);
  auto prompt = shared;
  prompt.push_back(99);
  for (uint64_t i = 0; i < 12; ++i) {
    const auto hit = mgr.OpenSequence(1, 100 + i, 100 + i, kLocalTenant, prompt, {}, 1, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128);
    mgr.ReleaseSequence(1, 100 + i, true);
    CacheTurn(mgr, 200 + i, Tokens(128, 1000 + int(i) * 50));
    CHECK(mgr.KdaStoreSizeForTest() <= 4);
  }
  // Peek is a query, not a use: the fourth checkpoint after the last hit (the burst stored the first) evicts the prefix.
  // All of them save 128 tokens, so the least recently used one leaves.
  for (uint64_t i = 0; i < 3; ++i) {
    CHECK(mgr.PeekMatchTokens(kLocalTenant, prompt, {}) == 128);
    CacheTurn(mgr, 300 + i, Tokens(128, 3000 + int(i) * 50));
  }
  CHECK(mgr.PeekMatchTokens(kLocalTenant, prompt, {}) == 0);
}

// G6: an off-grid checkpoint is reachable only through the full pages below it. When they leave RAM and disk, it must
// give its host budget back.
static void TestOrphanedOffGridCheckpointPruning() {
  const auto tiny = MakeTinyConfig();
  const auto evict_all = [](Glm5NextPagedKvManager& mgr, uint64_t id) {
    CHECK(mgr.OpenSequence(1, id, id, kLocalTenant, Tokens(8 * 64, 7000), {}, 0, "bypass", false).admitted);
    mgr.ReleaseSequence(1, id, false);
  };
  {
    FakePagedStorage storage(tiny, 8, 1, 1, 2);
    Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(8, 32ULL << 20));
    const auto below_page = Tokens(40, 300);
    CacheTurn(mgr, 1, Tokens(100, 5));
    CacheTurn(mgr, 2, below_page);
    CHECK(mgr.OffGridCheckpointCountForTest() == 2);
    evict_all(mgr, 3);
    // The 40-token checkpoint holds its whole prompt, so it needs no page and still serves a hit.
    CHECK(mgr.OffGridCheckpointCountForTest() == 1);
    auto prompt = below_page;
    prompt.push_back(9);
    const auto hit = mgr.OpenSequence(0, 4, 4, kLocalTenant, prompt, {}, 1, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 40);
    mgr.ReleaseSequence(0, 4, false);
  }
  const auto dir = fs::temp_directory_path() / ("glm-orphan-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  {
    FakePagedStorage storage(tiny, 8, 1, 1, 2);
    auto opts = HostCacheOpts(8, 32ULL << 20);
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.spill_identity = "glm-orphan";
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    auto& store = *mgr.SpillStore();
    const auto ids = Tokens(100, 5);
    CacheTurn(mgr, 1, ids);
    mgr.SpillColdPages(8);
    mgr.FlushSpills();
    const auto key = spill_test::BlockKey(ids, 1);
    CHECK(store.HasPage(key));
    evict_all(mgr, 2);
    CHECK(!mgr.Pool().HasPrefixKey(key));
    CHECK(mgr.OffGridCheckpointCountForTest() == 1);  // the page is on disk, so the tail is reachable
    auto prompt = ids;
    prompt.push_back(9);
    const auto hit = mgr.OpenSequence(0, 3, 3, kLocalTenant, prompt, {}, 1, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 100);
    mgr.ReleaseSequence(0, 3, false);
    evict_all(mgr, 4);
    CHECK(mgr.OffGridCheckpointCountForTest() == 1);

    // The disk copy goes (a bad digest deletes the file) with no further cold eviction.
    fs::resize_file(store.PageDirectory() / (store.PageFileStem(key) + ".kvp"), 10);
    const uint64_t evictions = mgr.Pool().Stats().cold_evictions;
    CHECK(mgr.OpenSequence(0, 5, 5, kLocalTenant, prompt, {}, 1, "auto", true).matched_tokens == 0);
    CHECK(!store.HasPage(key));
    mgr.ReleaseSequence(0, 5, false);
    CHECK(mgr.Pool().Stats().cold_evictions == evictions);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0);
    CHECK(mgr.HostCheckpointBytesForTest() == 0);
  }
  fs::remove_all(dir);
}

static void TestPrefillCheckpointsAndOrphanReleasePrune() {
  // 1. NextPrefillCapture merges cache_breakpoints and periodic_interval on 64-token grid,
  //    clamps out of image spans, and suppresses all mid-prefill splits on exact_mode or bypass.
  const std::vector<int> bps{150, 390};
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(0, 500, 0, 0, bps, 0, {}, false, "auto") == 128u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(128, 500, 0, 0, bps, 0, {}, false, "auto") == 384u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(384, 500, 0, 0, bps, 0, {}, false, "auto") == 448u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(448, 500, 0, 0, bps, 0, {}, false, "auto") == 500u);

  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(0, 400, 0, 0, {}, 128, {}, false, "auto") == 128u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(128, 400, 0, 0, {}, 128, {}, false, "auto") == 256u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(256, 400, 0, 0, {}, 128, {}, false, "auto") == 384u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(384, 400, 0, 0, {}, 128, {}, false, "auto") == 400u);

  // Image span [250, 270) clamps breakpoint 260 down to 192.
  const std::vector<ImageSpanDesc> imgs{{250, 270, 64, 64, {}}};
  const std::vector<int> img_bp{260};
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(0, 320, 0, 0, img_bp, 0, imgs, false, "auto") == 192u);

  // Exact mode and bypass suppress all forced mid-prefill captures.
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(0, 500, 256, 256, bps, 128, {}, true, "auto") == 500u);
  CHECK(Glm5NextPagedKvManager::NextPrefillCapture(0, 500, 256, 256, bps, 128, {}, false, "bypass") == 500u);

  // A yield can fall inside an image, but a checkpoint cannot. Cover the watchdog-sized prompt too.
  const std::vector<ImageSpanDesc> wide{{4080, 4144, 64, 64, {}}};
  for (const bool exact : {false, true}) {
    constexpr size_t length = 65536;
    constexpr size_t rows = 4096;
    size_t pos = 0;
    for (size_t end = rows; end <= length; end += rows) {
      while (pos < end) {
        const auto next = Glm5NextPagedKvManager::NextPrefillCapture(pos, length, 0, 0, {}, 768, wide, exact, "auto");
        CHECK(next <= 4080 || next >= 4144);
        const auto step = PlanGlm5NextPrefillStep(pos, length, rows, end, next);
        CHECK(step.rows > 0 && pos + step.rows <= end);
        pos += step.rows;
        CHECK(step.should_yield_after == (pos == end && end < length));
      }
      CHECK(pos == end);
    }
  }

  // H1: cooperative yield every <= chunk rows even when prefill_checkpoint_interval < pass_rows.
  for (const int interval : {1024, 768, 64}) {
    constexpr size_t kPrompt = 5000;
    constexpr size_t kChunk = 2048;
    size_t pos = 0;
    int yield_count = 0;
    std::vector<size_t> captured;
    while (pos < kPrompt) {
      const size_t call_start = pos;
      const size_t yield_at = std::min(kPrompt, call_start + kChunk);
      while (pos < kPrompt) {
        const size_t next_cap =
            Glm5NextPagedKvManager::NextPrefillCapture(pos, kPrompt, 0, 0, {}, interval, {}, false, "auto");
        const auto step = PlanGlm5NextPrefillStep(pos, kPrompt, kChunk, yield_at, next_cap);
        CHECK(step.rows > 0 && pos + step.rows <= yield_at);
        pos += step.rows;
        if (pos == next_cap && pos < kPrompt) captured.push_back(pos);
        if (step.should_yield_after) {
          ++yield_count;
          break;
        }
      }
      CHECK(pos - call_start <= kChunk);
    }
    CHECK(pos == kPrompt);
    CHECK(yield_count == 2);  // Yields at 2048 and 4096 on a 5000-token prompt with chunk=2048.
    for (size_t expected = size_t(interval); expected < kPrompt; expected += size_t(interval)) {
      if (expected + 64 <= kPrompt || expected % 64 == 0) {
        CHECK(std::find(captured.begin(), captured.end(), expected) != captured.end());
      }
    }
  }

  // 2. PR #358 M1 regression: ReleaseSequence(..., keep_in_cache=false) prunes orphaned off-grid
  //    checkpoints immediately even when cold_evictions did not increment.
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, 8, 1, 1, 2);
  Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(8, 32ULL << 20));
  const auto ids = Tokens(100, 7);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, ids, {}, 1, "auto", false).admitted);
  mgr.MarkWrittenTokens(1, ids.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  mgr.CaptureCheckpoint(0, 1, kLocalTenant, ids, {}, false);
  CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
  const uint64_t evictions_before = mgr.Pool().Stats().cold_evictions;
  mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/false);
  CHECK(mgr.Pool().Stats().cold_evictions == evictions_before);
  CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
  CHECK(mgr.HostCheckpointBytesForTest() == 0u);

  // 3. Glm5NextHostServe CLI + wire validation for --prefill-checkpoint-interval and cache_breakpoints.
  const fs::path ckpt_dir = fs::temp_directory_path() / ("glm5next_ckpt_wire_" + std::to_string(getpid()));
  fs::remove_all(ckpt_dir);
  fs::create_directories(ckpt_dir);
  {
    std::ofstream cfg_out(ckpt_dir / "config.json");
    cfg_out << R"({
      "model_type": "glm5_next", "architectures": ["Glm5NextForCausalLM"],
      "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
      "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
      "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
      "q_lora_rank": 16, "index_head_dim": 8, "index_n_heads": 2, "index_topk": 4, "index_kpool": 4,
      "kda_num_heads": 2, "kda_head_dim": 8, "kda_short_conv_kernel": 4, "hc_mult": 4,
      "num_nextn_predict_layers": 0, "max_position_embeddings": 512, "eos_token_id": [2],
      "layer_types": ["kda", "full_attention"], "mlp_layer_types": ["dense", "dense"]
    })";
  }
  struct CapturingSession final : Glm5NextSessionBase {
    SessionConfig sc;
    std::vector<int> last_breakpoints;
    CapturingSession(int slots, const SessionConfig& s) : Glm5NextSessionBase(slots, s), sc(s) {}
    SessionInfo Info() const override { return SessionInfo{sc.slots, 512, 64}; }
    bool Poisoned() const override { return false; }
    std::string KvPoolStatusJson() override { return R"({"supported":true})"; }
    Events Open(uint64_t id, const OpenRequest& r) override { return OpenWithImages(id, r, {}); }
    void AttachImages(uint64_t, std::vector<Glm5NextImageInput>) override {}
    Events OpenWithImages(uint64_t id, const OpenRequest& r, std::vector<Glm5NextImageInput>) override {
      last_breakpoints = r.cache_breakpoints;
      Event ev;
      ev.kind = CRUCIBLE_EVENT_OPENED;
      ev.request_id = id;
      ev.slot_generation = id;
      ev.slot_context = r.slot_context;
      return {ev};
    }
    Events Prefill(uint64_t, const std::vector<uint64_t>&, int, const PartCallback&) override { return {}; }
    Events Step(const std::vector<uint64_t>&) override { return {}; }
    Events VerifyStep(const std::vector<uint64_t>&) override { return {}; }
    Events SpecStep(uint64_t) override { return {}; }
    void Settle() override {}
    void Close(uint64_t) override {}
  };
  struct CapturingEngine final : EngineBackend {
    SessionConfig* out_sc = nullptr;
    CapturingSession* last = nullptr;
    EngineInfo Info() const override { return EngineInfo{128, 512, 64, 2, 2, 64, false, false}; }
    std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& s) override {
      *out_sc = s;
      auto ptr = std::make_unique<CapturingSession>(s.slots, s);
      last = ptr.get();
      return ptr;
    }
    void CopyLogits(int, int, float*) override {}
    int LogitRows() const override { return 0; }
  };
  SessionConfig sc_got;
  CapturingEngine* eng_ptr = nullptr;
  std::vector<std::string> lines;
  // A positive interval is valid only in default mode. Exercise both CLI contracts
  // regardless of the caller's mode and restore it for the remaining tests.
  const char* mode = std::getenv("CRUCIBLE_EXACT");
  const bool configured = mode != nullptr;
  const std::string original = mode ? mode : "";
  CHECK(setenv("CRUCIBLE_EXACT", "0", 1) == 0);
  ServeConfig scfg{ckpt_dir.string(), {"--streams", "1", "--ctx", "512", "--prefill-checkpoint-interval", "256"}};
  Glm5NextHostServe srv(scfg, [&](std::string_view l) { lines.emplace_back(l); }, [&](const LoadConfig&) {
    auto e = std::make_unique<CapturingEngine>();
    e->out_sc = &sc_got;
    eng_ptr = e.get();
    return e;
  });
  CHECK(sc_got.prefill_checkpoint_interval == 256);
  CHECK(!lines.empty() && lines[0].find(R"("cache_breakpoints":true)") != std::string::npos);
  lines.clear();
  srv.Command(R"({"op":"open","request_id":1,"request":{"ids":[1,2,3,4],"max_tokens":1,"cache_breakpoints":[0,2,4]}})");
  CHECK((eng_ptr->last->last_breakpoints == std::vector<int>{0, 2, 4}));
  srv.Command(R"({"op":"close","request_id":1})");
  lines.clear();
  srv.Command(R"({"op":"open","request_id":2,"request":{"ids":[1,2],"max_tokens":1,"cache_breakpoints":[3]}})");
  CHECK(!lines.empty() && lines[0].find(R"("event":"error")") != std::string::npos &&
        lines[0].find(R"("recoverable":true)") != std::string::npos);
  for (const char* bad : {"-64", "65", "1048577"}) {
    bool threw = false;
    try {
      Glm5NextHostServe bad_srv({ckpt_dir.string(), {"--streams", "1", "--ctx", "512", "--prefill-checkpoint-interval", bad}},
                                [](std::string_view) {});
    } catch (const ServeEnded&) { threw = true; }
    CHECK(threw);
  }
  CHECK(setenv("CRUCIBLE_EXACT", "1", 1) == 0);
  {
    bool threw = false;
    try {
      Glm5NextHostServe bad_srv({ckpt_dir.string(), {"--streams", "1", "--ctx", "512", "--prefill-checkpoint-interval", "64"}},
                                [](std::string_view) {});
    } catch (const ServeEnded&) { threw = true; }
    CHECK(threw);
  }
  CHECK(setenv("CRUCIBLE_EXACT", "0", 1) == 0);
  // M2: non-paged Glm5NextHostServe must reject positive --prefill-checkpoint-interval.
  {
    struct NonPagedSession final : Glm5NextSessionBase {
      NonPagedSession(int slots, const SessionConfig& s) : Glm5NextSessionBase(slots, s) {}
      SessionInfo Info() const override { return SessionInfo{1, 512, 64}; }
      bool Poisoned() const override { return false; }
      std::string KvPoolStatusJson() override { return {}; }
      Events Open(uint64_t, const OpenRequest&) override { return {}; }
      void AttachImages(uint64_t, std::vector<Glm5NextImageInput>) override {}
      Events OpenWithImages(uint64_t, const OpenRequest&, std::vector<Glm5NextImageInput>) override { return {}; }
      Events Prefill(uint64_t, const std::vector<uint64_t>&, int, const PartCallback&) override { return {}; }
      Events Step(const std::vector<uint64_t>&) override { return {}; }
      Events VerifyStep(const std::vector<uint64_t>&) override { return {}; }
      Events SpecStep(uint64_t) override { return {}; }
      void Settle() override {}
      void Close(uint64_t) override {}
    };
    struct NonPagedEngine final : EngineBackend {
      EngineInfo Info() const override { return EngineInfo{128, 512, 64, 2, 2, 64, false, false}; }
      std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& s) override {
        return std::make_unique<NonPagedSession>(s.slots, s);
      }
      void CopyLogits(int, int, float*) override {}
      int LogitRows() const override { return 0; }
    };
    bool rejected = false;
    try {
      Glm5NextHostServe bad_np({ckpt_dir.string(), {"--streams", "1", "--ctx", "512", "--prefill-checkpoint-interval", "64"}},
                               [](std::string_view) {},
                               [](const LoadConfig&) { return std::make_unique<NonPagedEngine>(); });
    } catch (const ServeEnded& e) {
      rejected = (e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2);
    }
    CHECK(rejected);
  }
  CHECK((configured ? setenv("CRUCIBLE_EXACT", original.c_str(), 1) : unsetenv("CRUCIBLE_EXACT")) == 0);
  fs::remove_all(ckpt_dir);
}

static void TestIsm01SessionHardeningAndOlatGuard() {
  const auto tiny = MakeTinyConfig();

  // 1. Poisoned Close() must perform 0 cache canonicalizations and 0 checkpoint writes.
  {
    FakePagedStorage storage(tiny, /*pps=*/8, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(8, 32ULL << 20));
    const auto ids = Tokens(64, 15);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, ids, {}, 16, "auto", true).admitted);
    mgr.MarkWrittenTokens(1, ids.size());
    int canonicalize_calls = 0;
    int capture_calls = 0;
    bool slot_released = false;
    const auto policy = ResolveCloseCachePolicy(/*poisoned=*/true, /*can_cache=*/true);
    CHECK(!policy.keep_in_cache && !policy.capture_ckpt);
    ExecuteFinishRequest(
        /*poisoned=*/true, policy.keep_in_cache, policy.capture_ckpt, /*has_written_tokens=*/true,
        /*can_capture_ckpt=*/true,
        [&]() {
          ++canonicalize_calls;
          mgr.CanonicalizeCompletedBlocks(0, 1, 1);
        },
        [&]() {
          ++capture_calls;
          mgr.CaptureCheckpoint(0, 1, kLocalTenant, ids, {}, false);
        },
        []() {},
        [&](bool keep) { mgr.ReleaseSequence(0, 1, keep); },
        [&]() { slot_released = true; });
    CHECK(canonicalize_calls == 0);
    CHECK(capture_calls == 0);
    CHECK(storage.extract_kda_calls == 0);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    CHECK(mgr.KdaStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
    CHECK(slot_released);
    mgr.Pool().CheckInvariants();
  }

  // 2. PrepareDecodeSlots throw during victim pause or KV op must poison the session and clear logits.
  {
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(4, 32ULL << 20));
    const auto a = Tokens(128, 10);
    const auto b = Tokens(128, 20);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, a.size());
    mgr.MarkWrittenTokens(2, b.size());
    storage.throw_on_extract_kda = true;

    bool poisoned = false;
    bool logits_cleared = false;
    bool threw = false;
    try {
      GuardPrepareDecodeSlots(
          poisoned, [&]() { logits_cleared = true; },
          [&]() {
            (void)mgr.EnsureCapacityForStep(
                1, 1, /*allow_preempt=*/true,
                [&](uint64_t victim_seq) {
                  mgr.CaptureCheckpoint(1, victim_seq, kLocalTenant, b, {}, true);
                },
                0);
          });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(poisoned);
    CHECK(logits_cleared);
    storage.throw_on_extract_kda = false;
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(0, 1, false);
    mgr.Pool().CheckInvariants();
  }

  // 3. Mixed spec=0 / spec>0 batches isolate warm_mask per slot and enforce MtpState transitions.
  {
    std::map<uint64_t, SlotMtpState> mtp_slots;
    mtp_slots.emplace(10, SlotMtpState(false));  // spec=0 -> Disabled
    mtp_slots.emplace(20, SlotMtpState(true));   // spec>0 -> Synced
    mtp_slots.emplace(30, SlotMtpState(false));  // spec=0 -> Disabled
    const std::vector<uint64_t> ids{10, 20, 30};
    const auto mask = BuildMtpWarmMask(ids, [&](uint64_t id) -> const SlotMtpState& { return mtp_slots.at(id); });
    CHECK((mask == std::vector<uint8_t>{0u, 1u, 0u}));
    const auto summary = SummarizeWarmMask(mask);
    CHECK(summary.any && !summary.all);

    auto& s20 = mtp_slots.at(20);
    CHECK(s20.State() == MtpState::Synced && s20.IsSyncedForCache(10, 9));
    s20.BeginDraft();
    CHECK(s20.State() == MtpState::DraftDirty && !s20.IsSyncedForCache(10, 9) && s20.ShareableWrittenTokens(10, 9) == 0);
    s20.CancelDraft();
    CHECK(s20.State() == MtpState::Synced && s20.IsSyncedForCache(10, 9));
    s20.BeginDraft();
    s20.BeginReconcile();
    CHECK(s20.State() == MtpState::Reconciling && !s20.IsSyncedForCache(10, 9));
    s20.MarkSynced();
    CHECK(s20.State() == MtpState::Synced && s20.ShareableWrittenTokens(10, 9) == 10);
  }

  // 4. Pre-token LIFO preemption commits surviving tokens before emitting CRUCIBLE_EVENT_TOKEN
  //    (zero token-before-pause mismatch for both peer-preempted and self-paused slots, while
  //    preserving C1 token-before-done on SingleSessionCeiling).
  {
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvManager mgr(tiny, storage, HostCacheOpts(4, 32ULL << 20));
    const auto a = Tokens(128, 10);
    const auto b = Tokens(128, 20);
    CHECK(mgr.OpenSequence(0, 100, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 200, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, a.size());
    mgr.MarkWrittenTokens(2, b.size());

    std::map<uint64_t, std::pair<int, uint64_t>> live{{100, {0, 1}}, {200, {1, 2}}};
    Events out;
    auto pause_victim = [&](uint64_t victim_seq) {
      for (auto it = live.begin(); it != live.end(); ++it) {
        if (it->second.second == victim_seq) {
          mgr.PauseSequence(it->second.first, victim_seq, true);
          Event pev;
          pev.kind = kEventPaused;
          pev.request_id = it->first;
          pev.message = "kv_pool_lifo";
          out.push_back(std::move(pev));
          live.erase(it);
          break;
        }
      }
    };

    std::vector<SurvivingCommitItem> items;
    for (size_t idx = 0; idx < 2; ++idx) {
      const uint64_t rid = (idx == 0) ? 100 : 200;
      Event tev;
      tev.kind = CRUCIBLE_EVENT_TOKEN;
      tev.request_id = rid;
      tev.token = 42 + int(idx);
      items.push_back({rid, idx, {7 + int(idx)}, {tev}});
    }
    CommitSurvivingTokensOrdered(
        items, out, [&](uint64_t rid) { return live.contains(rid); },
        [&](uint64_t rid) { return mgr.SequenceAdmitOrder(live.at(rid).second); },
        [&](uint64_t rid, std::span<const int> toks) {
          const auto [slot, seq] = live.at(rid);
          return mgr.CommitDecodeTokens(slot, seq, toks, true, /*allow_preempt=*/true, pause_victim);
        },
        [&](uint64_t rid, Events& evs) {
          const auto [slot, seq] = live.at(rid);
          mgr.ReleaseSequence(slot, seq, true);
          Event dev;
          dev.kind = CRUCIBLE_EVENT_DONE;
          dev.request_id = rid;
          dev.pool_limit = true;
          evs.push_back(dev);
          live.erase(rid);
        },
        [](uint64_t, size_t) {});

    int req100_tokens = 0, req200_tokens = 0, req200_pauses = 0;
    for (const auto& ev : out) {
      if (ev.request_id == 100 && ev.kind == CRUCIBLE_EVENT_TOKEN) ++req100_tokens;
      if (ev.request_id == 200 && ev.kind == CRUCIBLE_EVENT_TOKEN) ++req200_tokens;
      if (ev.request_id == 200 && ev.kind == kEventPaused) ++req200_pauses;
    }
    CHECK(req100_tokens == 1);
    CHECK(req200_pauses == 1);
    CHECK(req200_tokens == 0);

    // Grow sole remaining req 100 to the 4-page ceiling, then trigger SingleSessionCeiling:
    // Batch-v1 C1 requires TOKEN immediately before DONE(pool_limit:true).
    CHECK(mgr.CommitDecodeTokens(0, 1, Tokens(63, 30), true, true, [](uint64_t) {}) ==
          Glm5NextPagedKvManager::CommitOutcome::Ok);
    CHECK(mgr.CommitDecodeTokens(0, 1, Tokens(64, 40), true, true, [](uint64_t) {}) ==
          Glm5NextPagedKvManager::CommitOutcome::Ok);
    out.clear();
    Event last_tok;
    last_tok.kind = CRUCIBLE_EVENT_TOKEN;
    last_tok.request_id = 100;
    last_tok.token = 99;
    std::vector<SurvivingCommitItem> ceil_items{{100, 0, {99}, {last_tok}}};
    CommitSurvivingTokensOrdered(
        ceil_items, out, [&](uint64_t rid) { return live.contains(rid); },
        [&](uint64_t rid) { return mgr.SequenceAdmitOrder(live.at(rid).second); },
        [&](uint64_t rid, std::span<const int> toks) {
          const auto [slot, seq] = live.at(rid);
          return mgr.CommitDecodeTokens(slot, seq, toks, true, /*allow_preempt=*/true, pause_victim);
        },
        [&](uint64_t rid, Events& evs) {
          const auto [slot, seq] = live.at(rid);
          mgr.ReleaseSequence(slot, seq, true);
          Event dev;
          dev.kind = CRUCIBLE_EVENT_DONE;
          dev.request_id = rid;
          dev.pool_limit = true;
          evs.push_back(dev);
          live.erase(rid);
        },
        [](uint64_t, size_t) {});
    CHECK(out.size() == 2u && out[0].kind == CRUCIBLE_EVENT_TOKEN && out[1].kind == CRUCIBLE_EVENT_DONE &&
          out[1].pool_limit);
    mgr.Pool().CheckInvariants();

    // SelfPaused case: newest seq (2) alone commits crossing a page boundary while seq (1) holds pages;
    // seq (2) self-pauses and MUST emit ONLY kEventPaused (0 CRUCIBLE_EVENT_TOKEN!).
    FakePagedStorage storage2(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvManager mgr2(tiny, storage2, HostCacheOpts(4, 32ULL << 20));
    CHECK(mgr2.OpenSequence(0, 10, 1, kLocalTenant, a, {}, 64, "auto", false).admitted);
    CHECK(mgr2.OpenSequence(1, 20, 2, kLocalTenant, b, {}, 64, "auto", false).admitted);
    mgr2.MarkWrittenTokens(1, a.size());
    mgr2.MarkWrittenTokens(2, b.size());
    std::map<uint64_t, std::pair<int, uint64_t>> live2{{10, {0, 1}}, {20, {1, 2}}};
    Events out2;
    auto pause2 = [&](uint64_t victim_seq) {
      for (auto it = live2.begin(); it != live2.end(); ++it) {
        if (it->second.second == victim_seq) {
          mgr2.PauseSequence(it->second.first, victim_seq, true);
          Event pev;
          pev.kind = kEventPaused;
          pev.request_id = it->first;
          pev.message = "kv_pool_lifo";
          out2.push_back(std::move(pev));
          live2.erase(it);
          break;
        }
      }
    };
    Event self_tok;
    self_tok.kind = CRUCIBLE_EVENT_TOKEN;
    self_tok.request_id = 20;
    self_tok.token = 55;
    std::vector<SurvivingCommitItem> self_items{{20, 0, {55}, {self_tok}}};
    CommitSurvivingTokensOrdered(
        self_items, out2, [&](uint64_t rid) { return live2.contains(rid); },
        [&](uint64_t rid) { return mgr2.SequenceAdmitOrder(live2.at(rid).second); },
        [&](uint64_t rid, std::span<const int> toks) {
          const auto [slot, seq] = live2.at(rid);
          return mgr2.CommitDecodeTokens(slot, seq, toks, true, /*allow_preempt=*/true, pause2);
        },
        [](uint64_t, Events&) {}, [](uint64_t, size_t) {});
    CHECK(out2.size() == 1u && out2[0].kind == kEventPaused && out2[0].request_id == 20u);
    mgr2.ReleaseSequence(0, 1, false);
    mgr2.Pool().CheckInvariants();
  }

  // 5. olat_f16 offset guard fails closed on overflow and undersized scratch, and computes checked offsets.
  {
    // Valid Flash configuration: chunk=16, s_k=2, nh=64, R=512, mla_prefill_chunk=64, half_io=true (4 MiB buffers).
    const auto ok16 = PlanGlm5NextMlaSplitKScratch(16, 2, 64, 512, 64, true);
    CHECK(ok16.has_value());
    if (ok16.has_value()) {
      CHECK(ok16->olat_offset == size_t(16) * 64u * 512u * sizeof(uint16_t));
      CHECK(ok16->m_offset >= ok16->olat_offset + size_t(16) * 64u * 512u * sizeof(uint16_t));
      CHECK(ok16->l_offset >= ok16->m_offset + size_t(16) * 2u * 64u * sizeof(float));
    }
    // Larger chunk=20 on mla_prefill_chunk=128: olat_offset must scale past 1 MiB (never overlap qabs_bf16!).
    const auto ok20 = PlanGlm5NextMlaSplitKScratch(20, 2, 64, 512, 128, true);
    CHECK(ok20.has_value());
    if (ok20.has_value()) {
      CHECK(ok20->olat_offset == size_t(20) * 64u * 512u * sizeof(uint16_t));
    }
    // Undersized scratch: chunk=16, s_k=4 needs 64*64*512*4 = 8 MiB o_part > 4 MiB molat at mla_prefill_chunk=64.
    CHECK(!PlanGlm5NextMlaSplitKScratch(16, 4, 64, 512, 64, true).has_value());
    // Integer overflow in chunk * nh * 512 * sizeof(uint16_t) must fail closed without UB!
    CHECK(!PlanGlm5NextMlaSplitKScratch(std::numeric_limits<int>::max(), 2, 64, 512, 1024, true).has_value());
    CHECK(!PlanGlm5NextMlaSplitKScratch(16, std::numeric_limits<int>::max(), 64, 512, 1024, true).has_value());
    CHECK(!PlanGlm5NextMlaSplitKScratch(0, 2, 64, 512, 64, true).has_value());
    CHECK(!PlanGlm5NextMlaSplitKScratch(16, 0, 64, 512, 64, true).has_value());
  }

  // 6. Property/fuzz check over SlotMtpState transitions, draft pruning, and randomized commit-ordering batches.
  {
    std::mt19937 rng(0x51a7e123u);
    SlotMtpState disabled(false);
    SlotMtpState enabled(true);
    for (int step = 0; step < 256; ++step) {
      const int ev = int(rng() % 4u);
      auto apply = [&](SlotMtpState& st) {
        if (ev == 0) st.BeginDraft();
        else if (ev == 1) st.CancelDraft();
        else if (ev == 2) st.BeginReconcile();
        else st.MarkSynced();
      };
      apply(disabled);
      apply(enabled);
      CHECK(disabled.State() == MtpState::Disabled && disabled.IsSyncedForCache(10, 0) &&
            disabled.ShareableWrittenTokens(10, 0) == 10 && !disabled.Enabled());
      const bool dirty = (enabled.State() == MtpState::DraftDirty || enabled.State() == MtpState::Reconciling);
      CHECK(enabled.Enabled());
      CHECK(enabled.IsSyncedForCache(10, 9) == !dirty);
      CHECK(enabled.ShareableWrittenTokens(10, 9) == (dirty ? 0 : 10));
    }

    const auto caps = ComputeSlotDraftCaps(/*req_spec=*/5, /*req_lookup=*/4, /*remaining=*/4, /*max_ctx=*/64,
                                           /*pos=*/60, /*can_cache=*/false, /*has_spill_store=*/false,
                                           /*pool_tight=*/false, /*page_remaining=*/64, /*per_slot_ws=*/7,
                                           /*max_copy_ws=*/7);
    CHECK(caps.eff_room == 4 && caps.k_cap == 3 && caps.k_copy_cap == 3);
    DraftFeedback fb;
    Glm5NextAdaptiveDraftState adaptive;
    const std::vector<int> chain_toks{11, 22, 33, 44};
    std::vector<float> chain_probs{0.9f, 0.8f, 0.7f, 0.6f};
    const auto pruned1 = PruneDraftChain(chain_toks, chain_probs, 3, 1, 128, /*exact_mode=*/true, fb, adaptive,
                                         [](int t) { return t == 22; });
    CHECK((pruned1 == std::vector<int>{11}));
    const auto pruned0 = PruneDraftChain(chain_toks, chain_probs, 3, 1, 128, /*exact_mode=*/true, fb, adaptive,
                                         [](int t) { return t == 11; });
    CHECK(pruned0.empty());

    // Fuzz CommitSurvivingTokensOrdered across 64 randomized 4-slot batches:
    // invariant: a paused request NEVER emits CRUCIBLE_EVENT_TOKEN; surviving Ok slots preserve batch order.
    for (int trial = 0; trial < 64; ++trial) {
      std::vector<uint64_t> rids{1, 2, 3, 4};
      std::shuffle(rids.begin(), rids.end(), rng);
      std::map<uint64_t, uint64_t> admit_order;
      std::map<uint64_t, bool> alive;
      for (size_t i = 0; i < rids.size(); ++i) {
        admit_order[rids[i]] = uint64_t(i + 1);
        alive[rids[i]] = true;
      }
      const uint64_t preempt_victim = rids[3];  // newest admitted
      const bool trigger_peer_preempt = (trial & 1) != 0;
      const bool trigger_self_pause = (trial & 2) != 0;
      std::vector<SurvivingCommitItem> items;
      for (size_t i = 0; i < 4; ++i) {
        Event tev;
        tev.kind = CRUCIBLE_EVENT_TOKEN;
        tev.request_id = uint64_t(i + 1);
        tev.token = int(100 + i);
        items.push_back({uint64_t(i + 1), i, {int(100 + i)}, {tev}});
      }
      Events out;
      CommitSurvivingTokensOrdered(
          items, out, [&](uint64_t rid) { return alive[rid]; }, [&](uint64_t rid) { return admit_order[rid]; },
          [&](uint64_t rid, std::span<const int>) {
            if (trigger_peer_preempt && rid == rids[0] && alive[preempt_victim]) {
              alive[preempt_victim] = false;
              Event pev;
              pev.kind = kEventPaused;
              pev.request_id = preempt_victim;
              out.push_back(pev);
            }
            if (trigger_self_pause && rid == rids[2] && alive[rid]) {
              alive[rid] = false;
              Event pev;
              pev.kind = kEventPaused;
              pev.request_id = rid;
              out.push_back(pev);
              return Glm5NextPagedKvManager::CommitOutcome::SelfPaused;
            }
            return Glm5NextPagedKvManager::CommitOutcome::Ok;
          },
          [](uint64_t, Events&) {}, [](uint64_t, size_t) {});
      std::map<uint64_t, int> tok_cnt, pause_cnt;
      uint64_t last_tok_rid = 0;
      for (const auto& ev : out) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
          ++tok_cnt[ev.request_id];
          CHECK(ev.request_id > last_tok_rid);
          last_tok_rid = ev.request_id;
        } else if (ev.kind == kEventPaused) {
          ++pause_cnt[ev.request_id];
        }
      }
      for (uint64_t rid = 1; rid <= 4; ++rid) {
        CHECK(!(pause_cnt[rid] > 0 && tok_cnt[rid] > 0));
      }
    }
  }
}

// CRU-H11: Verify Glm5NextPagedKvManager::OpenSequence rolls back cleanly if checkpoint restoration throws
// and engine/ffi/glm5next_ffi.hip OpenSlotGuard checks IsSequenceActive(seq_id) instead of lagging seq_opened.
static void TestGlm5NextOpenRollbackAndGuardContract() {
  const auto cfg = MakeTinyConfig();
  FakePagedStorage storage(cfg, 4, 1, 1, 2);
  Glm5NextPagedKvOptions opts;
  opts.pages_per_segment = 4;
  opts.min_segments = opts.initial_segments = opts.max_segments = 1;
  opts.max_slots = 2;
  opts.cache_budget_bytes = 64 * 1024;
  Glm5NextPagedKvManager mgr(cfg, storage, opts);
  nemochonk::HostPressureSample ps;
  ps.valid = true;
  ps.host_available_bytes = 64ULL << 30;
  mgr.SetHostPressureOverrideForTest(ps);

  const std::vector<int> prompt(65, 7);
  const auto o0 = mgr.OpenSequence(0, 1, 1, kLocalTenant, prompt, {}, 4, "auto", true);
  CHECK(o0.admitted);
  mgr.MarkWrittenTokens(1, prompt.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  mgr.CaptureCheckpoint(0, 1, o0.effective_tenant, std::span<const int>(prompt).first(64), {}, false);
  mgr.ReleaseSequence(0, 1, true);

  storage.throw_on_restore_kda = true;
  bool threw = false;
  try {
    (void)mgr.OpenSequence(0, 2, 2, kLocalTenant, prompt, {}, 4, "auto", true);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  storage.throw_on_restore_kda = false;
  CHECK(threw);
  CHECK(!mgr.IsSequenceActive(2));
  CHECK(mgr.Pool().ActiveSequenceCount() == 0);
  CHECK(storage.bound_pages[0].empty());

  // Structural check on engine/ffi/glm5next_ffi.hip OpenSlotGuard when run from repo root.
  const fs::path ffi_path = fs::path("engine/ffi/glm5next_ffi.hip");
  if (fs::exists(ffi_path)) {
    std::ifstream in(ffi_path);
    CHECK(in.good());
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t g0 = src.find("struct OpenSlotGuard");
    const size_t g1 = src.find("} open_guard", g0);
    CHECK(g0 != std::string::npos && g1 != std::string::npos && g0 < g1);
    const std::string guard_src = src.substr(g0, g1 - g0);
    CHECK(guard_src.find("IsSequenceActive(seq_id)") != std::string::npos);
    CHECK(guard_src.find("seq_opened") == std::string::npos);
  }
}

// CRU-H11: FindPagedMatch must store/pin before attaching so tight host-cache reloads neither
// evict best.off_grid nor attach dangling pool checkpoint IDs; ReopenSequence must not destroy
// old_seq_id on double-counted matched pages, segment contraction, or invalid reopen inputs.
static void TestCruH11ReloadOrderingAndReopenAtomicity() {
  // 1. Tight host-cache reload in FindPagedMatch preserves best.off_grid and leaves zero dangling
  //    pool checkpoint IDs when the reloaded grid checkpoint cannot fit beside best.off_grid.
  {
    Glm5NextConfig wide_kv = MakeTinyConfig();
    wide_kv.geom.kv_lora_rank = 512;
    const auto geom = ComputeGlm5NextPagedKvGeometry(wide_kv);
    const size_t tail_bytes = geom.PartialTailBytes(1, 63, /*include_mtp=*/false);
    const size_t off_charge =
        geom.kda_checkpoint_bytes + tail_bytes + 127 * sizeof(int) + sizeof(Glm5NextOffGridCheckpoint);
    CHECK(off_charge > 3 * geom.kda_checkpoint_bytes);

    const auto dir = fs::temp_directory_path() / ("glm-cru-h11-reload-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 8;
    opts.min_segments = opts.initial_segments = opts.max_segments = 1;
    opts.max_slots = 2;
    opts.cache_budget_bytes = 1;  // StoreGrid cap = 4 * kda_checkpoint_bytes < off_charge + kda_checkpoint_bytes
    opts.mtp_enabled = false;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "glm-cru-h11-reload";

    {
      FakePagedStorage storage(wide_kv, 8, 1, 1, 2);
      Glm5NextPagedKvManager mgr(wide_kv, storage, opts);
      mgr.SetNvmeTempOverrideForTest(40);

      // Build a 192-token prefix (3 full blocks) and spill block 2's checkpoint to disk.
      std::vector<int> p192(192);
      for (int i = 0; i < 192; ++i) p192[size_t(i)] = 500 + i;
      CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p192, {}, 16, "auto", false).admitted);
      mgr.MarkWrittenTokens(1, 192);
      mgr.CanonicalizeCompletedBlocks(0, 1, 3);
      mgr.CaptureCheckpoint(0, 1, kLocalTenant, p192, {}, false);
      mgr.ReleaseSequence(0, 1, true);
      // Persist the cold prefix without removing its pages. Only the host payload must be
      // missing for FindPagedMatch to attempt the optional reload.
      mgr.Pool().QueueShutdownWriteThroughs(/*include_probation=*/true);
      mgr.FlushSpills();
      const auto key_b2 = spill_test::BlockKey(p192, 3);
      CHECK(mgr.SpillStore()->HasPage(key_b2) && mgr.SpillStore()->HasGdpCheckpoint(key_b2));
      const auto stored = mgr.Pool().GetNodeGdpCheckpoint(mgr.Pool().FindNode(key_b2));
      CHECK(stored && mgr.Checkpoints().FindGrid(stored->checkpoint_id));
      if (stored) mgr.Checkpoints().EraseGrid(stored->checkpoint_id);

      std::vector<int> p193 = p192;
      p193.push_back(999);
      CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, p193, {}, 16, "auto", false).admitted);
      mgr.MarkWrittenTokens(2, 193);
      mgr.CanonicalizeCompletedBlocks(0, 2, 3);
      storage.slot_kda[0][0] = 127;
      mgr.CaptureCheckpoint(0, 2, kLocalTenant, std::span<const int>(p192).first(127), {}, false);
      storage.slot_kda[0][0] = 0;
      mgr.ReleaseSequence(0, 2, true);

      // Block 2's page is still resident in pool_, its host grid payload was evicted, and its disk
      // checkpoint exists. best.off_grid is at 127 tokens and cannot coexist with a reloaded grid entry.
      CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
      CHECK(mgr.Pool().HasPrefixKey(key_b2));
      const uint32_t b2_node = mgr.Pool().FindNode(key_b2);
      const auto meta_before = mgr.Pool().GetNodeGdpCheckpoint(b2_node);
      CHECK(!meta_before || !mgr.Checkpoints().FindGrid(meta_before->checkpoint_id));

      CHECK(!mgr.Checkpoints().OffGrid().front().record.shared_use);
      auto opened = mgr.OpenSequence(0, 3, 3, kLocalTenant, p193, {}, 16, "auto", true, PrefixUse::Prompt, 127);
      CHECK(opened.admitted);
      CHECK(mgr.Checkpoints().OffGrid().front().record.shared_use > 0);
      // Reload must not evict best.off_grid when optional StoreGrid rejects the reload over budget,
      // and must not attach a dangling pool checkpoint ID to block 2.
      CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
      CHECK(opened.matched_tokens == 127u);
      CHECK(storage.slot_kda[0][0] == 127);
      CHECK(mgr.KdaStoreSizeForTest() == 0u);
      const auto meta_after = mgr.Pool().GetNodeGdpCheckpoint(b2_node);
      if (meta_after && (!meta_before || meta_after->checkpoint_id != meta_before->checkpoint_id)) {
        CHECK(mgr.Checkpoints().FindGrid(meta_after->checkpoint_id) != nullptr);
      }
      mgr.ReleaseSequence(0, 3, false);
      mgr.Pool().CheckInvariants();
    }
    fs::remove_all(dir);
  }

  // 2. ReopenSequence must not double-count a matched canonical page held by old_seq_id, must not
  //    destroy old_seq_id on invalid reopen inputs, and must preserve prefix matches across reopen.
  {
    const auto tiny = MakeTinyConfig();
    FakePagedStorage storage(tiny, /*pps=*/3, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 3;
    opts.min_segments = opts.initial_segments = opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    // Seed canonical block 0 (64 tokens) + KDA checkpoint into the prefix tree.
    std::vector<int> p64(64, 17);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p64, {}, 16, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, 64);
    mgr.CanonicalizeCompletedBlocks(0, 1, 1);
    mgr.CaptureCheckpoint(0, 1, kLocalTenant, p64, {}, false);
    mgr.ReleaseSequence(0, 1, true);

    // Open seq 2 on slot 0 matching block 0 (active_ref=1) + 1 private page (2 pages total),
    // and seq 3 on slot 1 holding the 3rd page (0 free, 0 cold pages left).
    std::vector<int> p128 = p64;
    p128.resize(128, 23);
    auto r2 = mgr.OpenSequence(0, 2, 2, kLocalTenant, p128, {}, 16, "auto", true, crucible::PrefixUse::Replay);
    CHECK(r2.admitted && r2.matched_tokens == 64u);
    CHECK(mgr.Pool().Stats().probation_promotions == 0);
    std::vector<int> p60(60, 41);
    CHECK(mgr.OpenSequence(1, 3, 3, kLocalTenant, p60, {}, 16, "auto", false).admitted);
    CHECK(mgr.AllocatableAndEvictablePages() == 0u);

    // Reopen seq 2 with 192 tokens matching block 0 (needs 2 new pages, only 1 non-matched page
    // is returned by seq 2). Must refuse WITHOUT releasing seq 2!
    std::vector<int> p192 = p64;
    p192.resize(192, 29);
    bool reset_called = false;
    auto ref = mgr.ReopenSequence(0, 2, 2, 4, kLocalTenant, p192, {}, 16, "auto", true,
                                  [&]() { reset_called = true; });
    CHECK(!ref.admitted);
    CHECK(!ref.old_released);
    CHECK(!reset_called);
    CHECK(mgr.IsSequenceActive(2));
    CHECK(mgr.PageSpan(2).size() == 2u);

    // Invalid new_seq_id == 0 must also refuse BEFORE releasing seq 2.
    auto bad_id = mgr.ReopenSequence(0, 2, 2, 0, kLocalTenant, p128, {}, 16, "auto", true,
                                     [&]() { reset_called = true; });
    CHECK(!bad_id.admitted);
    CHECK(!bad_id.old_released);
    CHECK(!reset_called);
    CHECK(mgr.IsSequenceActive(2));

    // Reopening seq 2 with a 128-token prompt that still shares block 0 fits (1 non-matched page
    // returned, 1 new page needed) and MUST preserve the 64-token prefix match!
    std::vector<int> p128_b = p64;
    p128_b.resize(128, 31);
    auto ok = mgr.ReopenSequence(0, 2, 2, 5, kLocalTenant, p128_b, {}, 16, "auto", true,
                                 [&]() { reset_called = true; }, crucible::PrefixUse::Replay);
    CHECK(ok.admitted);
    CHECK(ok.old_released);
    CHECK(reset_called);
    CHECK(ok.matched_tokens == 64u);
    CHECK(mgr.Pool().Stats().probation_promotions == 0);
    CHECK(mgr.IsSequenceActive(5));
    mgr.ReleaseSequence(0, 5, false);
    mgr.ReleaseSequence(1, 3, false);
    mgr.Pool().CheckInvariants();
  }

  // 3. ReopenSequence must not lose expanded segments to MaybeContractSegments() between
  //    releasing old_seq_id and admitting new_seq_id under host pressure / idle shrink.
  {
    const auto tiny = MakeTinyConfig();
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 2;
    opts.reserve_bytes = 1ULL << 30;
    opts.idle_shrink_seconds = 1.0;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.1, true});

    // Open seq 1 with 128 tokens (2 pages -> expands 1 -> 2 segments = 4 pages).
    std::vector<int> p128(128, 12);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p128, {}, 16, "auto", false).admitted);
    CHECK(mgr.Pool().AllocatedSegments() == 2u);

    // Now drop host headroom below reserve and block new segment allocations so a premature shrink
    // inside ReleaseSequence would permanently drop capacity from 4 pages to 2 pages.
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{256ULL << 20, 0.9, true});
    storage.force_oom = true;

    std::vector<int> p192(192, 13);
    bool reset_called = false;
    auto ok = mgr.ReopenSequence(0, 1, 1, 2, kLocalTenant, p192, {}, 16, "auto", false,
                                 [&]() { reset_called = true; });
    CHECK(ok.admitted);
    CHECK(ok.old_released);
    CHECK(reset_called);
    CHECK(mgr.IsSequenceActive(2));
    CHECK(mgr.PageSpan(2).size() == 3u);
    mgr.ReleaseSequence(0, 2, false);
    mgr.Pool().CheckInvariants();
  }

  // 4. R1-H1: ReopenSequence must propagate storage/FatalError exceptions thrown during
  //    tail-segment contraction on the normal return path instead of catching them in a destructor.
  {
    const auto tiny = MakeTinyConfig();
    FakePagedStorage storage(tiny, /*pps=*/2, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 2;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 2;
    opts.reserve_bytes = 1ULL << 30;
    opts.idle_shrink_seconds = 1.0;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.1, true});

    std::vector<int> p128(128, 61);
    std::vector<int> p60(60, 62);
    std::vector<int> p60_new(60, 63);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p128, {}, 16, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, p60, {}, 16, "auto", false).admitted);
    CHECK(mgr.Pool().AllocatedSegments() == 2u);
    CHECK(mgr.PageSpan(2).size() == 1u && mgr.PageSpan(2)[0] >= 2);

    // Drop host headroom below reserve_bytes so releasing seq 1 triggers tail-segment contraction
    // after seq 3 opens on slot 0, relocating seq 2 on slot 1 -> BindSlotPages(1, ...) throws.
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{256ULL << 20, 0.9, true});
    storage.throw_on_bind_nonempty_slot = 1;
    bool threw = false;
    try {
      (void)mgr.ReopenSequence(0, 1, 1, 3, kLocalTenant, p60_new, {}, 16, "auto", false, [] {});
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("injected BindSlotPages failure") != std::string::npos;
    }
    storage.throw_on_bind_nonempty_slot = -1;
    CHECK(threw);
    CHECK(mgr.WrittenTokens(1) == 0u);
    CHECK(mgr.SequenceAdmitOrder(1) == 0u);
  }

  // 5. R1-L1: If storage_.Detach(slot_idx, old_seq_id) throws during ReopenSequence after
  //    pool_.ReleaseSequence(old_seq_id, true), unwind cleanup must still erase old_seq_id metadata.
  {
    const auto tiny = MakeTinyConfig();
    FakePagedStorage storage(tiny, /*pps=*/4, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    Glm5NextPagedKvOptions opts;
    opts.pages_per_segment = 4;
    opts.min_segments = opts.initial_segments = opts.max_segments = 1;
    opts.max_slots = 2;
    opts.mtp_enabled = false;
    Glm5NextPagedKvManager mgr(tiny, storage, opts);

    std::vector<int> p60(60, 71);
    std::vector<int> p60_new(60, 72);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, p60, {}, 16, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, 60);
    CHECK(mgr.WrittenTokens(1) == 60u);
    CHECK(mgr.SequenceAdmitOrder(1) > 0u);

    storage.throw_on_bind_empty = true;
    bool threw = false;
    try {
      (void)mgr.ReopenSequence(0, 1, 1, 2, kLocalTenant, p60_new, {}, 16, "auto", false, [] {});
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("injected BindSlotPages empty detach failure") != std::string::npos;
    }
    storage.throw_on_bind_empty = false;
    CHECK(threw);
    CHECK(mgr.WrittenTokens(1) == 0u);
    CHECK(mgr.SequenceAdmitOrder(1) == 0u);
    mgr.Pool().CheckInvariants();
  }
}

int main() {
  TestIsm01SessionHardeningAndOlatGuard();
  TestRoutedThoughtSharesNoAnswerRows();
  TestSharedPrefixCheckpointSurvivesBurst();
  TestLongerHitPromotesShortTail();
  TestOrphanedOffGridCheckpointPruning();
  TestPrefillCheckpointsAndOrphanReleasePrune();
  TestFullPoolReload();
  TestPageTableSync();
  TestPairedKvRows();
  TestCheckpointBackpressure();
  TestSpillRestart();
  TestSlotReuseAndSharedOverflow();
  TestExactFlashByteMath();
  TestDynamicExpandOomRollbackAndShrinkRelocation();
  TestReleaseFinalizesPendingSpillOnce();
  TestPrefixSharingTenantIsolationAndSsdSpill();
  TestLifoPauseSingleSessionCeilingAndStatusJson();
  TestEnsureCapacityAndServeWireProtocol();
  TestWrittenGuardExactMultipleCapAndSpeculativeCapacity();
  TestRound1AuditRegressions();
  TestDecodeCommitDoesNoThermalSysfsProbes();
  TestExpandBeforeEvictingColdPages();
  CheckIdleContraction(45.0, true);
  CheckIdleContraction(45.0, false);
  CheckIdleContraction(0.0, false);
  CheckIdleContraction(0.0, true);
  CheckCheckpointWithoutPageKey();
  CheckColdMaxIdle(600.0);
  CheckColdMaxIdle(0.0);
  TestIdleTimerResetsAboveShrinkCap();
  TestBackoffZeroColdAndSharedCheckpointBudget();
  TestGlm5NextOpenRollbackAndGuardContract();
  TestCruH11ReloadOrderingAndReopenAtomicity();
  if (g_failures == 0) {
    std::printf("PASS glm5next_unified_kv_test\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED glm5next_unified_kv_test (%d failures)\n", g_failures);
  return 1;
}
