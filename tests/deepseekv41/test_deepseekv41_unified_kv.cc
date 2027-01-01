// Pure-host adversarial unit tests for the DeepSeek-V4.1 Phase 3D unified dynamic paged KV pool:
// exact Flash byte math, bitshift page addressing, dynamic segment expand/shrink/relocation, prefix sharing
// with O(1) turn checkpoints and tenant isolation, async SSD spill/reload, NVMe 73.0 C thermal guard,
// strict FIFO admission, live LIFO pause, single-session ceiling, and kv-pool telemetry JSON.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/ffi/deepseekv41_decode_ckpt.h"
#include "../../engine/ffi/deepseekv41_paged_kv.h"
#include "../../engine/model/deepseekv41/kv_pool_layout.h"
#include "../../engine/runtime/ablate_request.h"

#include "../spill_test_helpers.h"
#include "paged_key_reads.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible;
using namespace crucible::ffi;
using namespace crucible::ffi::deepseekv41;
using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

static DeepseekV41Config MakeFlashConfig() { return DeepseekV41Config{}; }

// Tiny geometry: L2 r=2 KV source, L4 r=1 KV source, Engram on L1, no DSpark.
static DeepseekV41Config MakeTinyConfig() {
  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Tiny;
  cfg.compress_ratios = {0, 0, 2, 2, 1, 1};
  cfg.kv_source_layer_ids = {2, 4};
  cfg.index_source_layer_ids = {2, 4, 5};
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {1000};
  cfg.dspark_target_layer_ids.clear();
  return cfg;
}

static void TestExactFlashByteMath() {
  const auto flash = MakeFlashConfig();
  const auto g = ComputeDsv41PagedKvGeometry(flash, /*include_mtp=*/true);
  CHECK(g.num_sources == 4);
  CHECK(g.ratio[0] == 2 && g.ratio[1] == 2 && g.ratio[2] == 2 && g.ratio[3] == 1);
  CHECK(g.rows_per_page[0] == 32 && g.rows_per_page[3] == 64);
  CHECK(g.rows_shift[0] == 5 && g.rows_shift[3] == 6);
  CHECK(g.comp_row_bytes == 288u);
  CHECK(g.index_row_bytes == 68u);
  CHECK(g.page_payload_bytes == 56960u);
  CHECK(g.page_payload_bytes == kDsv41FlashPagePayloadBytes);
  CHECK(g.SegmentAllocBytes(kDsv41KvDefaultPagesPerSegment) == 233308160ull);
  CHECK(g.SegmentAllocBytes(kDsv41KvDefaultPagesPerSegment) == kDsv41FlashDefaultSegmentBytes);
  CHECK(2ull * g.SegmentAllocBytes(kDsv41KvDefaultPagesPerSegment) == 466616320ull);  // 445.00 MiB
  // Fixed slot = 40 x 128 x 528 window + 3 x 128 x 528 DSpark window + 3 x 2 x 4096 compressor state.
  CHECK(g.fixed_slot_bytes == 2930688u);
  CHECK(g.rollback_bytes == 305152u);
  CHECK(g.fixed_slot_bytes + g.rollback_bytes == 3235840u);
  // Turn checkpoint = fixed slot payload + 3 x int32 Engram rolling tail.
  CHECK(g.checkpoint_bytes == 2930700u);
  CHECK(g.encoder_checkpoint_bytes == 1376268u);
  CHECK(g.engram_tail_tokens == 3);
  // Flat serialized offsets: per source, compressed rows then index rows.
  CHECK(g.flat_comp_off[0] == 0u);
  CHECK(g.flat_index_off[0] == 32u * 288u);
  CHECK(g.flat_comp_off[1] == 32u * 356u);
  CHECK(g.flat_comp_off[3] == 3u * 32u * 356u);
  CHECK(g.flat_index_off[3] == 3u * 32u * 356u + 64u * 288u);
  // Off-grid partial tails: rem=37 -> 18 rows per r=2 source and 37 rows for r=1.
  CHECK(g.PartialTailBytes(37) == (3u * 18u + 37u) * 356u);
  CHECK(g.PartialTailBytes(0) == 0u);
  CHECK(g.PartialTailBytes(64) == 0u);
  CHECK(g.PartialTailBytes(1) == 1u * 356u);

  const auto no_mtp = ComputeDsv41PagedKvGeometry(flash, /*include_mtp=*/false);
  CHECK(no_mtp.page_payload_bytes == 56960u);
  CHECK(no_mtp.fixed_slot_bytes == 2930688u - 202752u);
  CHECK(no_mtp.rollback_bytes == 0u);
  CHECK(no_mtp.checkpoint_bytes == 2930700u - 202752u);

  // Bitshift GPU page encoding (zero udiv in kernels).
  CHECK(EncodeDsv41GpuPageId(0, 4096) == 0);
  CHECK(EncodeDsv41GpuPageId(4095, 4096) == 4095);
  CHECK(EncodeDsv41GpuPageId(4096, 4096) == (1 << 13));
  CHECK(EncodeDsv41GpuPageId(4099, 4096) == ((1 << 13) | 3));
  CHECK(EncodeDsv41GpuPageId(8192, 8192) == 8192);
  CHECK(EncodeDsv41GpuPageId(-1, 4096) == -1);
  CHECK(Dsv41OverflowGpuPageId(5) == int32_t((256u << 13) | 5u));
  CHECK(IsValidDsv41PagesPerSegment(4096));
  CHECK(!IsValidDsv41PagesPerSegment(3000));
  CHECK(!IsValidDsv41PagesPerSegment(16384));

  // Compressed row j of a ratio-r source lives in logical page (j * r) >> 6 at row j & (64 / r - 1).
  for (int s = 0; s < g.num_sources; ++s) {
    for (int j : {0, 1, 31, 32, 33, 63, 64, 65, 1000, 16383}) {
      const auto loc = ResolveDsv41PagedRow(j, g.rows_shift[s]);
      CHECK(loc.page_idx == (j * g.ratio[s]) / 64);
      CHECK(loc.row_in_page == j % g.rows_per_page[s]);
    }
  }
}

static void TestTinyGeometryAndValidation() {
  const auto tiny = MakeTinyConfig();
  const auto g = ComputeDsv41PagedKvGeometry(tiny, false);
  CHECK(g.num_sources == 2);
  // head_dim 64 -> 32 + 4 = 36 B compressed row; index 32 -> 16 + 1 = 17 B.
  CHECK(g.comp_row_bytes == 36u);
  CHECK(g.index_row_bytes == 17u);
  CHECK(g.page_payload_bytes == (32u + 64u) * (36u + 17u));
  CHECK(g.engram_tail_tokens == 3);
  // Tiny window = 6 layers x 6 rows x (64 + 2) B, compressor state 2 x 2 x 64 x 4 B.
  CHECK(g.checkpoint_bytes == 6u * 6u * 66u + 2u * 2u * 64u * 4u + 3u * 4u);

  auto bad = tiny;
  bad.compress_ratios = {0, 0, 3, 3, 1, 1};
  bool threw = false;
  try {
    (void)ComputeDsv41PagedKvGeometry(bad, false);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  bad = tiny;
  bad.compress_ratios = {0, 0, 128, 128, 1, 1};
  threw = false;
  try {
    (void)ComputeDsv41PagedKvGeometry(bad, false);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}


// Host-side fake paged storage with the exact flat page layout (per source: compressed rows, index rows).
struct FakePagedStorage final : public Dsv41PagedStorage {
  Dsv41PagedKvGeometry geom;
  uint32_t pages_per_segment = 0;
  uint32_t max_segments = 0;
  bool force_oom = false;
  bool throw_on_restore_ckpt = false;
  int alloc_calls = 0;
  int free_calls = 0;
  int bind_calls = 0;
  int copy_calls = 0;
  bool sync_before_free_ok = true;
  int last_sync_seq = 0;
  int op_seq = 0;

  std::map<uint32_t, std::vector<uint8_t>> segments;
  std::vector<std::vector<uint8_t>> overflow_pages;
  std::vector<std::vector<int32_t>> bound_pages;
  std::vector<std::vector<uint8_t>> slot_ckpt;

  FakePagedStorage(const DeepseekV41Config& cfg, bool mtp, uint32_t pps, uint32_t init_segs, uint32_t max_segs,
                   int slots)
      : geom(ComputeDsv41PagedKvGeometry(cfg, mtp)),
        pages_per_segment(pps),
        max_segments(max_segs),
        overflow_pages(size_t(slots), std::vector<uint8_t>(geom.page_payload_bytes, 0)),
        bound_pages(size_t(slots)),
        slot_ckpt(size_t(slots), std::vector<uint8_t>(geom.checkpoint_bytes, 0)) {
    for (uint32_t s = 0; s < init_segs; ++s) {
      const bool ok = TryAllocateSegment(s);
      assert(ok);
      (void)ok;
    }
  }

  uint8_t* PageBuf(int32_t pool_pid) {
    if (pool_pid < 0) return nullptr;
    const uint32_t seg = uint32_t(pool_pid) / pages_per_segment;
    const uint32_t loc = uint32_t(pool_pid) % pages_per_segment;
    auto it = segments.find(seg);
    if (it == segments.end()) return nullptr;
    return it->second.data() + size_t(loc) * geom.page_payload_bytes;
  }

  // Copies the compressed and index rows of tokens [src_tok, src_tok + tokens) between two flat pages.
  void CopyTokens(uint8_t* dst, int dst_tok, const uint8_t* src, int src_tok, int tokens) {
    for (int s = 0; s < geom.num_sources; ++s) {
      const int r = geom.ratio[size_t(s)];
      const int rows = tokens / r;
      if (rows <= 0) continue;
      const size_t c = geom.comp_row_bytes, x = geom.index_row_bytes;
      std::memcpy(dst + geom.flat_comp_off[size_t(s)] + size_t(dst_tok / r) * c,
                  src + geom.flat_comp_off[size_t(s)] + size_t(src_tok / r) * c, size_t(rows) * c);
      std::memcpy(dst + geom.flat_index_off[size_t(s)] + size_t(dst_tok / r) * x,
                  src + geom.flat_index_off[size_t(s)] + size_t(src_tok / r) * x, size_t(rows) * x);
    }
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
  void Synchronize() override { last_sync_seq = op_seq; }
  void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) override {
    ++bind_calls;
    bound_pages[size_t(slot_idx)].assign(pool_pages.begin(), pool_pages.end());
    ++op_seq;
  }
  void CopyPageRows(int32_t dst_pid, int dst_tok, int32_t src_pid, int src_tok, int tokens) override {
    ++copy_calls;
    uint8_t* dst = PageBuf(dst_pid);
    const uint8_t* src = PageBuf(src_pid);
    assert(dst && src);
    CopyTokens(dst, dst_tok, src, src_tok, tokens);
    ++op_seq;
  }
  void CopyOverflowToPage(int slot_idx, int32_t dst_pid, int tokens) override {
    ++copy_calls;
    uint8_t* dst = PageBuf(dst_pid);
    assert(dst && tokens > 0 && tokens <= int(kDsv41KvPageTokens));
    CopyTokens(dst, 0, overflow_pages[size_t(slot_idx)].data(), 0, tokens);
    ++op_seq;
  }
  void ExtractKvPage(int32_t pid, uint8_t* dst) override { std::memcpy(dst, PageBuf(pid), geom.page_payload_bytes); }
  void RestoreKvPage(int32_t pid, const uint8_t* src) override {
    std::memcpy(PageBuf(pid), src, geom.page_payload_bytes);
    ++op_seq;
  }
  void ExtractTurnCheckpoint(int slot_idx, uint8_t* dst, bool decoder) override {
    const size_t bytes = decoder ? geom.checkpoint_bytes : geom.encoder_checkpoint_bytes;
    std::memcpy(dst, slot_ckpt[size_t(slot_idx)].data(), bytes);
  }
  void RestoreTurnCheckpoint(int slot_idx, const uint8_t* src, bool decoder) override {
    if (throw_on_restore_ckpt) throw std::runtime_error("injected RestoreTurnCheckpoint failure");
    const size_t bytes = decoder ? geom.checkpoint_bytes : geom.encoder_checkpoint_bytes;
    std::memcpy(slot_ckpt[size_t(slot_idx)].data(), src, bytes);
  }
  void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* buf, bool restore) override {
    const auto& pages = bound_pages[size_t(slot_idx)];
    assert(page_idx >= 0 && size_t(page_idx) < pages.size());
    uint8_t* p = PageBuf(pages[size_t(page_idx)]);
    assert(p);
    size_t off = 0;
    for (int s = 0; s < geom.num_sources; ++s) {
      const size_t rows = size_t(geom.TailRows(s, rem));
      for (auto [base, rb] : {std::pair{geom.flat_comp_off[size_t(s)], geom.comp_row_bytes},
                              std::pair{geom.flat_index_off[size_t(s)], geom.index_row_bytes}}) {
        if (restore) std::memcpy(p + base, buf + off, rows * rb);
        else std::memcpy(buf + off, p + base, rows * rb);
        off += rows * rb;
      }
    }
    assert(off == geom.PartialTailBytes(rem));
  }
};

static Dsv41CheckpointState Coherent(size_t n, bool mtp = false) {
  Dsv41CheckpointState s;
  s.tokens = n;
  s.written_tokens = n;
  s.pos = int(n);
  s.mtp_pos = int(n);
  s.decoder_window_valid = true;
  s.mtp_window_valid = mtp;
  return s;
}

static std::vector<int> Seq(int n, int salt) {
  std::vector<int> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[size_t(i)] = ((i * 7 + salt) % 200) + 3;
  return v;
}

static Dsv41PagedKvOptions Opts(uint32_t pps, uint32_t init, uint32_t min_s, uint32_t max_s, bool mtp = false) {
  Dsv41PagedKvOptions o;
  o.pages_per_segment = pps;
  o.initial_segments = init;
  o.min_segments = min_s;
  o.max_segments = max_s;
  o.max_slots = 4;
  o.reserve_bytes = 1ULL << 20;
  o.idle_shrink_seconds = 0.0;
  o.mtp_enabled = mtp;
  o.cache_budget_bytes = 8ULL << 20;
  return o;
}

static const std::vector<Dsv41ImageInput> kNoImages;

// Copies a page table so the test never holds a view into pool storage across pool mutations.
static std::vector<int32_t> Pages(const Dsv41PagedKvManager& mgr, uint64_t seq) {
  const auto s = mgr.PageSpan(seq);
  return {s.begin(), s.end()};
}

static void TestDynamicExpandOomRollbackAndShrinkRelocation() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 4, 1, 4, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(4, 1, 1, 4));
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.15, true});

  const auto p1 = Seq(200, 1);
  auto r1 = mgr.OpenSequence(0, 101, 1, kLocalTenant, "", p1, kNoImages, false, "auto", true);
  CHECK(r1.admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 2u);
  CHECK(mgr.Pool().Counts().Conserved());
  auto span1 = Pages(mgr, 1);
  CHECK(span1.size() == 4u);
  for (size_t i = 0; i < span1.size(); ++i) {
    std::memset(storage.PageBuf(span1[i]), int(0x30 + i), storage.geom.page_payload_bytes);
  }
  mgr.MarkWrittenTokens(1, 200);
  mgr.CanonicalizeCompletedBlocks(0, 1, 3);

  // Invariant 5: a device OOM on expand leaves the pool intact and sets the pressure ceiling.
  const uint32_t segs_before = mgr.Pool().AllocatedSegments();
  storage.force_oom = true;
  CHECK(!mgr.EnsurePagesOrExpand(20, 0));
  CHECK(mgr.Pool().AllocatedSegments() == segs_before);
  CHECK(mgr.PressureCeiling());
  CHECK(mgr.Pool().Counts().Conserved());
  storage.force_oom = false;
  mgr.AdvanceTimeForTest(std::chrono::seconds(6));

  const auto p2 = Seq(256, 17);
  auto r2 = mgr.OpenSequence(1, 102, 2, kLocalTenant, "", p2, kNoImages, false, "auto", true);
  CHECK(r2.admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 3u);
  auto span2 = Pages(mgr, 2);
  CHECK(span2.size() == 4u);
  for (size_t i = 0; i < span2.size(); ++i) {
    std::memset(storage.PageBuf(span2[i]), int(0xA0 + i), storage.geom.page_payload_bytes);
  }

  mgr.ReleaseSequence(0, 1, false);
  const uint32_t before_shrink = mgr.Pool().AllocatedSegments();
  CHECK(mgr.ShrinkTailSegmentNow(false));
  CHECK(mgr.Pool().AllocatedSegments() == before_shrink - 1u);
  // Invariant 6: the device is synchronized before the retiring segment is freed.
  CHECK(storage.sync_before_free_ok);
  CHECK(mgr.Pool().Counts().Conserved());
  auto span2_after = Pages(mgr, 2);
  CHECK(span2_after.size() == 4u);
  CHECK(storage.bound_pages[1].size() == 4u);
  for (size_t i = 0; i < span2_after.size(); ++i) {
    const uint8_t* p = storage.PageBuf(span2_after[i]);
    CHECK(p != nullptr);
    CHECK(storage.bound_pages[1][i] == span2_after[i]);
    bool intact = true;
    for (size_t b = 0; b < storage.geom.page_payload_bytes; ++b) intact = intact && p[b] == uint8_t(0xA0 + i);
    CHECK(intact);
  }
  mgr.ReleaseSequence(1, 2, false);
  CHECK(mgr.Pool().Counts().Conserved());
}

static void TestPrefixSharingCheckpointsTenantIsolationAndSsdSpill() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::current_path() / ("dsv41-spill-test-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);
  {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    auto opts = Opts(4, 2, 2, 2);
    opts.state_dir = spill_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_max_temp_c = 73;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "deepseekv41-spill-v1|exact=0";
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);

    const auto shared = Seq(128, 5);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "exact=0", shared, kNoImages, false, "auto", true);
    CHECK(r1.admitted && r1.matched_tokens == 0);
    auto p1 = Pages(mgr, 1);
    CHECK(p1.size() == 2u);
    std::memset(storage.PageBuf(p1[0]), 0x5A, storage.geom.page_payload_bytes);
    std::memset(storage.PageBuf(p1[1]), 0x6B, storage.geom.page_payload_bytes);
    std::memset(storage.slot_ckpt[0].data(), 0x77, storage.geom.checkpoint_bytes);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, shared, kNoImages, Coherent(128), false, 128));
    CHECK(mgr.Checkpoints().Grid().begin()->second.record.shared_use > 0);

    // Same tenant and policy: share both full pages with zero copies and restore the O(1) checkpoint.
    auto shared2 = shared;
    shared2.push_back(42);
    const auto first_hint = mgr.Checkpoints().Grid().begin()->second.record.shared_use;
    auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "exact=0", shared2, kNoImages, false, "auto", true,
                               PrefixUse::Prompt, 128);
    CHECK(mgr.Checkpoints().Grid().begin()->second.record.shared_use > first_hint);
    CHECK(r2.admitted && r2.matched_tokens == 128);
    CHECK(storage.slot_ckpt[1][0] == 0x77 && storage.slot_ckpt[1].back() == 0x77);
    auto p2 = Pages(mgr, 2);
    CHECK(p2.size() == 3u && p2[0] == p1[0] && p2[1] == p1[1]);
    CHECK(mgr.Pool().ActiveSharedPageCount() == 2u);
    // A DSpark request cannot use a checkpoint without a valid DSpark window.
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "exact=0", shared2, kNoImages, /*need_mtp=*/true) == 0u);

    // Different numerics policy or abliterated tenant: zero hits.
    auto r3 = mgr.OpenSequence(2, 3, 3, kLocalTenant, "exact=1", shared2, kNoImages, false, "auto", true);
    CHECK(r3.admitted && r3.matched_tokens == 0);
    mgr.ReleaseSequence(2, 3, false);
    auto r3b = mgr.OpenSequence(2, 33, 33, AblatedTenant(kLocalTenant), "exact=0", shared2, kNoImages, false, "auto",
                                true);
    CHECK(r3b.admitted && r3b.matched_tokens == 0);
    mgr.ReleaseSequence(2, 33, false);
    // bypass and refresh never hit.
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "exact=0", shared2, kNoImages, false, "bypass") == 0u);
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "exact=0", shared2, kNoImages, false, "refresh") == 0u);

    mgr.ReleaseSequence(0, 1, true);
    mgr.ReleaseSequence(1, 2, true);

    CHECK(mgr.SpillColdPages(2) >= 1u);
    mgr.FlushSpills();
    CHECK(mgr.SpillStore() != nullptr && mgr.SpillStore()->SpilledPagesOnDisk() >= 1u);

    auto r4 = mgr.OpenSequence(0, 4, 4, kLocalTenant, "exact=0", shared2, kNoImages, false, "auto", true);
    CHECK(r4.admitted && r4.matched_tokens == 128);
    auto p4 = Pages(mgr, 4);
    CHECK(storage.PageBuf(p4[0])[0] == 0x5A && storage.PageBuf(p4[0])[storage.geom.page_payload_bytes - 1] == 0x5A);
    CHECK(storage.PageBuf(p4[1])[0] == 0x6B);
    mgr.ReleaseSequence(0, 4, true);

    // Thermal gate at >= 73.0 C fails closed: zero new spills.
    mgr.SetNvmeTempOverrideForTest(73.5);
    const uint64_t spills_before = mgr.Pool().Stats().spills_enqueued;
    const std::string json_hot = mgr.StatusJson("deepseek-v4.1-flash", {}, 0);
    CHECK(json_hot.find("\"state\":\"throttled_thermal\"") != std::string::npos);
    mgr.SpillColdPages(4);
    CHECK(mgr.Pool().Stats().spills_enqueued == spills_before);
    spill_test::CheckDropCounters(mgr.StatusJson("deepseek", {}, 0), mgr.Pool().GetSpillBudget().Stats());
    mgr.SetNvmeTempOverrideForTest(45.0);
    // Spill everything cold so a fresh process must reload from disk.
    mgr.SpillColdPages(8);
    mgr.FlushSpills();
  }
  // Restart: a fresh manager reloads the pages and the checkpoint from --state-dir with exact bytes.
  {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    auto opts = Opts(4, 2, 2, 2);
    opts.state_dir = spill_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "deepseekv41-spill-v1|exact=0";
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);
    auto shared2 = Seq(128, 5);
    shared2.push_back(42);
    auto r = mgr.OpenSequence(0, 9, 9, kLocalTenant, "exact=0", shared2, kNoImages, false, "auto", true);
    CHECK(r.admitted && r.matched_tokens == 128);
    auto p = Pages(mgr, 9);
    CHECK(p.size() == 3u);
    CHECK(storage.PageBuf(p[0])[0] == 0x5A);
    CHECK(storage.PageBuf(p[1])[storage.geom.page_payload_bytes - 1] == 0x6B);
    CHECK(storage.slot_ckpt[0][0] == 0x77);
    CHECK(spill_test::RanksGridAt(mgr.Checkpoints(), 128));
    mgr.ReleaseSequence(0, 9, false);
  }
  fs::remove_all(spill_dir);
}

// With the smallest budget, the store holds 4 grid checkpoints or 2 tails. A second capture of a tail adds no bytes, so the
// grid checkpoints stay.
static void TestSecondCaptureOfTailEvictsNothing() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 32, 1, 1, 4);
  auto opts = Opts(32, 1, 1, 1, /*mtp=*/true);
  opts.cache_budget_bytes = 1;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  uint64_t seq = 0;
  const auto turn = [&](const std::vector<int>& ids) {
    ++seq;
    const auto open = mgr.OpenSequence(0, seq, seq, kLocalTenant, "", ids, kNoImages, true, "auto", true);
    CHECK(open.admitted);
    mgr.MarkWrittenTokens(seq, ids.size());
    mgr.CanonicalizeCompletedBlocks(0, seq, ids.size() / 64);
    CHECK(mgr.CaptureCheckpoint(0, seq, open.effective_tenant, ids, kNoImages, Coherent(ids.size(), true), false));
    mgr.ReleaseSequence(0, seq, true);
  };
  const auto tail = Seq(1 + 64 * 8, 9);  // saves more than the others, so it stays
  turn(tail);
  for (int i = 1; i <= 4; ++i) turn(std::vector<int>(64, 20 + i));
  const auto& store = mgr.Checkpoints();
  const size_t grids = store.GridCount();
  CHECK(store.OffGridCount() == 1 && store.TotalBytes() > 2 * store.OffGridBytes());
  turn(tail);
  CHECK(mgr.Pool().Stats().cold_evictions == 0);
  CHECK(store.GridCount() == grids && store.OffGridCount() == 1);
}

static void TestLongerHitPromotesShortTail() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1, /*mtp=*/true));
  const auto prompt = Seq(165, 9);
  auto opened = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", prompt, kNoImages, true, "auto", true);
  CHECK(opened.admitted);
  for (size_t n : {100, 164}) {
    mgr.MarkWrittenTokens(1, n);
    mgr.CanonicalizeCompletedBlocks(0, 1, n / 64);
    CHECK(mgr.CaptureCheckpoint(0, 1, opened.effective_tenant, std::span(prompt).first(n), kNoImages,
                                Coherent(n, true), false, n));
  }
  mgr.ReleaseSequence(0, 1, true);
  const auto& tails = mgr.Checkpoints().OffGrid();
  CHECK(tails.size() == 2 && tails.front().record.shared_use > tails.back().record.shared_use);
  const auto hit = mgr.OpenSequence(0, 2, 2, kLocalTenant, "", prompt, kNoImages, true, "auto", true,
                                    PrefixUse::Prompt, 100);
  CHECK(hit.admitted && hit.matched_tokens == 164);
  CHECK(tails.front().TokenCount() == 164 && tails.back().record.shared_use > tails.front().record.shared_use);
  mgr.ReleaseSequence(0, 2, true);
}

static void TestOffGridCheckpointPartialTailAndMtp() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1, /*mtp=*/true));
  const auto p = Seq(100, 9);  // 1 full page + 36 tokens
  auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p, kNoImages, true, "auto", true);
  CHECK(r1.admitted);
  auto s1 = Pages(mgr, 1);
  CHECK(s1.size() == 2u);
  for (size_t b = 0; b < storage.geom.page_payload_bytes; ++b) {
    storage.PageBuf(s1[0])[b] = uint8_t(b * 3);
    storage.PageBuf(s1[1])[b] = uint8_t(b * 5 + 1);
  }
  std::memset(storage.slot_ckpt[0].data(), 0x42, storage.geom.checkpoint_bytes);
  mgr.MarkWrittenTokens(1, 100);
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p, kNoImages, Coherent(100, true), false, 99));
  CHECK(!mgr.Checkpoints().OffGrid().front().record.shared_use);
  CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p, kNoImages, Coherent(100, true), false, 100));
  CHECK(mgr.Checkpoints().OffGrid().front().record.shared_use > 0);
  mgr.ReleaseSequence(0, 1, true);

  auto p2 = p;
  p2.push_back(11);
  p2.push_back(12);
  const auto tail_hint = mgr.Checkpoints().OffGrid().front().record.shared_use;
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, true, "auto", true, PrefixUse::Prompt, 100);
  CHECK(r2.admitted && r2.matched_tokens == 100u && r2.matched_mtp_valid);
  CHECK(mgr.Checkpoints().OffGrid().front().record.shared_use > tail_hint);
  CHECK(storage.slot_ckpt[1][0] == 0x42);
  auto s2 = Pages(mgr, 2);
  CHECK(s2.size() == 2u && s2[0] == s1[0]);
  // The private tail page holds exactly the complete rows of the first 36 tokens (18 + 36 rows).
  const uint8_t* tail = storage.PageBuf(s2[1]);
  bool rows_ok = true;
  for (int s = 0; s < storage.geom.num_sources; ++s) {
    const size_t rows = size_t(storage.geom.TailRows(s, 36));
    CHECK(rows == (s == 0 ? 18u : 36u));
    for (auto [base, rb] : {std::pair{storage.geom.flat_comp_off[size_t(s)], storage.geom.comp_row_bytes},
                            std::pair{storage.geom.flat_index_off[size_t(s)], storage.geom.index_row_bytes}}) {
      for (size_t b = base; b < base + rows * rb; ++b) rows_ok = rows_ok && tail[b] == uint8_t(b * 5 + 1);
    }
  }
  CHECK(rows_ok);
  mgr.ReleaseSequence(1, 2, false);

  // Invariant 3: incoherent device state never produces a checkpoint.
  auto r3 = mgr.OpenSequence(0, 3, 3, kLocalTenant, "", Seq(80, 44), kNoImages, false, "auto", true);
  CHECK(r3.admitted);
  mgr.MarkWrittenTokens(3, 80);
  const auto p3 = Seq(80, 44);
  const size_t store_before = mgr.CheckpointStoreSizeForTest();
  auto bad = Coherent(80);
  bad.pending_decoder_begin = 12;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  bad = Coherent(80);
  bad.think_moe_top_k = 8;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  bad = Coherent(80, true);
  bad.mtp_pos = 79;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  bad = Coherent(80);
  bad.pos = 79;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  bad = Coherent(80);
  bad.decoder_window_valid = false;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  bad = Coherent(80);
  bad.written_tokens = 64;
  CHECK(!mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, bad, false));
  CHECK(mgr.CheckpointStoreSizeForTest() == store_before);
  // A coherent state at the same boundary succeeds.
  mgr.CanonicalizeCompletedBlocks(0, 3, 1);
  CHECK(mgr.CaptureCheckpoint(0, 3, r3.effective_tenant, p3, kNoImages, Coherent(80), false));
  mgr.ReleaseSequence(0, 3, true);

  // Same rule as the flat cache (Dsv41SnapshotEligible): a DSpark request may use a checkpoint without a valid
  // MTP window when its suffix is at least one sliding window, because the suffix prefill rebuilds that window.
  const size_t window = size_t(tiny.geom.sliding_window);
  CHECK(window == 6u);
  auto short_suffix = p3;
  for (size_t i = 0; i + 1 < window; ++i) short_suffix.push_back(int(30 + i));
  auto r4 = mgr.OpenSequence(1, 4, 4, kLocalTenant, "", short_suffix, kNoImages, true, "auto", true);
  CHECK(r4.admitted && r4.matched_tokens == 0u);
  mgr.ReleaseSequence(1, 4, false);
  auto long_suffix = p3;
  for (size_t i = 0; i < window; ++i) long_suffix.push_back(int(30 + i));
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", long_suffix, kNoImages, true) == 80u);
  auto r5 = mgr.OpenSequence(1, 5, 5, kLocalTenant, "", long_suffix, kNoImages, true, "auto", true);
  CHECK(r5.admitted && r5.matched_tokens == 80u && !r5.matched_mtp_valid);
  mgr.ReleaseSequence(1, 5, false);
}

static void TestLifoPauseSingleSessionCeilingAndStatusJson() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 4, 1, 1, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(4, 1, 1, 1));
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.42, true});

  const std::vector<int> a(128, 10), b(128, 20), c(64, 30);
  CHECK(mgr.OpenSequence(0, 10, 1, kLocalTenant, "", a, kNoImages, false, "auto", false).admitted);
  CHECK(mgr.OpenSequence(1, 20, 2, kLocalTenant, "", b, kNoImages, false, "auto", false).admitted);
  auto rc = mgr.OpenSequence(2, 30, 3, kLocalTenant, "", c, kNoImages, false, "auto", false);
  CHECK(!rc.admitted);
  CHECK(rc.error.starts_with("kv_pool_busy:"));

  std::vector<Dsv41SessionTelemetryItem> items;
  items.push_back({10, 1, "decode", 128, 1, 0, 0.5});
  items.push_back({20, 2, "decode", 128, 1, 0, 0.2});
  const std::string json = mgr.StatusJson("deepseek-v4.1-flash", items, 2);
  CHECK(json.find("\"object\":\"crucible.kv_pool\"") != std::string::npos);
  CHECK(json.find("\"schema_version\":1") != std::string::npos);
  CHECK(json.find("\"supported\":true") != std::string::npos);
  CHECK(json.find("\"model\":\"deepseek-v4.1-flash\"") != std::string::npos);
  CHECK(json.find("\"page_bytes\":" + std::to_string(storage.geom.page_payload_bytes)) != std::string::npos);
  CHECK(json.find("\"psi_some_avg10\":0.42") != std::string::npos);
  CHECK(json.find("\"state\":\"disabled\"") != std::string::npos);
  CHECK(json.find("\"id\":\"req-10\"") != std::string::npos);
  CHECK(json.find("/tmp") == std::string::npos && json.find("/home") == std::string::npos);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, std::nullopt, true});
  CHECK(mgr.StatusJson("deepseek-v4.1-flash", items, 2).find("\"psi_some_avg10\":null") != std::string::npos);
  mgr.SetHostPressureOverrideForTest(
      crucible::nemochonk::HostPressureSample{64ULL << 30, std::numeric_limits<double>::quiet_NaN(), true});
  CHECK(mgr.StatusJson("deepseek-v4.1-flash", items, 2).find("\"psi_some_avg10\":null") != std::string::npos);
  // C locale: a comma-decimal global locale never leaks into the JSON.
  try {
    std::locale::global(std::locale("de_DE.UTF-8"));
  } catch (...) {
  }
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.42, true});
  CHECK(mgr.StatusJson("deepseek-v4.1-flash", items, 2).find("0,42") == std::string::npos);
  std::locale::global(std::locale::classic());

  // Growing the oldest sequence across a page boundary LIFO-pauses the newest (invariant 4).
  std::vector<uint64_t> paused;
  const int tok = 7;
  auto g1 = mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok, 1), true, true,
                                   [&](uint64_t victim) { paused.push_back(victim); });
  CHECK(g1 == Dsv41PagedKvManager::CommitOutcome::Ok);
  CHECK(paused.size() == 1u && paused[0] == 2u);
  CHECK(storage.bound_pages[1].empty());

  const std::vector<int> fill1(63, 8), fill2(64, 8);
  CHECK(mgr.CommitDecodeTokens(0, 1, fill1, true, true, [](uint64_t) {}) == Dsv41PagedKvManager::CommitOutcome::Ok);
  CHECK(mgr.CommitDecodeTokens(0, 1, fill2, true, true, [](uint64_t) {}) == Dsv41PagedKvManager::CommitOutcome::Ok);
  const int tok2 = 9;
  CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok2, 1), true, true, [](uint64_t) {}) ==
        Dsv41PagedKvManager::CommitOutcome::SingleSessionCeiling);
  CHECK(mgr.PressureCeiling());
  bool threw = false;
  try {
    const std::vector<int> big(65, 1);
    (void)mgr.CommitDecodeTokens(0, 1, big, true, true, [](uint64_t) {});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  mgr.ReleaseSequence(0, 1, false);
  CHECK(mgr.Pool().Counts().Conserved());
}

static void TestDecodeHotPathAndOverflowPromotion() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::current_path() / ("dsv41-hot-test-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);
  FakePagedStorage storage(tiny, false, 8, 1, 1, 2);
  auto opts = Opts(8, 1, 1, 1);
  opts.state_dir = spill_dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  mgr.SetNvmeTempOverrideForTest(45.0);
  const auto p = Seq(60, 3);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p, kNoImages, false, "auto", true).admitted);
  // Fill the overflow page with a known pattern: decode rows past the last page land there first.
  for (size_t b = 0; b < storage.geom.page_payload_bytes; ++b) storage.overflow_pages[0][b] = uint8_t(0xC0 ^ b);

  // Decode path (invariant: #168): zero NVMe sensor reads and page-table uploads only on page changes.
  const uint64_t thermal_before = mgr.ThermalReadsForTest();
  const int binds_before = storage.bind_calls;
  int page_changes = 0;
  for (int i = 0; i < 200; ++i) {
    const int t = 5 + (i % 50);
    const size_t before_pages = mgr.PageSpan(1).size();
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&t, 1), true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    if (mgr.PageSpan(1).size() != before_pages) {
      ++page_changes;
      if (page_changes == 1) {
        // 60 + 5 tokens: page 1 holds 1 token, copied from the overflow page (1 row for r=1, 0 rows for r=2).
        const uint8_t* np = storage.PageBuf(mgr.PageSpan(1)[1]);
        const size_t off = storage.geom.flat_comp_off[1];
        CHECK(np[off] == uint8_t(0xC0 ^ off));
      }
    }
  }
  CHECK(mgr.ThermalReadsForTest() == thermal_before);
  CHECK(page_changes == 4);  // 260 tokens span 5 pages, starting from 1
  CHECK(storage.bind_calls - binds_before <= 2 * page_changes + 1);
  CHECK(mgr.WrittenTokens(1) == 260u);
  // The maintenance tick refreshes the cached sensor value.
  mgr.TickMaintenance();
  CHECK(mgr.ThermalReadsForTest() > thermal_before);
  mgr.ReleaseSequence(0, 1, false);
  fs::remove_all(spill_dir);
}

static void TestWrittenGuardExactMultipleCapAndSpeculativeCapacity() {
  const auto tiny = MakeTinyConfig();
  {
    FakePagedStorage storage(tiny, false, 8, 2, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 2, 2, 2));
    const auto p128 = Seq(128, 10);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p128, kNoImages, false, "auto", true);
    CHECK(r1.admitted && r1.matched_tokens == 0);
    // Invariant 1: only written pages become shared, whatever the caller asks for.
    mgr.MarkWrittenTokens(1, 64);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.WrittenTokens(1) == 64u);
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, std::span<const int>(p128).first(64), kNoImages,
                                Coherent(64), false));
    // 128 tokens are not written yet, so this capture must refuse.
    CHECK(!mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p128, kNoImages, Coherent(128), false));
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p128, kNoImages, Coherent(128), false));
    mgr.ReleaseSequence(0, 1, true);

    // Invariant 2: an exact 64-multiple prompt never matches fully (replay >= 1).
    auto r2 = mgr.OpenSequence(0, 2, 2, kLocalTenant, "", p128, kNoImages, false, "auto", true);
    CHECK(r2.admitted && r2.matched_tokens == 64u);
    mgr.ReleaseSequence(0, 2, true);
    auto p129 = p128;
    p129.push_back(77);
    auto r3 = mgr.OpenSequence(0, 3, 3, kLocalTenant, "", p129, kNoImages, false, "auto", true);
    CHECK(r3.admitted && r3.matched_tokens == 128u);
    mgr.ReleaseSequence(0, 3, false);
  }
  {
    // Cumulative batch reservation: the newer sequence self-pauses cleanly.
    FakePagedStorage storage(tiny, false, 5, 1, 1, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(5, 1, 1, 1));
    const std::vector<int> a(128, 15), b(128, 25);
    CHECK(mgr.OpenSequence(0, 10, 1, kLocalTenant, "", a, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.OpenSequence(1, 20, 2, kLocalTenant, "", b, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.AllocatableAndEvictablePages() == 1u);
    std::vector<uint64_t> paused;
    CHECK(mgr.EnsureCapacityForStep(1, 1, true, [&](uint64_t v) { paused.push_back(v); }, 0) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(mgr.EnsureCapacityForStep(2, 1, true, [&](uint64_t v) { paused.push_back(v); }, 1) ==
          Dsv41PagedKvManager::CommitOutcome::SelfPaused);
    CHECK(paused.size() == 1u && paused[0] == 2u);
    CHECK(mgr.Pool().ActiveSequenceCount() == 1u);
    CHECK(mgr.Pool().Counts().Conserved());
    mgr.ReleaseSequence(0, 1, false);
  }
  {
    FakePagedStorage storage(tiny, false, 1, 1, 1, 2);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(1, 1, 1, 1));
    const std::vector<int> p61(61, 51);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p61, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.SequenceRemainingInCurrentPage(1) == 3);
    uint64_t zero_extra = 0;
    CHECK(mgr.ClampSpeculativeDraftsToCapacity(1, 5, zero_extra) == 2);
    uint64_t one_extra = 1;
    CHECK(mgr.ClampSpeculativeDraftsToCapacity(1, 5, one_extra) == 5);
    CHECK(one_extra == 0u);
    mgr.ReleaseSequence(0, 1, false);
  }
  {
    // A storage failure during open rolls back every page and slot binding.
    FakePagedStorage storage(tiny, false, 4, 1, 1, 2);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(4, 1, 1, 1));
    const auto p = Seq(70, 2);
    auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p, kNoImages, false, "auto", true);
    mgr.MarkWrittenTokens(1, 70);
    mgr.CanonicalizeCompletedBlocks(0, 1, 1);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, std::span<const int>(p).first(64), kNoImages, Coherent(64),
                                false));
    mgr.ReleaseSequence(0, 1, true);
    storage.throw_on_restore_ckpt = true;
    bool threw = false;
    try {
      (void)mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p, kNoImages, false, "auto", true);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(mgr.Pool().ActiveSequenceCount() == 0u);
    CHECK(storage.bound_pages[1].empty());
    CHECK(mgr.Pool().Counts().Conserved());
  }
}

static void TestImageBoundaryClamp() {
  DeepseekV41VisionGeometry vg = kDeepseekV41TinyVision;
  Dsv41ImageInput img;
  img.offset = 50;
  img.height = 32;
  img.width = 32;
  const int n = img.Tokens(vg);
  CHECK(n > 0);
  const std::vector<Dsv41ImageInput> imgs{img};
  CHECK(ClampDsv41CachedTokens(50, imgs, vg) == 50u);
  if (n > 1) CHECK(ClampDsv41CachedTokens(51, imgs, vg) == 50u);
  CHECK(ClampDsv41CachedTokens(size_t(50 + n), imgs, vg) == size_t(50 + n));
  CHECK(ClampDsv41CachedTokens(10, imgs, vg) == 10u);
}

// #207: the two-page prefix spans the last two segments and fits exactly at the idle cap.
static void CheckIdleContraction(double seconds, bool cache) {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 2, 2, 3, 4);
  auto opts = Opts(2, 2, 2, 3);
  opts.idle_shrink_seconds = seconds;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  auto prefix = Seq(128, 22);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", Seq(192, 11), kNoImages, false, "auto", false).admitted);
  const auto r = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", prefix, kNoImages, false, "auto", true);
  CHECK(r.admitted);
  if (cache) {
    mgr.MarkWrittenTokens(2, 128);
    mgr.CanonicalizeCompletedBlocks(1, 2, 2);
    CHECK(mgr.CaptureCheckpoint(1, 2, r.effective_tenant, prefix, kNoImages, Coherent(128), false));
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
    const auto hit = mgr.OpenSequence(1, 3, 3, kLocalTenant, "", prefix, kNoImages, false, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128);
    mgr.ReleaseSequence(1, 3, true);
  }
  CHECK(mgr.OpenSequence(0, 4, 4, kLocalTenant, "", Seq(1, 91), kNoImages, false, "auto", false).admitted);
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

// #297: with an age limit, one tick releases every segment that only expired cold pages keep.
static void CheckColdMaxIdle(double limit) {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 2, 1, 3, 4);
  auto opts = Opts(2, 1, 1, 3);
  opts.idle_shrink_seconds = 45.0;
  opts.cold_max_idle_seconds = limit;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  auto prefix = Seq(192, 22);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", Seq(192, 11), kNoImages, false, "auto", false).admitted);
  const auto r = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", prefix, kNoImages, false, "auto", true);
  CHECK(r.admitted);
  mgr.MarkWrittenTokens(2, 192);
  mgr.CanonicalizeCompletedBlocks(1, 2, 3);
  CHECK(mgr.CaptureCheckpoint(1, 2, r.effective_tenant, prefix, kNoImages, Coherent(192), false));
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
  const auto hit = mgr.OpenSequence(1, 3, 3, kLocalTenant, "", prefix, kNoImages, false, "auto", true);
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

// #297: a release evicts cold tail pages at normal headroom and keeps the active page.
static void TestReleaseSegments() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 2, 1, 3, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(2, 1, 1, 3));
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", Seq(256, 11), kNoImages, false, "auto", false).admitted);
  mgr.MarkWrittenTokens(1, 256);
  mgr.CanonicalizeCompletedBlocks(0, 1, 4);
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", Seq(1, 91), kNoImages, false, "auto", false).admitted);
  const auto& pool = mgr.Pool();
  CHECK(pool.AllocatedSegments() == 3 && pool.Counts().cold_cached_pages == 4);
  const std::string json = mgr.ReleaseSegmentsJson(0);
  CHECK(pool.AllocatedSegments() == 1);
  CHECK(pool.Counts().active_unique_pages == 1);
  CHECK(json.find(R"("target_segments":1,"allocated_segments":1,"min_segments":1,"released_segments":2)") !=
        std::string::npos);
  mgr.ReleaseSequence(1, 2, false);
  pool.CheckInvariants();
}

// #297: a tail segment that already waits for disk writes counts as the one released segment.
static void TestReleaseFinalizesPendingSpillOnce() {
  const auto tiny = MakeTinyConfig();
  const fs::path dir = fs::current_path() / ("dsv41-release-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  {
    FakePagedStorage storage(tiny, false, 2, 1, 3, 4);
    auto opts = Opts(2, 1, 1, 3);
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", Seq(384, 11), kNoImages, false, "auto", false).admitted);
    mgr.MarkWrittenTokens(1, 384);
    mgr.CanonicalizeCompletedBlocks(0, 1, 6);
    // Hold async spill writes so ReleaseSequence -> ShrinkTailSegmentNow deterministically leaves
    // the retiring tail segment waiting on pending disk writes (no race with fast worker completion).
    mgr.SpillStore()->SetWorkerPausedForTest(true);
    mgr.ReleaseSequence(0, 1, true);
    CHECK(mgr.Pool().AllocatedSegments() == 3);
    (void)mgr.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    CHECK(mgr.Pool().HasRetiringSegment());
    mgr.SpillStore()->SetWorkerPausedForTest(false);
    mgr.SpillStore()->Flush();  // The writes are complete, but the controller did not collect them.
    const std::string json = mgr.ReleaseSegmentsJson(2);
    CHECK(mgr.Pool().AllocatedSegments() == 2);
    CHECK(json.find(R"("released_segments":1)") != std::string::npos);
    mgr.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
}

// #297: a release drops the off-grid checkpoints of the pages that it evicts.
static void TestReleasePrunesOffGridCheckpoints() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 2, 1, 3, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(2, 1, 1, 3));
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  const auto prompt = Seq(330, 11);
  const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", prompt, kNoImages, false, "auto", true);
  CHECK(r.admitted);
  mgr.MarkWrittenTokens(1, 330);
  mgr.CanonicalizeCompletedBlocks(0, 1, 5);
  CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, prompt, kNoImages, Coherent(330), false));
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
  (void)mgr.ReleaseSegmentsJson(0);
  CHECK(mgr.Pool().AllocatedSegments() == 1);
  CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
}

static void TestIdleShrinkHighUsageThreshold() {
  // 3 segments of 4 pages: the shrink cap and the high-usage threshold are both (3 - 1) * 4 / 2 = 4 pages.
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 4, 3, 3, 2);
  auto opts = Opts(4, 3, 1, 3);
  opts.idle_shrink_seconds = 30.0;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});
  const auto p = Seq(256, 21);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p, kNoImages, false, "auto", false).admitted);
  CHECK(mgr.Pool().AllocatedSegments() == 3u);
  mgr.MarkWrittenTokens(1, 256);
  mgr.CanonicalizeCompletedBlocks(0, 1, 4);
  // Let the idle window expire, then grow to 5 active pages (between 50% and 75% of the remaining 8 pages).
  mgr.AgeIdleTimerForTest(100.0);
  const int tok = 9;
  CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok, 1), true, false, [](uint64_t) {}) ==
        Dsv41PagedKvManager::CommitOutcome::Ok);
  CHECK(mgr.Pool().Counts().active_unique_pages == 5u);
  // That turn counts as high usage, so the close does not shrink the tail or evict its cached pages.
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.Pool().AllocatedSegments() == 3u);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 4u);
  CHECK(mgr.Pool().Counts().Conserved());
}

static void TestStaleReleaseKeepsNewBinding() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 3);
  auto opts = Opts(8, 1, 1, 1);
  opts.max_slots = 2;
  Dsv41PagedKvManager mgr(tiny, storage, opts);
  CHECK(!mgr.OpenSequence(2, 3, 3, kLocalTenant, "", Seq(64, 31), kNoImages, false, "auto", true).admitted);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", Seq(64, 11), kNoImages, false, "auto", true).admitted);
  CHECK(!mgr.OpenSequence(0, 4, 4, kLocalTenant, "", Seq(64, 41), kNoImages, false, "auto", true).admitted);
  mgr.PauseSequence(0, 1, false);
  CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, "", Seq(64, 23), kNoImages, false, "auto", true).admitted);
  mgr.ReleaseSequence(0, 1, false);
  CHECK(storage.bound_pages[0] == Pages(mgr, 2));
  mgr.ReleaseSequence(0, 2, false);
  mgr.Pool().CheckInvariants();
}

// Review M2: the forward pass writes decode rows before CommitDecodeTokens runs. A commit that completes a page
// whose tokens equal a cached shared page must not copy those rows into the shared page (dedup before copy).
static void TestCommitNeverWritesIntoSharedPage() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1));
  const auto a = Seq(64, 11);
  const auto b = Seq(64, 23);
  auto fill_overflow = [&](int slot, uint8_t salt) {
    for (size_t i = 0; i < storage.geom.page_payload_bytes; ++i) storage.overflow_pages[size_t(slot)][i] = uint8_t(salt ^ i);
  };
  // Sequence 1 writes A as its prompt and B by decode, then keeps both pages cached as shared pages.
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", a, kNoImages, false, "auto", true).admitted);
  mgr.MarkWrittenTokens(1, a.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  fill_overflow(0, 0x11);
  CHECK(mgr.CommitDecodeTokens(0, 1, b, true, false, [](uint64_t) {}) == Dsv41PagedKvManager::CommitOutcome::Ok);
  const int32_t shared_b = Pages(mgr, 1).at(1);
  mgr.ReleaseSequence(0, 1, true);
  const std::vector<uint8_t> shared_before(storage.PageBuf(shared_b),
                                           storage.PageBuf(shared_b) + storage.geom.page_payload_bytes);

  // Sequence 2 (cache bypass is not set) repeats A and B on slot 1 with different device rows in its overflow page.
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", a, kNoImages, false, "auto", true).admitted);
  mgr.MarkWrittenTokens(2, a.size());
  fill_overflow(1, 0x77);
  CHECK(mgr.CommitDecodeTokens(1, 2, b, true, false, [](uint64_t) {}) == Dsv41PagedKvManager::CommitOutcome::Ok);
  const std::vector<uint8_t> shared_after(storage.PageBuf(shared_b),
                                          storage.PageBuf(shared_b) + storage.geom.page_payload_bytes);
  CHECK(shared_after == shared_before);
  // The completed page still canonicalizes after the copy, so the slot ends up on the shared pages.
  CHECK(Pages(mgr, 2).size() == 2u && Pages(mgr, 2)[1] == shared_b);
  CHECK(storage.bound_pages[1] == Pages(mgr, 2));
  mgr.ReleaseSequence(1, 2, true);
  CHECK(mgr.Pool().Counts().Conserved());
}

// Session pool sizing: default-on dynamic 4096-page segments (kv_pool_enabled=false keeps flat slots for tests);
// an explicit kv_pool_pages alone is one fixed segment; otherwise the host headroom sets the cap.
static void TestSessionPoolPlan() {
  const auto geom = ComputeDsv41PagedKvGeometry(MakeFlashConfig(), true);
  crucible::ffi::SessionConfig sc;
  CHECK(crucible::ffi::deepseekv41::UseDsv41UnifiedKv(sc));
  sc.kv_pool_enabled = false;
  CHECK(!crucible::ffi::deepseekv41::UseDsv41UnifiedKv(sc));
  sc.kv_pool_pages = 512;
  CHECK(crucible::ffi::deepseekv41::UseDsv41UnifiedKv(sc));
  auto o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8,
                                                               100ULL << 30);
  CHECK(o.pages_per_segment == 512u && o.min_segments == 1u && o.max_segments == 1u && o.max_slots == 2u);
  // Default config (no --kv-* flags) plans 4096-page dynamic segments starting at min_segments=2.
  sc = {};
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 4, true, KvPrecisionTier::kNativeFp4Fp8,
                                                          100ULL << 30);
  CHECK(o.pages_per_segment == 4096u && o.min_segments == 2u && o.initial_segments == 2u && o.max_segments >= 2u);
  sc = {};
  sc.kv_pages_per_segment = 4096;
  sc.host_reserve_mib = 8192;
  const uint64_t seg = geom.SegmentAllocBytes(4096);
  const uint64_t fixed =
      2 * (uint64_t(geom.fixed_slot_bytes) + uint64_t(geom.rollback_bytes) + geom.page_payload_bytes) +
      geom.page_payload_bytes;
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8,
                                                          (8192ULL << 20) + fixed + 10 * seg + seg / 2, "id");
  CHECK(o.pages_per_segment == 4096u && o.max_segments == 10u && o.min_segments == 2u && o.initial_segments == 2u);
  CHECK(o.spill_identity == "id" && o.tier == KvPrecisionTier::kNativeFp4Fp8 && o.mtp_enabled);
  // DSV41-2: cache_mib == 0 keeps cache_budget_bytes == 0 (matching Rust memory_fit.rs), and zero headroom
  // without pool_pages_only must fail closed with CRUCIBLE_E_REFUSED instead of silently clamping to 1 segment.
  CHECK(o.cache_budget_bytes == 0u);
  bool zero_headroom_refused = false;
  try {
    (void)crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8, 0);
  } catch (const Failure& f) {
    zero_headroom_refused = (f.Status() == CRUCIBLE_E_REFUSED);
  }
  CHECK(zero_headroom_refused);
  // Explicit cache_mib must be deducted from host_headroom before computing fit_segs, and refuse when fit_segs == 0.
  {
    crucible::ffi::SessionConfig sc_cache;
    sc_cache.kv_pages_per_segment = 4096;
    sc_cache.host_reserve_mib = 8192;
    sc_cache.cache_mib = 2048;
    const uint64_t cache_bytes = uint64_t(sc_cache.cache_mib) << 20;
    const uint64_t avail_with_cache = (8192ULL << 20) + fixed + cache_bytes + 4 * seg + seg / 2;
    auto o_cache = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(
        sc_cache, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8, avail_with_cache);
    CHECK(o_cache.cache_budget_bytes == cache_bytes);
    CHECK(o_cache.max_segments == 4u);
    bool cache_exhausted_refused = false;
    try {
      (void)crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(
          sc_cache, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8, (8192ULL << 20) + fixed + cache_bytes + seg / 2);
    } catch (const Failure& f) {
      cache_exhausted_refused = (f.Status() == CRUCIBLE_E_REFUSED);
    }
    CHECK(cache_exhausted_refused);
    // pool_pages_only (explicit kv_pool_pages without kv_pages_per_segment) still permits 1 fixed segment.
    crucible::ffi::SessionConfig sc_pool;
    sc_pool.kv_pool_pages = 512;
    auto o_pool = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(
        sc_pool, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8, 0);
    CHECK(o_pool.max_segments == 1u && o_pool.min_segments == 1u && o_pool.cache_budget_bytes == 0u);
  }
  sc.kv_pages_per_segment = 3000;
  sc.kv_min_segments = 3;
  sc.kv_max_segments = 5;
  sc.state_dir = "/x";
  bool min_refused = false;
  try {
    (void)crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 1, false, KvPrecisionTier::kBf16, 0);
  } catch (const Failure& f) {
    min_refused = (f.Status() == CRUCIBLE_E_REFUSED);
  }
  CHECK(min_refused);
  const auto geom_bf16 = ComputeDsv41PagedKvGeometry(MakeFlashConfig(), false, KvPrecisionTier::kBf16);
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom_bf16, 1, false, KvPrecisionTier::kBf16,
                                                          100ULL << 30);
  CHECK(o.pages_per_segment == 2048u && o.min_segments == 3u && o.max_segments == 5u && o.state_dir == "/x");
  CHECK(IsValidDsv41PagesPerSegment(o.pages_per_segment));
}

// Minimal synthetic config.json on disk for DeepseekV41HostServe CLI/event tests.
static fs::path WriteTinyServeConfig(const std::string& tag) {
  const fs::path dir = fs::current_path() / ("dsv41-serve-cfg-" + tag + "-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::ofstream f(dir / "config.json");
  f << R"({
    "model_type": "deepseek_v41",
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 2,
    "max_position_embeddings": 1024,
    "sliding_window": 6,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 16,
    "v_head_dim": 16,
    "index_head_dim": 32,
    "index_n_heads": 2,
    "compress_ratios": [0, 0, 2, 2, 1, 1],
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 4, 5],
    "engram_layer_ids": [1],
    "engram_num_embeddings": [1000],
    "engram_compressed_vocab_size": 64,
    "bos_token_id": 1,
    "eos_token_id": 2
  })";
  return dir;
}

// H2: ReleaseSequence spill path must read fresh thermal state (not stale CheapClock temp).
static void TestH2_ReleaseSequenceFreshThermalAndStaleSampler() {
  const auto tiny = MakeTinyConfig();
  // Case 1: temp starts at 55 C at OpenSequence, rises to 76 C before ReleaseSequence without TickMaintenance.
  {
    const fs::path spill_dir = fs::current_path() / ("dsv41-h2-hot-" + std::to_string(::getpid()));
    fs::remove_all(spill_dir);
    {
      FakePagedStorage storage(tiny, false, 4, 1, 1, 4);
      auto opts = Opts(4, 1, 1, 1);
      opts.state_dir = spill_dir.string();
      opts.state_disk_gib = 1;
      opts.state_disk_max_temp_c = 73;
      opts.state_disk_write_gib_per_day = 10;
      Dsv41PagedKvManager mgr(tiny, storage, opts);
      mgr.SetNvmeTempOverrideForTest(55.0);

      const auto p1 = Seq(128, 101);
      auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", true);
      CHECK(r1.admitted);
      mgr.MarkWrittenTokens(1, 128);
      mgr.CanonicalizeCompletedBlocks(0, 1, 2);
      mgr.ReleaseSequence(0, 1, true);
      CHECK(mgr.Pool().Counts().cold_cached_pages == 2u);

      // Fill remaining 2 pages so free_pages == 0 (< low_water) when seq 2 releases.
      const auto p2 = Seq(128, 202);
      auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", true);
      CHECK(r2.admitted);
      mgr.MarkWrittenTokens(2, 128);
      mgr.CanonicalizeCompletedBlocks(1, 2, 2);

      // Advance NVMe temperature directly in the thermal reader (no OpenSequence/TickMaintenance).
      mgr.ThermalReaderForTest().SetOverride(76.0);
      mgr.ReleaseSequence(1, 2, true);
      mgr.FlushSpills();
      CHECK(mgr.Pool().GetSpillBudget().Stats().drop_thermal > 0u);
      CHECK(mgr.Pool().Stats().spills_enqueued == 0u);
      CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 0u);
    }
    fs::remove_all(spill_dir);
  }
  // Case 2: stale thermal sampler (> max_age) fails closed (+inf -> DropThermal, zero disk writes).
  {
    const fs::path spill_dir = fs::current_path() / ("dsv41-h2-stale-" + std::to_string(::getpid()));
    fs::remove_all(spill_dir);
    {
      FakePagedStorage storage(tiny, false, 4, 1, 1, 4);
      auto opts = Opts(4, 1, 1, 1);
      opts.state_dir = spill_dir.string();
      opts.state_disk_gib = 1;
      opts.state_disk_max_temp_c = 73;
      opts.state_disk_write_gib_per_day = 10;
      Dsv41PagedKvManager mgr(tiny, storage, opts);
      mgr.SetNvmeTempOverrideForTest(55.0);

      const auto p1 = Seq(128, 103);
      CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", true).admitted);
      mgr.MarkWrittenTokens(1, 128);
      mgr.CanonicalizeCompletedBlocks(0, 1, 2);
      mgr.ReleaseSequence(0, 1, true);

      const auto p2 = Seq(128, 204);
      CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", true).admitted);
      mgr.MarkWrittenTokens(2, 128);
      mgr.CanonicalizeCompletedBlocks(1, 2, 2);

      // The test directory may be on tmpfs, where the nominal temperature never expires.
      mgr.ThermalReaderForTest().StopSampler();
      mgr.ThermalReaderForTest().SetHwmonRootForTest(spill_dir / "empty-hwmon");
      mgr.ThermalReaderForTest().RefreshNow();
      mgr.ThermalReaderForTest().SetOverride(std::nullopt);
      mgr.ThermalReaderForTest().SetMaxReadingAgeForTest(std::chrono::milliseconds(0));
      usleep(2000);
      mgr.ReleaseSequence(1, 2, true);
      mgr.FlushSpills();
      CHECK(mgr.Pool().GetSpillBudget().Stats().drop_thermal > 0u);
      CHECK(mgr.Pool().Stats().spills_enqueued == 0u);
      CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 0u);
    }
    fs::remove_all(spill_dir);
  }
}

// H3 + L1: Serve EmitEvents emits {"event":"paused",...} for kEventPaused and never sets pool_limit on stop.
static void TestH3AndL1_ServeEventsPausedAndStopPoolLimit() {
  struct StubSession final : public DeepseekV41Session {
    SessionInfo Info() const override { return {2, 1024, 1, 1}; }
    bool Poisoned() const override { return false; }
    bool HasVisionLoaded() const noexcept override { return false; }
    uint64_t VisionImagesEncoded() const noexcept override { return 0; }
    bool UsesUnifiedKv() const noexcept override { return true; }
    void SetEngramTokenMap(std::vector<int>) override {}
    Events Open(uint64_t id, const OpenRequest&) override {
      Event ev;
      ev.kind = CRUCIBLE_EVENT_OPENED;
      ev.request_id = id;
      ev.slot_generation = id;
      ev.slot_context = 1024;
      return {ev};
    }
    Events OpenWithImages(uint64_t id, const OpenRequest& r, std::vector<Dsv41ImageInput>) override {
      return Open(id, r);
    }
    Events PrefillChunk(uint64_t id, size_t& cursor) override {
      cursor = 1;
      Event ev;
      ev.kind = CRUCIBLE_EVENT_TOKEN;
      ev.request_id = id;
      ev.slot_generation = id;
      ev.token = 5;
      return {ev};
    }
    Events Step(const std::vector<uint64_t>& ids) override {
      Events out;
      if (ids.size() == 2u) {
        Event p;
        p.kind = kEventPaused;
        p.request_id = ids[1];
        p.slot_generation = ids[1];
        p.message = "kv_pool_lifo";
        out.push_back(std::move(p));
        Event t;
        t.kind = CRUCIBLE_EVENT_TOKEN;
        t.request_id = ids[0];
        t.slot_generation = ids[0];
        t.token = 2;
        out.push_back(std::move(t));
        // L1: stopped=true with pool_limit=true must emit finish_reason="stop" WITHOUT pool_limit=true.
        Event d;
        d.kind = CRUCIBLE_EVENT_DONE;
        d.request_id = ids[0];
        d.slot_generation = ids[0];
        d.stopped = true;
        d.pool_limit = true;
        d.prompt_tokens = 1;
        d.completion_tokens = 2;
        d.slot_context = 1024;
        out.push_back(std::move(d));
      }
      return out;
    }
    Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
    Events SpecStep(uint64_t id) override { return Step({id}); }
    void Settle() override {}
    void Close(uint64_t) override {}
  };
  struct StubEngine final : public EngineBackend {
    EngineInfo Info() const override { return {256, 1024, 64, 2, 6, 64, false, false, false}; }
    std::unique_ptr<SessionBackend> CreateSession(const SessionConfig&) override {
      return std::make_unique<StubSession>();
    }
    void CopyLogits(int, int, float*) override {}
    int LogitRows() const override { return 0; }
  };

  const fs::path cfg_dir = WriteTinyServeConfig("h3l1");
  std::vector<std::string> lines;
  ServeConfig sc;
  sc.checkpoint = cfg_dir.string();
  sc.args = {"--ctx", "1024", "--streams", "2", "--kv-pages-per-segment", "2", "--kv-min-segments", "1",
             "--kv-max-segments", "1"};
  DeepseekV41HostServe srv(
      sc, [&](std::string_view l) { lines.emplace_back(l); },
      [](const LoadConfig&, bool) { return std::make_unique<StubEngine>(); });
  (void)srv.Command(R"({"op":"open","request_id":1,"request":{"ids":[3],"max_tokens":4}})");
  (void)srv.Command(R"({"op":"open","request_id":2,"request":{"ids":[4],"max_tokens":4}})");
  const size_t before_step = lines.size();
  (void)srv.Command(R"({"op":"step","request_ids":[1,2]})");
  bool saw_paused = false;
  bool saw_error = false;
  bool saw_done_stop = false;
  bool saw_done_pool_limit = false;
  for (size_t i = before_step; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"paused")") != std::string::npos &&
        lines[i].find(R"("request_id":2)") != std::string::npos &&
        lines[i].find(R"("reason":"kv_pool_lifo")") != std::string::npos) {
      saw_paused = true;
    }
    if (lines[i].find(R"("event":"error")") != std::string::npos) saw_error = true;
    if (lines[i].find(R"("event":"done")") != std::string::npos) {
      if (lines[i].find(R"("finish_reason":"stop")") != std::string::npos) saw_done_stop = true;
      if (lines[i].find(R"("pool_limit":true)") != std::string::npos) saw_done_pool_limit = true;
    }
  }
  CHECK(saw_paused);
  CHECK(!saw_error);
  CHECK(saw_done_stop);
  CHECK(!saw_done_pool_limit);
  (void)srv.Command(R"({"op":"shutdown"})");
  CHECK(srv.Finish() == 0);
  fs::remove_all(cfg_dir);
}

// H4: Reloading an ineligible .gdp checkpoint inside OpenSequence must NOT evict a usable in-RAM
// checkpoint matched by PeekMatchTokens.
static void TestH4_ReloadPreservesMatchedInRamCheckpoint() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::current_path() / ("dsv41-h4-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);
  {
    FakePagedStorage storage(tiny, false, 16, 1, 1, 4);
    auto opts = Opts(16, 1, 1, 1, /*mtp=*/true);
    opts.state_dir = spill_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    // Cap ckpt_store_ at its minimum of 4 entries so reloading 1 .gdp evicts the LRU front.
    opts.cache_budget_bytes = 1;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);

    // Seq 1: 128 tokens (2 blocks). Block 0 has an MTP-valid checkpoint; block 1 has an MTP-invalid one.
    const auto p = Seq(128, 55);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p, kNoImages, true, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, std::span<const int>(p).first(64), kNoImages,
                                Coherent(64, /*mtp=*/true), false));
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p, kNoImages, Coherent(128, /*mtp=*/false), false));
    mgr.ReleaseSequence(0, 1, true);

    // Spill ONLY the leaf (block 1, with MTP-invalid checkpoint) to SSD. Block 0 stays in RAM!
    CHECK(mgr.SpillColdPages(1) == 1u);
    mgr.FlushSpills();
    CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 1u);

    // Fill the remaining 3 slots of ckpt_store_ (cap == 4) so block 0's checkpoint sits at LRU front.
    for (int k = 0; k < 3; ++k) {
      const auto u = Seq(64, 100 + k);
      const uint64_t sid = uint64_t(10 + k);
      auto ru = mgr.OpenSequence(1, sid, sid, kLocalTenant, "", u, kNoImages, false, "auto", true);
      CHECK(ru.admitted);
      mgr.MarkWrittenTokens(sid, 64);
      mgr.CanonicalizeCompletedBlocks(1, sid, 1);
      CHECK(mgr.CaptureCheckpoint(1, sid, ru.effective_tenant, u, kNoImages, Coherent(64, false), false));
      mgr.ReleaseSequence(1, sid, true);
    }
    CHECK(mgr.CheckpointStoreSizeForTest() == 4u);

    // Prompt Q = p + [99] (129 tokens). Short suffix (1 < sliding_window=6) makes block 1's mtp=false
    // checkpoint ineligible for need_mtp=true, while block 0's mtp=true checkpoint IS eligible!
    auto q = p;
    q.push_back(99);
    const size_t peek = mgr.PeekMatchTokens(kLocalTenant, "", q, kNoImages, /*need_mtp=*/true);
    CHECK(peek == 64u);

    auto rq = mgr.OpenSequence(2, 99, 99, kLocalTenant, "", q, kNoImages, /*need_mtp=*/true, "auto", true);
    CHECK(rq.admitted);
    // Block 0's matched in-RAM checkpoint must survive reloading block 1's ineligible .gdp checkpoint!
    CHECK(rq.matched_tokens == 64u);
    CHECK(rq.matched_mtp_valid);
    mgr.ReleaseSequence(2, 99, false);
  }
  fs::remove_all(spill_dir);
}

// M1: Orphaned off-grid checkpoints must be pruned once their ancestor full page leaves both RAM and SSD.
static void TestM1_OrphanedOffGridCheckpointPruning() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 4, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(4, 1, 1, 1));
  const auto p1 = Seq(100, 31);  // 1 full page + 36 tail
  auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", true);
  CHECK(r1.admitted);
  mgr.MarkWrittenTokens(1, 100);
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p1, kNoImages, Coherent(100), false));
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.CachedBytes() > 0u);

  // Evict p1's cold ancestor full page by occupying all 4 pages of the pool.
  const auto p2 = Seq(256, 77);
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", false);
  CHECK(r2.admitted);
  mgr.ReleaseSequence(1, 2, false);
  mgr.TickMaintenance();
  CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
  CHECK(mgr.CachedBytes() == 0u);
}

// M2: Pool CLI validation and startup UMA/rollback/explicit min_segments headroom checks.
static void TestM2_PoolCliValidationAndStartupHeadroom() {
  const fs::path cfg_dir = WriteTinyServeConfig("m2");
  auto expect_serve_rejected = [&](std::vector<std::string> extra) {
    ServeConfig sc;
    sc.checkpoint = cfg_dir.string();
    sc.args = {"--ctx", "128", "--streams", "1"};
    sc.args.insert(sc.args.end(), extra.begin(), extra.end());
    bool rejected = false;
    try {
      DeepseekV41HostServe srv(sc, [](std::string_view) {});
    } catch (const ServeEnded& e) {
      rejected = (e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2);
    }
    CHECK(rejected);
  };
  expect_serve_rejected({"--kv-idle-shrink-seconds", "nan"});
  expect_serve_rejected({"--kv-cold-max-idle-seconds", "nan"});
  // The age limit needs idle contraction.
  expect_serve_rejected({"--kv-idle-shrink-seconds", "0", "--kv-cold-max-idle-seconds", "600"});
  // Reject --kv-min-segments > --kv-max-segments.
  expect_serve_rejected({"--kv-pages-per-segment", "4", "--kv-min-segments", "4", "--kv-max-segments", "2"});
  expect_serve_rejected({"--kv-min-segments", "4", "--kv-max-segments", "2"});
  // Reject --kv-pool-pages combined with --kv-min-segments or --kv-max-segments (R2-L1).
  expect_serve_rejected({"--kv-pool-pages", "4", "--kv-min-segments", "1"});
  expect_serve_rejected({"--kv-pool-pages", "4", "--kv-max-segments", "2"});
  // Reject passing both --kv-pool-pages and --kv-pages-per-segment.
  expect_serve_rejected({"--kv-pool-pages", "4", "--kv-pages-per-segment", "4"});
  // With unified paged KV default-on, --kv-min-segments / --kv-max-segments alone override the default 4096-page pool.
  {
    ServeConfig sc_ok;
    sc_ok.checkpoint = cfg_dir.string();
    sc_ok.args = {"--ctx", "128", "--streams", "1", "--kv-min-segments", "1", "--kv-max-segments", "4",
                  "--kv-idle-shrink-seconds", "0.5", "--kv-cold-max-idle-seconds", "600"};
    DeepseekV41HostServe srv_ok(sc_ok, [](std::string_view) {});
    (void)srv_ok.Command(R"({"op":"shutdown"})");
    CHECK(srv_ok.Finish() == 0);
  }
  fs::remove_all(cfg_dir);

  // Rollback bytes must be accounted for in startup headroom.
  const auto geom = ComputeDsv41PagedKvGeometry(MakeFlashConfig(), /*include_mtp=*/true);
  CHECK(geom.rollback_bytes > 0u);
  const uint64_t seg = geom.SegmentAllocBytes(4096);
  const uint64_t reserve = 8192ULL << 20;
  const uint64_t n_slots = 4;
  const uint64_t fixed_no_rb = n_slots * (uint64_t(geom.fixed_slot_bytes) + geom.page_payload_bytes) +
                               geom.page_payload_bytes;
  // Give enough headroom for 3 segments without rollback_bytes, but only 2 segments once n_slots*rollback_bytes counts.
  const uint64_t avail_tight = reserve + fixed_no_rb + 3 * seg;
  SessionConfig sc;
  sc.kv_pages_per_segment = 4096;
  sc.host_reserve_mib = 8192;
  auto o = PlanDsv41PagedKvOptions(sc, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8, avail_tight);
  CHECK(o.max_segments == 2u);

  // Explicit --kv-min-segments exceeding available headroom must fail closed.
  sc.kv_min_segments = 4;
  sc.kv_max_segments = 8;
  bool refused = false;
  try {
    (void)PlanDsv41PagedKvOptions(sc, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8, avail_tight);
  } catch (const Failure& f) {
    refused = (f.Status() == CRUCIBLE_E_REFUSED);
  }
  CHECK(refused);

  // GPU GTT+VRAM headroom (HostPressureReader::ProbeDrm) constrains segments even when host RAM is huge.
  sc = {};
  sc.kv_pages_per_segment = 4096;
  sc.host_reserve_mib = 8192;
  const uint64_t fixed_with_rb = fixed_no_rb + n_slots * uint64_t(geom.rollback_bytes);
  crucible::nemochonk::GpuMemCounters gpu;
  gpu.gtt_total = reserve + fixed_with_rb + 5 * seg;
  gpu.gtt_used = 3 * seg;  // Leaves room for exactly 2 segments above reserve + fixed_with_rb.
  auto o_gpu = PlanDsv41PagedKvOptions(sc, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8,
                                       100ULL << 30, "", gpu);
  CHECK(o_gpu.max_segments == 2u);
  // Explicit --kv-min-segments exceeding GPU GTT headroom must also fail closed.
  sc.kv_min_segments = 3;
  sc.kv_max_segments = 5;
  bool gpu_refused = false;
  try {
    (void)PlanDsv41PagedKvOptions(sc, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8,
                                  100ULL << 30, "", gpu);
  } catch (const Failure& f) {
    gpu_refused = (f.Status() == CRUCIBLE_E_REFUSED);
  }
  CHECK(gpu_refused);

  // Configured expert store arena reduces host UMA headroom when DRM counters are absent.
  sc = {};
  sc.kv_pages_per_segment = 4096;
  sc.host_reserve_mib = 8192;
  const uint64_t expert_arena = 2 * seg;
  const uint64_t avail_for_5 = reserve + fixed_with_rb + 5 * seg;
  auto o_exp = PlanDsv41PagedKvOptions(sc, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8,
                                       avail_for_5, "", std::nullopt, expert_arena);
  CHECK(o_exp.max_segments == 3u);

  // R2-H1: When DRM counters are present, hipMalloc'd expert_arena_bytes is ALREADY reflected in
  // gtt_used and bare-metal MemAvailable, so PlanDsv41PagedKvOptions must not double-subtract it.
  {
    SessionConfig sc_r2;
    sc_r2.kv_pages_per_segment = 4096;
    sc_r2.kv_min_segments = 1;
    sc_r2.host_reserve_mib = 8192;
    const uint64_t host_40g = 40ULL << 30;
    const uint64_t arena_48g = 48ULL << 30;
    crucible::nemochonk::GpuMemCounters gpu_40g_free;
    gpu_40g_free.gtt_total = 128ULL << 30;
    gpu_40g_free.gtt_used = 88ULL << 30;  // 40 GiB free in GTT (already includes 48 GiB arena)
    bool r2_ok = false;
    uint32_t r2_max = 0;
    try {
      auto o_r2 = PlanDsv41PagedKvOptions(sc_r2, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8,
                                          host_40g, "", gpu_40g_free, arena_48g);
      r2_ok = (o_r2.min_segments == 1u);
      r2_max = o_r2.max_segments;
    } catch (const Failure&) {
      r2_ok = false;
    }
    // ~31.9 GiB headroom above 8 GiB reserve -> ~146 segments at 222.5 MiB each (must not collapse to 0).
    CHECK(r2_ok && r2_max > 100u);

    // Without DRM counters, expert_arena_bytes is still conservatively deducted from host_avail_bytes.
    bool no_drm_refused = false;
    try {
      (void)PlanDsv41PagedKvOptions(sc_r2, geom, int(n_slots), true, KvPrecisionTier::kNativeFp4Fp8,
                                    host_40g, "", std::nullopt, arena_48g);
    } catch (const Failure& f) {
      no_drm_refused = (f.Status() == CRUCIBLE_E_REFUSED);
    }
    CHECK(no_drm_refused);
  }
}

// R2-M1: Releasing an opened sequence with keep_in_cache=true (e.g. after StageDsv41MissedImages throws)
// preserves pre-existing matched prefix pages in ColdCached while freeing unwritten private pages.
static void TestR2_M1_ReleaseKeepInCachePreservesMatchedPrefix() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1));
  const auto p64 = Seq(64, 91);
  auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p64, kNoImages, false, "auto", true);
  CHECK(r1.admitted);
  mgr.MarkWrittenTokens(1, 64);
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p64, kNoImages, Coherent(64), false));
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 1u);

  // Seq 2 matches block 0 (64 tokens) and allocates 1 unwritten private page for tokens 64..127.
  auto p128 = p64;
  const auto tail = Seq(64, 92);
  p128.insert(p128.end(), tail.begin(), tail.end());
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p128, kNoImages, false, "auto", true);
  CHECK(r2.admitted && r2.matched_tokens == 64u);
  CHECK(mgr.Pool().Counts().active_unique_pages == 2u);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);

  // Abort open with keep_in_cache=true: matched block 0 returns to ColdCached, unwritten private page frees.
  mgr.ReleaseSequence(1, 2, /*keep_in_cache=*/true);
  CHECK(mgr.Pool().Counts().active_unique_pages == 0u);
  CHECK(mgr.Pool().Counts().cold_cached_pages == 1u);
  CHECK(mgr.Pool().Counts().free_pages == 7u);
  CHECK(mgr.Pool().Counts().Conserved());
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", p128, kNoImages, false) == 64u);
}

// M3: OpenSequence must still reload spilled prefix pages when free==0 && cold==0 but CanExpandSegment() is true.
static void TestM3_ReloadSpilledPrefixWhenCanExpand() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::current_path() / ("dsv41-m3-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);
  {
    FakePagedStorage storage(tiny, false, 2, 1, 3, 4);
    auto opts = Opts(2, 1, 1, 3);
    opts.state_dir = spill_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    // Seq 1 writes 128 tokens (2 pages) and spills them to SSD.
    const auto p1 = Seq(128, 61);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p1, kNoImages, Coherent(128), false));
    mgr.ReleaseSequence(0, 1, true);
    CHECK(mgr.SpillColdPages(2) == 2u);
    mgr.FlushSpills();
    CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 2u);

    // Fill both pages of segment 0 with active seq 2 while host pressure prevents expansion so
    // free_pages == 0 and cold_cached_pages == 0; then restore headroom so CanExpandSegment() succeeds on seq 3.
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{0, 0.1, true});
    mgr.TickMaintenance();  // Retire the empty expansion under pressure, even with the idle timer disabled.
    const auto p2 = Seq(128, 62);
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.Pool().AllocatedSegments() == 1u);
    CHECK(mgr.Pool().Counts().free_pages == 0u);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    CHECK(mgr.Pool().CanExpandSegment());
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    // Open seq 3 matching p1 + [88]: must expand a segment, reload p1 from SSD, and hit 128 tokens!
    auto p3 = p1;
    p3.push_back(88);
    auto r3 = mgr.OpenSequence(2, 3, 3, kLocalTenant, "", p3, kNoImages, false, "auto", true);
    CHECK(r3.admitted);
    CHECK(r3.matched_tokens == 128u);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(2, 3, false);
  }
  fs::remove_all(spill_dir);
}

// L2: Overflow-segment bounds check in EncodeDsv41GpuPageId.
static void TestL2_OverflowSegmentBounds() {
  CHECK(EncodeDsv41GpuPageId(int32_t(kDsv41KvMaxSegments * 4096u), 4096u) == -1);
  CHECK(EncodeDsv41GpuPageId(int32_t(kDsv41KvMaxSegments * 1u), 1u) == -1);
  CHECK(EncodeDsv41GpuPageId(int32_t((kDsv41KvMaxSegments - 1u) * 4096u + 4095u), 4096u) ==
        int32_t(((kDsv41KvMaxSegments - 1u) << kDsv41KvSegShift) | 4095u));
}

// L3: ShrinkTailSegmentNow must preserve is_protected on spilled cold pages and checkpoints.
static void TestL3_ShrinkTailPreservesProtectedFlag() {
  const auto tiny = MakeTinyConfig();
  const fs::path spill_dir = fs::current_path() / ("dsv41-l3-" + std::to_string(::getpid()));
  fs::remove_all(spill_dir);
  {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    auto opts = Opts(4, 2, 1, 2);
    opts.idle_shrink_seconds = 3600.0;
    opts.state_dir = spill_dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_max_temp_c = 73;
    opts.state_disk_write_gib_per_day = 10;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(45.0);
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    // Fill segment 0 (4 pages) with active seq 0 so seq 1's 2 pages land on tail segment 1, leaving 2 free pages.
    const auto p0 = Seq(256, 70);
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p0, kNoImages, false, "auto", false).admitted);

    const auto p1 = Seq(128, 71);
    auto r1 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p1, kNoImages, false, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(2, 128);
    mgr.CanonicalizeCompletedBlocks(1, 2, 2);
    CHECK(mgr.CaptureCheckpoint(1, 2, r1.effective_tenant, p1, kNoImages, Coherent(128), false));
    mgr.ReleaseSequence(1, 2, true);

    // Block eager writes so the shrink alone must persist the protected page and checkpoint.
    mgr.SetNvmeTempOverrideForTest(75);
    // Hit p1 once so its 2 cold pages on tail segment 1 promote to the protected tier.
    auto p1_hit = p1;
    p1_hit.push_back(42);
    auto r1b = mgr.OpenSequence(1, 3, 3, kLocalTenant, "", p1_hit, kNoImages, false, "auto", true);
    CHECK(r1b.admitted && r1b.matched_tokens == 128u);
    mgr.ReleaseSequence(1, 3, true);
    mgr.ReleaseSequence(0, 1, false);
    const auto [prob, prot] = mgr.Pool().ColdTierPageCounts();
    CHECK(prot >= 2u);
    mgr.SpillStore()->Flush();
    CHECK(mgr.SpillStore()->DiskFileCount() == 0);
    mgr.SetNvmeTempOverrideForTest(45);
    (void)mgr.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
    mgr.FlushSpills();

    int kvp_checked = 0;
    int gdp_checked = 0;
    for (const auto& entry : fs::recursive_directory_iterator(spill_dir)) {
      if (!entry.is_regular_file()) continue;
      const auto ext = entry.path().extension();
      if (ext != ".kvp" && ext != ".gdp") continue;
      std::ifstream f(entry.path(), std::ios::binary);
      uint8_t hdr[16]{};
      f.read(reinterpret_cast<char*>(hdr), 16);
      CHECK(f.gcount() == 16);
      // Byte 12 holds little-endian flags u32; bit 0 is kFlagProtected.
      CHECK((hdr[12] & 1u) != 0u);
      if (ext == ".kvp") ++kvp_checked;
      if (ext == ".gdp") ++gdp_checked;
    }
    CHECK(kvp_checked >= 1);
    CHECK(gdp_checked >= 1);
  }
  fs::remove_all(spill_dir);
}

// H1: Routed thinking (think_moe_top_k > 0) must not canonicalize decode blocks into the shared prefix tree.
static void TestH1_RoutedThinkingDoesNotCanonicalizeDecodeBlocks() {
  CHECK(Dsv41CanCanonicalizeDecode("auto", 0));
  CHECK(!Dsv41CanCanonicalizeDecode("bypass", 0));
  CHECK(!Dsv41CanCanonicalizeDecode("auto", 4));
  CHECK(Dsv41CloseCanonicalizeBlocks(128, 64, 0) == 2u);
  CHECK(Dsv41CloseCanonicalizeBlocks(128, 64, 4) == 1u);
  CHECK(Dsv41CloseCanonicalizeBlocks(64, 128, 4) == 1u);

  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1));
  const auto prompt = Seq(64, 13);
  const auto decoded = Seq(64, 29);
  auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", prompt, kNoImages, false, "auto", true);
  CHECK(r1.admitted);
  mgr.MarkWrittenTokens(1, prompt.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, prompt.size() / kKvPageTokens);
  // Decode 64 tokens under think_moe_top_k = 4: can_canonicalize must be false.
  CHECK(mgr.CommitDecodeTokens(0, 1, decoded, Dsv41CanCanonicalizeDecode("auto", /*think_moe_top_k=*/4),
                               /*allow_preempt=*/false, [](uint64_t) {}) == Dsv41PagedKvManager::CommitOutcome::Ok);
  // Close under think_moe_top_k = 4 caps canonicalization to prompt blocks (block 0 only).
  mgr.CanonicalizeCompletedBlocks(0, 1, Dsv41CloseCanonicalizeBlocks(128, prompt.size(), /*think_moe_top_k=*/4));
  mgr.ReleaseSequence(0, 1, true);

  // Only prompt block 0 is cached in the prefix tree; decode block 1 was NOT canonicalized.
  CHECK(mgr.Pool().Counts().cold_cached_pages == 1u);
  std::vector<int> full = prompt;
  full.insert(full.end(), decoded.begin(), decoded.end());
  const PrefixPlan plan = mgr.Pool().PlanPrefix(r1.effective_tenant, full, {});
  CHECK(plan.matched_nodes.size() == 1u);
}

// H3: With 2 active streams on a 2-page pool (max_segments=1), the newer sequence is LIFO-paused so the
// older sequence completes instead of failing with SingleSessionCeiling / pool_limit.
static void TestH3_TwoStreamTwoPagePoolLifoPause() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 2, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(2, 1, 1, 1));
  const auto p1 = Seq(64, 41);
  const auto p2 = Seq(64, 42);
  CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", false).admitted);
  CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", false).admitted);
  CHECK(mgr.Pool().Counts().free_pages == 0u);

  std::vector<uint64_t> paused;
  // Pre-step reservation for older seq 1 LIFO-pauses newer seq 2 before forward runs.
  const auto cap = mgr.EnsureCapacityForStep(
      1, 1, /*allow_preempt=*/true,
      [&](uint64_t victim) {
        paused.push_back(victim);
        mgr.PauseSequence(1, victim, /*keep_in_cache=*/true);
      },
      /*extra_reserved_pages=*/0);
  CHECK(cap == Dsv41PagedKvManager::CommitOutcome::Ok);
  CHECK(paused.size() == 1u && paused[0] == 2u);
  CHECK(mgr.Pool().ActiveSequenceCount() == 1u);

  // Older seq 1 now commits all 64 decoded tokens cleanly without hitting pool_limit.
  const auto dec = Seq(64, 43);
  CHECK(mgr.CommitDecodeTokens(0, 1, dec, true, /*allow_preempt=*/true, [](uint64_t) {}) ==
        Dsv41PagedKvManager::CommitOutcome::Ok);
  CHECK(mgr.WrittenTokens(1) == 128u);
  mgr.ReleaseSequence(0, 1, false);
  CHECK(mgr.Pool().Counts().Conserved());
}

// H4: StageDsv41MissedImages stages [actual_matched, planned_restored) and fails cleanly on invalid files.
static void TestH4_StageMissedImagesRange() {
  const fs::path img_dir = fs::temp_directory_path() / ("dsv41-h4-img-" + std::to_string(::getpid()));
  fs::remove_all(img_dir);
  fs::create_directories(img_dir);
  const DeepseekV41VisionGeometry vg = kDeepseekV41TinyVision;
  auto write_rgb = [&](const std::string& name, uint8_t fill) -> Dsv41ImageInput {
    const fs::path p = img_dir / name;
    Dsv41ImageInput img;
    img.height = 32;
    img.width = 32;
    img.path = p.string();
    std::vector<uint8_t> raw(img.Bytes(), fill);
    {
      std::ofstream f(p, std::ios::binary);
      f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    img.digest = ComputeDsv41ImageDigest(img.height, img.width, raw.data(), raw.size());
    return img;
  };

  Dsv41ImageInput img0 = write_rgb("img0.rgb", 0x11);
  img0.offset = 10;  // Inside [0, 64): skipped when planned_restored == 64.
  Dsv41ImageInput img1 = write_rgb("img1.rgb", 0x22);
  img1.offset = 70;  // Past planned_restored == 64: already staged during PeekMatchTokens.
  std::vector<Dsv41ImageInput> imgs;
  imgs.push_back(img0);
  imgs.push_back(img1);

  std::vector<Dsv41StagedImage> staged(2);
  staged[1] = VerifyAndStageDsv41Image(imgs[1], true);
  CHECK(!staged[0].verified && staged[1].verified);

  // Actual match fell back from 64 -> 0: StageDsv41MissedImages must stage img0 without re-staging img1.
  StageDsv41MissedImages(imgs, vg, /*actual_matched=*/0, /*planned_restored=*/64, staged);
  CHECK(staged[0].verified && staged[0].rgb.size() == img0.Bytes() && staged[0].rgb[0] == 0x11);
  CHECK(staged[1].verified && staged[1].rgb[0] == 0x22);

  // Corrupt digest on missed image throws cleanly.
  imgs[0].digest[0] = (imgs[0].digest[0] == 'a') ? 'b' : 'a';
  std::vector<Dsv41StagedImage> bad_staged(2);
  bad_staged[1] = VerifyAndStageDsv41Image(imgs[1], true);
  bool threw = false;
  try {
    StageDsv41MissedImages(imgs, vg, /*actual_matched=*/0, /*planned_restored=*/64, bad_staged);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  fs::remove_all(img_dir);
}

// M4: Engram token map generation is a deterministic content hash, never a process-local counter.
static void TestM4_EngramTokenMapContentHash() {
  CHECK(HashDsv41EngramTokenMap({}) == 0u);
  const std::vector<int> map_a = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<int> map_b = {7, 6, 5, 4, 3, 2, 1, 0};
  const uint64_t ha1 = HashDsv41EngramTokenMap(map_a);
  const uint64_t ha2 = HashDsv41EngramTokenMap(map_a);
  const uint64_t hb = HashDsv41EngramTokenMap(map_b);
  CHECK(ha1 != 0u && hb != 0u);
  CHECK(ha1 == ha2);
  CHECK(ha1 != hb);
  // Distinct maps across restarts produce distinct policy tenants (zero --state-dir spill collision).
  const sampling::Phases empty_phases;
  const StateTenant t_default = Dsv41PolicyTenant(kLocalTenant, empty_phases, 0);
  const StateTenant t_a = Dsv41PolicyTenant(kLocalTenant, empty_phases, ha1);
  const StateTenant t_b = Dsv41PolicyTenant(kLocalTenant, empty_phases, hb);
  CHECK(t_a != t_default && t_b != t_default && t_a != t_b);
}

static void TestBackoffZeroColdAndSharedCheckpointBudget() {
  const auto tiny = MakeTinyConfig();
  // 1) Low-water expand backoff must suppress repeated probes even when cold_cached_pages == 0.
  {
    FakePagedStorage storage(tiny, false, /*pps=*/8, /*init_segs=*/1, /*max_segs=*/4, /*slots=*/4);
    Dsv41PagedKvOptions opts;
    opts.pages_per_segment = 8;  // low_water = 2
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 4;
    opts.max_slots = 4;
    opts.reserve_bytes = 8ULL << 30;
    opts.mtp_enabled = false;
    opts.spill_identity = "dsv41-backoff-zero-cold-v1";
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    int probes = 0;
    mgr.SetHostPressureProbeForTest([&]() {
      ++probes;
      return crucible::nemochonk::HostPressureSample{4ULL << 30, 0.0, true};
    });
    std::vector<int> p1(384, 11);  // 6 pages -> free=2, cold=0; 8 >= 6 + 2 -> 0 probes
    CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p1, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    CHECK(probes == 0);
    std::vector<int> p2(64, 22);  // 1 page; free=2 < 1 + 2 -> 1 probe, enters backoff; leaves free=1
    CHECK(mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, false, "auto", false).admitted);
    CHECK(mgr.Pool().Counts().cold_cached_pages == 0u);
    const int probes_after_second = probes;
    CHECK(probes_after_second == 1);
    std::vector<int> p3(64, 33);  // 1 page; free=1 >= 1, cold=0 -> must NOT re-probe during backoff
    CHECK(mgr.OpenSequence(2, 3, 3, kLocalTenant, "", p3, kNoImages, false, "bypass", false).admitted);
    CHECK(probes == probes_after_second);
    mgr.ReleaseSequence(2, 3, false);
    mgr.AdvanceTimeForTest(std::chrono::seconds(6));
    std::vector<int> p4(64, 44);
    CHECK(mgr.OpenSequence(2, 4, 4, kLocalTenant, "", p4, kNoImages, false, "bypass", false).admitted);
    CHECK(probes > probes_after_second);
    mgr.ReleaseSequence(2, 4, false);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(0, 1, false);
  }
  // 2) Combined grid + off-grid checkpoint bytes must stay within cache_budget_bytes.
  {
    FakePagedStorage storage(tiny, false, /*pps=*/64, /*init_segs=*/1, /*max_segs=*/2, /*slots=*/2);
    const auto geom = crucible::deepseekv41::ComputeDsv41PagedKvGeometry(tiny, false);
    const size_t ckpt_bytes = geom.checkpoint_bytes + 4;
    const size_t off_charge = ckpt_bytes + geom.PartialTailBytes(6) + 70 * sizeof(int) + 256;
    const size_t budget = std::max<size_t>(5 * ckpt_bytes, 3 * off_charge);
    Dsv41PagedKvOptions opts;
    opts.pages_per_segment = 64;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 2;
    opts.max_slots = 2;
    opts.cache_budget_bytes = budget;
    opts.mtp_enabled = false;
    opts.spill_identity = "dsv41-shared-budget-v1";
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    for (int i = 0; i < 6; ++i) {
      std::vector<int> g(64);
      for (int t = 0; t < 64; ++t) g[t] = 1000 * (i + 1) + t;
      auto rg = mgr.OpenSequence(0, uint64_t(10 + i), uint64_t(10 + i), kLocalTenant, "", g, kNoImages, false, "auto", false);
      CHECK(rg.admitted);
      mgr.MarkWrittenTokens(uint64_t(10 + i), g.size());
      mgr.CanonicalizeCompletedBlocks(0, uint64_t(10 + i), g.size() / 64);
      CHECK(mgr.CaptureCheckpoint(0, uint64_t(10 + i), rg.effective_tenant, g, kNoImages, Coherent(g.size()), true));
      mgr.ReleaseSequence(0, uint64_t(10 + i), true);
      std::vector<int> o(70);
      for (int t = 0; t < 70; ++t) o[t] = 20000 * (i + 1) + t;
      auto ro = mgr.OpenSequence(0, uint64_t(100 + i), uint64_t(100 + i), kLocalTenant, "", o, kNoImages, false, "auto", false);
      CHECK(ro.admitted);
      mgr.MarkWrittenTokens(uint64_t(100 + i), o.size());
      mgr.CanonicalizeCompletedBlocks(0, uint64_t(100 + i), o.size() / 64);
      CHECK(mgr.CaptureCheckpoint(0, uint64_t(100 + i), ro.effective_tenant, o, kNoImages, Coherent(o.size()), true));
      mgr.ReleaseSequence(0, uint64_t(100 + i), true);
      CHECK(mgr.HostCheckpointBytesForTest() <= budget);
    }
    CHECK(mgr.CheckpointStoreSizeForTest() >= 1u);
    CHECK(mgr.OffGridCheckpointCountForTest() >= 1u);
  }
  // 3) Astra H2 + M2 regressions: reload over many spilled blocks never exceeds cache_budget_bytes
  //    and never evicts the best matching off-grid checkpoint for the incoming prompt.
  {
    const std::string spill_dir = "/tmp/crucible-dsv41-h2m2-" + std::to_string(::getpid());
    std::filesystem::remove_all(spill_dir);
    auto cfg_m2 = tiny;
    cfg_m2.geom.sliding_window = 128;
    FakePagedStorage storage(cfg_m2, true, /*pps=*/32, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    const auto geom = crucible::deepseekv41::ComputeDsv41PagedKvGeometry(cfg_m2, true);
    const size_t ckpt_bytes = geom.checkpoint_bytes + 4;
    const size_t budget = 4 * ckpt_bytes + geom.PartialTailBytes(1) + geom.PartialTailBytes(31) + 4096;
    Dsv41PagedKvOptions opts;
    opts.pages_per_segment = 32;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.cache_budget_bytes = budget;
    opts.mtp_enabled = true;
    opts.state_dir = spill_dir;
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "dsv41-h2m2-v1";
    {
      Dsv41PagedKvManager mgr(cfg_m2, storage, opts);
      mgr.SetNvmeTempOverrideForTest(40.0);
      // Seed 10 spilled prefix blocks of a 641-token prompt -> evict to SSD -> reload progressively.
      const auto long_seq = Seq(641, 77);
      auto r_seed = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", long_seq, kNoImages, true, "auto", false);
      CHECK(r_seed.admitted);
      mgr.MarkWrittenTokens(1, long_seq.size());
      mgr.CanonicalizeCompletedBlocks(0, 1, 10);
      for (size_t b = 1; b <= 10; ++b) {
        std::span<const int> pref(long_seq.data(), b * 64);
        CHECK(mgr.CaptureCheckpoint(0, 1, r_seed.effective_tenant, pref, kNoImages, Coherent(b * 64, true), true));
      }
      mgr.ReleaseSequence(0, 1, true);
      mgr.SpillColdPages(32);
      mgr.FlushSpills();
      // Open progressively longer prefixes (1..10 blocks + 1): reloaded checkpoints MUST stay <= budget.
      for (size_t b = 1; b <= 10; ++b) {
        std::vector<int> sub(long_seq.begin(), long_seq.begin() + ptrdiff_t(b * 64 + 1));
        auto ro = mgr.OpenSequence(0, uint64_t(10 + b), uint64_t(10 + b), kLocalTenant, "", sub, kNoImages, true, "auto", true);
        CHECK(ro.admitted);
        CHECK(mgr.HostCheckpointBytesForTest() <= budget);
        mgr.ReleaseSequence(0, uint64_t(10 + b), true);
      }
      // M2: off-grid MTP-valid 65-token prefix must survive reload of an MTP-invalid block 2.
      const auto p129 = Seq(129, 300);
      auto rs = mgr.OpenSequence(0, 50, 50, kLocalTenant, "", p129, kNoImages, true, "auto", false);
      CHECK(rs.admitted);
      mgr.MarkWrittenTokens(50, 129);
      mgr.CanonicalizeCompletedBlocks(0, 50, 2);
      CHECK(mgr.CaptureCheckpoint(0, 50, rs.effective_tenant, std::span<const int>(p129.data(), 128), kNoImages,
                                  Coherent(128, false), true));
      mgr.ReleaseSequence(0, 50, true);
      mgr.SpillColdPages(32);
      mgr.FlushSpills();
      // M2 + mixed-MTP off-grid regression: cache 65 (MTP-valid) AND 95 (MTP-invalid) on p129,
      // plus distinct unrelated fillers. Reloading MTP-invalid block 2 (128) for a 129-token
      // prompt requiring MTP MUST protect the usable 65-token hit, not the unusable 95-token one!
      std::vector<int> p65(p129.begin(), p129.begin() + 65);
      auto r65 = mgr.OpenSequence(0, 51, 51, kLocalTenant, "", p65, kNoImages, true, "auto", true);
      CHECK(r65.admitted);
      mgr.MarkWrittenTokens(51, 65);
      mgr.CanonicalizeCompletedBlocks(0, 51, 1);
      CHECK(mgr.CaptureCheckpoint(0, 51, r65.effective_tenant, p65, kNoImages, Coherent(65, true), true));
      mgr.ReleaseSequence(0, 51, true);
      std::vector<int> p95(p129.begin(), p129.begin() + 95);
      auto r95 = mgr.OpenSequence(0, 52, 52, kLocalTenant, "", p95, kNoImages, true, "auto", true);
      CHECK(r95.admitted);
      mgr.MarkWrittenTokens(52, 95);
      mgr.CanonicalizeCompletedBlocks(0, 52, 1);
      CHECK(mgr.CaptureCheckpoint(0, 52, r95.effective_tenant, p95, kNoImages, Coherent(95, false), true));
      mgr.ReleaseSequence(0, 52, true);
      for (int u = 0; u < 2; ++u) {
        auto other = Seq(64, 11 + u * 31);
        auto ru = mgr.OpenSequence(0, uint64_t(60 + u), uint64_t(60 + u), kLocalTenant, "", other, kNoImages, true, "auto", false);
        CHECK(ru.admitted);
        mgr.MarkWrittenTokens(uint64_t(60 + u), 64);
        mgr.CanonicalizeCompletedBlocks(0, uint64_t(60 + u), 1);
        CHECK(mgr.CaptureCheckpoint(0, uint64_t(60 + u), ru.effective_tenant, other, kNoImages, Coherent(64, true), true));
        mgr.ReleaseSequence(0, uint64_t(60 + u), true);
      }
      auto r129 = mgr.OpenSequence(0, 99, 99, kLocalTenant, "", p129, kNoImages, true, "auto", true);
      CHECK(r129.admitted);
      CHECK(r129.matched_tokens == 65u);
      CHECK(r129.matched_mtp_valid);
      CHECK(mgr.HostCheckpointBytesForTest() <= budget);
      mgr.ReleaseSequence(0, 99, false);
    }
    std::filesystem::remove_all(spill_dir);
  }
  // 4) Astra R2 mixed-MTP grid regression: cache MTP-invalid grid checkpoints at 64 and 128 on
  //    one prefix (with sliding_window=128) plus distinct unrelated fillers. Reloading MTP-invalid
  //    block 3 (192) for a 193-token prompt requiring MTP MUST protect 64 (the only checkpoint
  //    that leaves >= 128 suffix tokens to rebuild the MTP window), not 128.
  {
    const std::string spill_dir = "/tmp/crucible-dsv41-r2grid-" + std::to_string(::getpid());
    std::filesystem::remove_all(spill_dir);
    auto cfg_sw = tiny;
    cfg_sw.geom.sliding_window = 128;
    FakePagedStorage storage(cfg_sw, true, /*pps=*/32, /*init_segs=*/1, /*max_segs=*/1, /*slots=*/2);
    const auto geom = crucible::deepseekv41::ComputeDsv41PagedKvGeometry(cfg_sw, true);
    const size_t ckpt_bytes = geom.checkpoint_bytes + 4;
    const size_t budget = 4 * ckpt_bytes;
    Dsv41PagedKvOptions opts;
    opts.pages_per_segment = 32;
    opts.min_segments = 1;
    opts.initial_segments = 1;
    opts.max_segments = 1;
    opts.max_slots = 2;
    opts.cache_budget_bytes = budget;
    opts.mtp_enabled = true;
    opts.state_dir = spill_dir;
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.spill_identity = "dsv41-r2grid-v1";
    {
      Dsv41PagedKvManager mgr(cfg_sw, storage, opts);
      mgr.SetNvmeTempOverrideForTest(40.0);
      const auto p193 = Seq(193, 53);
      auto rs = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", p193, kNoImages, true, "auto", false);
      CHECK(rs.admitted);
      mgr.MarkWrittenTokens(1, 193);
      mgr.CanonicalizeCompletedBlocks(0, 1, 3);
      CHECK(mgr.CaptureCheckpoint(0, 1, rs.effective_tenant, std::span<const int>(p193.data(), 192), kNoImages,
                                  Coherent(192, false), true));
      mgr.ReleaseSequence(0, 1, true);
      mgr.SpillColdPages(32);
      mgr.FlushSpills();
      // Cache MTP-invalid checkpoints at 64 and 128 on the same prefix + 2 distinct unrelated 64s.
      std::vector<int> p129_pre(p193.begin(), p193.begin() + 129);
      auto r12 = mgr.OpenSequence(0, 2, 2, kLocalTenant, "", p129_pre, kNoImages, true, "auto", true);
      CHECK(r12.admitted);
      mgr.MarkWrittenTokens(2, 129);
      mgr.CanonicalizeCompletedBlocks(0, 2, 2);
      CHECK(mgr.CaptureCheckpoint(0, 2, r12.effective_tenant, std::span<const int>(p193.data(), 64), kNoImages,
                                  Coherent(64, false), true));
      CHECK(mgr.CaptureCheckpoint(0, 2, r12.effective_tenant, std::span<const int>(p193.data(), 128), kNoImages,
                                  Coherent(128, false), true));
      mgr.ReleaseSequence(0, 2, true);
      for (int u = 0; u < 2; ++u) {
        auto other = Seq(64, 19 + u * 37);
        auto ru = mgr.OpenSequence(0, uint64_t(10 + u), uint64_t(10 + u), kLocalTenant, "", other, kNoImages, true, "auto", false);
        CHECK(ru.admitted);
        mgr.MarkWrittenTokens(uint64_t(10 + u), 64);
        mgr.CanonicalizeCompletedBlocks(0, uint64_t(10 + u), 1);
        CHECK(mgr.CaptureCheckpoint(0, uint64_t(10 + u), ru.effective_tenant, other, kNoImages, Coherent(64, true), true));
        mgr.ReleaseSequence(0, uint64_t(10 + u), true);
      }
      // Open 193-token prompt requiring MTP: reload of invalid 192 MUST preserve 64 (193 - 64 = 129 >= 128).
      auto r193 = mgr.OpenSequence(0, 99, 99, kLocalTenant, "", p193, kNoImages, true, "auto", true);
      CHECK(r193.admitted);
      CHECK(r193.matched_tokens == 64u);
      CHECK(mgr.HostCheckpointBytesForTest() <= budget);
      mgr.ReleaseSequence(0, 99, false);
    }
    std::filesystem::remove_all(spill_dir);
  }
}

static void TestIncrementalCheckpointKeys() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 64;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};
  std::mt19937 rng(4192);
  const std::vector<ImageSpanDesc> images = {{17, 80, 16, 32, {7}}};
  std::vector<int> ids;
  CHECK(!Dsv41PrivatePrefixKey(kLocalTenant, ids, images));
  CHECK(!pool.SequenceBlockKey(1, 0));
  for (int step = 0; step < 1000; ++step) {
    // Rollback discards the speculative suffix. Resume through admission, as the runtime does.
    if (!ids.empty() && (ids.size() > 1600 || rng() % 7 == 0)) {
      CHECK(pool.ReleaseSequence(1, true));
      CHECK(!pool.SequenceBlockKey(1, 0));
      ids.resize(rng() % (ids.size() + 1));
      if (!ids.empty()) CHECK(pool.OpenSequence(1, kLocalTenant, ids, images, clk, step + 1));
    }
    const size_t keep = ids.empty() ? kKvPageTokens : 1 + rng() % kKvPageTokens;
    std::vector<int> draft(keep + rng() % 5);
    for (auto& token : draft) token = int(rng() % 131072);
    draft.resize(keep);
    if (ids.empty()) {
      CHECK(pool.OpenSequence(1, kLocalTenant, draft, images, clk, step + 1));
    } else {
      CHECK(pool.AppendTokens(1, draft, clk, false).status == GrowStatus::Ok);
      pool.CanonicalizeCompletedBlocks(1, (ids.size() + keep) / kKvPageTokens);
    }
    ids.insert(ids.end(), draft.begin(), draft.end());
    BlockDigest parent{};
    const size_t blocks = ids.size() / kKvPageTokens;
    for (size_t b = 0; b < blocks; ++b) {
      const auto start = b * kKvPageTokens;
      const auto img = ComputeBlockImageDigest(images, start, kKvPageTokens);
      parent = ComputePrefixBlockHash(kLocalTenant, parent, std::span(ids).subspan(start, kKvPageTokens), img);
      const PageKey expected{kLocalTenant, parent, img};
      CHECK(pool.SequenceBlockKey(1, b) == expected);
    }
    const auto last = blocks ? pool.SequenceBlockKey(1, blocks - 1) : std::nullopt;
    CHECK(Dsv41PrivatePrefixKey(kLocalTenant, ids, images) == last);
    CHECK(!pool.SequenceBlockKey(1, blocks));
  }
}

static void TestOffGridKeyBoundedStorage() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 32, 1, 1, 4);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(32, 1, 1, 1));
  size_t charge = 0;
  for (int id = 1; id <= 3; ++id) {
    auto history = Seq(id == 1 ? 66 : 514, 42);
    history[0] = id;  // Same partial tail, different ancestor.
    auto r = mgr.OpenSequence(0, id, id, kLocalTenant, "", history, kNoImages, false, "auto", true);
    CHECK(r.admitted && r.matched_tokens == 0);
    mgr.MarkWrittenTokens(id, history.size());
    mgr.CanonicalizeCompletedBlocks(0, id, history.size() / kKvPageTokens);
    const size_t before = mgr.HostCheckpointBytesForTest();
    CHECK(mgr.CaptureCheckpoint(0, id, r.effective_tenant, history, kNoImages, Coherent(history.size()), false));
    if (id == 1) charge = mgr.HostCheckpointBytesForTest() - before;
    CHECK(mgr.HostCheckpointBytesForTest() - before == charge);
    CHECK(mgr.OffGridCheckpointCountForTest() == size_t(id));
    mgr.ReleaseSequence(0, id, true);
    history.push_back(11);
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "", history, kNoImages, false) == history.size() - 1);
    history[history.size() - 2] ^= 1;
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "", history, kNoImages, false) == 0u);
  }
}

static void TestPrivateRefreshReplacesKeyedCheckpoint() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, true, 8, 1, 1, 1);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1, true));
  auto history = Seq(66, 42);
  for (int id : {1, 2}) {
    auto r = mgr.OpenSequence(0, id, id, kLocalTenant, "", history, kNoImages, false, "refresh", true);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(id, history.size());
    if (id == 1) mgr.CanonicalizeCompletedBlocks(0, id, 1);
    CHECK(mgr.CaptureCheckpoint(0, id, r.effective_tenant, history, kNoImages, Coherent(66, id == 1), true));
    mgr.ReleaseSequence(0, id, true);
  }
  CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
  history.push_back(222);
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", history, kNoImages, true) == 0u);
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", history, kNoImages, false) == 66u);
}

static void TestPrivateCheckpointKeyUpgrade() {
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 1);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 1));
  auto history = Seq(130, 73);
  auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, false, "auto", true);
  CHECK(r.admitted);
  mgr.MarkWrittenTokens(1, history.size());
  CHECK(!mgr.Pool().SequenceBlockKey(1, 1));
  CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, history, kNoImages, Coherent(130), false));
  const auto before = mgr.HostCheckpointBytesForTest();
  mgr.CanonicalizeCompletedBlocks(0, 1, 2);
  auto probe = history;
  probe.push_back(74);
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", probe, kNoImages, false) == 130u);
  CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, history, kNoImages, Coherent(130), true));
  CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
  CHECK(mgr.HostCheckpointBytesForTest() + 128 * sizeof(int) == before);
  mgr.ReleaseSequence(0, 1, true);
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", history, kNoImages, false) == 0u);
  CHECK(mgr.PeekMatchTokens(kLocalTenant, "", probe, kNoImages, false) == 130u);
}

static void TestPeriodicDecodeCheckpointPolicyAndManager() {
  // Pure predicate checks covering single-token crossing, multi-token spec crossing, gates, and non-crossings.
  CHECK(ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 512, true, true, 512, 512));
  CHECK(ShouldCaptureDsv41PeriodicDecodeCheckpoint(1023, 1024, true, true, 1024, 1024));
  CHECK(ShouldCaptureDsv41PeriodicDecodeCheckpoint(510, 514, true, true, 514, 514));
  CHECK(ShouldCaptureDsv41PeriodicDecodeCheckpoint(508, 512, true, true, 512, 512));
  CHECK(ShouldCaptureDsv41PeriodicDecodeCheckpoint(1020, 1026, true, true, 1026, 1026));
  // Routed thinking (can_canon == false) and cache disabled (can_cache == false) skip capture.
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 512, true, false, 512, 512));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(510, 514, true, false, 514, 514));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 512, false, true, 512, 512));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(510, 514, false, false, 514, 514));
  // Non-crossing steps skip capture.
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(510, 511, true, true, 511, 511));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(512, 513, true, true, 513, 513));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(508, 511, true, true, 511, 511));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(512, 515, true, true, 515, 515));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(0, 1, true, true, 1, 1));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 511, true, true, 511, 511));
  // Synchronized pool/token counts required.
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 512, true, true, 511, 512));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(511, 512, true, true, 512, 511));
  CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(-1, 512, true, true, 512, 512));

  const auto tiny = MakeTinyConfig();

  // (a) + (e) Single-token decode: 510->511 skips, 511->512 captures on-grid checkpoint, 512->513 skips.
  {
    FakePagedStorage storage(tiny, false, 16, 1, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(16, 1, 1, 2));
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    std::vector<int> history = Seq(510, 91);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, false, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, history.size());
    mgr.CanonicalizeCompletedBlocks(0, 1, history.size() / kKvPageTokens);
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);

    // 510 -> 511: does not cross 512.
    const int tok511 = 777;
    history.push_back(tok511);
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok511, 1), true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                     Coherent(history.size()), /*committed_count=*/1,
                                                     /*can_cache=*/true, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);

    // 511 -> 512: crosses 512 on a 64-token grid boundary -> on-grid checkpoint captured.
    std::memset(storage.slot_ckpt[0].data(), 0x5A, storage.geom.checkpoint_bytes);
    const int tok512 = 778;
    history.push_back(tok512);
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok512, 1), true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                    Coherent(history.size()), /*committed_count=*/1,
                                                    /*can_cache=*/true, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 1u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);

    // 512 -> 513: does not cross 512 -> no second checkpoint.
    const int tok513 = 779;
    history.push_back(tok513);
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok513, 1), true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                     Coherent(history.size()), /*committed_count=*/1,
                                                     /*can_cache=*/true, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 1u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);

    // Release without end-of-turn capture: follow-up request still hits the periodic 512-token checkpoint.
    mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    std::memset(storage.slot_ckpt[1].data(), 0x00, storage.geom.checkpoint_bytes);
    auto probe = history;
    probe.push_back(780);
    auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", probe, kNoImages, false, "auto", true);
    CHECK(r2.admitted);
    CHECK(r2.matched_tokens == 512u);
    CHECK(storage.slot_ckpt[1][0] == 0x5A);
    mgr.ReleaseSequence(1, 2, false);
  }

  // (b) Multi-token speculative commit crossing 512 (510 -> 514): captures off-grid checkpoint safely and restores it.
  {
    FakePagedStorage storage(tiny, false, 16, 1, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(16, 1, 1, 2));
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    std::vector<int> history = Seq(510, 92);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, false, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, history.size());
    mgr.CanonicalizeCompletedBlocks(0, 1, history.size() / kKvPageTokens);

    const std::vector<int> spec_toks = {801, 802, 803, 804};
    history.insert(history.end(), spec_toks.begin(), spec_toks.end());
    std::memset(storage.slot_ckpt[0].data(), 0x7C, storage.geom.checkpoint_bytes);
    std::memset(storage.overflow_pages[0].data(), 0x3E, storage.geom.page_payload_bytes);
    CHECK(mgr.CommitDecodeTokens(0, 1, spec_toks, true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                    Coherent(history.size()), static_cast<int>(spec_toks.size()),
                                                    /*can_cache=*/true, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 1u);

    // Release without end-of-turn capture: follow-up request hits all 514 tokens and restores turn ckpt + partial tail.
    mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    std::memset(storage.slot_ckpt[1].data(), 0x00, storage.geom.checkpoint_bytes);
    auto probe = history;
    probe.push_back(805);
    auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", probe, kNoImages, false, "auto", true);
    CHECK(r2.admitted);
    CHECK(r2.matched_tokens == 514u);
    CHECK(storage.slot_ckpt[1][0] == 0x7C);
    const auto pages = Pages(mgr, 2);
    CHECK(pages.size() >= 9u);
    CHECK(storage.PageBuf(pages[8])[0] == 0x3E);
    mgr.ReleaseSequence(1, 2, false);
  }

  // (b2) M1 + L1/L2: Multi-token speculative crossing (510 -> 514) with MTP enabled:
  // rejects incoherent mtp_window_valid && mtp_pos != pos, rejects committed_count > new_pos,
  // captures coherent MTP off-grid checkpoint, restores matched_mtp_valid == true on need_mtp=true,
  // and honors refresh=true forwarding.
  {
    FakePagedStorage storage(tiny, /*mtp=*/true, 16, 1, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(16, 1, 1, 2, /*mtp=*/true));
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    std::vector<int> history = Seq(510, 95);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, /*need_mtp=*/true, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, history.size());
    mgr.CanonicalizeCompletedBlocks(0, 1, history.size() / kKvPageTokens);

    const std::vector<int> spec_toks = {851, 852, 853, 854};
    history.insert(history.end(), spec_toks.begin(), spec_toks.end());
    std::memset(storage.slot_ckpt[0].data(), 0x6B, storage.geom.checkpoint_bytes);
    std::memset(storage.overflow_pages[0].data(), 0x2D, storage.geom.page_payload_bytes);
    CHECK(mgr.CommitDecodeTokens(0, 1, spec_toks, true, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);

    // L2 guard: committed_count > new_pos rejected before subtraction.
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                     Coherent(history.size(), /*mtp=*/true),
                                                     /*committed_count=*/int(history.size()) + 1,
                                                     /*can_cache=*/true, /*can_canon=*/true));
    // M1: incoherent MTP state (mtp_window_valid && mtp_pos != pos) must be rejected.
    Dsv41CheckpointState bad_mtp = Coherent(history.size(), /*mtp=*/true);
    bad_mtp.mtp_pos = int(history.size()) - 1;
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages, bad_mtp,
                                                     static_cast<int>(spec_toks.size()), /*can_cache=*/true,
                                                     /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);

    // Coherent MTP state captures off-grid checkpoint at 514 with valid MTP flag.
    CHECK(MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                    Coherent(history.size(), /*mtp=*/true),
                                                    static_cast<int>(spec_toks.size()), /*can_cache=*/true,
                                                    /*can_canon=*/true, /*refresh=*/false));
    CHECK(mgr.OffGridCheckpointCountForTest() == 1u);

    // L1: refresh=true overwrites the existing off-grid checkpoint payload with updated bytes.
    std::memset(storage.slot_ckpt[0].data(), 0x9E, storage.geom.checkpoint_bytes);
    CHECK(MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                    Coherent(history.size(), /*mtp=*/true),
                                                    static_cast<int>(spec_toks.size()), /*can_cache=*/true,
                                                    /*can_canon=*/true, /*refresh=*/true));
    CHECK(mgr.OffGridCheckpointCountForTest() == 1u);

    mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    std::memset(storage.slot_ckpt[1].data(), 0x00, storage.geom.checkpoint_bytes);
    auto probe = history;
    probe.push_back(855);
    auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", probe, kNoImages, /*need_mtp=*/true, "auto", true);
    CHECK(r2.admitted);
    CHECK(r2.matched_tokens == 514u);
    CHECK(r2.matched_mtp_valid);
    CHECK(storage.slot_ckpt[1][0] == 0x9E);
    const auto pages = Pages(mgr, 2);
    CHECK(pages.size() >= 9u);
    CHECK(storage.PageBuf(pages[8])[0] == 0x2D);
    mgr.ReleaseSequence(1, 2, false);
  }

  // (c) Routed thinking (can_canon == false, H1): skips periodic checkpoint on both single-token and spec commits.
  {
    FakePagedStorage storage(tiny, false, 16, 1, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(16, 1, 1, 2));
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    std::vector<int> history = Seq(511, 93);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, false, "auto", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, history.size());
    mgr.CanonicalizeCompletedBlocks(0, 1, history.size() / kKvPageTokens);

    const bool can_canon = Dsv41CanCanonicalizeDecode("auto", /*think_moe_top_k=*/4);
    CHECK(!can_canon);
    const int tok512 = 811;
    history.push_back(tok512);
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok512, 1), can_canon, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    Dsv41CheckpointState routed_st = Coherent(history.size());
    routed_st.think_moe_top_k = 4;
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages, routed_st,
                                                     /*committed_count=*/1, /*can_cache=*/true, can_canon));
    // Defense in depth: even with can_canon forced true, Dsv41CheckpointCoherent rejects think_moe_top_k != 0.
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages, routed_st,
                                                     /*committed_count=*/1, /*can_cache=*/true, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
    mgr.ReleaseSequence(0, 1, false);
  }

  // (d) can_cache == false (cache_control == "bypass" or poisoned): skips periodic checkpoint.
  {
    FakePagedStorage storage(tiny, false, 16, 1, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, Opts(16, 1, 1, 2));
    mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});

    std::vector<int> history = Seq(511, 94);
    auto r1 = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", history, kNoImages, false, "bypass", true);
    CHECK(r1.admitted);
    mgr.MarkWrittenTokens(1, history.size());

    const int tok512 = 821;
    history.push_back(tok512);
    const bool can_canon = Dsv41CanCanonicalizeDecode("bypass", 0);
    CHECK(!can_canon);
    CHECK(mgr.CommitDecodeTokens(0, 1, std::span<const int>(&tok512, 1), can_canon, false, [](uint64_t) {}) ==
          Dsv41PagedKvManager::CommitOutcome::Ok);
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                     Coherent(history.size()), /*committed_count=*/1,
                                                     /*can_cache=*/false, can_canon));
    // Also verify can_cache == false alone blocks capture even when can_canon == true.
    CHECK(!MaybeCaptureDsv41PeriodicDecodeCheckpoint(mgr, 0, 1, r1.effective_tenant, history, kNoImages,
                                                     Coherent(history.size()), /*committed_count=*/1,
                                                     /*can_cache=*/false, /*can_canon=*/true));
    CHECK(mgr.CheckpointStoreSizeForTest() == 0u);
    CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
    mgr.ReleaseSequence(0, 1, false);
  }

  // Property sweep across varied speculative step sizes (1..8): fires once per 512-token crossing and never when gated.
  for (uint32_t seed = 1; seed <= 8; ++seed) {
    uint32_t rng = seed * 2654435761u;
    int pos = 1;
    int triggers = 0;
    int last_bucket = 0;
    while (pos < 2200) {
      rng = rng * 1664525u + 1013904223u;
      const int step = int(rng % 8u) + 1;
      const int next = pos + step;
      const bool fire = ShouldCaptureDsv41PeriodicDecodeCheckpoint(pos, next, true, true, size_t(next), size_t(next));
      const int bucket = next / kDsv41PeriodicDecodeCheckpointTokens;
      CHECK(fire == (bucket > last_bucket));
      CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(pos, next, true, false, size_t(next), size_t(next)));
      CHECK(!ShouldCaptureDsv41PeriodicDecodeCheckpoint(pos, next, false, true, size_t(next), size_t(next)));
      if (fire) {
        ++triggers;
        last_bucket = bucket;
      }
      pos = next;
    }
    CHECK(triggers == pos / kDsv41PeriodicDecodeCheckpointTokens);
  }
}

enum class PriorSpill { PendingDspark, PendingEncoder, StoredDecoder };

static void TestDecoderSpill(PriorSpill prior) {
  const bool dspark = prior == PriorSpill::PendingDspark;
  const bool pending_write = prior != PriorSpill::StoredDecoder;
  const auto cfg = MakeFlashConfig();
  const auto dir = fs::current_path() / ("dsv41-pending-window-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  auto opts = Opts(16, 1, 1, 1, true);
  opts.state_dir = dir.string();
  opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
  FakePagedStorage storage(cfg, true, 16, 1, 1, 1);
  auto ids = Seq(64, 39);
  {
    Dsv41PagedKvManager mgr(cfg, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "fast", ids, {}, false, dspark ? "refresh" : "auto", false);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, ids.size());
    mgr.CanonicalizeCompletedBlocks(0, 1, 1);
    auto& store = *mgr.SpillStore();
    const auto key = spill_test::BlockKey(ids, 1, r.effective_tenant);
    std::vector<uint8_t> pending(mgr.StoredCheckpointBytes());
    // An existing decoder file must survive a non-refresh capture after host eviction.
    pending.front() = 0x57;
    const std::array<uint8_t, 4> trailer{'D', 'V', 1, uint8_t(dspark ? 3 : pending_write ? 0 : 2)};
    std::ranges::copy(trailer, pending.end() - 4);
    store.SetWorkerPausedForTest(pending_write);
    store.EnqueueGdpSpill(key, std::move(pending), {});
    if (!pending_write) store.Flush();
    CHECK(store.HasPendingGdp(key) == pending_write);
    CHECK(store.HasPendingGdp(key, true) == dspark);
    CHECK(store.HasPendingGdp(key, false, true) == dspark);
    CHECK(store.HasGdpCheckpoint(key) != pending_write);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, {}, Coherent(64), dspark));
    mgr.PauseSequence(0, 1, true);
    CHECK(mgr.SpillColdPages(1) == 1);
    store.SetWorkerPausedForTest(false);
    mgr.FlushSpills();
    CHECK(store.HasGdpCheckpoint(key, true) == dspark);
    CHECK(store.HasGdpCheckpoint(key, false, true));
    std::vector<uint8_t> disk;
    CHECK(store.TryReloadGdpCheckpoint(key, disk, mgr.StoredCheckpointBytes()));
    if (!pending_write) CHECK(!disk.empty() && disk.front() == 0x57);
  }
  {
    Dsv41PagedKvManager mgr(cfg, storage, opts);
    ids.push_back(99);
    const auto hit = mgr.OpenSequence(0, 2, 2, kLocalTenant, "fast", ids, {}, dspark, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 64 && hit.matched_decoder_valid && hit.matched_mtp_valid == dspark);
    mgr.ReleaseSequence(0, 2, true);
  }
  fs::remove_all(dir);
}

static void TestSpillUpgradesDSparkWindow() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::current_path() / ("dsv41-upgrade-" + std::to_string(::getpid()));
  auto opts = Opts(16, 1, 1, 1, /*mtp=*/true);
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  auto ids = Seq(128, 55);
  for (bool mtp : {false, true}) {
    FakePagedStorage storage(tiny, false, 16, 1, 1, 4);
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", ids, kNoImages, mtp, "auto", false);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, kNoImages, Coherent(128, mtp), false));
    mgr.ReleaseSequence(0, 1, true);
    CHECK(mgr.SpillColdPages(2) == 2);
    mgr.FlushSpills();
  }
  {
    // A non-speculative run can leave a less capable host copy than the disk checkpoint.
    FakePagedStorage storage(tiny, false, 16, 1, 1, 4);
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", ids, kNoImages, false, "auto", false);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, kNoImages, Coherent(128, false), false));
    mgr.ReleaseSequence(0, 1, true);
    auto longer = ids;
    longer.push_back(99);
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "", longer, kNoImages, true) == 0);
    const auto hit = mgr.OpenSequence(0, 2, 2, kLocalTenant, "", longer, kNoImages, true, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128 && hit.matched_mtp_valid);
    CHECK(mgr.CheckpointStoreSizeForTest() == 1);
    mgr.ReleaseSequence(0, 2, false);
  }
  {
    FakePagedStorage storage(tiny, false, 16, 1, 1, 4);
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    ids.push_back(99);
    const auto hit = mgr.OpenSequence(0, 3, 3, kLocalTenant, "", ids, kNoImages, true, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 128);
    mgr.ReleaseSequence(0, 3, false);
  }
  fs::remove_all(dir);
}

static void TestShutdownWriteThrough() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::current_path() / ("dsv41-stop-" + std::to_string(::getpid()));
  auto opts = Opts(4, 2, 2, 2);
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  opts.spill_identity = "deepseekv41-stop";
  auto ids = Seq(128, 5);
  {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(75);
    const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "exact=0", ids, kNoImages, false, "auto", true);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, kNoImages, Coherent(128), false));
    mgr.ReleaseSequence(0, 1, true);
    ids.push_back(13);
    CHECK(mgr.OpenSequence(0, 2, 2, kLocalTenant, "exact=0", ids, kNoImages, false, "auto", true).matched_tokens == 128);
    mgr.ReleaseSequence(0, 2, true);
    CHECK(mgr.SpillStore()->SpilledPagesOnDisk() == 0);
    mgr.SetNvmeTempOverrideForTest(40);
    mgr.FlushSpills();
    CHECK(mgr.SpillStore()->DiskFileCount() == 3);
  }
  {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    CHECK(mgr.OpenSequence(0, 3, 3, kLocalTenant, "exact=0", ids, kNoImages, false, "auto", true).matched_tokens == 128);
    mgr.ReleaseSequence(0, 3, false);
  }
  fs::remove_all(dir);
}

// The checkpoint can be absent, on disk with its pages, or on disk while the pages stay resident.
static void TestPartialDiskSnapshot() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("dsv41-reload-" + std::to_string(::getpid()));
  const auto ids = Seq(257, 7);
  enum class Snapshot { Missing, Disk, Resident };
  for (auto mode : {Snapshot::Missing, Snapshot::Disk, Snapshot::Resident}) {
    FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
    auto opts = Opts(4, 2, 2, 2);
    opts.state_dir = (dir / std::to_string(int(mode))).string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    spill_test::SeedFourPages(*mgr.SpillStore(), ids, storage.geom.page_payload_bytes,
                              mode != Snapshot::Missing ? mgr.StoredCheckpointBytes() : 0);
    if (mode == Snapshot::Resident) {
      CHECK(mgr.OpenSequence(0, 1, 1, kLocalTenant, "", std::span(ids).first(128), kNoImages, false, "auto", false).admitted);
      mgr.MarkWrittenTokens(1, 128);
      mgr.CanonicalizeCompletedBlocks(0, 1, 2);
      mgr.ReleaseSequence(0, 1, true);
    }
    const auto hit = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", ids, kNoImages, false, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == (mode != Snapshot::Missing ? 128u : 0u));
    CHECK(mgr.SpillStore()->PagesReloadedTotal() == (mode == Snapshot::Disk ? 2u : 0u));
    mgr.ReleaseSequence(1, 2, false);
    mgr.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
}

// An off-grid checkpoint in RAM needs every full ancestor and a matching private suffix.
static void TestPartialTailsAfterSpill() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("dsv41-tails-" + std::to_string(::getpid()));
  std::mt19937 rng(0xd5141);
  {
    FakePagedStorage storage(tiny, false, 2, 4, 4, 4);
    auto opts = Opts(2, 4, 4, 4, true);
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    auto& store = *mgr.SpillStore();
    for (int i = 0; i < 128; ++i) {
      const size_t blocks = 1 + rng() % 5, rem = 1 + rng() % 63;
      const size_t n = blocks * kKvPageTokens + rem;
      auto ids = Seq(n, 1000 + i);
      const bool mtp = rng() % 2;
      const uint64_t seq = 2 * i + 1;
      const auto first = mgr.OpenSequence(0, seq, seq, kLocalTenant, "", ids, kNoImages, mtp, "auto", false);
      CHECK(first.admitted);
      const auto pages = Pages(mgr, seq);
      for (size_t b = 0; b < pages.size(); ++b) {
        std::memset(storage.PageBuf(pages[b]), int(i + b), storage.geom.page_payload_bytes);
      }
      mgr.MarkWrittenTokens(seq, n);
      mgr.CanonicalizeCompletedBlocks(0, seq, blocks);
      CHECK(mgr.CaptureCheckpoint(0, seq, kLocalTenant, ids, kNoImages, Coherent(n, mtp), false));
      mgr.ReleaseSequence(0, seq, true);
      mgr.SpillColdPages(8);
      mgr.FlushSpills();
      CHECK(mgr.Pool().Counts().cold_cached_pages == 0);
      const auto read_before = store.PagesReloadedTotal();
      const auto mode = rng() % 4;
      const auto key = spill_test::BlockKey(ids, blocks);
      CHECK(store.HasPage(key));
      if (mode == 1) ids.back() ^= 1;
      if (mode == 2) {
        // A bad digest must stop the chain before the checkpoint, even if all names match.
        std::fstream file(store.PageDirectory() / (store.PageFileStem(key) + ".kvp"),
                          std::ios::binary | std::ios::in | std::ios::out);
        file.seekg(-1, std::ios::end);
        const int byte = file.get();
        CHECK(byte != EOF);
        file.seekp(-1, std::ios::end);
        file.put(char(byte ^ 1));
        file.close();
        CHECK(file.good());
      }
      ids.push_back(7);
      const bool need_mtp = mtp || mode == 3;
      const bool usable = mode != 1 && mode != 2 && (!need_mtp || mtp);
      const auto hit = mgr.OpenSequence(1, seq + 1, seq + 1, kLocalTenant, "", ids, kNoImages, need_mtp, "auto", true);
      CHECK(hit.admitted && hit.matched_tokens == (usable ? n : 0));
      const size_t reads = mode == 2 ? blocks - 1 : usable ? blocks : 0;
      CHECK(store.PagesReloadedTotal() == read_before + reads);
      if (mode == 2) CHECK(!store.HasPage(key));
      if (usable) {
        CHECK(hit.matched_mtp_valid == mtp);
        const auto restored = Pages(mgr, seq + 1);
        for (size_t b = 0; b < blocks; ++b) CHECK(*storage.PageBuf(restored[b]) == uint8_t(i + b));
        std::vector<uint8_t> tail(storage.geom.PartialTailBytes(int(rem)));
        storage.TransferPartialTail(1, int(blocks), int(rem), tail.data(), false);
        CHECK(std::all_of(tail.begin(), tail.end(), [&](uint8_t v) { return v == uint8_t(i + blocks); }));
      }
      spill_test::CheckResidentCounters(mgr.StatusJson("deepseek", {}, 1), mgr.Pool());
      mgr.ReleaseSequence(1, seq + 1, false);
      mgr.Pool().CheckInvariants();
      CHECK(mgr.HostCheckpointBytesForTest() <= opts.cache_budget_bytes);
    }
  }
  fs::remove_all(dir);
}

// DSV41-02: a DSpark request finds a better checkpoint on disk than the resident one, but the host budget refuses it.
// The resident checkpoint must stay in the store: the old code reused its ID, so StoreCheckpoint erased it first.
static void TestRefusedDiskCheckpointKeepsResident() {
  auto tiny = MakeTinyConfig();
  tiny.compress_ratios = {0, 0, 1, 1, 1, 1};  // a 63-row tail is then larger than two checkpoints
  const auto dir = fs::temp_directory_path() / ("dsv41-refused-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  {
    FakePagedStorage storage(tiny, false, 16, 1, 1, 4);
    auto opts = Opts(16, 1, 1, 1, /*mtp=*/true);
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.cache_budget_bytes = 1;  // the floor: four stored checkpoints
    Dsv41PagedKvManager mgr(tiny, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    const auto ids = Seq(128, 55);
    const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", ids, kNoImages, true, "auto", false);
    CHECK(r.admitted);
    mgr.MarkWrittenTokens(1, 128);
    mgr.CanonicalizeCompletedBlocks(0, 1, 2);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, kNoImages, Coherent(128, false), false));
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, std::span(ids).first(127), kNoImages, Coherent(127, true), false));
    CHECK(mgr.CheckpointStoreSizeForTest() == 1u && mgr.OffGridCheckpointCountForTest() == 1u);
    const size_t stored = mgr.StoredCheckpointBytes();
    CHECK(mgr.HostCheckpointBytesForTest() + stored > 4 * stored);
    std::vector<uint8_t> disk(stored, 0x33);
    std::fill_n(disk.end() - 4, 4, 0);  // Legacy full checkpoint.
    disk.back() = 1;  // the DSpark window is valid
    mgr.SpillStore()->EnqueueGdpSpill(spill_test::BlockKey(ids, 2), disk, {});
    mgr.FlushSpills();

    auto longer = ids;
    longer.push_back(99);
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "", longer, kNoImages, /*need_mtp=*/false) == 128u);
    const auto hit = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", longer, kNoImages, /*need_mtp=*/true, "auto", true);
    CHECK(hit.admitted && hit.matched_tokens == 127u && hit.matched_mtp_valid);
    CHECK(mgr.CheckpointStoreSizeForTest() == 1u);
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "", longer, kNoImages, /*need_mtp=*/false) == 128u);
    mgr.ReleaseSequence(1, 2, false);
    mgr.ReleaseSequence(0, 1, false);
    mgr.Pool().CheckInvariants();
  }
  fs::remove_all(dir);
}

// DSV41-07: pages under a disk checkpoint without a DSpark window are useless to a DSpark request with a short suffix, so
// they are not read. A page chain is read up to the last checkpoint that the request can use.
static void TestDiskPlanSkipsCheckpointWithoutMtpWindow() {
  const auto tiny = MakeTinyConfig();
  const auto dir = fs::temp_directory_path() / ("dsv41-mtp-plan-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  struct Case {
    const char* name;
    int first, second;  // checkpoint of block 1 and 2: -1 none, 0 no window, 1 window
    size_t prompt;
    bool need_mtp;
    size_t match, pages_read;
  };
  const Case cases[] = {
      {"no-window", -1, 0, 129, true, 0, 0},      {"window", -1, 1, 129, true, 128, 2},
      {"plain-request", -1, 0, 129, false, 128, 2}, {"long-suffix", -1, 0, 134, true, 128, 2},
      {"short-suffix", -1, 0, 133, true, 0, 0},   {"window-below", 1, 0, 129, true, 64, 1},
      {"no-window-below", 0, 0, 129, true, 64, 1},
  };
  for (const auto& c : cases) {
    auto opts = Opts(4, 2, 2, 2, /*mtp=*/true);
    opts.state_dir = (dir / c.name).string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    const auto ids = Seq(int(c.prompt), 7);
    for (bool restart : {false, true}) {  // the second manager reads the flag back from the files
      FakePagedStorage storage(tiny, false, 4, 2, 2, 4);
      Dsv41PagedKvManager mgr(tiny, storage, opts);
      auto& store = *mgr.SpillStore();
      if (!restart) {
        for (int b = 0; b < 2; ++b) {
          const auto key = spill_test::BlockKey(ids, size_t(b) + 1);
          store.EnqueueSpill(b, key, std::vector<uint8_t>(storage.geom.page_payload_bytes, 0x57));
          const int window = b == 0 ? c.first : c.second;
          if (window < 0) continue;
          std::vector<uint8_t> ckpt(mgr.StoredCheckpointBytes(), 0x44);
          std::fill_n(ckpt.end() - 4, 4, 0);
          ckpt.back() = uint8_t(window);
          store.EnqueueGdpSpill(key, std::move(ckpt), {});
        }
        store.Flush();
        (void)store.DrainCompleted();
      }
      const auto hit = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", ids, kNoImages, c.need_mtp, "auto", true);
      const bool ok = hit.admitted && hit.matched_tokens == c.match && store.PagesReloadedTotal() == c.pages_read;
      if (!ok) {
        std::fprintf(stderr, "case %s restart=%d: matched=%zu pages_read=%llu\n", c.name, int(restart), hit.matched_tokens,
                     static_cast<unsigned long long>(store.PagesReloadedTotal()));
      }
      CHECK(ok);
      mgr.ReleaseSequence(0, 1, false);
      mgr.Pool().CheckInvariants();
    }
  }
  fs::remove_all(dir);
}

// The first window-trailer writer used only the MTP header bit. A missing bit did not mean encoder-only.
static void TestLegacyDecoderIndex() {
  using Store = crucible::nemochonk::KvPageSpillStore;
  const auto dir = fs::current_path() / ("dsv41-old-index-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  crucible::nemochonk::SpillStoreConfig cfg;
  cfg.state_dir = dir.string();
  const auto ids = Seq(128, 8);
  const auto encoder = spill_test::BlockKey(ids, 1), decoder = spill_test::BlockKey(ids, 2);
  {
    Store writer(cfg);
    writer.EnqueueGdpSpill(encoder, {'D', 'V', 1, 0}, {});
    writer.EnqueueGdpSpill(decoder, {'D', 'V', 1, 2}, {});
    writer.Flush();
  }
  {
    cfg.checkpoint_decoder_valid = [](std::span<const uint8_t> p) { return p.back() == 2; };
    Store reader(cfg);
    CHECK(reader.HasGdpCheckpoint(encoder) && !reader.HasGdpCheckpoint(encoder, false, true));
    CHECK(reader.HasGdpCheckpoint(decoder, false, true));
    std::vector<uint8_t> payload;
    CHECK(reader.TryReloadGdpCheckpoint(decoder, payload, 4));
  }
  fs::remove_all(dir);
}

// DSV41-07: both window flags follow the file through promotion on reload, demotion at the protected cap, overwrite,
// eviction and a restart scan, in any order.
static void TestDiskMtpFlagFollowsTheFile() {
  using Store = crucible::nemochonk::KvPageSpillStore;
  const auto dir = fs::temp_directory_path() / ("dsv41-mtp-flag-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  constexpr size_t kPayload = 64, kKeys = 9;
  crucible::nemochonk::SpillStoreConfig cfg;
  cfg.state_dir = dir.string();
  cfg.page_payload_bytes = kPayload;
  cfg.max_disk_bytes = 6 * (144 + kPayload + 32);  // six files, so three protected ones
  cfg.checkpoint_mtp_valid = [](const std::vector<uint8_t>& p) { return (p.back() & 1u) != 0; };
  cfg.checkpoint_decoder_valid = [](std::span<const uint8_t> p) { return (p.back() & 2u) != 0; };
  cfg.log = [](const std::string&) {};
  std::vector<PageKey> keys;
  const auto ids = Seq(int(kKeys * kKvPageTokens), 3);
  for (size_t k = 0; k < kKeys; ++k) keys.push_back(spill_test::BlockKey(ids, k + 1));
  std::vector<bool> window(kKeys, false), decoder(kKeys, false);
  std::mt19937 rng(0xd507);
  auto store = std::make_unique<Store>(cfg);
  size_t present_windows = 0, reloads = 0;
  for (int step = 0; step < 600; ++step) {
    const size_t k = rng() % kKeys;
    const unsigned op = rng() % 16;
    if (op < 7) {
      window[k] = rng() % 2;
      decoder[k] = window[k] || rng() % 2;
      std::vector<uint8_t> payload(kPayload, uint8_t(step));
      payload.back() = uint8_t(window[k]) | (decoder[k] ? 2u : 0u);
      store->EnqueueGdpSpill(keys[k], std::move(payload), {}, 0, /*is_protected=*/rng() % 2);
      store->Flush();
      CHECK(store->HasGdpCheckpoint(keys[k], window[k]));
    } else if (op < 15) {
      std::vector<uint8_t> out;
      if (store->TryReloadGdpCheckpoint(keys[k], out, kPayload)) {
        ++reloads;
        CHECK((out.back() & 1u) == unsigned(window[k]));
        CHECK(bool(out.back() & 2u) == decoder[k]);
      }
    } else {
      store.reset();
      store = std::make_unique<Store>(cfg);
    }
    for (size_t i = 0; i < kKeys; ++i) {
      const bool on_disk = store->HasGdpCheckpoint(keys[i]);
      CHECK(store->HasGdpCheckpoint(keys[i], /*require_mtp=*/true) == (on_disk && window[i]));
      CHECK(store->HasGdpCheckpoint(keys[i], false, true) == (on_disk && decoder[i]));
      present_windows += on_disk && window[i];
    }
  }
  CHECK(present_windows > 100 && reloads > 50);  // the walk reached the states that it checks
  store.reset();
  fs::remove_all(dir);
}

// DSV41-03: the spill folder key changes with the bytes of tokenizer.json. The old key hashed a map that was always empty.
static void TestSpillIdentityFollowsTokenizer() {
  const auto dir = fs::temp_directory_path() / ("dsv41-identity-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto write = [&](const char* text) { std::ofstream(dir / "tokenizer.json") << text; };
  const std::string none = Dsv41SpillIdentity(dir.string(), 40, true);
  CHECK(none.starts_with("deepseekv41-kv-v3|"));
  write(R"({"model":{"vocab":{"a":0,"b":1}}})");
  const std::string first = Dsv41SpillIdentity(dir.string(), 40, true);
  CHECK(first == Dsv41SpillIdentity(dir.string(), 40, true));
  write(R"({"model":{"vocab":{"a":1,"b":0}}})");
  const std::string second = Dsv41SpillIdentity(dir.string(), 40, true);
  CHECK(none != first && first != second && none != second);
  CHECK(second != Dsv41SpillIdentity(dir.string(), 39, true) && second != Dsv41SpillIdentity(dir.string(), 40, false));

  // CRU-H8: symlinked tokenizer.json (HF snapshot) hashes identically; FIFO, non-regular, and >64 MiB reject immediately.
  const fs::path blob = dir / "tok.blob";
  fs::rename(dir / "tokenizer.json", blob);
  fs::create_symlink(blob, dir / "tokenizer.json");
  CHECK(Dsv41SpillIdentity(dir.string(), 40, true) == second);
  fs::remove(dir / "tokenizer.json");
  fs::remove(blob);

  const auto expect_fail_closed = [&]() {
    ::alarm(2);
    bool threw = false;
    try {
      (void)Dsv41SpillIdentity(dir.string(), 40, true);
    } catch (const Failure&) {
      threw = true;
    }
    ::alarm(0);
    CHECK(threw);
  };

  CHECK(::mkfifo((dir / "tokenizer.json").c_str(), 0600) == 0);
  expect_fail_closed();
  fs::remove(dir / "tokenizer.json");

  const fs::path fifo_target = dir / "real.fifo";
  CHECK(::mkfifo(fifo_target.c_str(), 0600) == 0);
  fs::create_symlink(fifo_target, dir / "tokenizer.json");
  expect_fail_closed();
  fs::remove(dir / "tokenizer.json");
  fs::remove(fifo_target);

  fs::create_symlink("/dev/zero", dir / "tokenizer.json");
  expect_fail_closed();
  fs::remove(dir / "tokenizer.json");

  fs::create_directory(dir / "tokenizer.json");
  expect_fail_closed();
  fs::remove(dir / "tokenizer.json");

  write("x");
  fs::resize_file(dir / "tokenizer.json", (uint64_t{64} << 20) + 1);
  expect_fail_closed();
  fs::remove_all(dir);
}

static void TestPrefillCheckpointsBreakpointsPeriodicAndOrphanRelease() {
  // 1. Dsv41ChunkCapturePoints merges cache_breakpoints + periodic_interval on 64-token grid,
  //    clamps out of image spans, and suppresses mid-prefill cuts under bypass.
  const std::vector<int> bps{150, 390};
  const auto pts = Dsv41ChunkCapturePoints(0, 500, 500, 0, 0, bps, 256, {}, false, "auto");
  CHECK(pts.size() == 4u && pts[0].pos == 128u && pts[1].pos == 256u && pts[2].pos == 384u && pts[3].pos == 500u);

  const std::vector<ImageSpanDesc> imgs{{250, 270, 64, 64, {}}};
  const std::vector<int> img_bp{260};
  const auto img_pts = Dsv41ChunkCapturePoints(0, 320, 320, 0, 0, img_bp, 0, imgs, false, "auto");
  CHECK(img_pts.size() == 2u && img_pts[0].pos == 192u && img_pts[1].pos == 320u);

  // Exact prefill honors explicit cuts but skips automatic periodic cuts.
  const auto exact_pts = Dsv41ChunkCapturePoints(0, 500, 500, 97, 256, bps, 64, {}, true, "auto");
  CHECK(exact_pts.size() == 5u && exact_pts[0].pos == 97u && exact_pts[1].pos == 128u &&
        exact_pts[2].pos == 256u && exact_pts[3].pos == 384u && exact_pts[4].pos == 500u);

  const auto bypass_pts = Dsv41ChunkCapturePoints(0, 500, 500, 256, 256, bps, 128, {}, false, "bypass");
  CHECK(bypass_pts.empty());

  // 2. Orphaned off-grid checkpoint pruning on ReleaseSequence(..., keep_in_cache=false) with 0 cold_evictions.
  const auto tiny = MakeTinyConfig();
  FakePagedStorage storage(tiny, false, 8, 1, 1, 2);
  Dsv41PagedKvManager mgr(tiny, storage, Opts(8, 1, 1, 2));
  const auto ids = Seq(100, 17);
  auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "", ids, kNoImages, false, "auto", false);
  CHECK(r.admitted);
  mgr.MarkWrittenTokens(1, ids.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, 1);
  CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, ids, kNoImages, Coherent(ids.size()), false));
  CHECK(mgr.OffGridCheckpointCountForTest() == 1u);
  const uint64_t evictions_before = mgr.Pool().Stats().cold_evictions;
  mgr.ReleaseSequence(0, 1, /*keep_in_cache=*/false);
  CHECK(mgr.Pool().Stats().cold_evictions == evictions_before);
  CHECK(mgr.OffGridCheckpointCountForTest() == 0u);
  CHECK(mgr.HostCheckpointBytesForTest() == 0u);

  // 3. DeepseekV41HostServe CLI + wire validation for --prefill-checkpoint-interval and cache_breakpoints.
  const fs::path cfg_dir = WriteTinyServeConfig("ckpt");
  for (const char* bad : {"-64", "65", "1048577"}) {
    ServeConfig sc{cfg_dir.string(), {"--ctx", "128", "--streams", "1", "--prefill-checkpoint-interval", bad}};
    bool rejected = false;
    try { DeepseekV41HostServe srv(sc, [](std::string_view) {}); }
    catch (const ServeEnded& e) { rejected = (e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2); }
    CHECK(rejected);
  }
  setenv("CRUCIBLE_EXACT", "1", 1);
  {
    ServeConfig sc{cfg_dir.string(), {"--ctx", "128", "--streams", "1", "--prefill-checkpoint-interval", "64"}};
    bool rejected = false;
    try { DeepseekV41HostServe srv(sc, [](std::string_view) {}); }
    catch (const ServeEnded& e) { rejected = (e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2); }
    CHECK(rejected);
  }
  unsetenv("CRUCIBLE_EXACT");
  // M2: non-paged DeepseekV41HostServe rejects positive --prefill-checkpoint-interval.
  {
    ServeConfig sc{cfg_dir.string(), {"--ctx", "128", "--streams", "1", "--prefill-checkpoint-interval", "64"}};
    bool rejected = false;
    try { DeepseekV41HostServe srv(sc, [](std::string_view) {}); }
    catch (const ServeEnded& e) { rejected = (e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && e.ExitStatus() == 2); }
    CHECK(rejected);
  }
  // Paged DeepseekV41HostServe accepts positive --prefill-checkpoint-interval, advertises cache_breakpoints, and validates wire arrays.
  {
    struct PagedMockSession final : DeepseekV41Session {
      SessionConfig sc;
      std::vector<int> last_bps;
      explicit PagedMockSession(const SessionConfig& s) : sc(s) {}
      SessionInfo Info() const override { return SessionInfo{sc.slots, 128, 64}; }
      bool Poisoned() const override { return false; }
      bool UsesUnifiedKv() const noexcept override { return true; }
      Events Open(uint64_t id, const OpenRequest& r) override { return OpenWithImages(id, r, {}); }
      Events OpenWithImages(uint64_t id, const OpenRequest& r,
                            std::vector<crucible::deepseekv41::Dsv41ImageInput>) override {
        last_bps = r.cache_breakpoints;
        Event ev;
        ev.kind = CRUCIBLE_EVENT_OPENED;
        ev.request_id = id;
        ev.slot_generation = id;
        ev.slot_context = r.slot_context;
        return {ev};
      }
      Events PrefillChunk(uint64_t, size_t&) override { return {}; }
      Events Step(const std::vector<uint64_t>&) override { return {}; }
      Events VerifyStep(const std::vector<uint64_t>&) override { return {}; }
      Events SpecStep(uint64_t) override { return {}; }
      void Settle() override {}
      void Close(uint64_t) override {}
      void SetEngramTokenMap(std::vector<int>) override {}
    };
    struct PagedMockEngine final : EngineBackend {
      SessionConfig* out_sc = nullptr;
      PagedMockSession* last = nullptr;
      EngineInfo Info() const override { return EngineInfo{128, 128, 64, 2, 2, 64, false, false}; }
      std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& s) override {
        *out_sc = s;
        auto ptr = std::make_unique<PagedMockSession>(s);
        last = ptr.get();
        return ptr;
      }
      void CopyLogits(int, int, float*) override {}
      int LogitRows() const override { return 0; }
    };
    SessionConfig sc_got;
    PagedMockEngine* eng_ptr = nullptr;
    std::vector<std::string> lines;
    ServeConfig sc{cfg_dir.string(), {"--ctx", "128", "--streams", "1", "--prefill-checkpoint-interval", "64"}};
    DeepseekV41HostServe srv(
        sc, [&](std::string_view l) { lines.emplace_back(l); },
        [&](const LoadConfig&, bool) {
          auto e = std::make_unique<PagedMockEngine>();
          e->out_sc = &sc_got;
          eng_ptr = e.get();
          return e;
        });
    CHECK(sc_got.prefill_checkpoint_interval == 64);
    CHECK(!lines.empty() && lines[0].find(R"("cache_breakpoints":true)") != std::string::npos);
    lines.clear();
    srv.Command(R"({"op":"open","request_id":1,"request":{"ids":[1,2,3],"max_tokens":1,"cache_breakpoints":[0,2,3]}})");
    CHECK(!lines.empty() && lines[0].find(R"("event":"opened")") != std::string::npos);
    CHECK((eng_ptr->last->last_bps == std::vector<int>{0, 2, 3}));
    srv.Command(R"({"op":"close","request_id":1})");
    lines.clear();
    srv.Command(R"({"op":"open","request_id":2,"request":{"ids":[1,2],"max_tokens":1,"cache_breakpoints":[3]}})");
    CHECK(!lines.empty() && lines[0].find(R"("event":"error")") != std::string::npos &&
          lines[0].find(R"("recoverable":true)") != std::string::npos);
    (void)srv.Command(R"({"op":"shutdown"})");
    CHECK(srv.Finish() == 0);
  }
  fs::remove_all(cfg_dir);
}

static Dsv41CheckpointState EncoderAt(size_t n, int begin) {
  auto state = Coherent(n);
  state.pending_decoder_begin = begin;
  state.decoder_window_valid = false;
  state.mtp_pos = 0;
  return state;
}

// Each restart discards the host store. The next eligible request must read the grid state from disk.
static void TestFlashCheckpointWalk() {
  const auto cfg = MakeFlashConfig();
  const auto dir = fs::current_path() / ("dsv41-flash-walk-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  auto opts = Opts(16, 1, 1, 1, true);
  opts.state_dir = dir.string();
  opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
  FakePagedStorage storage(cfg, true, 16, 1, 1, 1);
  std::mt19937 rng(0x41c0);
  constexpr int tail = Dsv41PrefillPlan::kTail;
  int restores = 0, misses = 0;
  for (int cycle = 0; cycle < 6; ++cycle) {
    const int n = 64 * (1 + int(rng() % 3));
    const int salt = cycle + 5;
    const auto seed = Seq(n + tail + 30, salt);
    const uint8_t tag = uint8_t(salt);
    {
      Dsv41PagedKvManager mgr(cfg, storage, opts);
      mgr.SetNvmeTempOverrideForTest(40);
      const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "fast", seed, {}, false, "auto", false);
      CHECK(r.admitted);
      const auto prefix = std::span(seed).first(n);
      const auto state = EncoderAt(n, n + 30);
      std::ranges::fill(storage.slot_ckpt[0], tag);
      mgr.MarkWrittenTokens(1, n - 1);
      CHECK(!mgr.CaptureCheckpoint(0, 1, r.effective_tenant, prefix, {}, state, false));
      mgr.MarkWrittenTokens(1, n);
      mgr.CanonicalizeCompletedBlocks(0, 1, n / 64);
      CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, prefix, {}, state, false));
      if (rng() % 2) mgr.PauseSequence(0, 1, true);
      else mgr.ReleaseSequence(0, 1, true);
      mgr.SpillColdPages(16);
      mgr.FlushSpills();
    }
    Dsv41PagedKvManager mgr(cfg, storage, opts);
    mgr.SetNvmeTempOverrideForTest(40);
    // The disk index must reject a short tail before the first page read, including after restart.
    const auto short_ids = Seq(n + tail - 1, salt);
    const auto miss = mgr.OpenSequence(0, 33, 33, kLocalTenant, "fast", short_ids, {}, false, "auto", true);
    CHECK(miss.admitted && !miss.matched_tokens);
    CHECK(mgr.SpillStore()->PagesReloadedTotal() == 0);
    mgr.ReleaseSequence(0, 33, false);
    for (int step = 1; step <= 32; ++step) {
      const bool exact = rng() % 5 == 0, other = rng() % 5 == 0;
      const int suffix = tail + int(rng() % 5) - 2;
      auto ids = Seq(n + suffix, salt);
      ++ids[n];
      const bool eligible = !exact && !other && suffix >= tail;
      std::ranges::fill(storage.slot_ckpt[0], 0);
      const auto tenant = other ? AblatedTenant(kLocalTenant) : kLocalTenant;
      const auto hit = mgr.OpenSequence(0, step, step, tenant, exact ? "exact" : "fast", ids, {},
                                        rng() % 2, "auto", true);
      CHECK(hit.admitted && hit.matched_tokens == (eligible ? size_t(n) : 0u) && !hit.matched_mtp_valid);
      CHECK(!hit.matched_decoder_valid);
      CHECK(storage.slot_ckpt[0].front() == (eligible ? tag : 0));
      CHECK(storage.slot_ckpt[0][storage.geom.encoder_checkpoint_bytes - 1] == (eligible ? tag : 0));
      CHECK(storage.slot_ckpt[0][storage.geom.encoder_checkpoint_bytes] == 0);
      if (eligible) ++restores;
      else ++misses;
      if (rng() % 2) mgr.PauseSequence(0, step, true);
      else mgr.ReleaseSequence(0, step, true);
      if (rng() % 4 == 0) {
        mgr.SpillColdPages(16);
        mgr.FlushSpills();
      }
      mgr.Pool().CheckInvariants();
    }
  }
  CHECK(restores > 40 && misses > 60);
  fs::remove_all(dir);
}

// A valid file checksum alone cannot establish decoder continuity. Inject a payload under the
// requested tenant, so even exact requests exercise the decoder check rather than a tenant miss.
static void TestFlashDiskTrailer() {
  const auto cfg = MakeFlashConfig();
  auto opts = Opts(16, 1, 1, 1, true);
  const auto dir = fs::current_path() / ("dsv41-flash-flags-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  opts.state_dir = dir.string();
  opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
  FakePagedStorage storage(cfg, true, 16, 1, 1, 1);
  {
    Dsv41PagedKvManager mgr(cfg, storage, opts);
    auto& store = *mgr.SpillStore();
    int seq = 0;
    const auto attempt = [&](std::string_view mode, std::array<uint8_t, 4> trailer, size_t expected,
                             bool dirty_padding = false) {
      const auto ids = Seq(204, ++seq);
      const auto key = spill_test::BlockKey(ids, 1, Dsv41PolicyTenant(kLocalTenant, mode));
      std::vector<uint8_t> payload(mgr.StoredCheckpointBytes());
      std::ranges::copy(trailer, payload.end() - 4);
      if (dirty_padding) payload[storage.geom.encoder_checkpoint_bytes] = 1;
      store.EnqueueSpill(0, key, std::vector<uint8_t>(storage.geom.page_payload_bytes));
      store.EnqueueGdpSpill(key, std::move(payload), {});
      store.Flush();
      (void)store.DrainCompleted();
      const auto hit = mgr.OpenSequence(0, seq, seq, kLocalTenant, mode, ids, {}, false, "auto", true);
      CHECK(hit.admitted && hit.matched_tokens == expected);
      mgr.ReleaseSequence(0, seq, false);
    };
    attempt("exact", {0, 0, 0, 0}, 64);  // Legacy full state.
    attempt("exact", {'D', 'V', 1, 2}, 64);
    attempt("exact", {'D', 'V', 1, 0}, 0);
    attempt("fast", {'D', 'V', 1, 0}, 64);
    attempt("fast", {'D', 'V', 1, 0}, 0, true);
    attempt("fast", {'D', 'V', 1, 1}, 0);  // MTP without decoder.
    attempt("fast", {'D', 'V', 1, 4}, 0);
    attempt("fast", {'D', 'V', 2, 2}, 0);
    attempt("fast", {0, 0, 0, 2}, 0);
  }
  fs::remove_all(dir);
}

static void TestFlashPausedPrefill() {
  const auto cfg = MakeFlashConfig();
  const auto ids = Seq(300, 3);
  const auto plan = PlanDsv41Prefill(cfg, int(ids.size()), false, false);
  CHECK(plan.begin == 160);
  FakePagedStorage storage(cfg, false, 16, 1, 1, 1);
  auto opts = Opts(16, 1, 1, 1);
  opts.cache_budget_bytes = 16ULL << 20;  // Two grid records and two partial tails.
  Dsv41PagedKvManager mgr(cfg, storage, opts);
  const auto r = mgr.OpenSequence(0, 1, 1, kLocalTenant, "fast", ids, {}, false, "auto", false);
  CHECK(r.admitted);
  for (const size_t n : {64, 97, 128, 160}) {
    auto st = EncoderAt(n, plan.begin);
    CHECK(!plan.HasWindow(int(n)));
    mgr.MarkWrittenTokens(1, n);
    CHECK(mgr.SequencePoolTokenCount(1) == ids.size() && mgr.WrittenTokens(1) == n);
    mgr.CanonicalizeCompletedBlocks(0, 1, n / 64);
    CHECK(mgr.CaptureCheckpoint(0, 1, r.effective_tenant, std::span(ids).first(n), {}, st, false));
    st.mtp_window_valid = true;
    st.mtp_pos = st.pos;
    CHECK(!Dsv41CheckpointCoherent(st));
    st.mtp_window_valid = false;
    st.pending_decoder_begin = int(n) - 1;
    CHECK(!Dsv41CheckpointCoherent(st));
    st.decoder_window_valid = true;
    CHECK(!Dsv41CheckpointCoherent(st));
  }
  mgr.PauseSequence(0, 1, true);
  for (const size_t n : {64, 97, 128, 160}) {
    auto branch = Seq(int(n) + Dsv41PrefillPlan::kTail, 3);
    ++branch[n];
    CHECK(mgr.PeekMatchTokens(kLocalTenant, "fast", branch, {}, false) == n);
    const auto hit = mgr.OpenSequence(0, n, n, kLocalTenant, "fast", branch, {}, false, "auto", true);
    std::printf("Flash pause prefix=%zu matched_tokens=%zu\n", n, hit.matched_tokens);
    CHECK(hit.admitted && hit.matched_tokens == n && !hit.matched_mtp_valid);
    mgr.ReleaseSequence(0, n, true);
  }
}

int main() {
  TestFlashPausedPrefill();
  TestFlashCheckpointWalk();
  TestFlashDiskTrailer();
  TestRefusedDiskCheckpointKeepsResident();
  TestDiskPlanSkipsCheckpointWithoutMtpWindow();
  TestLegacyDecoderIndex();
  TestDiskMtpFlagFollowsTheFile();
  TestSpillIdentityFollowsTokenizer();
  TestPartialDiskSnapshot();
  TestPartialTailsAfterSpill();
  test_util::TestPagedKeyReads();
  TestShutdownWriteThrough();
  TestDecoderSpill(PriorSpill::PendingDspark);
  TestDecoderSpill(PriorSpill::PendingEncoder);
  TestDecoderSpill(PriorSpill::StoredDecoder);
  TestSpillUpgradesDSparkWindow();
  TestStaleReleaseKeepsNewBinding();
  TestExactFlashByteMath();
  TestTinyGeometryAndValidation();
  TestDynamicExpandOomRollbackAndShrinkRelocation();
  TestPrefixSharingCheckpointsTenantIsolationAndSsdSpill();
  TestSecondCaptureOfTailEvictsNothing();
  TestLongerHitPromotesShortTail();
  TestOffGridCheckpointPartialTailAndMtp();
  TestLifoPauseSingleSessionCeilingAndStatusJson();
  TestDecodeHotPathAndOverflowPromotion();
  TestWrittenGuardExactMultipleCapAndSpeculativeCapacity();
  TestImageBoundaryClamp();
  CheckIdleContraction(45.0, true);
  CheckIdleContraction(45.0, false);
  CheckIdleContraction(0.0, false);
  CheckIdleContraction(0.0, true);
  CheckColdMaxIdle(600.0);
  CheckColdMaxIdle(0.0);
  TestIdleShrinkHighUsageThreshold();
  TestReleaseSegments();
  TestReleaseFinalizesPendingSpillOnce();
  TestReleasePrunesOffGridCheckpoints();
  TestCommitNeverWritesIntoSharedPage();
  TestSessionPoolPlan();
  TestH1_RoutedThinkingDoesNotCanonicalizeDecodeBlocks();
  TestH2_ReleaseSequenceFreshThermalAndStaleSampler();
  TestH3_TwoStreamTwoPagePoolLifoPause();
  TestH3AndL1_ServeEventsPausedAndStopPoolLimit();
  TestH4_ReloadPreservesMatchedInRamCheckpoint();
  TestH4_StageMissedImagesRange();
  TestM1_OrphanedOffGridCheckpointPruning();
  TestM2_PoolCliValidationAndStartupHeadroom();
  TestR2_M1_ReleaseKeepInCachePreservesMatchedPrefix();
  TestM3_ReloadSpilledPrefixWhenCanExpand();
  TestM4_EngramTokenMapContentHash();
  TestL2_OverflowSegmentBounds();
  TestL3_ShrinkTailPreservesProtectedFlag();
  TestBackoffZeroColdAndSharedCheckpointBudget();
  TestIncrementalCheckpointKeys();
  TestOffGridKeyBoundedStorage();
  TestPrivateRefreshReplacesKeyedCheckpoint();
  TestPrivateCheckpointKeyUpgrade();
  TestPeriodicDecodeCheckpointPolicyAndManager();
  TestPrefillCheckpointsBreakpointsPeriodicAndOrphanRelease();
  if (g_failures) {
    std::fprintf(stderr, "deepseekv41_unified_kv_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_unified_kv_test: all suites passed\n");
  return 0;
}
