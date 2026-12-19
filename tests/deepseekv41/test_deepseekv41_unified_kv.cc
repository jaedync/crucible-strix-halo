// Pure-host adversarial unit tests for the DeepSeek-V4.1 Phase 3D unified dynamic paged KV pool:
// exact Flash byte math, bitshift page addressing, dynamic segment expand/shrink/relocation, prefix sharing
// with O(1) turn checkpoints and tenant isolation, async SSD spill/reload, NVMe 73.0 C thermal guard,
// strict FIFO admission, live LIFO pause, single-session ceiling, and kv-pool telemetry JSON.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/ffi/deepseekv41_paged_kv.h"
#include "../../engine/model/deepseekv41/kv_pool_layout.h"
#include "../../engine/runtime/ablate_request.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <string>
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
  void ExtractTurnCheckpoint(int slot_idx, uint8_t* dst) override {
    std::memcpy(dst, slot_ckpt[size_t(slot_idx)].data(), geom.checkpoint_bytes);
  }
  void RestoreTurnCheckpoint(int slot_idx, const uint8_t* src) override {
    if (throw_on_restore_ckpt) throw std::runtime_error("injected RestoreTurnCheckpoint failure");
    std::memcpy(slot_ckpt[size_t(slot_idx)].data(), src, geom.checkpoint_bytes);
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
    CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, shared, kNoImages, Coherent(128), false));

    // Same tenant and policy: share both full pages with zero copies and restore the O(1) checkpoint.
    auto shared2 = shared;
    shared2.push_back(42);
    auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "exact=0", shared2, kNoImages, false, "auto", true);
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
    mgr.ReleaseSequence(0, 9, false);
  }
  fs::remove_all(spill_dir);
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
  CHECK(mgr.CaptureCheckpoint(0, 1, r1.effective_tenant, p, kNoImages, Coherent(100, true), false));
  mgr.ReleaseSequence(0, 1, true);

  auto p2 = p;
  p2.push_back(11);
  p2.push_back(12);
  auto r2 = mgr.OpenSequence(1, 2, 2, kLocalTenant, "", p2, kNoImages, true, "auto", true);
  CHECK(r2.admitted && r2.matched_tokens == 100u && r2.matched_mtp_valid);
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

// Session pool sizing: an explicit page count alone is one fixed segment; otherwise the host headroom sets the cap.
static void TestSessionPoolPlan() {
  const auto geom = ComputeDsv41PagedKvGeometry(MakeFlashConfig(), true);
  crucible::ffi::SessionConfig sc;
  CHECK(!crucible::ffi::deepseekv41::UseDsv41UnifiedKv(sc));
  sc.kv_pool_pages = 512;
  CHECK(crucible::ffi::deepseekv41::UseDsv41UnifiedKv(sc));
  auto o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8,
                                                               100ULL << 30);
  CHECK(o.pages_per_segment == 512u && o.min_segments == 1u && o.max_segments == 1u && o.max_slots == 2u);
  sc = {};
  sc.kv_pages_per_segment = 4096;
  sc.host_reserve_mib = 8192;
  const uint64_t seg = geom.SegmentAllocBytes(4096);
  const uint64_t fixed = 2 * (uint64_t(geom.fixed_slot_bytes) + geom.page_payload_bytes) + geom.page_payload_bytes;
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8,
                                                          (8192ULL << 20) + fixed + 10 * seg + seg / 2, "id");
  CHECK(o.pages_per_segment == 4096u && o.max_segments == 10u && o.min_segments == 2u && o.initial_segments == 2u);
  CHECK(o.spill_identity == "id" && o.tier == KvPrecisionTier::kNativeFp4Fp8 && o.mtp_enabled);
  // No headroom still leaves one segment; explicit segment bounds win; page counts round down to a power of two.
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 2, true, KvPrecisionTier::kNativeFp4Fp8, 0);
  CHECK(o.max_segments == 1u && o.min_segments == 1u);
  sc.kv_pages_per_segment = 3000;
  sc.kv_min_segments = 3;
  sc.kv_max_segments = 5;
  sc.state_dir = "/x";
  o = crucible::ffi::deepseekv41::PlanDsv41PagedKvOptions(sc, geom, 1, false, KvPrecisionTier::kBf16, 0);
  CHECK(o.pages_per_segment == 2048u && o.min_segments == 3u && o.max_segments == 5u && o.state_dir == "/x");
  CHECK(IsValidDsv41PagesPerSegment(o.pages_per_segment));
}

int main() {
  TestExactFlashByteMath();
  TestTinyGeometryAndValidation();
  TestDynamicExpandOomRollbackAndShrinkRelocation();
  TestPrefixSharingCheckpointsTenantIsolationAndSsdSpill();
  TestOffGridCheckpointPartialTailAndMtp();
  TestLifoPauseSingleSessionCeilingAndStatusJson();
  TestDecodeHotPathAndOverflowPromotion();
  TestWrittenGuardExactMultipleCapAndSpeculativeCapacity();
  TestImageBoundaryClamp();
  TestIdleShrinkHighUsageThreshold();
  TestCommitNeverWritesIntoSharedPage();
  TestSessionPoolPlan();
  if (g_failures) {
    std::fprintf(stderr, "deepseekv41_unified_kv_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_unified_kv_test: all suites passed\n");
  return 0;
}
