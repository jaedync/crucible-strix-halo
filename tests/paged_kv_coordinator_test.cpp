// The shared paged KV layers with fake storage: the host checkpoint store, the segment controller and the slot-mapped
// coordinator. Family tests cover the same code with real page layouts.
#include "../engine/runtime/paged_kv_coordinator.h"
#include "../engine/runtime/fatal.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

// Counts down to one failed allocation. Negative: never fail.
static thread_local long g_fail_after = -1;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_fail_after >= 0 && g_fail_after-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { ::operator delete(p); }

namespace {
using namespace crucible;
using nemochonk::HostPressureSample;
namespace fs = std::filesystem;
constexpr uint64_t kPageBytes = 256;
constexpr size_t kGridBytes = 100;

struct OffGrid {
  std::optional<PageKey> last_full_key{};
  size_t charge = 0;
  int tag = 0;
};
using Store = HostCheckpointStore<OffGrid>;

// A device whose rows hold the token of their position, so a test can compare the pages of a sequence with its text.
struct Storage {
  using Rows = std::array<int, kKvPageTokens>;
  std::set<uint32_t> segments;
  std::map<int, std::vector<int32_t>> bound;
  std::map<int32_t, Rows> pages;
  std::map<int, Rows> overflow;
  bool oom = false;
  bool throw_on_bind = false;
  bool fail_next_extract = false;
  bool fail_next_free = false;
  bool device_lost = false;
  int binds = 0;
  int overflow_copies = 0;
  int cow_copies = 0;
  int last_overflow_rows = 0;
  bool synced = false;

  bool TryAllocateSegment(uint32_t id) { return !oom && segments.insert(id).second; }
  void FreeSegment(uint32_t id) {
    assert(synced);  // The device must be idle before a segment is freed.
    synced = false;
    if (std::exchange(fail_next_free, false)) throw std::runtime_error("free failed");
    assert(segments.erase(id) == 1);
  }
  void Synchronize() { synced = true; }
  void BindSlotPages(int slot, std::span<const int32_t> pages) {
    if (throw_on_bind && !pages.empty()) throw std::runtime_error("bind failed");
    ++binds;
    bound[slot].assign(pages.begin(), pages.end());
  }
  void ExtractKvPage(int32_t pid, uint8_t* dst) {
    if (std::exchange(fail_next_extract, false)) throw std::runtime_error("read failed");
    if (device_lost) return HipFailed("injected", __FILE__, __LINE__, "page read");
    std::fill_n(dst, kPageBytes, uint8_t(pid));
  }
  void RestoreKvPage(int32_t, const uint8_t*) {}
  // A forward pass writes through the bound table. Rows past the last bound page go to the overflow page of the slot.
  void Forward(int slot, size_t position, std::span<const int> tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
      const size_t page = (position + i) / kKvPageTokens;
      Rows& rows = page < bound[slot].size() ? pages[bound[slot][page]] : overflow[slot];
      rows[(position + i) % kKvPageTokens] = tokens[i];
    }
  }
  bool Holds(std::span<const int32_t> table, std::span<const int> text) {
    for (size_t i = 0; i < text.size(); ++i)
      if (pages[table[i / kKvPageTokens]][i % kKvPageTokens] != text[i]) return false;
    return true;
  }
};

template <bool BindOnGrowthOnly>
struct TestPolicy : PagedStoragePolicy<Storage> {
  using PagedStoragePolicy::PagedStoragePolicy;
  using OffGridEntry = OffGrid;
  static constexpr std::string_view kBypassTag = "crucible-test-bypass-v1";
  static constexpr std::string_view kFamilyLabel = "testfamily";
  static constexpr bool kBindOnGrowthOnly = BindOnGrowthOnly;
  void CopyRelocatedPage(int32_t dst, int32_t src, int rows) {
    std::copy_n(storage_.pages[src].begin(), rows, storage_.pages[dst].begin());
  }
  void CopyOverflowToPage(int slot, int32_t dst, int rows) {
    std::copy_n(storage_.overflow[slot].begin(), rows, storage_.pages[dst].begin());
    ++storage_.overflow_copies;
    storage_.last_overflow_rows = rows;
  }
  void OnDecodeCowCopy(const CowCopyDesc&) { ++storage_.cow_copies; }
};
static_assert(PagedKvFamilyPolicy<TestPolicy<false>>);
static_assert(!std::is_polymorphic_v<PagedKvCoordinator<TestPolicy<false>>>);

HostPressureSample Host(uint64_t available, std::optional<double> psi = {}) {
  HostPressureSample s;
  s.valid = true;
  s.host_available_bytes = available;
  s.psi_some_avg10 = psi;
  return s;
}

template <bool BindOnGrowthOnly = false>
struct Kv : PagedKvCoordinator<TestPolicy<BindOnGrowthOnly>> {
  using Base = PagedKvCoordinator<TestPolicy<BindOnGrowthOnly>>;
  Kv(Storage& storage, KvSegmentControllerConfig cfg, size_t cache_bytes = 0)
      : Base(TestPolicy<BindOnGrowthOnly>(storage), std::move(cfg), kGridBytes, cache_bytes) {
    this->SetHostPressureOverrideForTest(Host(uint64_t(1) << 40));
  }
  using Base::AdmitAndBind;
  using Base::BypassTenant;
  using Base::CheapClock;
  using Base::Checkpoints;
  using Base::NowClock;
  using Base::SetAdmissionWaitBudgetForTest;
  // Opens a cold sequence and marks its prompt as written, as a finished prefill does.
  bool Open(int slot, uint64_t seq, const std::vector<int>& prompt) {
    std::string error;
    size_t matched = 0;
    if (!AdmitAndBind(slot, seq, seq, kLocalTenant, prompt, {}, matched, error, [] { return false; })) return false;
    this->MarkWrittenTokens(seq, prompt.size());
    return true;
  }
};

KvSegmentControllerConfig Config(uint32_t pps, uint32_t min_s, uint32_t max_s, uint32_t slots) {
  KvSegmentControllerConfig c;
  c.pages_per_segment = pps;
  c.min_segments = c.initial_segments = min_s;
  c.max_segments = max_s;
  c.max_active_sequences = slots;
  c.page_payload_bytes = kPageBytes;
  c.reserve_bytes = 0;
  return c;
}

Storage WithSegments(uint32_t n) {
  Storage s;
  for (uint32_t i = 0; i < n; ++i) s.segments.insert(i);
  return s;
}

std::vector<int> Tokens(size_t n, int seed) {
  std::vector<int> t(n);
  for (size_t i = 0; i < n; ++i) t[i] = seed * 1000 + int(i);
  return t;
}

const auto kNoPause = [](uint64_t) { assert(!"unexpected pause"); };

// ---- HostCheckpointStore ----

void CheckStore(const Store& s) {
  size_t charges = 0;
  for (const auto& e : s.OffGrid()) charges += e.charge;
  assert(s.OffGridBytes() == charges);
  assert(s.GridCount() == s.GridLruSize());
  assert(s.TotalBytes() == s.GridCount() * kGridBytes + charges);
}

void TestStoreEvictionOrder() {
  Store s(kGridBytes, 400);
  for (uint64_t id = 1; id <= 4; ++id) assert(s.StoreGrid(id, std::vector<uint8_t>(kGridBytes)));
  s.TouchGrid(1);  // A resume is a use, so 2 is now the oldest.
  assert(s.StoreGrid(5, std::vector<uint8_t>(kGridBytes)));
  assert(s.FindGrid(1) && !s.FindGrid(2) && s.GridCount() == 4);

  // A pinned payload stays, and an optional store gives up when only pinned payloads remain.
  const uint64_t pinned[] = {3, 4, 1, 5};
  assert(!s.StoreGrid(6, std::vector<uint8_t>(kGridBytes), pinned, /*optional=*/true));
  assert(s.GridCount() == 4 && !s.FindGrid(6));
  assert(s.StoreGrid(7, std::vector<uint8_t>(kGridBytes), std::span(pinned, 1)));
  assert(s.FindGrid(3) && !s.FindGrid(4));
  CheckStore(s);
}

void TestStoreSharesBudget() {
  // A grid insert takes from off-grid entries above half of the budget first, and an off-grid insert the reverse.
  Store s(kGridBytes, 400);
  for (int i = 0; i < 3; ++i) s.InsertOffGrid({.charge = 100, .tag = i});
  assert(s.StoreGrid(1, std::vector<uint8_t>(kGridBytes)));
  assert(s.StoreGrid(2, std::vector<uint8_t>(kGridBytes)));
  assert(s.OffGridCount() == 2 && s.GridCount() == 2);
  assert(s.OffGrid().front().tag == 2 && s.OffGrid().back().tag == 1);  // the oldest entry left

  const OffGrid* oldest = &s.OffGrid().back();
  s.EvictFor(200, 400, /*prefer_evict_off_grid=*/true, {}, oldest);
  assert(s.OffGridCount() == 2 && s.GridCount() == 0);  // half of the budget is not above half
  s.EvictFor(300, 400, /*prefer_evict_off_grid=*/true, {}, oldest);
  assert(s.OffGridCount() == 1 && &s.OffGrid().back() == oldest);
  CheckStore(s);

  s.RechargeOffGrid(s.OffGrid().begin(), 40);
  assert(s.OffGridBytes() == 40);
  CheckStore(s);
}

void TestStoreMinimumBudget() {
  Store s(kGridBytes, 0);  // A store without a configured cache still holds four states.
  for (uint64_t id = 1; id <= 6; ++id) assert(s.StoreGrid(id, std::vector<uint8_t>(kGridBytes)));
  assert(s.GridCount() == 4 && s.FindGrid(3) && !s.FindGrid(2));
}

void TestStoreFuzzWithFailedAllocations() {
  std::mt19937 rng(7);
  Store s(kGridBytes, 1200);
  uint64_t next = 0;
  int failures = 0;
  for (int step = 0; step < 20000; ++step) {
    const uint64_t id = next ? 1 + rng() % next : 1;
    std::vector<uint8_t> payload(kGridBytes);
    OffGrid entry{.charge = 1 + rng() % 300, .tag = step};
    const size_t before = s.TotalBytes();
    try {
      switch (rng() % 6) {
        case 0:
        case 1: {
          const uint64_t cid = rng() % 4 ? ++next : id;  // Some stores replace a resident ID.
          s.EraseGrid(cid);
          g_fail_after = rng() % 5;
          (void)s.StoreGrid(cid, std::move(payload));
          g_fail_after = -1;
          assert(s.FindGrid(cid));
          break;
        }
        case 2:
          s.EvictFor(entry.charge, 1200, /*prefer_evict_off_grid=*/false);
          g_fail_after = rng() % 2;
          s.InsertOffGrid(std::move(entry));
          g_fail_after = -1;
          break;
        case 3: s.TouchGrid(id); break;
        case 4: s.EraseGrid(id); break;
        case 5:
          if (s.OffGridCount()) {
            auto it = std::next(s.OffGrid().begin(), long(rng() % s.OffGridCount()));
            if (rng() % 2) s.TouchOffGrid(it);
            else s.EraseOffGrid(it);
          }
          break;
      }
    } catch (const std::bad_alloc&) {
      g_fail_after = -1;
      ++failures;
      assert(s.TotalBytes() <= before);  // A failed insert can evict, but it adds nothing.
    }
    CheckStore(s);
    assert(s.TotalBytes() <= 1200);
  }
  assert(failures > 500);
}

// ---- KvSegmentController ----

void TestBypassTenantBytes() {
  // SHA-256 of the tag and the little-endian nonce 1, from Python hashlib. The bytes name pages, so they cannot change.
  const auto want = ParseTenantHex("7c382bdd05009bdee9e65bb2d27b58f87d1b3b3a13f299c9056e216b7a97ae35");
  assert(want && EphemeralBypassTenant("crucible-test-bypass-v1", 1) == *want);
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(4, 1, 1, 1));
  const auto first = kv.BypassTenant();
  assert(first == *want && kv.BypassTenant() != first);
}

void TestExpandStopsAtCeiling() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 4, 2));
  storage.oom = true;
  assert(!kv.EnsurePagesOrExpand(8, 0));
  assert(kv.PressureCeiling() && kv.Pool().AllocatedSegments() == 1);
  // In the backoff, cold pages count as room and a satisfied request does not probe again.
  assert(!kv.NeedsLowWaterExpand(8, 0) && kv.NeedsLowWaterExpand(9, 0));
  storage.oom = false;
  kv.AdvanceTimeForTest(std::chrono::seconds(6));
  assert(kv.NeedsLowWaterExpand(8, 0) && kv.EnsurePagesOrExpand(8, 0));
  assert(!kv.PressureCeiling() && storage.segments.size() == 2);

  // Host memory: the next segment (8 pages) must fit above the reserve.
  kv.SetHostPressureOverrideForTest(Host(8 * kPageBytes - 1));
  assert(!kv.EnsurePagesOrExpand(24, 0) && kv.Pool().AllocatedSegments() == 2);
  kv.SetHostPressureOverrideForTest(Host(8 * kPageBytes));
  assert(kv.EnsurePagesOrExpand(16, 0) && kv.Pool().AllocatedSegments() == 3);
  assert(kv.ReleaseSegmentsJson(0).find("\"released_segments\":2") != std::string::npos);
  assert(storage.segments == std::set<uint32_t>{0});
}

void TestEvictColdPagesWithoutDisk() {
  // The coordinator only spills, so without a disk it keeps its cold pages. The segment controller can also drop them.
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 2));
  assert(kv.Open(0, 1, Tokens(256, 1)));
  kv.CanonicalizeCompletedBlocks(0, 1, 4);
  kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
  assert(kv.Pool().Counts().cold_cached_pages == 4);
  assert(kv.SpillColdPages(4) == 0 && kv.Pool().Counts().cold_cached_pages == 4);
  assert(kv.EvictColdPages(8, /*stop_when_refused=*/true).evicted == 1);
  const auto all = kv.EvictColdPages(8, /*stop_when_refused=*/false);
  assert(all.evicted == 3 && all.enqueued == 0 && kv.Pool().Counts().cold_cached_pages == 0);
}

struct DiskFolder {
  fs::path path;
  explicit DiskFolder(const char* name)
      : path(fs::temp_directory_path() / (std::string(name) + "-" + std::to_string(::getpid()))) {
    fs::remove_all(path);
  }
  ~DiskFolder() { fs::remove_all(path); }
  KvSegmentControllerConfig Use(KvSegmentControllerConfig cfg) const {
    cfg.state_dir = path.string();
    cfg.state_disk_gib = cfg.state_disk_write_gib_per_day = 1;
    cfg.spill_identity = "paged-kv-coordinator-test";
    return cfg;
  }
};

template <class F>
bool Throws(F f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

// A page that could not be read for the disk goes back to the pool. No completion will name it.
void TestFailedSpillReturnsItsPage() {
  const DiskFolder disk("crucible-coordinator-spill");
  Storage storage = WithSegments(1);
  Kv<> kv(storage, disk.Use(Config(8, 1, 1, 2)));
  assert(kv.Open(0, 1, Tokens(256, 1)));
  kv.CanonicalizeCompletedBlocks(0, 1, 4);
  kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
  storage.fail_next_extract = true;
  assert(Throws([&] { kv.SpillColdPages(4); }));
  const auto counts = kv.Pool().Counts();
  assert(counts.spilling_pages == 0 && counts.cold_cached_pages == 3 && counts.free_pages == 5);
  kv.Pool().CheckInvariants();
}

// A page read for the disk can fail in a release. The slot is free by then and can open again.
void TestFailedSpillInAReleaseFreesTheSlot() {
  const DiskFolder disk("crucible-coordinator-release");
  Storage storage = WithSegments(1);
  Kv<> kv(storage, disk.Use(Config(8, 1, 1, 2)));
  for (const uint64_t seq : {1, 2}) {  // The second request proves both pages.
    assert(kv.Open(0, seq, Tokens(129, 1)));
    kv.CanonicalizeCompletedBlocks(0, seq, 2);
    storage.fail_next_extract = seq == 2;
    assert(Throws([&] { kv.ReleaseSequence(0, seq, /*keep_in_cache=*/true); }) == (seq == 2));
    assert(storage.bound[0].empty());
  }
  assert(kv.Open(0, 3, Tokens(129, 1)) && kv.PageSpan(3).size() == 3);
  kv.Pool().CheckInvariants();
}

// A free of a session counts a failed device read and goes on. The buffer then has no rows of the page, so no page may
// reach the disk, where a later start would take it.
void TestCountedReadFailureWritesNoPage() {
  for (const bool lost : {false, true}) {
    const DiskFolder disk("crucible-coordinator-counted");
    Storage storage = WithSegments(1);
    {
      const FatalScope record(FatalMode::kRecord);
      Kv<> kv(storage, disk.Use(Config(8, 1, 1, 2)));
      for (const uint64_t seq : {1, 2}) {  // The second request proves both pages.
        assert(kv.Open(0, seq, Tokens(129, 1)));
        kv.CanonicalizeCompletedBlocks(0, seq, 2);
        storage.device_lost = lost && seq == 2;
        kv.ReleaseSequence(0, seq, /*keep_in_cache=*/true);
      }
      assert(kv.SpillColdPages(1) == 1);
      assert(!lost || kv.Pool().Counts().spilling_pages == 0);
      kv.Pool().CheckInvariants();
    }  // The close tries the queued pages again.
    const auto files = fs::recursive_directory_iterator(disk.path);
    const auto pages = std::count_if(begin(files), end(files), [](const auto& f) { return f.path().extension() == ".kvp"; });
    assert(pages == (lost ? 0 : 2));
  }
}

// A page read or a page upload can fail in a shrink. The active page that moved keeps its rows, and the evicted pages come
// back to the pool.
void TestFailedShrinkKeepsMovedPages() {
  for (const bool upload : {false, true}) {
    const DiskFolder disk("crucible-coordinator-shrink");
    Storage storage = WithSegments(1);
    Kv<> kv(storage, disk.Use(Config(4, 1, 2, 3)));
    const auto text = Tokens(64, 2);
    assert(kv.Open(0, 1, Tokens(256, 1)) && kv.Open(1, 2, text) && kv.Open(2, 3, Tokens(128, 3)));
    storage.Forward(1, 0, text);
    kv.CanonicalizeCompletedBlocks(2, 3, 2);
    assert(kv.Checkpoints().StoreGrid(9, std::vector<uint8_t>(kGridBytes)));
    assert(kv.Pool().AttachGdpCheckpoint(3, 1, 9, kGridBytes));
    kv.ReleaseSequence(2, 3, /*keep_in_cache=*/true);
    kv.ReleaseSequence(0, 1, /*keep_in_cache=*/false);
    assert(kv.PageSpan(2).front() >= 4 && kv.Pool().Counts().cold_cached_pages == 2);
    (upload ? storage.throw_on_bind : storage.fail_next_extract) = true;
    assert(Throws([&] { kv.ShrinkTailSegmentNow(/*allow_spill_cold=*/true); }));
    storage.throw_on_bind = false;
    const auto pages = kv.PageSpan(2);
    assert(pages.front() < 4 && storage.Holds(pages, text));
    assert(upload || storage.bound[1].front() == pages.front());
    assert(kv.Checkpoints().GridCount() == 0);
    assert(kv.Pool().Counts().spilling_pages == 0);
    kv.DrainSpillCompletions();
    assert(storage.segments == std::set<uint32_t>{0} && kv.Pool().AllocatedSegments() == 1);
    kv.Pool().CheckInvariants();
  }
}

// The pool keeps a retired segment until the storage has freed it, so a failed free can run again.
void TestFailedSegmentFreeCanRunAgain() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(4, 1, 2, 2));
  assert(kv.Open(0, 1, Tokens(256, 1)) && storage.segments.size() == 2);
  storage.fail_next_free = true;
  assert(Throws([&] { kv.ShrinkTailSegmentNow(/*allow_spill_cold=*/false); }));
  assert(storage.segments.size() == 2 && kv.Pool().AllocatedSegments() == 2);
  assert(kv.ShrinkTailSegmentNow(/*allow_spill_cold=*/false) && storage.segments.size() == 1);
  assert(kv.EnsurePagesOrExpand(4, 0) && storage.segments.size() == 2 && kv.Pool().AllocatedSegments() == 2);
}

std::string MaskTime(std::string json) {
  const std::string field = "\"timestamp_s\":";
  const size_t at = json.find(field) + field.size();
  return json.replace(at, json.find(',', at) - at, "T");
}

void TestStatusJsonBytes() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(4, 1, 2, 3));
  assert(kv.Open(0, 1, Tokens(65, 1)));
  kv.SetHostPressureOverrideForTest(Host(5000));
  KvSessionTelemetryItem item{.request_id = 9, .pool_seq_id = 1, .state = "decode", .prompt_tokens = 65,
                              .generated_tokens = 2, .spilled_pages = 1, .age_s = 1.256};
  const std::string head = R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,)";
  const auto tail = [](std::string page_bytes, std::string psi) {
    return R"("timestamp_s":T,"pages":{"page_tokens":64,"page_bytes":)" + page_bytes +
           R"(,"total_pages":4,"active_unique_pages":2,"active_shared_pages":0,"cold_cached_pages":0,)"
           R"("probation_pages":0,"protected_pages":0,"spilling_pages":0,"free_pages":2,"evictable_pages":0},)"
           R"("tokens":{"active_tokens":128,"cached_tokens":0,"free_tokens":128,"total_tokens":256,)"
           R"("dedup_saved_tokens":0},"segments":{"segment_bytes":1024,"pages_per_segment":4,"allocated_segments":1,)"
           R"("min_segments":1,"max_segments":2,"allocated_bytes":1024,"max_bytes":2048,"host_available_bytes":5000,)"
           R"("reserve_bytes":0,"pressure_state":"normal","psi_some_avg10":)" + psi +
           R"(,"items":[{"id":0,"state":"active","pages_total":4,"pages_active":2,"pages_shared":0,"pages_cold":0,)"
           R"("pages_spilling":0,"pages_free":2}]},"sessions":{"active_streams":2,"max_streams":3,"paused_count":0,)"
           R"("fifo_queue_depth":0,"items":[{"id":"req-9","state":"decode","prompt_tokens":65,"generated_tokens":2,)"
           R"("private_pages":2,"shared_prefix_pages":0,"spilled_pages":1,"age_s":1.26,"queue_wait_s":0.0,)"
           R"("paused_count":0}]},"spill":{"enabled":false,"state":"disabled","nvme_temp_c":null,)"
           R"("nvme_throttle_c":0.0,"spilled_pages_on_disk":0,"spilled_bytes_on_disk":0,"written_today_bytes":0,)"
           R"("daily_budget_bytes":322122547200,"write_rate_mb_s":0.00,"pending_bytes":0,)"
           R"("pages_spilled_total":0,"pages_reloaded_total":0,"pages_dropped_total":0,"dropped_thermal":0,)"
           R"("dropped_write_cap":0,"dropped_queue_full":0,"dropped_rate_limited":0},)"
           R"("stats":{"prefix_page_hits":0,"prefix_page_misses":2,)"
           R"("hit_rate":0.0000,"deduplicated_pages":0,"cow_copies":0,"cold_evictions":0,)"
           R"("idle_shrink_evicted_pages":0,"pressure_shrink_evicted_pages":0,"preemptions":0,"segment_expands":0,)"
           R"("segment_shrinks":0}})";
  };
  const auto check = [&](const KvTelemetryFormatOptions& format, const std::string& want) {
    const std::string got = MaskTime(kv.StatusJson(format, {&item, 1}, 2));
    if (got != want) std::fprintf(stderr, "got  %s\nwant %s\n", got.c_str(), want.c_str());
    assert(got == want);
  };
  check({.model_name = "test-model"}, head + R"("model":"test-model",)" + tail("256", "null"));
  check({.reported_page_bytes = 777, .psi_null_when_absent = false}, head + tail("777", "0.00"));
  kv.SetHostPressureOverrideForTest(Host(5000, 0.42));
  check({.psi_null_when_absent = false}, head + tail("256", "0.42"));
  // A reading that is not a number must not reach the JSON.
  kv.SetHostPressureOverrideForTest(Host(5000, std::numeric_limits<double>::quiet_NaN()));
  check({}, head + tail("256", "null"));
  check({.psi_null_when_absent = false}, head + tail("256", "0.00"));
}

void TestFixedPool() {
  Storage storage;
  KvSegmentControllerConfig cfg = Config(0, 1, 1, 2);
  cfg.total_pages = 6;
  Kv<> kv(storage, cfg);
  assert(kv.Pool().TotalPages() == 6 && !kv.EnsurePagesOrExpand(100, 0) && storage.segments.empty());
  assert(kv.StatusJson("", {}, 0).find("\"segment_bytes\":1536,") != std::string::npos);
}

// ---- PagedKvCoordinator ----

void TestDecodeUsesCachedClock() {
  const fs::path dir = fs::temp_directory_path() / ("paged-kv-coordinator-" + std::to_string(getpid()));
  {
    Storage storage = WithSegments(1);
    auto cfg = Config(16, 1, 1, 2);
    cfg.state_dir = dir.string();
    cfg.state_disk_max_temp_c = 73;
    cfg.spill_identity = "test-v1";
    Kv<> kv(storage, cfg);
    kv.SetNvmeTempOverrideForTest(45.0);
    assert(kv.Open(0, 1, Tokens(60, 1)));
    const uint64_t reads = kv.ThermalReadsForTest();
    const uint64_t probes = nemochonk::HostPressureReader::DrmProbesOnThisThread();
    const uint64_t day = kv.CheapClock().day_id;
    assert(day > 20260000);
    for (int i = 0; i < 300; ++i) {
      assert(kv.EnsureCapacityForStep(1, 1, true, kNoPause) == PagedCommitOutcome::Ok);
      assert(kv.CommitDecodeTokens(0, 1, std::span<const int>(&i, 1), true, true, kNoPause) == PagedCommitOutcome::Ok);
    }
    // ThermalReadsForTest counts each full clock, which reads the wall day and the sensor value.
    assert(kv.ThermalReadsForTest() == reads);
    assert(nemochonk::HostPressureReader::DrmProbesOnThisThread() == probes);
    assert(kv.WrittenTokens(1) == 360 && storage.overflow_copies == 5);
    // The cached clock still follows the sampler: a hot drive closes the gate without a full clock.
    kv.SetNvmeTempOverrideForTest(90.0);
    assert(kv.CheapClock().nvme_temp_c == 90.0 && kv.CheapClock().day_id == day);
    kv.TickMaintenance();
    assert(kv.ThermalReadsForTest() > reads + 1);
    kv.ReleaseSequence(0, 1, false);
  }
  fs::remove_all(dir);
}

template <bool BindOnGrowthOnly>
int BindsForDecode(int steps, bool canonicalize) {
  Storage storage = WithSegments(1);
  Kv<BindOnGrowthOnly> kv(storage, Config(16, 1, 1, 1));
  assert(kv.Open(0, 1, Tokens(64, 1)));
  const int before = storage.binds;
  for (int i = 0; i < steps; ++i)
    assert(kv.CommitDecodeTokens(0, 1, std::span<const int>(&i, 1), canonicalize, false, kNoPause) ==
           PagedCommitOutcome::Ok);
  const auto pages = kv.PageSpan(1);
  assert(std::equal(pages.begin(), pages.end(), storage.bound[0].begin(), storage.bound[0].end()));
  return storage.binds - before;
}

void TestBindPolicy() {
  assert(BindsForDecode<false>(130, true) == 130);
  assert(BindsForDecode<true>(130, true) == 3);
}

void TestCommitCrossesOnePage() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 1));
  assert(kv.Open(0, 1, Tokens(60, 1)));
  const auto run = Tokens(64, 2);
  assert(kv.CommitDecodeTokens(0, 1, run, false, false, kNoPause) == PagedCommitOutcome::Ok);
  assert(storage.overflow_copies == 1 && storage.last_overflow_rows == 60);
  try {
    (void)kv.CommitDecodeTokens(0, 1, Tokens(65, 3), false, false, kNoPause);
    assert(!"a commit larger than the overflow page must fail");
  } catch (const std::invalid_argument& e) {
    assert(std::string(e.what()).starts_with("testfamily paged kv:"));
  }
  assert(kv.WrittenTokens(1) == 124);
}

// A block that the device did not write yet must stay private.
void TestCanonicalizeOnlyWrittenBlocks() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 1));
  std::string error;
  size_t matched = 0;
  assert(kv.AdmitAndBind(0, 1, 1, kLocalTenant, Tokens(192, 1), {}, matched, error, [] { return false; }));
  kv.CanonicalizeCompletedBlocks(0, 1, 3);
  assert(!kv.Pool().SequenceBlockKey(1, 0));
  kv.MarkWrittenTokens(1, 130);
  kv.MarkWrittenTokens(1, 70);  // The count never moves back.
  kv.CanonicalizeCompletedBlocks(0, 1, 3);
  assert(kv.Pool().SequenceBlockKey(1, 1) && !kv.Pool().SequenceBlockKey(1, 2));
}

// While a request waits in the queue and another one runs, a later request must not pass it, even if its pages fit.
void TestAdmitKeepsFifoOrder() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 3));
  assert(kv.Open(0, 1, Tokens(64, 1)));
  SequenceRequest waiting;
  waiting.request_id = 50;
  waiting.prompt_tokens = Tokens(8 * 64, 5);
  assert(kv.Admission().Submit(waiting, kv.NowClock()).status == AdmitStatus::Queued);
  assert(!kv.Open(1, 2, Tokens(64, 2)) && storage.bound[1].empty());
  kv.ReleaseSequence(0, 1, false);
  assert(kv.Open(1, 2, Tokens(64, 2)));
}

void TestLifoPauseOrder() {
  // Four sequences of 2 pages fill the pool. The oldest one grows: newer peers pause newest first, and a sequence that
  // is itself the newest pauses itself.
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 4));
  for (uint64_t seq = 1; seq <= 4; ++seq) assert(kv.Open(int(seq) - 1, seq, Tokens(128, int(seq))));
  assert(kv.SequenceAdmitOrder(1) < kv.SequenceAdmitOrder(4) && kv.IsPoolTight());
  std::vector<uint64_t> paused;
  const auto record = [&](uint64_t victim) { paused.push_back(victim); };  // The coordinator must release the victim.
  assert(kv.EnsureCapacityForStep(4, 1, true, record) == PagedCommitOutcome::SelfPaused);
  assert((paused == std::vector<uint64_t>{4}) && storage.bound[3].empty() && kv.PressureCeiling());
  assert(kv.PageSpan(4).empty() && kv.WrittenTokens(4) == 0 && kv.SequenceAdmitOrder(4) == 0);

  // 3 pages promised to older peers plus one of its own need more than the 2 free pages: 3 pauses, 2 stays.
  assert(kv.EnsureCapacityForStep(1, 1, true, record, /*extra_reserved_pages=*/3) == PagedCommitOutcome::Ok);
  assert((paused == std::vector<uint64_t>{4, 3}) && kv.PageSpan(2).size() == 2);

  // Commit takes the same order. Without preemption it reports the ceiling and changes nothing.
  assert(kv.Open(2, 5, Tokens(256, 5)));
  const auto run = Tokens(1, 9);
  assert(kv.CommitDecodeTokens(0, 1, run, false, /*allow_preempt=*/false, kNoPause) ==
         PagedCommitOutcome::SingleSessionCeiling);
  assert(kv.SequencePoolTokenCount(1) == 128);
  paused.clear();
  assert(kv.CommitDecodeTokens(0, 1, run, false, true, record) == PagedCommitOutcome::Ok);
  assert((paused == std::vector<uint64_t>{5}) && kv.PageSpan(1).size() == 3 && kv.Pool().Stats().preemptions == 3);

  // A single session at the ceiling ends without a pause.
  kv.ReleaseSequence(1, 2, false);
  assert(kv.EnsureCapacityForStep(1, 6 * 64, true, kNoPause) == PagedCommitOutcome::SingleSessionCeiling);
}

void TestLateCloseKeepsNextOwner() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 1));
  assert(kv.Open(0, 1, Tokens(64, 1)));
  kv.PauseSequence(0, 1, true);
  assert(kv.Open(0, 2, Tokens(64, 2)) && !storage.bound[0].empty());
  kv.ReleaseSequence(0, 1, true);  // the late close of sequence 1
  assert(!storage.bound[0].empty() && kv.PageSpan(2).size() == 1);
}

// A discarded page leaves the pool without a cold eviction. The checkpoint that continues it must still go.
void TestDiscardDropsOrphanedCheckpoint() {
  for (const bool keep : {true, false}) {
    Storage storage = WithSegments(1);
    Kv<> kv(storage, Config(8, 1, 1, 1));
    assert(kv.Open(0, 1, Tokens(65, 1)));
    kv.CanonicalizeCompletedBlocks(0, 1, 1);
    kv.Checkpoints().InsertOffGrid({.last_full_key = kv.Pool().SequenceBlockKey(1, 0), .charge = 10});
    kv.ReleaseSequence(0, 1, keep);
    assert(kv.Checkpoints().OffGridCount() == (keep ? 1 : 0));
  }
}

void TestAdmitRollsBack() {
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 2));
  std::string error;
  size_t matched = 0;
  const auto prompt = Tokens(65, 1);
  const auto expect_clean = [&] {
    kv.Pool().CheckInvariants();
    assert(kv.Pool().Counts().free_pages == 8 && kv.Pool().ActiveSequenceCount() == 0);
    assert(kv.SequenceAdmitOrder(1) == 0 && kv.WrittenTokens(1) == 0);
  };
  storage.throw_on_bind = true;
  try {
    (void)kv.AdmitAndBind(0, 1, 1, kLocalTenant, prompt, {}, matched, error, [] { return true; });
    assert(!"bind must throw");
  } catch (const std::runtime_error&) {
  }
  storage.throw_on_bind = false;
  expect_clean();

  // Publish one page, so a second prompt matches it. A checkpoint that fails to restore leaves only the cached page.
  assert(kv.Open(0, 1, prompt));
  kv.CanonicalizeCompletedBlocks(0, 1, 1);
  matched = 64;
  try {
    (void)kv.AdmitAndBind(1, 2, 2, kLocalTenant, prompt, {}, matched, error,
                          []() -> bool { throw std::runtime_error("restore failed"); });
    assert(!"restore must throw");
  } catch (const std::runtime_error&) {
  }
  assert(storage.bound[1].empty() && kv.Pool().ActiveSequenceCount() == 1 && kv.SequenceAdmitOrder(2) == 0);
  // The slot is free again. A lost checkpoint admits the sequence with no matched tokens and private pages.
  assert(kv.AdmitAndBind(1, 2, 2, kLocalTenant, prompt, {}, matched, error, [] { return false; }));
  assert(matched == 0 && kv.WrittenTokens(2) == 0);
  assert(kv.PageSpan(2)[0] != kv.PageSpan(1)[0] && !kv.Pool().SequenceBlockKey(2, 0).has_value());

  // Refusals name the reason and leave no state.
  matched = 0;
  assert(!kv.AdmitAndBind(0, 77, 3, kLocalTenant, Tokens(9 * 64, 3), {}, matched, error, [] { return false; }));
  assert(error == "testfamily: prompt exceeds unified KV pool capacity");
  assert(!kv.AdmitAndBind(0, 77, 3, kLocalTenant, Tokens(8 * 64, 3), {}, matched, error, [] { return false; }));
  assert(error == "kv_pool_busy: waiting for unified KV pages (req=77)" && kv.PressureCeiling());
}

// Random opens, commits, pauses, releases, shrinks and expansions. After each step the device tables of the bound slots
// equal the pool's tables, and the segments that the storage holds are the segments that the pool counts.
template <bool BindOnGrowthOnly>
void FuzzCoordinator(uint32_t seed) {
  std::mt19937 rng(seed);
  Storage storage = WithSegments(1);
  constexpr int kSlots = 4;
  Kv<BindOnGrowthOnly> kv(storage, Config(8, 1, 3, kSlots));
  std::array<uint64_t, kSlots> owner{};
  std::array<std::vector<int>, kSlots> text;
  uint64_t next_seq = 0;
  int pauses = 0, expands = 0, shared = 0;
  const auto forget = [&](uint64_t victim) {
    ++pauses;
    for (auto& o : owner)
      if (o == victim) o = 0;
  };
  for (int step = 0; step < 6000; ++step) {
    const int slot = int(rng() % kSlots);
    const uint64_t seq = owner[size_t(slot)];
    const size_t segments = storage.segments.size();
    switch (rng() % 16) {
      case 0:
      case 1:
        if (const auto prompt = Tokens(1 + rng() % 400, int(rng() % 3)); !seq && kv.Open(slot, ++next_seq, prompt)) {
          owner[size_t(slot)] = next_seq;
          text[size_t(slot)] = prompt;
          storage.Forward(slot, 0, prompt);
          kv.CanonicalizeCompletedBlocks(slot, next_seq, 1 + rng() % 6);
        }
        break;
      case 2:
        if (seq) {
          kv.ReleaseSequence(slot, seq, rng() % 4 != 0);
          owner[size_t(slot)] = 0;
        }
        break;
      case 3: storage.oom = rng() % 3 == 0; break;
      case 4:
        kv.AdvanceTimeForTest(std::chrono::seconds(rng() % 60));
        kv.TickMaintenance();
        break;
      case 5: (void)kv.ShrinkTailSegmentNow(false); break;
      default:
        if (seq) {
          const auto run = Tokens(1 + rng() % 64, 100 + int(rng() % 5));
          if (rng() % 2 &&
              kv.EnsureCapacityForStep(seq, run.size(), true, forget) == PagedCommitOutcome::SelfPaused) break;
          auto& ids = text[size_t(slot)];
          storage.Forward(slot, ids.size(), run);
          if (kv.CommitDecodeTokens(slot, seq, run, rng() % 2, rng() % 2, forget) == PagedCommitOutcome::Ok)
            ids.insert(ids.end(), run.begin(), run.end());
        }
    }
    expands += storage.segments.size() > segments;
    shared += kv.Pool().ActiveSharedPageCount() > 0;
    kv.Pool().CheckInvariants();
    assert(storage.segments.size() == kv.Pool().AllocatedSegments());
    for (int i = 0; i < kSlots; ++i) {
      const auto pages = kv.PageSpan(owner[size_t(i)]);
      assert(std::equal(pages.begin(), pages.end(), storage.bound[i].begin(), storage.bound[i].end()));
      assert(kv.WrittenTokens(owner[size_t(i)]) == kv.SequencePoolTokenCount(owner[size_t(i)]));
      assert(!owner[size_t(i)] || storage.Holds(pages, text[size_t(i)]));
    }
  }
  assert(pauses > 50 && expands > 10 && shared > 50);
}

void TestMaxPoolCeilingSkipsPeerPause() {
  // A sequence that exceeds MaxTotalPages() returns SingleSessionCeiling without pausing peers.
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(4, 1, 1, 2));
  assert(kv.Open(0, 1, Tokens(192, 1)));
  assert(kv.Open(1, 2, Tokens(64, 2)));
  std::vector<uint64_t> paused;
  const auto record = [&](uint64_t v) { paused.push_back(v); };
  assert(kv.EnsureCapacityForStep(1, 65, true, record) == PagedCommitOutcome::SingleSessionCeiling);
  assert(paused.empty() && kv.IsSequenceActive(2));
  kv.ReleaseSequence(1, 2, false);
  kv.ReleaseSequence(0, 1, false);

  // While the pool can still grow later, OOM pauses the newest slot instead of ending it.
  Storage storage2 = WithSegments(1);
  Kv<> kv2(storage2, Config(2, 1, 2, 2));
  storage2.oom = true;
  assert(kv2.Open(0, 1, Tokens(64, 1)));
  assert(kv2.Open(1, 2, Tokens(64, 2)));
  assert(kv2.Pool().AllocatedSegments() == 1);
  assert(kv2.EnsureCapacityForStep(2, 1, true, record) == PagedCommitOutcome::SelfPaused);
  assert((paused == std::vector<uint64_t>{2}) && kv2.IsSequenceActive(1));
  kv2.ReleaseSequence(0, 1, false);
  kv2.Pool().CheckInvariants();
}

void TestRestoreFalseTightPoolRefusesCleanly() {
  // Pool has 3 pages: slot 0 holds 2 pages (B0 canonical + private B1). Slot 1 opens 2 pages matching B0
  // (needs 1 new page, fits). restore_checkpoint() returns false, and reopening unmatched needs 2 private pages
  // (2 + 2 = 4 > 3), so AdmitAndBind must release seq 2, detach slot 1, and return kv_pool_busy.
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(3, 1, 1, 2));
  const auto prompt = Tokens(128, 11);
  assert(kv.Open(0, 1, prompt));
  kv.CanonicalizeCompletedBlocks(0, 1, 1);
  size_t matched = 64;
  std::string error;
  assert(!kv.AdmitAndBind(1, 2, 2, kLocalTenant, prompt, {}, matched, error, [] { return false; }));
  assert(error.find("kv_pool_busy") != std::string::npos);
  assert(!kv.IsSequenceActive(2) && storage.bound[1].empty());
  assert(kv.IsSequenceActive(1) && kv.Pool().SequenceBlockKey(1, 0).has_value());
  kv.ReleaseSequence(0, 1, false);
  kv.Pool().CheckInvariants();
}

void TestPartialPrefixEvictionOpensPrivate() {
  // 2-block prefix B0 -> B1: slot 0 pins B0 active; B1 is cold protected; 4 Tenant-2 pages spill while
  // a 2-page Tenant-2 request waits in FIFO. When spill 1 completes, TryAdmitFront evicts B1 while B0 stays
  // active on slot 0. AdmitAndBind must drop matched to 0 and allocate private pages (not share B0).
  const auto dir = std::filesystem::temp_directory_path() / "crucible_coord_partial_evict_test";
  std::filesystem::remove_all(dir);
  Storage storage = WithSegments(1);
  auto cfg = Config(6, 1, 1, 4);
  cfg.state_dir = dir.string();
  cfg.spill_identity = "coord-partial-evict-v1";
  cfg.state_disk_write_delay_ms = 30;
  Kv<> kv(storage, cfg);

  const auto b0_toks = Tokens(64, 1);
  auto b01_toks = b0_toks;
  const auto b1_part = Tokens(64, 2);
  b01_toks.insert(b01_toks.end(), b1_part.begin(), b1_part.end());
  auto p_toks = b01_toks;
  p_toks.push_back(999);
  p_toks.push_back(1000);  // 130 tokens = 3 pages

  // Slot 0 pins B0 active throughout.
  assert(kv.Open(0, 1, b0_toks));
  kv.CanonicalizeCompletedBlocks(0, 1, 1);
  const int32_t slot0_b0_page = kv.PageSpan(1)[0];

  // Slot 1 creates B1 under B0, promotes B1 to Protected, then pauses.
  assert(kv.Open(1, 2, b01_toks));
  kv.CanonicalizeCompletedBlocks(1, 2, 2);
  kv.PauseSequence(1, 2, true);
  size_t m_prom = 128;
  std::string err;
  assert(kv.AdmitAndBind(1, 3, 3, kLocalTenant, b01_toks, {}, m_prom, err, [] { return true; }));
  kv.PauseSequence(1, 3, true);

  // Tenant 2 fills the remaining 4 pages and spills them.
  auto t2 = kLocalTenant;
  t2[0] ^= 0x55;
  size_t m_t2 = 0;
  assert(kv.AdmitAndBind(1, 4, 4, t2, Tokens(256, 7), {}, m_t2, err, [] { return false; }));
  kv.MarkWrittenTokens(4, 256);
  kv.CanonicalizeCompletedBlocks(1, 4, 4);
  kv.PauseSequence(1, 4, true);
  assert(kv.SpillColdPages(4) == 4);
  assert(kv.Pool().Counts().spilling_pages == 4 && kv.Pool().Counts().cold_cached_pages == 1);

  SequenceRequest queued;
  queued.request_id = 50;
  queued.tenant = t2;
  queued.prompt_tokens = Tokens(128, 8);
  assert(kv.Admission().Submit(queued, kv.NowClock()).status == AdmitStatus::Queued);

  size_t matched = 128;
  assert(kv.AdmitAndBind(1, 10, 10, kLocalTenant, p_toks, {}, matched, err, [] { return true; }));
  assert(matched == 0 && kv.WrittenTokens(10) == 0);
  assert(kv.PageSpan(10)[0] != slot0_b0_page);
  assert(!kv.Pool().SequenceBlockKey(10, 0).has_value());

  kv.ReleaseSequence(1, 10, false);
  if (kv.Pool().HasSequence(50)) kv.Pool().ReleaseSequence(50, false);
  kv.ReleaseSequence(0, 1, false);
  kv.FlushSpills();
  kv.Pool().CheckInvariants();
  std::filesystem::remove_all(dir);
}

void TestAdmissionWaitTotalDeadline() {
  // Verifies M1: the while loop around WaitForAdmissionSpills shares one steady_clock deadline across
  // drained completions instead of resetting the wait budget on every iteration.
  // Setup: 4-page pool, 1 protected cold page (B0), 3 spilling pages (50 ms delay each = 150 ms total),
  // 2-page queued FIFO request, and 115 ms total admission budget.
  // Spill 1 (~50 ms) admits FIFO req (evicting B0); spill 2 (~100 ms) satisfies stale plan (new_pages_needed=1)
  // so iteration 1 returns true; iteration 2 recomputes plan (new_pages_needed=2) and needs spill 3 (~150 ms).
  // With one shared 115 ms deadline, iteration 2 times out cleanly; a reset deadline would wait to 150 ms and succeed.
  const auto dir = std::filesystem::temp_directory_path() / "crucible_coord_deadline_test";
  std::filesystem::remove_all(dir);
  Storage storage = WithSegments(1);
  auto cfg = Config(4, 1, 1, 3);
  cfg.state_dir = dir.string();
  cfg.spill_identity = "coord-deadline-v1";
  cfg.state_disk_write_delay_ms = 100;
  Kv<> kv(storage, cfg);
  kv.SetAdmissionWaitBudgetForTest(std::chrono::milliseconds(250));

  const auto p = Tokens(67, 1);
  assert(kv.Open(0, 1, p));
  kv.CanonicalizeCompletedBlocks(0, 1, 1);
  kv.PauseSequence(0, 1, true);
  size_t mp = 64;
  std::string err;
  assert(kv.AdmitAndBind(0, 2, 2, kLocalTenant, p, {}, mp, err, [] { return true; }));
  kv.PauseSequence(0, 2, true);

  auto t2 = kLocalTenant;
  t2[0] ^= 0x55;
  size_t m2 = 0;
  assert(kv.AdmitAndBind(0, 3, 3, t2, Tokens(192, 9), {}, m2, err, [] { return false; }));
  kv.MarkWrittenTokens(3, 192);
  kv.CanonicalizeCompletedBlocks(0, 3, 3);
  kv.PauseSequence(0, 3, true);
  assert(kv.SpillColdPages(3) == 3);

  SequenceRequest queued;
  queued.request_id = 50;
  queued.tenant = t2;
  queued.prompt_tokens = Tokens(128, 7);
  assert(kv.Admission().Submit(queued, kv.NowClock()).status == AdmitStatus::Queued);

  size_t matched = 64;
  const bool ok = kv.AdmitAndBind(1, 10, 10, kLocalTenant, p, {}, matched, err, [] { return true; });
  assert(!ok && err.find("kv_pool_busy") != std::string::npos);
  assert(!kv.IsSequenceActive(10) && storage.bound[1].empty());

  if (kv.Pool().HasSequence(50)) kv.Pool().ReleaseSequence(50, false);
  kv.FlushSpills();
  kv.Pool().CheckInvariants();
  std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
  TestStoreEvictionOrder();
  TestStoreSharesBudget();
  TestStoreMinimumBudget();
  TestStoreFuzzWithFailedAllocations();
  TestBypassTenantBytes();
  TestExpandStopsAtCeiling();
  TestEvictColdPagesWithoutDisk();
  TestFailedSpillReturnsItsPage();
  TestFailedSpillInAReleaseFreesTheSlot();
  TestCountedReadFailureWritesNoPage();
  TestFailedShrinkKeepsMovedPages();
  TestFailedSegmentFreeCanRunAgain();
  TestStatusJsonBytes();
  TestFixedPool();
  TestDecodeUsesCachedClock();
  TestBindPolicy();
  TestCommitCrossesOnePage();
  TestCanonicalizeOnlyWrittenBlocks();
  TestAdmitKeepsFifoOrder();
  TestLifoPauseOrder();
  TestLateCloseKeepsNextOwner();
  TestDiscardDropsOrphanedCheckpoint();
  TestAdmitRollsBack();
  TestMaxPoolCeilingSkipsPeerPause();
  TestRestoreFalseTightPoolRefusesCleanly();
  TestPartialPrefixEvictionOpensPrivate();
  TestAdmissionWaitTotalDeadline();
  for (uint32_t seed = 1; seed <= 4; ++seed) {
    FuzzCoordinator<false>(seed);
    FuzzCoordinator<true>(seed);
  }
  std::puts("paged_kv_coordinator_test: all passed");
}
