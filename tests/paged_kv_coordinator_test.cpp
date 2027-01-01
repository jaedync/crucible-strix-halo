// The shared paged KV layers with fake storage: the host checkpoint store, the segment controller and the slot-mapped
// coordinator. Family tests cover the same code with real page layouts.
#include "../engine/runtime/paged_kv_coordinator.h"
#include "../engine/runtime/fatal.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

// Counts down to one failed allocation. Negative: never fail.
static thread_local long g_fail_after = -1;
static thread_local long g_alloc_count = 0;

[[gnu::noinline]] void* operator new(size_t bytes) {
  ++g_alloc_count;
  if (g_fail_after >= 0 && g_fail_after-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  ++g_alloc_count;
  if (g_fail_after >= 0 && g_fail_after-- == 0) return nullptr;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
[[gnu::noinline]] void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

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
  size_t tokens = 0;
  std::vector<int> suffix{};
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return tokens; }
  std::span<const int> Suffix() const noexcept { return suffix; }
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
  bool throw_on_unbind = false;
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
    if (throw_on_unbind && pages.empty()) throw std::runtime_error("unbind failed");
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

HostPressureSample Host(uint64_t available, std::optional<double> psi = {}, std::optional<double> psi_full = {}) {
  HostPressureSample s;
  s.valid = true;
  s.host_available_bytes = available;
  s.psi_some_avg10 = psi;
  s.psi_full_avg10 = psi_full;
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
  assert(s.TotalBytes() == s.GridCount() * s.GridEntryBytes() + charges);
  std::vector<uint64_t> ids{0}, links;
  for (const auto& [cid, e] : s.Grid()) ids.push_back(e.record.id), links.push_back(e.record.before);
  for (const auto& e : s.OffGrid()) ids.push_back(e.record.id), links.push_back(e.record.before);
  std::ranges::sort(ids);
  assert(std::ranges::adjacent_find(ids) == ids.end());
  for (const uint64_t id : links) assert(std::ranges::binary_search(ids, id));  // each link names a stored checkpoint
}

// A pool and its store, with the calls that a family makes. The pages of each text stay in the pool.
struct CheckpointRig {
  KvPagePool pool;
  Store store;
  uint64_t seq = 0;
  int tag = 0;

  CheckpointRig(uint32_t pages, size_t grid_bytes, size_t budget)
      : pool({.total_pages = pages, .page_bytes = kPageBytes, .max_active_sequences = 2}),
        store(pool, grid_bytes, budget) {}

  void Open(std::span<const int> text, const StateTenant& tenant = kLocalTenant) {
    ++seq;
    assert(pool.OpenSequence(seq, tenant, text, {}, {}, seq));
    store.ReclaimEvicted(pool);
  }
  void Close() { pool.ReleaseSequence(seq, /*keep_in_cache=*/true); }
  // Saves the state after text, which ends at a page end.
  uint64_t SaveGrid(std::span<const int> text, const StateTenant& tenant = kLocalTenant) {
    Open(text, tenant);
    const size_t block = text.size() / kKvPageTokens - 1;
    const uint64_t cid = store.NextGridId();
    assert(pool.AttachGdpCheckpoint(seq, block, cid, kGridBytes));
    assert(store.StoreGrid(cid, {}, pool.SequenceBlockNode(seq, block), text.size()));
    Close();
    return cid;
  }
  // Saves the state after text, which ends inside a page.
  Store::OffGridIterator SaveTail(std::span<const int> text, size_t charge) {
    Open(text);
    OffGrid entry = Tail(text, charge);
    store.EvictForOffGrid(charge, entry.last_full_key, text);
    store.InsertOffGrid(std::move(entry));
    Close();
    return store.OffGrid().begin();
  }
  OffGrid Tail(std::span<const int> text, size_t charge) {
    const size_t blocks = text.size() / kKvPageTokens;
    const auto suffix = text.last(text.size() % kKvPageTokens);
    return {.last_full_key = blocks ? pool.SequenceBlockKey(seq, blocks - 1) : std::nullopt, .charge = charge,
            .tag = ++tag, .tokens = text.size(), .suffix = {suffix.begin(), suffix.end()}};
  }
  // The tokens of a prompt that the best stored checkpoint saves.
  size_t Match(std::span<const int> prompt) {
    const auto plan = pool.PlanPrefix(kLocalTenant, prompt);
    size_t best = 0;
    for (size_t b = 0; b < plan.matched_nodes.size(); ++b) {
      const auto meta = pool.GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      if (meta && store.FindGrid(meta->checkpoint_id)) best = (b + 1) * kKvPageTokens;
    }
    for (const auto& e : store.OffGrid()) {
      const size_t blocks = e.tokens / kKvPageTokens;
      if (e.tokens > prompt.size() || blocks > plan.matched_nodes.size()) continue;
      if (blocks && e.last_full_key->prefix_block_hash != plan.matched_hashes[blocks - 1]) continue;
      if (std::ranges::equal(e.suffix, prompt.subspan(blocks * kKvPageTokens, e.suffix.size()))) best = std::max(best, e.tokens);
    }
    return best;
  }
  // The rank of a stored grid checkpoint, or of a tail by its tag.
  Store::Ranked RankOf(uint64_t cid) {
    for (const auto& c : store.Rank()) if (c.grid_id == cid) return c;
    throw std::logic_error("not stored");
  }
  Store::Ranked RankOf(Store::OffGridIterator tail) {
    for (const auto& c : store.Rank()) if (c.off_grid == tail) return c;
    throw std::logic_error("not stored");
  }
};

std::vector<int> Joined(std::span<const int> start, const std::vector<int>& more) {
  std::vector<int> text(start.begin(), start.end());
  text.insert(text.end(), more.begin(), more.end());
  return text;
}

// A tail depends on its last full page even when that page has no grid checkpoint.
void TestTailRecoveryPrice() {
  auto storage = WithSegments(1);
  Kv<> owner(storage, Config(72, 1, 1, 2), 8 * kGridBytes);
  auto& pool = owner.Pool();
  auto& store = owner.Checkpoints();
  const auto header = Tokens(64, 1), tail = Tokens(4097, 2);
  assert(pool.OpenSequence(1, kLocalTenant, header, {}, {}, 1));
  const auto id = store.NextGridId();
  assert(pool.AttachGdpCheckpoint(1, 0, id, kGridBytes));
  assert(store.StoreGrid(id, {}, pool.SequenceBlockNode(1, 0), 64));
  assert(pool.ReleaseSequence(1));
  assert(pool.OpenSequence(2, kLocalTenant, tail, {}, {}, 2));
  store.InsertOffGrid({.last_full_key = pool.SequenceBlockKey(2, 63), .charge = kGridBytes + 4,
                       .tokens = tail.size(), .suffix = {tail.back()}});
  assert(pool.ReleaseSequence(2));
  assert(pool.EvictOneColdLeaf({}, false).evicted);
  store.ReclaimEvicted(pool);
  store.PruneOrphans(pool, nullptr);
  assert(store.OffGridCount() == 1 && store.GridCount() == 0);
  assert(pool.PlanPrefix(kLocalTenant, tail, {}).matched_nodes.size() == 64);
  pool.CheckInvariants();
}

// Compare long suffixes back to a grid checkpoint or the root. A short
// common start must not hide the rest of the replay cost.
void TestLongRecoveryPrice() {
  for (bool tail : {false, true}) {
    for (size_t prior : {0, 1, 320}) {
      auto storage = WithSegments(1);
      Kv<> owner(storage, Config(768, 1, 1, 2), 4 * kGridBytes);
      auto& pool = owner.Pool();
      auto& store = owner.Checkpoints();
      const auto save = [&](uint64_t seq, size_t pages) {
        const auto id = store.NextGridId();
        assert(pool.AttachGdpCheckpoint(seq, pages - 1, id, kGridBytes));
        assert(store.StoreGrid(id, {}, pool.SequenceBlockNode(seq, pages - 1), pages * kKvPageTokens));
      };
      const auto longer = Tokens(512 * kKvPageTokens + tail, 1);
      const auto shorter = Tokens(256 * kKvPageTokens, 2);
      assert(pool.OpenSequence(1, kLocalTenant, longer, {}, {}, 1));
      if (prior) save(1, prior);
      if (tail) {
        store.InsertOffGrid({.last_full_key = pool.SequenceBlockKey(1, 511), .charge = kGridBytes + 4,
                             .tokens = longer.size(), .suffix = {longer.back()}});
      } else {
        save(1, 512);
      }
      assert(pool.ReleaseSequence(1));
      assert(pool.OpenSequence(2, kLocalTenant, shorter, {}, {}, 2));
      save(2, 256);
      assert(pool.ReleaseSequence(2));

      // One new page forces a single demand eviction.
      assert(pool.OpenSequence(3, kLocalTenant, Tokens(kKvPageTokens, 3), {}, {}, 3));
      store.ReclaimEvicted(pool);
      store.PruneOrphans(pool, nullptr);
      const bool keep_longer = 512 - prior > 256;
      assert(pool.PlanPrefix(kLocalTenant, longer).matched_nodes.size() == (keep_longer ? 512 : 511));
      assert(pool.PlanPrefix(kLocalTenant, shorter).matched_nodes.size() == (keep_longer ? 255 : 256));
      assert(store.OffGridCount() == size_t(tail && keep_longer));
      pool.CheckInvariants();
    }
  }
}

// A partial ancestor can resume the same text. A different suffix still
// needs the common pages, but cannot supply the recurrent state. A suffix of
// a full page or more is not a partial state, so it also supplies nothing.
void TestPartialAncestorRecoveryPrice() {
  for (size_t suffix : {size_t(1), size_t(0), size_t(kKvPageTokens), size_t(kKvPageTokens) + 1}) {
    const bool matches = suffix == 1;
    auto storage = WithSegments(1);
    Kv<> owner(storage, Config(768, 1, 1, 2), 4 * kGridBytes);
    auto& pool = owner.Pool();
    auto& store = owner.Checkpoints();
    const auto longer = Tokens(512 * kKvPageTokens, 1);
    const auto shorter = Tokens(256 * kKvPageTokens, 2);
    assert(pool.OpenSequence(1, kLocalTenant, longer, {}, {}, 1));
    const size_t cut = 492 * kKvPageTokens;
    store.InsertOffGrid({.last_full_key = pool.SequenceBlockKey(1, 491), .charge = kGridBytes + 4,
                         .tokens = cut + 1,
                         .suffix = suffix ? std::vector<int>(longer.begin() + cut, longer.begin() + cut + suffix)
                                          : std::vector<int>{-1}});
    store.InsertOffGrid({.last_full_key = pool.SequenceBlockKey(1, 511), .charge = kGridBytes + 4,
                         .tokens = longer.size() + 1, .suffix = {8}});
    assert(pool.ReleaseSequence(1));
    assert(pool.OpenSequence(2, kLocalTenant, shorter, {}, {}, 2));
    store.InsertOffGrid({.last_full_key = pool.SequenceBlockKey(2, 255), .charge = kGridBytes + 4,
                         .tokens = shorter.size() + 1, .suffix = {9}});
    assert(pool.ReleaseSequence(2));
    assert(pool.EvictOneColdLeaf({}, false).evicted);
    assert(pool.PlanPrefix(kLocalTenant, longer).matched_nodes.size() == (matches ? 511 : 512));
    assert(pool.PlanPrefix(kLocalTenant, shorter).matched_nodes.size() == (matches ? 256 : 255));
    pool.CheckInvariants();
  }
}

// A checkpoint at the front can survive hundreds of successive allocations
// while another conversation gives up pages with no restore point.
void TestSkipAncestorWalkForFreeVictim(bool hot) {
  const size_t pages = hot ? 1600 : 3;
  KvPagePool pool({.total_pages = uint32_t(2 * pages)});
  const auto left = Tokens(pages * kKvPageTokens, 1);
  const auto right = Tokens(pages * kKvPageTokens, 2);
  if (hot) {
    assert(pool.OpenSequence(1, kLocalTenant, left, {}, {}, 1));
    assert(pool.ReleaseSequence(1));
    assert(pool.OpenSequence(2, kLocalTenant, right, {}, {}, 2));
    assert(pool.ReleaseSequence(2));
  }
  assert(pool.OpenSequence(3, kLocalTenant, left, {}, {}, 3));
  assert(pool.AttachGdpCheckpoint(3, pages - 2, 1));
  assert(pool.AttachGdpCheckpoint(3, pages - 1, 2));
  assert(pool.ReleaseSequence(3));
  assert(pool.OpenSequence(4, kLocalTenant, right, {}, {}, 4));
  const auto free_victim = pool.GetPageTableView(4).page_ids[pages - 1];
  assert(pool.ReleaseSequence(4));
  std::vector<uint64_t> probes;
  pool.SetCheckpointRetention([&](uint64_t id) {
    probes.push_back(id);
    return KvPagePool::CheckpointRetention::Resident;
  });
  const auto result = pool.EvictOneColdLeaf({}, false);
  assert(result.evicted && result.page_id == free_victim);
  assert(probes == std::vector<uint64_t>{2});
  pool.CheckInvariants();
}

void TestStoreEvictionOrder() {
  CheckpointRig rig(64, kGridBytes, 400);
  Store& s = rig.store;
  std::vector<uint64_t> ids;
  for (int i = 1; i <= 4; ++i) ids.push_back(rig.SaveGrid(Tokens(64, i)));
  s.TouchGrid(ids[0]);  // A resume is a use, so the second one is now the oldest.
  ids.push_back(rig.SaveGrid(Tokens(64, 5)));
  assert(s.FindGrid(ids[0]) && !s.FindGrid(ids[1]) && s.GridCount() == 4);

  // A pinned payload stays, and an optional store gives up when only pinned payloads remain.
  const uint64_t pinned[] = {ids[2], ids[3], ids[0], ids[4]};
  rig.Open(Tokens(64, 6));
  const uint32_t node = rig.pool.SequenceBlockNode(rig.seq, 0);
  assert(!s.StoreGrid(100, {}, node, 64, pinned, /*optional=*/true));
  assert(s.GridCount() == 4 && !s.FindGrid(100));
  assert(s.StoreGrid(101, {}, node, 64, std::span(pinned, 1)));
  assert(s.FindGrid(ids[2]) && !s.FindGrid(ids[3]));
  CheckStore(s);
}

// Issue #375: grid checkpoints could use only the half of the budget that the off-grid ones did not hold, so the start that
// all requests share left the store at the 68th grid save. Old tails of prompts that no client continues held the rest.
void TestGridCheckpointsUseTheWholeBudget() {
  constexpr size_t kBudget = size_t(4096) << 20, kState = kNemoGdpCheckpointBytes;
  for (const int tails : {0, 5, 67}) {
    CheckpointRig rig(4096, kState, kBudget);
    for (int i = 0; i < tails; ++i) rig.SaveTail(Tokens(100, 1000 + i), kState + 100000);
    const auto start = Tokens(1024, 1);
    rig.SaveGrid(start);
    for (int i = 1; i < 90; ++i) rig.SaveGrid(Tokens(1024, 1 + i * 2));
    assert(rig.store.GridCount() == 90 && rig.Match(start) == 1024);
    assert(rig.store.OffGridCount() == std::min<size_t>(size_t(tails), 45));
    for (int i = 90; i < 200; ++i) rig.SaveGrid(Tokens(1024, 1 + i * 2));
    assert(rig.store.GridCount() >= 130 && rig.store.TotalBytes() <= kBudget);
    CheckStore(rig.store);
  }
}

// Issue #375: one stream saves many checkpoints of a long conversation. Its early ones leave first. An idle conversation and
// a system prompt that two conversations share keep theirs.
void TestBusyStreamKeepsIdleAndSharedCheckpoints() {
  for (const size_t step : {size_t(512), size_t(8192)}) {
    CheckpointRig rig(16384, kGridBytes, 12 * kGridBytes);
    const auto idle = Tokens(9000, 1), start = Tokens(32768, 100);
    rig.SaveTail(idle, kGridBytes);
    rig.SaveGrid(start);
    for (const int seed : {200, 300}) rig.SaveTail(Joined(start, Tokens(100, seed)), kGridBytes);
    rig.store.TouchGrid(rig.pool.GetNodeGdpCheckpoint(rig.pool.PlanPrefix(kLocalTenant, start).matched_nodes.back())->checkpoint_id);
    const auto busy = Tokens(64 * step, 5000);
    for (size_t turn = 1; turn <= 64; ++turn) {
      const auto text = std::span(busy).first(turn * step);
      if (turn % 4 == 0) rig.SaveTail(text.first(text.size() - 30), kGridBytes);
      rig.SaveGrid(text);
      assert(rig.Match(text) == text.size());
      assert(rig.store.TotalBytes() <= 12 * kGridBytes);
    }
    assert(rig.pool.Stats().cold_evictions == 0);
    assert(rig.Match(idle) == 9000);
    assert(rig.Match(Joined(start, Tokens(500, 400))) == 32768);
    CheckStore(rig.store);
  }
}

// The start that conversations share gets its checkpoint after a long conversation saved later ones. The later ones must link
// to it: the store would otherwise take it for an early part of one conversation.
void TestSharedStartSavedLateStays() {
  CheckpointRig rig(4096, kGridBytes, 12 * kGridBytes);
  const auto start = Tokens(10240, 1), first = Joined(start, Tokens(30720, 100)), second = Joined(start, Tokens(12800, 200));
  for (const size_t tokens : {4096, 16384, 28672, 40960}) rig.SaveGrid(std::span(first).first(tokens));
  rig.SaveGrid(start);
  for (size_t turn = 1; turn <= 50; ++turn) {
    rig.SaveGrid(std::span(second).first(start.size() + turn * 256));
    assert(rig.Match(start) == start.size());
  }
  assert(rig.Match(Joined(start, Tokens(100, 300))) == start.size());
}

// A single branch does not show where the client will return after compaction.
void TestSharedStartAfterTenTurns() {
  CheckpointRig rig(512, kGridBytes, 4 * kGridBytes);
  const auto chat = Tokens(28000, 1);
  const auto start = std::span(chat).first(8000);
  const auto id = rig.SaveGrid(start);
  rig.store.MarkSharedGrid(id);
  for (size_t turn = 1; turn <= 10; ++turn) {
    const auto text = std::span(chat).first(start.size() + turn * 2000);
    if (text.size() % kKvPageTokens) rig.SaveTail(text, kGridBytes);
    else rig.SaveGrid(text);
    assert(rig.Match(text) == text.size());
    assert(rig.store.TotalBytes() <= rig.store.CacheBudgetBytes());
  }
  assert(rig.Match(Joined(start, Tokens(512, 100))) == start.size());
  assert(rig.RankOf(id).to_end == 0);
  CheckStore(rig.store);
}

// A settings header alone must not displace a full-page start from the reserve.
void TestShortHeaderYieldsToSharedStart() {
  CheckpointRig rig(256, kGridBytes, 4 * kGridBytes);
  const auto start = rig.SaveGrid(Tokens(64, 1));
  rig.store.MarkSharedGrid(start);
  auto header = rig.SaveTail(Tokens(12, 2), kGridBytes);
  rig.store.MarkSharedOffGrid(*header);
  for (int i = 3; i <= 5; ++i) rig.SaveGrid(Tokens(2048, i));
  assert(rig.store.FindGrid(start) && rig.store.OffGridCount() == 0);
  CheckStore(rig.store);
}

void TestSharedStartsAcrossTenants() {
  CheckpointRig rig(2048, kGridBytes, 4 * kGridBytes);
  auto& store = rig.store;
  const auto chat = Tokens(2048, 1);
  for (int i = 1; i <= 32; ++i) {
    StateTenant tenant = kLocalTenant;
    tenant[0] = i;
    const auto start = rig.SaveGrid(std::span(chat).first(64), tenant);
    store.MarkSharedGrid(start);
    for (size_t n : {512, 1024, 1536, 2048}) {
      const auto turn = rig.SaveGrid(std::span(chat).first(n), tenant);
      assert(store.TotalBytes() <= store.CacheBudgetBytes());
      assert(store.FindGrid(turn) && store.FindGrid(start));
      CheckStore(store);
    }
  }
  assert(rig.Match(chat) == 0);
}

// A checkpoint between two stored ones takes over a part of the tokens that the later one saves.
void TestInteriorSaveLinksLaterCheckpoints() {
  CheckpointRig rig(1024, kGridBytes, 100 * kGridBytes);
  const auto text = Tokens(33000, 1);
  const auto first = [&](size_t tokens) { return std::span(text).first(tokens); };
  rig.SaveGrid(first(8192));
  const uint64_t late = rig.SaveGrid(first(32768));
  const auto tail = rig.SaveTail(first(33000), kGridBytes);
  assert(rig.RankOf(late).saved_tokens == 24576 && rig.RankOf(tail).saved_tokens == 232);
  const double alone = rig.RankOf(late).cost;

  const uint64_t between = rig.SaveGrid(first(16384));
  assert(rig.RankOf(between).saved_tokens == 8192 && rig.RankOf(between).to_end == 33000 - 16384);
  assert(rig.RankOf(late).saved_tokens == 16384 && rig.RankOf(late).cost < alone);
  const auto off_grid = rig.SaveTail(first(20010), kGridBytes);  // also in the page that a later checkpoint continues
  assert(rig.RankOf(off_grid).saved_tokens == 20010 - 16384 && rig.RankOf(late).saved_tokens == 32768 - 20010);

  // Another text that leaves this one inside that page does not continue the tail, and its start is now a fork.
  const uint64_t other = rig.SaveGrid(Joined(first(20000), Tokens(32, 7)));
  assert(rig.RankOf(other).saved_tokens == 20032 - 16384 && rig.RankOf(between).to_end == 0);
  rig.store.EraseGrid(other);

  // The next stored one takes over the tokens of one that leaves.
  rig.store.EraseOffGrid(off_grid);
  rig.store.EraseGrid(between);
  assert(rig.RankOf(late).saved_tokens == 24576 && rig.RankOf(tail).saved_tokens == 232);
}

// A page of an idle conversation can leave the pool for the disk and come back as another tree node. Its tail stays, and
// then has its place again.
void TestTailFindsItsPageAgain() {
  CheckpointRig rig(16, kGridBytes, 100 * kGridBytes);
  const auto text = Tokens(200, 1);
  const uint64_t grid = rig.SaveGrid(std::span(text).first(64));
  const auto tail = rig.SaveTail(text, kGridBytes);
  const uint32_t node = rig.pool.FindNode(*tail->last_full_key);
  assert(rig.RankOf(tail).saved_tokens == 136);
  for (int i = 0; i < 2; ++i) assert(rig.pool.EvictOneColdLeaf({}, /*allow_spill=*/false).evicted);
  rig.store.ReclaimEvicted(rig.pool);
  assert(rig.RankOf(tail).at.node == kInvalidTreeNode && rig.RankOf(tail).saved_tokens == 136);
  rig.SaveGrid(Tokens(128, 9));  // takes the free nodes
  rig.SaveGrid(std::span(text).first(192));
  assert(rig.pool.FindNode(*tail->last_full_key) != node && rig.RankOf(tail).saved_tokens == 8);
  assert(rig.RankOf(grid).saved_tokens == 64);
}

// With a state folder, the pages of an idle conversation go to disk and its tails stay. They must keep their links: 20 turn
// ends of one conversation would otherwise each count as its only checkpoint, and push out the only one of another.
void TestTailsWithoutPagesKeepTheirLinks() {
  CheckpointRig rig(4096, kGridBytes, 24 * kGridBytes);
  const auto turns = Tokens(8001, 1), single = Tokens(4010, 20);
  for (size_t turn = 1; turn <= 20; ++turn) rig.SaveTail(std::span(turns).first(6001 + 100 * turn), kGridBytes);
  const auto last = rig.store.OffGrid().begin();
  const int tag = rig.SaveTail(single, kGridBytes)->tag;
  while (rig.pool.EvictOneColdLeaf({}, /*allow_spill=*/false).evicted) {}
  rig.store.ReclaimEvicted(rig.pool);
  assert(rig.RankOf(last).at.node == kInvalidTreeNode && rig.RankOf(last).saved_tokens == 100);
  assert(rig.RankOf(std::next(last)).to_end == 100);
  for (int i = 0; i < 22; ++i) rig.SaveTail(Tokens(3001, 100 + 5 * i), kGridBytes);
  assert(std::ranges::count(rig.store.OffGrid(), tag, &OffGrid::tag) == 1);
  CheckStore(rig.store);

  // While a new checkpoint replaces the one that a kept link names, the link goes to the one before that.
  CheckpointRig replacing(16, kGridBytes, 100 * kGridBytes);
  const auto text = Tokens(200, 1);
  for (const size_t tokens : {64, 128}) replacing.SaveGrid(std::span(text).first(tokens));
  const auto tail = replacing.SaveTail(text, kGridBytes);
  assert(replacing.pool.EvictOneColdLeaf({}, /*allow_spill=*/false).evicted);
  const uint32_t page = replacing.pool.PlanPrefix(kLocalTenant, text).matched_nodes.at(1);
  assert(replacing.RankOf(tail).saved_tokens == 72);
  for (const auto& c : replacing.store.Rank({page, 128})) assert(c.off_grid != tail || c.saved_tokens == 136);
}

// A page can get another checkpoint while the store still holds the old payload. No match can reach that payload, so it
// leaves first.
void TestUnreachablePayloadLeavesFirst() {
  CheckpointRig rig(64, kGridBytes, 400);
  const auto text = Tokens(1280, 1);
  const uint64_t old = rig.SaveGrid(text), other = rig.SaveGrid(Tokens(64, 9));
  assert(rig.RankOf(old).cost > rig.RankOf(other).cost);
  rig.Open(text);
  assert(rig.pool.AttachGdpCheckpoint(rig.seq, 19, rig.store.NextGridId(), kGridBytes));
  rig.Close();
  assert(rig.RankOf(old).cost == 0 && rig.RankOf(old).at.node == kInvalidTreeNode);
  rig.store.EvictFor(kGridBytes, 2 * kGridBytes, {});
  assert(!rig.store.FindGrid(old) && rig.store.FindGrid(other));
}

void TestStoreRechargesAndProtects() {
  CheckpointRig rig(64, kGridBytes, 400);
  Store& s = rig.store;
  for (int i = 0; i < 3; ++i) rig.SaveTail(Tokens(70, i + 1), 100);
  const uint64_t grid = rig.SaveGrid(Tokens(128, 9));
  const OffGrid* oldest = &s.OffGrid().back();
  s.EvictFor(200, 400, {}, {}, oldest);
  assert(s.OffGridCount() == 1 && &s.OffGrid().back() == oldest && s.FindGrid(grid));
  s.EvictFor(400, 400, {}, {}, oldest);
  assert(s.OffGridCount() == 1 && s.GridCount() == 0);
  s.RechargeOffGrid(s.OffGrid().begin(), 40);
  assert(s.OffGridBytes() == 40);
  CheckStore(s);
}

void TestStoreMinimumBudget() {
  CheckpointRig rig(64, kGridBytes, 0);  // A store without a configured cache still holds four states.
  std::vector<uint64_t> ids;
  for (int i = 1; i <= 6; ++i) ids.push_back(rig.SaveGrid(Tokens(64, i)));
  assert(rig.store.GridCount() == 4 && rig.store.FindGrid(ids[2]) && !rig.store.FindGrid(ids[1]));
  CheckpointRig tails(64, kGridBytes, 0);
  for (int i = 1; i <= 6; ++i) tails.SaveTail(Tokens(70, i), kGridBytes);
  assert(tails.store.OffGridCount() == 2);
}

// The rules of the store, written again over whole texts. It knows no tree: a checkpoint comes before another one when its
// text starts the other text. One whose page left the pool keeps the link of the last save.
struct StoreModel {
  struct Saved {
    StateTenant tenant;
    std::vector<int> text;
    size_t bytes;
    CheckpointUse use;
    bool placed = true;  // its last full page is in the pool
    bool replaced = false;
    int64_t before = 0;  // 0: none
    uint64_t shared = 0;
  };
  static constexpr int64_t kIncoming = std::numeric_limits<int64_t>::max();
  struct Cost {
    size_t tokens, saved, to_end;
    double cost;
    bool operator==(const Cost&) const = default;
  };
  std::map<int64_t, Saved> saved;  // Positive keys are grid IDs, negative ones the tags of tails.
  uint64_t saves = 0, uses = 0;

  static bool Before(const Saved& a, const Saved& b) {
    return a.placed && b.placed && !a.replaced && !b.replaced && a.tenant == b.tenant && a.text.size() < b.text.size() &&
           std::equal(a.text.begin(), a.text.end(), b.text.begin());
  }
  static std::map<int64_t, int64_t> Links(const std::map<int64_t, Saved>& all) {
    std::map<int64_t, int64_t> before;
    for (const auto& [id, c] : all) {
      if (!c.placed) {
        int64_t kept = c.before;
        while (kept && all.at(kept).replaced) kept = all.at(kept).before;
        if (kept) before[id] = kept;
        continue;
      }
      const Saved* nearest = nullptr;
      for (const auto& [other, p] : all) {
        if (!Before(p, c) || (nearest && p.text.size() <= nearest->text.size())) continue;
        nearest = &p;
        before[id] = other;
      }
    }
    return before;
  }
  static void Remove(std::map<int64_t, Saved>& all, int64_t id) {
    const auto gone = all.extract(id);
    if (gone.empty()) return;
    for (auto& [other, c] : all) if (c.before == id) c.before = gone.mapped().before;
  }
  std::map<int64_t, Saved> With(const Saved& incoming) const {
    auto all = saved;
    for (auto& [id, c] : all) c.replaced = id > 0 && incoming.text.size() % kKvPageTokens == 0 &&
                                           c.tenant == incoming.tenant && c.text == incoming.text;
    all.emplace(kIncoming, incoming);
    return all;
  }
  void Save(int64_t id, const Saved& incoming) {
    const auto all = With(incoming);
    auto links = Links(all);
    saved.emplace(id, incoming);
    for (const auto& [other, c] : all) {
      if (c.replaced) continue;
      const int64_t before = links[other];
      saved.at(other == kIncoming ? id : other).before = before == kIncoming ? id : before;
    }
    ++saves, ++uses;
  }
  std::map<int64_t, Cost> Costs(const std::map<int64_t, Saved>& all) const {
    const auto before = Links(all);
    std::map<int64_t, std::vector<int64_t>> after;
    for (const auto& [id, other] : before) after[other].push_back(id);
    std::map<int64_t, Cost> costs;
    for (const auto& [id, c] : all) {
      const size_t tokens = c.replaced ? 0 : c.text.size();
      const size_t only = tokens - (before.contains(id) ? all.at(before.at(id)).text.size() : 0);
      int64_t end = id;
      while (!all.at(end).shared && after[end].size() == 1) end = after[end].front();
      const size_t to_end = all.at(end).text.size() - c.text.size();
      costs[id] = {tokens, only, to_end, double(only) * 2048 / double(2048 + to_end) / double(saves + 2 - c.use.save) /
                                             double(c.bytes)};
    }
    return costs;
  }
  size_t Bytes() const {
    size_t bytes = 0;
    for (const auto& [id, c] : saved) bytes += c.bytes;
    return bytes;
  }
  // The checkpoints that leave for `bytes`, in order.
  std::vector<int64_t> Victims(size_t bytes, size_t budget, const std::optional<Saved>& incoming,
                               std::span<const uint64_t> pinned = {}) const {
    auto all = incoming ? With(*incoming) : saved;
    std::vector<int64_t> out;
    for (size_t total = Bytes(); total + bytes > budget;) {
      const auto costs = Costs(all);
      std::map<uint64_t, int64_t, std::greater<>> marked;
      for (const auto& [id, c] : all) if (c.shared && !c.replaced) marked.emplace(c.shared, id);
      std::set<int64_t> reserved;
      size_t used = 0;
      for (const auto& [stamp, id] : marked) {
        if (used + all.at(id).bytes > budget / 4) continue;
        used += all.at(id).bytes;
        reserved.insert(id);
      }
      int64_t victim = 0;
      for (const auto& [id, cost] : costs) {
        if (id == kIncoming || (id > 0 && std::ranges::count(pinned, uint64_t(id)))) continue;
        const auto order = [&](int64_t key) { return std::tuple(reserved.contains(key), costs.at(key).cost, all.at(key).use.order); };
        if (!victim || order(id) < order(victim)) victim = id;
      }
      if (!victim) break;
      total -= all.at(victim).bytes;
      Remove(all, victim);
      out.push_back(victim);
    }
    return out;
  }
};

// Saves, matches, interior saves, second saves of one place, page evictions, smaller budgets and failed allocations in
// random order, for two tenants whose texts share their starts. After each step the store has the bytes, the links, the costs
// and the checkpoints of the model.
void FuzzStoreAgainstModel(uint32_t seed, std::array<int, 7>& seen) {
  constexpr size_t kBlocks = 5;
  std::mt19937 rng(seed);
  const auto pick = [&](size_t n) { return size_t(rng()) % n; };
  const size_t budget = (4 + seed % 5) * kGridBytes;
  std::array<StateTenant, 2> tenants{kLocalTenant, kLocalTenant};
  tenants[1][0] = 1;
  std::vector<std::vector<int>> texts;  // The first and the third block have two versions. The tails can leave inside a page.
  for (int version = 0; version < 8; ++version) {
    auto& text = texts.emplace_back();
    for (size_t block = 0; block <= kBlocks; ++block) {
      const int kind = block < 1 ? version / 4 : block < 2 ? 0 : version / 2 % 2;
      const auto ids = Tokens(kKvPageTokens, 10 * int(block + 1) + kind);
      text.insert(text.end(), ids.begin(), ids.end());
    }
    if (version % 2) for (size_t i = 4 * kKvPageTokens + 20; i < text.size(); ++i) text[i] += 500000;
  }
  CheckpointRig rig(24, kGridBytes, budget);
  Store& s = rig.store;
  StoreModel model;
  using Saved = StoreModel::Saved;

  const auto resident = [&](const Saved& c) {
    const size_t blocks = c.text.size() / kKvPageTokens;
    return blocks > 0 && rig.pool.PlanPrefix(c.tenant, c.text).matched_nodes.size() == blocks;
  };
  const auto sync_pages = [&] {
    for (auto it = model.saved.begin(); it != model.saved.end();) {
      auto& [id, c] = *it++;
      c.placed = resident(c);
      if (id > 0 && !c.placed) StoreModel::Remove(model.saved, id);
    }
  };
  const auto check = [&] {
    CheckStore(s);
    assert(s.TotalBytes() == model.Bytes() && s.TotalBytes() <= budget);
    const auto ranked = s.Rank();
    const auto costs = model.Costs(model.saved);
    assert(ranked.size() == costs.size() && s.GridCount() + s.OffGridCount() == costs.size());
    for (const auto& c : ranked) {
      const auto want = costs.find(c.off_grid ? -int64_t((*c.off_grid)->tag) : int64_t(c.grid_id));
      assert(want != costs.end());
      assert((want->second == StoreModel::Cost{c.at.tokens, c.saved_tokens, c.to_end, c.cost}));
      seen[0] += c.before != Store::kNone;
      seen[1] += c.off_grid && c.before != Store::kNone && c.to_end > 0;
      seen[6] += c.before != Store::kNone && c.at.node == kInvalidTreeNode;
    }
  };
  // Runs one call of the store that can evict, sometimes with a failed allocation. Returns whether it ended.
  const auto evicting = [&](const std::vector<int64_t>& victims, bool can_fail, auto call) {
    bool ended = true;
    if (can_fail && pick(4) == 0) g_fail_after = long(pick(40));
    try {
      call();
    } catch (const std::bad_alloc&) {
      ended = false;
      ++seen[2];
    }
    g_fail_after = -1;
    // A failed call removed the first victims and added nothing.
    bool gone = true;
    for (const int64_t id : victims) {
      const bool stored = id > 0 ? s.FindGrid(uint64_t(id)) != nullptr
                                 : std::ranges::any_of(s.OffGrid(), [&](const OffGrid& e) { return e.tag == -id; });
      assert(gone || stored);
      gone = !stored;
      assert(gone || !ended);
      if (gone) StoreModel::Remove(model.saved, id);
      seen[3] += gone;
    }
    return ended;
  };

  for (int step = 0; step < 250; ++step) {
    const size_t op = pick(10);
    if (op < 6) {
      const auto& whole = texts[pick(texts.size())];
      const size_t tokens = pick(2) ? (1 + pick(kBlocks)) * kKvPageTokens : 1 + pick(whole.size() - 1);
      const StateTenant& tenant = tenants[pick(2)];
      const std::vector<int> text(whole.begin(), whole.begin() + long(tokens));
      rig.Open(text, tenant);
      sync_pages();
      const auto same = std::ranges::find_if(model.saved, [&](const auto& item) {
        return item.second.tenant == tenant && item.second.text == text;
      });
      seen[4] += std::ranges::any_of(model.saved, [&](const auto& item) {
        return item.second.tenant == tenant && item.second.text.size() > tokens &&
               std::equal(text.begin(), text.end(), item.second.text.begin());
      });
      Saved incoming{tenant, text, kGridBytes, {model.saves + 1, model.uses + 1}, tokens >= kKvPageTokens};
      if (tokens % kKvPageTokens == 0) {
        const size_t block = tokens / kKvPageTokens - 1;
        const uint64_t cid = s.NextGridId(), old = same == model.saved.end() ? 0 : uint64_t(same->first);
        const bool attach_first = pick(2);  // Hy4.1 stores the payload before it attaches the ID, the others after.
        const auto replace_id = [&] {
          assert(rig.pool.AttachGdpCheckpoint(rig.seq, block, cid, kGridBytes));
          s.EraseGrid(old);
          StoreModel::Remove(model.saved, int64_t(old));
        };
        if (attach_first) replace_id();
        std::vector<uint64_t> pinned;
        for (const auto& [id, c] : model.saved) if (id > 0 && pick(8) == 0) pinned.push_back(uint64_t(id));
        const auto victims = model.Victims(kGridBytes, budget, incoming, pinned);
        const uint32_t node = rig.pool.SequenceBlockNode(rig.seq, block);
        bool stored = false;
        evicting(victims, true, [&] { stored = s.StoreGrid(cid, {}, node, tokens, pinned, /*optional=*/true); });
        if (stored) model.Save(int64_t(cid), incoming);
        if (!attach_first && stored) {
          if (pick(4) == 0) {  // The attach failed.
            s.EraseGrid(cid);
            StoreModel::Remove(model.saved, int64_t(cid));
          } else {
            replace_id();
          }
        }
      } else if (same != model.saved.end()) {
        s.TouchOffGrid(std::ranges::find(s.OffGrid(), int(-same->first), &OffGrid::tag));
        same->second.use = {model.saves, ++model.uses};
      } else {
        incoming.bytes = 60 + pick(100);
        OffGrid entry = rig.Tail(text, incoming.bytes);
        const int tag = entry.tag;
        const auto victims = model.Victims(entry.charge, budget, incoming);
        if (evicting(victims, true, [&] { s.EvictForOffGrid(entry.charge, entry.last_full_key, text); }) &&
            evicting({}, true, [&] { s.InsertOffGrid(std::move(entry)); })) {
          model.Save(-tag, incoming);
        }
      }
      rig.Close();
    } else if (op == 6 && !model.saved.empty()) {
      auto& [id, c] = *std::next(model.saved.begin(), long(pick(model.saved.size())));
      if (id > 0) s.TouchGrid(uint64_t(id));
      else s.TouchOffGrid(std::ranges::find(s.OffGrid(), int(-id), &OffGrid::tag));
      c.use = {model.saves, ++model.uses};
    } else if (op == 7) {
      for (size_t n = 1 + pick(6); n > 0; --n) seen[5] += rig.pool.EvictOneColdLeaf({}, /*allow_spill=*/false).evicted;
      s.ReclaimEvicted(rig.pool);
      sync_pages();
    } else if (op == 8) {
      s.PruneOrphans(rig.pool, nullptr);
      for (auto it = model.saved.begin(); it != model.saved.end();) {
        const auto& [id, c] = *it++;
        if (!c.placed && c.text.size() >= kKvPageTokens) StoreModel::Remove(model.saved, id);
      }
    } else if (op == 9 && pick(4) == 0) {
      const size_t smaller = pick(budget + 1);
      evicting(model.Victims(0, smaller, {}), false, [&] { s.EvictFor(0, smaller, {}); });
      assert(s.TotalBytes() <= smaller);
    } else if (op == 9 && !model.saved.empty()) {
      auto& [id, c] = *std::next(model.saved.begin(), long(pick(model.saved.size())));
      if (id > 0) s.MarkSharedGrid(uint64_t(id));
      else s.MarkSharedOffGrid(*std::ranges::find(s.OffGrid(), int(-id), &OffGrid::tag));
      if (c.text.size() >= kKvPageTokens) c.shared = uint64_t(step + 1);
    }
    check();
  }
  rig.pool.CheckInvariants();
}

void TestStoreFuzzAgainstModel() {
  // Links, tails with links on both sides, failures, evictions, interior saves, page evictions, links without a page.
  std::array<int, 7> seen{};
  for (uint32_t seed = 0; seed < 32; ++seed) FuzzStoreAgainstModel(seed, seen);
  assert(seen[0] > 5000 && seen[1] > 200 && seen[2] > 200 && seen[3] > 1000 && seen[4] > 500 && seen[5] > 500 && seen[6] > 200);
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

// Issue #489: MemAvailable below reserve drains immediately until recovered, while PSI-only contraction
// rate-limits to one segment per 10s avg10 window and ignores some-only spikes when host RAM is plentiful.
void TestPressureContractionPolicy() {
  auto make_four_cold = [](Storage& storage) {
    storage = WithSegments(1);
    KvSegmentControllerConfig cfg = Config(4, 1, 4, 2);
    cfg.reserve_bytes = 4096;  // 4 segments (1024 B each); headroom band ends at 8192 B
    cfg.idle_shrink_seconds = 0.0;
    return cfg;
  };
  auto fill_four_cold = [](Kv<>& kv) {
    assert(kv.Open(0, 1, Tokens(16 * kKvPageTokens, 1)));
    kv.CanonicalizeCompletedBlocks(0, 1, 16);
    kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    assert(kv.Pool().AllocatedSegments() == 4 && kv.Pool().Counts().cold_cached_pages == 16);
  };

  // (a) Real MemAvailable deficit drains multiple segments in one call and stops once MemAvailable recovers,
  // even while the 10s PSI EWMA remains high; immediate follow-up respects the PSI cooldown.
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    kv.SetHostPressureOverrideForTest(std::nullopt);
    kv.SetHostPressureProbeForTest([&] {
      const uint32_t freed = 4 - kv.Pool().AllocatedSegments();
      return Host(cfg.reserve_bytes - 2048 + uint64_t(freed) * kv.SegmentBytes(), 25.0);
    });
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2 && storage.segments.size() == 2);
    // Still at reserve_bytes with high PSI some avg10, but inside the 10s cooldown from the deficit shrink.
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
    // A renewed MemAvailable deficit bypasses the PSI cooldown immediately.
    kv.SetHostPressureOverrideForTest(Host(cfg.reserve_bytes - 1, 0.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 1 && storage.segments.size() == 1);
  }
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    kv.SetHostPressureOverrideForTest(Host(cfg.reserve_bytes - 1, 0.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 1 && storage.segments.size() == 1);
  }

  // (b) High psi_some_avg10 with plentiful MemAvailable (e.g., capped sibling cgroup) does not evict cold KV,
  // and (c) within the headroom band above reserve_bytes it shrinks at most one segment per 10s cooldown.
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    const uint64_t headroom_end = cfg.reserve_bytes + nemochonk::kPsiHeadroomSegments * kv.SegmentBytes();
    kv.SetHostPressureOverrideForTest(Host(headroom_end, 35.0));
    kv.MaybeContractSegments();
    kv.AdvanceTimeForTest(std::chrono::seconds(20));
    kv.MaybeContractSegments();
    kv.SetHostPressureOverrideForTest(Host(uint64_t(1) << 40, 35.0, 9.9));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 4 && kv.Pool().Stats().cold_evictions == 0);

    kv.SetHostPressureOverrideForTest(Host(headroom_end - 1, 15.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.MaybeContractSegments();
    kv.AdvanceTimeForTest(std::chrono::seconds(5));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.AdvanceTimeForTest(std::chrono::seconds(6));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
  }

  // (d) Host-wide psi_full_avg10 >= 10.0 contracts even with plentiful MemAvailable, rate-limited by cooldown.
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    kv.SetHostPressureOverrideForTest(Host(uint64_t(1) << 40, 25.0, 10.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.AdvanceTimeForTest(std::chrono::seconds(5));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.AdvanceTimeForTest(std::chrono::seconds(6));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
  }

  // (e) Unknown MemAvailable (valid=false) with high psi_some_avg10 still shrinks safely, one segment per cooldown.
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    HostPressureSample no_meminfo{};
    no_meminfo.psi_some_avg10 = 15.0;
    kv.SetHostPressureOverrideForTest(no_meminfo);
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
  }

  // (f) Direct PsiContractionEligible checks: NaN/Inf, saturated headroom, reserve_bytes == 0, and LXC GPU counters.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const uint64_t umax = std::numeric_limits<uint64_t>::max();

    assert(!nemochonk::PsiContractionEligible(Host(0, qnan, qnan), 4096, 1024));
    assert(!nemochonk::PsiContractionEligible(Host(0, inf, inf), 4096, 1024));
    assert(!nemochonk::PsiContractionEligible(Host(0, -inf, -inf), 4096, 1024));
    assert(nemochonk::PsiContractionEligible(Host(umax, qnan, 10.0), 4096, 1024));
    assert(nemochonk::PsiContractionEligible(Host(0, 15.0, qnan), 4096, 1024));

    // Saturated headroom and reserve_bytes == 0.
    assert(nemochonk::PsiContractionEligible(Host(umax - 1, 15.0), 4096, umax));
    assert(nemochonk::PsiContractionEligible(Host(umax - 1, 15.0), umax, 1024));
    assert(nemochonk::PsiContractionEligible(Host(4095, 15.0), 0, 1024));
    assert(!nemochonk::PsiContractionEligible(Host(4096, 15.0), 0, 1024));
    assert(!nemochonk::PsiContractionEligible(Host(0, 15.0), 0, 0));
    assert(nemochonk::PsiContractionEligible(Host(0, 15.0, 10.0), 0, 0));

    // LXC containers: gpu_stale acts as unknown headroom, and low GPU free memory triggers despite plentiful host RAM.
    HostPressureSample stale = Host(uint64_t(1) << 40, 15.0, 0.0);
    stale.gpu_stale = true;
    assert(nemochonk::PsiContractionEligible(stale, 4096, 1024));
    stale.psi_some_avg10 = 9.9;
    assert(!nemochonk::PsiContractionEligible(stale, 4096, 1024));

    HostPressureSample lxc = Host(uint64_t(1) << 40, 15.0, 0.0);
    nemochonk::GpuMemCounters gpu{};
    gpu.gtt_total = 16384;
    gpu.gtt_used = 8192;  // gpu_free = 8192 == reserve(4096) + 4*1024
    lxc.gpu = gpu;
    assert(!nemochonk::PsiContractionEligible(lxc, 4096, 1024));
    lxc.gpu->gtt_used = 8193;  // gpu_free = 8191 < 8192
    assert(nemochonk::PsiContractionEligible(lxc, 4096, 1024));
    lxc.gpu->gtt_used = 20000;  // used > capacity clamps gpu_free to 0
    assert(nemochonk::PsiContractionEligible(lxc, 4096, 1024));
  }

  // (g) Idle contraction proceeds during the 10s PSI cooldown when idle_shrink_seconds < 10.0,
  // and manual shrinks leave last_psi_shrink_s_ unchanged.
  {
    Storage storage;
    auto cfg = make_four_cold(storage);
    cfg.idle_shrink_seconds = 2.0;
    Kv<> kv(storage, cfg);
    assert(kv.Open(0, 1, Tokens(16 * kKvPageTokens, 1)));
    kv.ReleaseSequence(0, 1, /*keep_in_cache=*/false);
    assert(kv.Pool().AllocatedSegments() == 4);
    kv.SetHostPressureOverrideForTest(Host(cfg.reserve_bytes + 512, 15.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.AdvanceTimeForTest(std::chrono::seconds(3));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
  }
  {
    Storage storage;
    const auto cfg = make_four_cold(storage);
    Kv<> kv(storage, cfg);
    fill_four_cold(kv);
    assert(kv.ShrinkTailSegmentNow(/*allow_spill_cold=*/false));
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.SetHostPressureOverrideForTest(Host(cfg.reserve_bytes + 512, 15.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
  }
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

// Issue #489: async retiring segments with an in-flight SSD spill must still arm the 10s PSI cooldown
// when TryFinalizeRetiringSegment finishes, for both PSI-only contraction and recovered reserve deficits.
void TestAsyncPressureContractionCooldown() {
  auto make_cfg = [](const DiskFolder& disk) {
    auto cfg = disk.Use(Config(4, 1, 4, 2));
    cfg.reserve_bytes = 4096;  // 4 segments (1024 B each); headroom band ends at 8192 B
    cfg.idle_shrink_seconds = 0.0;
    cfg.state_disk_write_delay_ms = 120;
    return cfg;
  };
  auto seed_with_tail_spill = [](Kv<>& kv) {
    // 14 of 16 pages leaves 2 free pages (== low_water), so ReleaseSequence keeps pages cold until SpillColdPages.
    assert(kv.Open(0, 1, Tokens(14 * kKvPageTokens, 1)));
    kv.CanonicalizeCompletedBlocks(0, 1, 14);
    kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    assert(kv.Pool().AllocatedSegments() == 4 && kv.Pool().Counts().cold_cached_pages == 14);
    assert(kv.SpillColdPages(1) == 1 && kv.Pool().Counts().spilling_pages == 1);
  };

  // PSI-only async retire arms cooldown when the spill completes and TryFinalizeRetiringSegment frees the segment.
  {
    const DiskFolder disk("crucible-coord-psi-async");
    Storage storage = WithSegments(1);
    const auto cfg = make_cfg(disk);
    Kv<> kv(storage, cfg);
    seed_with_tail_spill(kv);
    kv.SetHostPressureOverrideForTest(Host(cfg.reserve_bytes + 512, 15.0));
    kv.MaybeContractSegments();
    assert(kv.Pool().HasRetiringSegment() && kv.Pool().AllocatedSegments() == 4);
    kv.SpillStore()->Flush();
    kv.MaybeContractSegments();
    assert(!kv.Pool().HasRetiringSegment() && kv.Pool().AllocatedSegments() == 3);
    // Immediate follow-up tick must respect the 10s cooldown armed on finalization.
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.AdvanceTimeForTest(std::chrono::seconds(11));
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 2);
    kv.FlushSpills();
    kv.Pool().CheckInvariants();
  }

  // HostBelowReserve async retire that recovers MemAvailable >= reserve_bytes must also arm the PSI cooldown.
  {
    const DiskFolder disk("crucible-coord-deficit-async");
    Storage storage = WithSegments(1);
    const auto cfg = make_cfg(disk);
    Kv<> kv(storage, cfg);
    seed_with_tail_spill(kv);
    kv.SetHostPressureOverrideForTest(std::nullopt);
    kv.SetHostPressureProbeForTest([&] {
      const uint64_t avail = kv.Pool().AllocatedSegments() == 4 ? cfg.reserve_bytes - 1024 : cfg.reserve_bytes;
      return Host(avail, 25.0);
    });
    kv.MaybeContractSegments();
    assert(kv.Pool().HasRetiringSegment() && kv.Pool().AllocatedSegments() == 4);
    kv.SpillStore()->Flush();
    kv.MaybeContractSegments();
    assert(!kv.Pool().HasRetiringSegment() && kv.Pool().AllocatedSegments() == 3);
    kv.MaybeContractSegments();
    assert(kv.Pool().AllocatedSegments() == 3);
    kv.FlushSpills();
    kv.Pool().CheckInvariants();
  }
}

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
    assert(kv.Pool().AttachGdpCheckpoint(3, 1, 9, kGridBytes));
    assert(kv.Checkpoints().StoreGrid(9, std::vector<uint8_t>(kGridBytes), kv.Pool().SequenceBlockNode(3, 1), 128));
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
           R"("pages_spilled_total":0,"pages_reloaded_total":0,"checkpoints_reloaded_total":0,)"
           R"("write_failures_total":0,"last_write_error":null,"pages_dropped_total":0,"dropped_thermal":0,)"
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
  kv.SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));  // Under TSan on a busy host the writes took over 1 s.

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

// CRU-H11: AdmitAndBind must never leak an active KvPagePool sequence or GPU pages when admit_order_
// or written_tokens_ throws std::bad_alloc on initial open, partial-prefix reopen, or restore_checkpoint()==false reopen.
void TestAdmitAndBindOomRollsBackSequence() {
  // Helper: measure the exact allocation count of a cold KvPagePool::OpenSequence on a warmed pool
  // so we can deterministically fire std::bad_alloc immediately after pool_.OpenSequence returns true.
  auto measure_open_seq_allocs = [](const std::vector<int>& prompt) {
    KvPagePoolConfig pcfg;
    pcfg.pages_per_segment = 8;
    pcfg.min_segments = pcfg.initial_segments = pcfg.max_segments = 1;
    pcfg.total_pages = 8;
    pcfg.page_bytes = kPageBytes;
    pcfg.max_active_sequences = 2;
    KvPagePool pool(pcfg);
    // Warm the sequences_ hash bucket array so measurement reflects a steady-state OpenSequence.
    assert(pool.OpenSequence(1, kLocalTenant, prompt, {}, PoolClock{0.0, 0, 40.0}, 1, nullptr, 0, false));
    pool.ReleaseSequence(1, false);
    const long before = g_alloc_count;
    assert(pool.OpenSequence(2, kLocalTenant, prompt, {}, PoolClock{0.0, 0, 40.0}, 2, nullptr, 0, false));
    const long used = g_alloc_count - before;
    pool.ReleaseSequence(2, false);
    return used;
  };

  const auto prompt = Tokens(65, 1);  // 2 pages
  const long open_seq_allocs = measure_open_seq_allocs(prompt);

  // Path 1: Initial cold open OOM immediately after pool_.OpenSequence (admit_order_ / written_tokens_).
  {
    Storage storage = WithSegments(1);
    Kv<> kv(storage, Config(8, 1, 1, 2));
    // Warm pool_.sequences_ and storage.bound[0] buckets/capacity with one clean open+release.
    assert(kv.Open(0, 1, prompt));
    kv.ReleaseSequence(0, 1, false);
    assert(kv.Pool().Counts().free_pages == 8 && kv.Pool().ActiveSequenceCount() == 0);

    // Inject OOM at the exact allocation right after pool_.OpenSequence (open_seq_allocs),
    // and also at 0..open_seq_allocs-1 if pre-allocated before pool_.OpenSequence.
    // On unfixed code, after == open_seq_allocs throws inside admit_order_[seq_id] and leaks seq 2!
    std::string err;
    for (long after : {0L, 1L, open_seq_allocs, open_seq_allocs + 1}) {
      size_t matched = 0;
      const uint64_t seq = uint64_t(10 + after);
      bool threw = false;
      bool ok = false;
      g_fail_after = after;
      try {
        ok = kv.AdmitAndBind(0, seq, seq, kLocalTenant, prompt, {}, matched, err, [] { return false; });
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      g_fail_after = -1;
      if (threw) {
        assert(!kv.IsSequenceActive(seq));
        assert(!kv.Pool().HasSequence(seq));
        assert(kv.Pool().ActiveSequenceCount() == 0);
        assert(kv.Pool().Counts().free_pages == 8);
        assert(kv.SequenceAdmitOrder(seq) == 0 && kv.WrittenTokens(seq) == 0);
        assert(storage.bound[0].empty());
        kv.Pool().CheckInvariants();
      } else {
        assert(ok && kv.IsSequenceActive(seq));
        kv.ReleaseSequence(0, seq, false);
      }
    }
    // Follow-up open must succeed cleanly.
    size_t matched = 0;
    assert(kv.AdmitAndBind(0, 50, 50, kLocalTenant, prompt, {}, matched, err, [] { return false; }));
    kv.ReleaseSequence(0, 50, false);
    assert(kv.Pool().Counts().free_pages == 8 && kv.Pool().ActiveSequenceCount() == 0);
    kv.Pool().CheckInvariants();
  }

  // Path 2: restore_checkpoint() == false reopen OOM right after the reopen pool_.OpenSequence (line 418).
  {
    Storage storage = WithSegments(1);
    Kv<> kv(storage, Config(8, 1, 1, 2));
    // Publish block 0 on slot 0 so slot 1 matches 64 tokens.
    assert(kv.Open(0, 1, prompt));
    kv.CanonicalizeCompletedBlocks(0, 1, 1);
    // Warm slot 1 bound capacity.
    assert(kv.Open(1, 2, Tokens(65, 2)));
    kv.ReleaseSequence(1, 2, false);
    const uint32_t free_before = kv.Pool().Counts().free_pages;

    size_t matched = 64;
    std::string err;
    bool threw = false;
    bool ok = false;
    try {
      ok = kv.AdmitAndBind(1, 3, 3, kLocalTenant, prompt, {}, matched, err, [&] {
        // Arm OOM right after the reopen's pool_.OpenSequence returns true.
        g_fail_after = open_seq_allocs;
        return false;
      });
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_fail_after = -1;
    if (threw) {
      assert(!kv.IsSequenceActive(3) && !kv.Pool().HasSequence(3));
      assert(kv.Pool().ActiveSequenceCount() == 1);
      assert(kv.Pool().Counts().free_pages == free_before);
      assert(kv.SequenceAdmitOrder(3) == 0 && kv.WrittenTokens(3) == 0);
      assert(storage.bound[1].empty());
    } else {
      assert(ok && matched == 0 && kv.IsSequenceActive(3));
      kv.ReleaseSequence(1, 3, false);
    }
    kv.ReleaseSequence(0, 1, false);
    assert(kv.Pool().Counts().free_pages == 8 && kv.Pool().ActiveSequenceCount() == 0);
    kv.Pool().CheckInvariants();
  }

  // Path 3: restore_checkpoint() throwing std::bad_alloc rolls back cleanly.
  {
    Storage storage = WithSegments(1);
    Kv<> kv(storage, Config(8, 1, 1, 2));
    assert(kv.Open(0, 1, prompt));
    kv.CanonicalizeCompletedBlocks(0, 1, 1);
    const uint32_t free_before = kv.Pool().Counts().free_pages;
    size_t matched = 64;
    std::string err;
    bool threw = false;
    try {
      (void)kv.AdmitAndBind(1, 4, 4, kLocalTenant, prompt, {}, matched, err,
                            []() -> bool { throw std::bad_alloc(); });
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    assert(threw);
    assert(!kv.IsSequenceActive(4) && !kv.Pool().HasSequence(4));
    assert(kv.Pool().ActiveSequenceCount() == 1);
    assert(kv.Pool().Counts().free_pages == free_before);
    assert(kv.SequenceAdmitOrder(4) == 0 && kv.WrittenTokens(4) == 0);
    assert(storage.bound[1].empty());
    kv.ReleaseSequence(0, 1, false);
    kv.Pool().CheckInvariants();
  }

  // Path 4: partial-prefix eviction reopen (admit.matched_prefix_pages < matched / kKvPageTokens) with OOM
  // armed during WaitForAdmissionSpills still leaves zero leaked sequences or pages.
  {
    const auto dir = std::filesystem::temp_directory_path() / "crucible_coord_partial_oom_test";
    std::filesystem::remove_all(dir);
    Storage storage = WithSegments(1);
    auto cfg = Config(6, 1, 1, 3);
    cfg.state_dir = dir.string();
    cfg.spill_identity = "coord-partial-oom-v1";
    cfg.state_disk_write_delay_ms = 20;
    Kv<> kv(storage, cfg);
    // This case checks private reopen after four writes, not the deadline tested above.
    kv.SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));

    const auto b01_toks = Tokens(129, 1);
    const auto p_toks = Tokens(129, 1);
    assert(kv.Open(0, 1, Tokens(64, 1)));
    kv.CanonicalizeCompletedBlocks(0, 1, 1);
    assert(kv.Open(1, 2, b01_toks));
    kv.CanonicalizeCompletedBlocks(1, 2, 2);
    kv.PauseSequence(1, 2, true);
    size_t m_prom = 128;
    std::string err;
    assert(kv.AdmitAndBind(1, 3, 3, kLocalTenant, b01_toks, {}, m_prom, err, [] { return true; }));
    kv.PauseSequence(1, 3, true);

    auto t2 = kLocalTenant;
    t2[0] ^= 0x55;
    size_t m_t2 = 0;
    assert(kv.AdmitAndBind(1, 4, 4, t2, Tokens(256, 7), {}, m_t2, err, [] { return false; }));
    kv.MarkWrittenTokens(4, 256);
    kv.CanonicalizeCompletedBlocks(1, 4, 4);
    kv.PauseSequence(1, 4, true);
    assert(kv.SpillColdPages(4) == 4);

    SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = Tokens(128, 8);
    assert(kv.Admission().Submit(queued, kv.NowClock()).status == AdmitStatus::Queued);

    // Pre-allocate path works cleanly even when partial-prefix reopen executes after spill drain.
    size_t matched = 128;
    assert(kv.AdmitAndBind(1, 10, 10, kLocalTenant, p_toks, {}, matched, err, [] { return true; }));
    assert(matched == 0 && kv.WrittenTokens(10) == 0 && kv.SequenceAdmitOrder(10) > 0);
    kv.ReleaseSequence(1, 10, false);
    if (kv.Pool().HasSequence(50)) kv.Pool().ReleaseSequence(50, false);
    kv.ReleaseSequence(0, 1, false);
    kv.FlushSpills();
    kv.Pool().CheckInvariants();
    std::filesystem::remove_all(dir);
  }
}

// A step of the open rollback fails: the later steps still run, the caller gets the first error, and the fault counts as a
// device failure, so the C layer poisons the session.
void TestOpenRollbackRunsEachStep() {
  const auto prompt = Tokens(65, 1);
  const std::runtime_error first("restore failed");  // Made here: no allocation after the injection starts.
  const auto reopen = [&](Kv<>& kv, auto&& restore) {
    size_t matched = 64;
    std::string error;
    try {
      (void)kv.AdmitAndBind(0, 2, 2, kLocalTenant, prompt, {}, matched, error, restore);
      assert(!"restore must throw");
    } catch (const std::runtime_error& e) {
      assert(std::string_view(e.what()) == "restore failed");
    }
    g_fail_after = -1;
  };
  // release_fault: the release fails at its first allocation (the page is still cached then) or at the second one (the
  // page has left the cache). Negative: the release works and the unbind of the slot fails.
  for (const int release_fault : {0, 1, -1}) {
    Storage storage = WithSegments(1);
    Kv<> kv(storage, Config(8, 1, 1, 1));
    assert(kv.Open(0, 1, prompt));
    kv.CanonicalizeCompletedBlocks(0, 1, 1);
    // The release of a page with a checkpoint allocates a record of it.
    const uint64_t cid = kv.Checkpoints().NextGridId();
    assert(kv.Pool().AttachGdpCheckpoint(1, 0, cid, kGridBytes));
    assert(kv.Checkpoints().StoreGrid(cid, {}, kv.Pool().SequenceBlockNode(1, 0), 64));
    kv.Checkpoints().InsertOffGrid({.last_full_key = kv.Pool().SequenceBlockKey(1, 0), .charge = 10});
    kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
    assert(kv.Checkpoints().OffGridCount() == 1);

    const FatalScope call(FatalMode::kThrow);
    const auto failures = RecordedDeviceFailures();
    reopen(kv, [&]() -> bool {
      g_fail_after = release_fault;
      storage.throw_on_unbind = release_fault < 0;
      throw first;
    });
    assert(!kv.IsSequenceActive(2) && kv.SequenceAdmitOrder(2) == 0 && kv.WrittenTokens(2) == 0);
    if (release_fault >= 0) assert(storage.bound[0].empty());
    assert(kv.Checkpoints().OffGridCount() == (release_fault == 0 ? 1 : 0));  // The prune step ran.
    assert(RecordedDeviceFailures() == failures + 1);
  }
  // A rollback without a fault counts nothing.
  Storage storage = WithSegments(1);
  Kv<> kv(storage, Config(8, 1, 1, 1));
  assert(kv.Open(0, 1, prompt));
  kv.CanonicalizeCompletedBlocks(0, 1, 1);
  kv.ReleaseSequence(0, 1, /*keep_in_cache=*/true);
  const auto failures = RecordedDeviceFailures();
  reopen(kv, [&]() -> bool { throw first; });
  assert(RecordedDeviceFailures() == failures && storage.bound[0].empty());
  kv.Pool().CheckInvariants();
}

}  // namespace

int main() {
  TestTailRecoveryPrice();
  TestSkipAncestorWalkForFreeVictim(false);
  TestSkipAncestorWalkForFreeVictim(true);
  TestPartialAncestorRecoveryPrice();
  TestLongRecoveryPrice();
  TestStoreEvictionOrder();
  TestGridCheckpointsUseTheWholeBudget();
  TestBusyStreamKeepsIdleAndSharedCheckpoints();
  TestSharedStartSavedLateStays();
  TestSharedStartAfterTenTurns();
  TestShortHeaderYieldsToSharedStart();
  TestSharedStartsAcrossTenants();
  TestInteriorSaveLinksLaterCheckpoints();
  TestTailFindsItsPageAgain();
  TestTailsWithoutPagesKeepTheirLinks();
  TestUnreachablePayloadLeavesFirst();
  TestStoreRechargesAndProtects();
  TestStoreMinimumBudget();
  TestStoreFuzzAgainstModel();
  TestBypassTenantBytes();
  TestExpandStopsAtCeiling();
  TestPressureContractionPolicy();
  TestAsyncPressureContractionCooldown();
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
  TestAdmitAndBindOomRollsBackSequence();
  TestOpenRollbackRunsEachStep();
  for (uint32_t seed = 1; seed <= 4; ++seed) {
    FuzzCoordinator<false>(seed);
    FuzzCoordinator<true>(seed);
  }
  std::puts("paged_kv_coordinator_test: all passed");
}
