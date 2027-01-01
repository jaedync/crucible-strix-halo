// Tests for KvSpillWriter upgrade retry on failed disk spill completion (PR-ISM-2 Q5).
#include "../engine/runtime/kv_segment_controller.h"
#include "../engine/runtime/kv_spill_policy.h"
#include "support/disk_test_dir.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// ASan-safe std::malloc-forwarding OOM injector (same pattern as snapshot_bytes_test.cpp).
thread_local long allocations_left = -1, allocations_failed = 0;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (allocations_left == 0) {
    ++allocations_failed;
    throw std::bad_alloc();
  }
  if (allocations_left > 0) --allocations_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (allocations_left == 0) {
    ++allocations_failed;
    return nullptr;
  }
  if (allocations_left > 0) --allocations_left;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

using namespace crucible;
using nemochonk::KvPageSpillStore;
using nemochonk::SpillStoreConfig;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kPagePayloadBytes = 256;
constexpr uint64_t kFileOverheadBytes = 144 + 32;  // header + SHA-256 digest

struct DummyOffGrid {
  std::optional<PageKey> last_full_key;
  size_t charge = 0;
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return 0; }
  std::span<const int32_t> Suffix() const noexcept { return {}; }
};

struct FakeKvStorage {
  uint64_t page_bytes = kPagePayloadBytes;
  bool TryAllocateSegment(uint32_t) { return true; }
  void FreeSegment(uint32_t) {}
  void Synchronize() {}
  void CopyRelocatedPage(int32_t, int32_t, int) {}
  void RebindSequences(const KvPagePool&, std::span<const uint64_t>) {}
  void ExtractKvPage(int32_t, uint8_t* dst) { std::memset(dst, 0x5a, page_bytes); }
  void RestoreKvPage(int32_t, const uint8_t*) {}
};

struct TempRoot {
  fs::path path;
  explicit TempRoot(const std::string& name) : path(PickDiskTestDir(name).path) {
    fs::permissions(path, fs::perms::owner_all);
  }
  ~TempRoot() {
    std::error_code ec;
    fs::permissions(path, fs::perms::owner_all, ec);
    fs::remove_all(path, ec);
  }
};

struct DirPermsGuard {
  fs::path dir;
  explicit DirPermsGuard(fs::path d, fs::perms perms) : dir(std::move(d)) { fs::permissions(dir, perms); }
  ~DirPermsGuard() {
    std::error_code ec;
    fs::permissions(dir, fs::perms::owner_all, ec);
  }
};

std::vector<int> MakePrompt(size_t tokens, int seed) {
  std::vector<int> ids(tokens);
  for (size_t i = 0; i < tokens; ++i) ids[i] = seed + int(i);
  return ids;
}

KvPagePoolConfig SmallPoolConfig() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 8;
  cfg.pages_per_segment = 8;
  cfg.min_segments = 1;
  cfg.initial_segments = 1;
  cfg.max_segments = 1;
  cfg.page_bytes = kPagePayloadBytes;
  cfg.max_active_sequences = 2;
  cfg.spill.daily_write_cap_bytes = kUnlimitedWriteBytes;
  cfg.spill.max_rate_bytes_per_sec = uint64_t(256) << 20;
  cfg.spill.burst_bytes = uint64_t(512) << 20;
  cfg.spill.max_pending_pages = 32;
  cfg.spill.max_pending_bytes = uint64_t(16) << 20;
  cfg.spill.max_pending_aux_bytes = uint64_t(16) << 20;
  return cfg;
}

SpillStoreConfig MakeStoreConfig(const fs::path& root, uint64_t max_disk_bytes) {
  SpillStoreConfig cfg;
  cfg.state_dir = root.string();
  cfg.max_disk_bytes = max_disk_bytes;
  cfg.page_payload_bytes = kPagePayloadBytes;
  cfg.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity("kv-spill-policy-test");
  cfg.log = [](const std::string&) {};
  return cfg;
}

// Creates one proven ColdCached full page with key returned via `key_out` and node via `node_out`.
void PopulateProvenColdPage(KvPagePool& pool, const std::vector<int>& tokens, PoolClock clk, PageKey& key_out,
                            uint32_t& node_out) {
  const StateTenant tenant{};
  // First open + release creates a ColdCached probation page.
  assert(pool.OpenSequence(1, tenant, tokens, {}, clk, 1));
  assert(pool.ReleaseSequence(1, /*keep_in_cache=*/true));
  // Second open hits the probation page and promotes it to proven.
  const PrefixPlan p2 = pool.PlanPrefix(tenant, tokens);
  assert(p2.matched_nodes.size() == 1 && p2.matched_hashes.size() == 1);
  node_out = p2.matched_nodes[0];
  key_out = PageKey{tenant, p2.matched_hashes[0], BlockDigest{}};
  assert(pool.OpenSequence(2, tenant, tokens, {}, clk, 2));
  assert(pool.ReleaseSequence(2, /*keep_in_cache=*/true));
}

// Q5 Scenario 1: existing .gdp on disk + refresh upgrade + max_disk_bytes failure on Proven ->
// CompleteSpills restores cid in Upgraded() -> next Proven overwrites stale .gdp with refreshed payload.
void TestMaxDiskBytesFailureRestoresUpgradedAndRetriesOnNextProven() {
  TempRoot root("kv_spill_policy_max_disk");
  constexpr size_t kOldCkptBytes = 256;
  constexpr size_t kRefreshedCkptBytes = 1024;
  const uint64_t kOldFileBytes = kFileOverheadBytes + kOldCkptBytes;
  const uint64_t kPageFileBytes = kFileOverheadBytes + kPagePayloadBytes;
  const uint64_t kSmallCap = kOldFileBytes + kPageFileBytes;  // fits old .gdp + .kvp, rejects 1024-byte upgrade
  const uint64_t kRoomyCap = uint64_t(16) << 10;

  KvPagePool pool(SmallPoolConfig());
  FifoAdmissionController admission(pool);
  HostCheckpointStore<DummyOffGrid> store_ckpts(pool, kRefreshedCkptBytes, 8 * kRefreshedCkptBytes);
  FakeKvStorage storage{};
  const PoolClock clk{1.0, 20261228, 40.0};
  const auto tokens = MakePrompt(kKvPageTokens, 100);
  PageKey key{};
  uint32_t node = kInvalidTreeNode;
  PopulateProvenColdPage(pool, tokens, clk, key, node);

  const std::vector<uint8_t> old_payload(kOldCkptBytes, 0x11);
  const std::vector<uint8_t> refreshed_payload(kRefreshedCkptBytes, 0x22);

  const uint64_t cid_refresh = store_ckpts.NextGridId();
  assert(store_ckpts.StoreGrid(cid_refresh, refreshed_payload, node, kKvPageTokens));
  store_ckpts.Upgraded().insert(cid_refresh);
  assert(pool.AttachGdpCheckpointByKey(key, kKvPageTokens, cid_refresh, kRefreshedCkptBytes));
  pool.QueueShutdownWriteThroughs(/*include_probation=*/false);

  {
    KvPageSpillStore spill(MakeStoreConfig(root.path, kSmallCap));
    // Seed existing stale .kvp and .gdp on disk.
    spill.EnqueueSpill(0, key, std::vector<uint8_t>(kPagePayloadBytes, 0x5a), clk.day_id, true);
    spill.EnqueueGdpSpill(key, old_payload, SpillTicket{}, clk.day_id, true);
    spill.Flush();
    const auto seed_done = spill.DrainCompleted();
    assert(seed_done.size() == 2 && seed_done[0].succeeded && seed_done[1].succeeded);
    assert(spill.HasPage(key) && spill.HasGdpCheckpoint(key));

    // Proven write-through attempts to write the 1024-byte refreshed .gdp under kSmallCap -> fails!
    KvSpillWriter writer{pool, spill, clk, storage, store_ckpts.Grid(), &store_ckpts.Upgraded(),
                         &store_ckpts.InFlightUpgrades()};
    assert(writer.Proven(64) == 1);
    assert(!store_ckpts.Upgraded().contains(cid_refresh));
    assert(store_ckpts.InFlightUpgrades().size() == 1);
    spill.Flush();
    auto done = spill.DrainCompleted();
    assert(done.size() == 1 && done[0].is_gdp && !done[0].succeeded);
    CompleteSpills(pool, admission, std::move(done), clk, &store_ckpts.InFlightUpgrades(), &store_ckpts.Upgraded(),
                   &store_ckpts.Grid());

    // Failed upgrade MUST restore cid_refresh into Upgraded() so a later Proven retries it.
    assert(store_ckpts.InFlightUpgrades().empty());
    assert(store_ckpts.Upgraded().contains(cid_refresh));
    std::vector<uint8_t> disk_bytes;
    assert(spill.TryReloadGdpCheckpoint(key, disk_bytes, kOldCkptBytes) && disk_bytes == old_payload);
  }

  // Reopen on the same directory with room for the refreshed checkpoint; stale .gdp is still scanned from disk.
  {
    KvPageSpillStore spill(MakeStoreConfig(root.path, kRoomyCap));
    assert(spill.HasGdpCheckpoint(key));
    pool.QueueShutdownWriteThroughs(/*include_probation=*/false);

    KvSpillWriter writer{pool, spill, clk, storage, store_ckpts.Grid(), &store_ckpts.Upgraded(),
                         &store_ckpts.InFlightUpgrades()};
    assert(writer.Proven(64) == 1);
    assert(store_ckpts.InFlightUpgrades().size() == 1);
    spill.Flush();
    auto done = spill.DrainCompleted();
    assert(done.size() == 1 && done[0].is_gdp && done[0].succeeded);
    CompleteSpills(pool, admission, std::move(done), clk, &store_ckpts.InFlightUpgrades(), &store_ckpts.Upgraded(),
                   &store_ckpts.Grid());

    assert(store_ckpts.InFlightUpgrades().empty());
    assert(!store_ckpts.Upgraded().contains(cid_refresh));
    std::vector<uint8_t> reloaded;
    assert(spill.TryReloadGdpCheckpoint(key, reloaded, kRefreshedCkptBytes));
    assert(reloaded == refreshed_payload);
  }
}

// Q5 Scenario 2: end-to-end KvSegmentController test on a single live store (same checkpoint size).
// Injects write failure on the upgrade pass, verifies Upgraded() is restored, then verifies the next
// Proven pass overwrites the stale .gdp on disk.
void TestSegmentControllerRestoresUpgradedOnFailedWriteAndOverwritesStaleGdp() {
  TempRoot root("kv_spill_policy_ctrl");
  constexpr size_t kCkptBytes = 512;

  KvSegmentControllerConfig cfg;
  cfg.total_pages = 8;
  cfg.max_active_sequences = 2;
  cfg.page_payload_bytes = kPagePayloadBytes;
  cfg.state_dir = root.path.string();
  cfg.state_disk_gib = 1;
  cfg.state_disk_write_gib_per_day = 100;
  cfg.spill_identity = "kv-spill-policy-ctrl";

  KvSegmentController<FakeKvStorage, FifoAdmissionController, DummyOffGrid> ctrl(
      FakeKvStorage{}, cfg, kCkptBytes, 8 * kCkptBytes);
  assert(ctrl.SpillStore() != nullptr);

  const PoolClock clk = ctrl.NowClock();
  const auto tokens = MakePrompt(kKvPageTokens, 200);
  PageKey key{};
  uint32_t node = kInvalidTreeNode;
  PopulateProvenColdPage(ctrl.Pool(), tokens, clk, key, node);

  // First checkpoint written cleanly to disk (stale baseline 0x11).
  const std::vector<uint8_t> old_payload(kCkptBytes, 0x11);
  const uint64_t cid_old = ctrl.Checkpoints().NextGridId();
  assert(ctrl.Checkpoints().StoreGrid(cid_old, old_payload, node, kKvPageTokens));
  assert(ctrl.Pool().AttachGdpCheckpointByKey(key, kKvPageTokens, cid_old, kCkptBytes));
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  assert(ctrl.EnqueueProvenWriteThroughs(64) >= 1);
  ctrl.SpillStore()->Flush();
  ctrl.DrainSpillCompletions();
  assert(ctrl.SpillStore()->HasPage(key) && ctrl.SpillStore()->HasGdpCheckpoint(key));
  const auto reports = [&](const std::string& counts) {
    return ctrl.StatusJson({}, {}, 0).find(counts) != std::string::npos;
  };
  assert(reports(R"("checkpoints_reloaded_total":0,"write_failures_total":0,"last_write_error":null,)"));

  // Refresh replaces the node's checkpoint with 0x22 and marks it Upgraded().
  const std::vector<uint8_t> refreshed_payload(kCkptBytes, 0x22);
  const uint64_t cid_new = ctrl.Checkpoints().NextGridId();
  assert(ctrl.Checkpoints().StoreGrid(cid_new, refreshed_payload, node, kKvPageTokens));
  ctrl.Checkpoints().Upgraded().insert(cid_new);
  assert(ctrl.Pool().AttachGdpCheckpointByKey(key, kKvPageTokens, cid_new, kCkptBytes));
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);

  // Make the page directory read-only so staging temp-file openat fails with EACCES.
  {
    DirPermsGuard ro(ctrl.SpillStore()->PageDirectory(), fs::perms::owner_read | fs::perms::owner_exec);
    assert(ctrl.EnqueueProvenWriteThroughs(64) == 1);
    assert(!ctrl.Checkpoints().Upgraded().contains(cid_new));
    ctrl.SpillStore()->Flush();
    ctrl.DrainSpillCompletions();
  }

  // Upgrade failed -> cid_new must be back in Upgraded(), stale 0x11 still on disk.
  assert(ctrl.Checkpoints().Upgraded().contains(cid_new));
  std::vector<uint8_t> disk_bytes;
  assert(ctrl.SpillStore()->TryReloadGdpCheckpoint(key, disk_bytes, kCkptBytes) && disk_bytes == old_payload);
  assert(reports(R"("checkpoints_reloaded_total":1,"write_failures_total":1,"last_write_error":"io errno=13",)"));

  // Directory writable again -> next Proven pass overwrites stale .gdp with 0x22.
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  assert(ctrl.EnqueueProvenWriteThroughs(64) == 1);
  ctrl.SpillStore()->Flush();
  ctrl.DrainSpillCompletions();

  assert(!ctrl.Checkpoints().Upgraded().contains(cid_new));
  assert(ctrl.SpillStore()->TryReloadGdpCheckpoint(key, disk_bytes, kCkptBytes) && disk_bytes == refreshed_payload);
  // A miss does not count. The last error stays after a good write.
  assert(!ctrl.SpillStore()->TryReloadGdpCheckpoint(PageKey{}, disk_bytes, kCkptBytes));
  assert(reports(R"("checkpoints_reloaded_total":2,"write_failures_total":1,"last_write_error":"io errno=13",)"));

  // Subsequent Proven pass sees Upgraded() is empty and disk already has .gdp -> queues nothing.
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  assert(ctrl.EnqueueProvenWriteThroughs(64) == 0);
}

// Q5 Scenario 3: if a checkpoint is evicted from HostCheckpointStore while its upgrade write is in flight,
// a write failure must NOT re-insert the evicted cid into Upgraded().
void TestEvictedCheckpointDuringFailedUpgradeIsNotRestored() {
  TempRoot root("kv_spill_policy_evict");
  constexpr size_t kCkptBytes = 512;

  KvSegmentControllerConfig cfg;
  cfg.total_pages = 8;
  cfg.max_active_sequences = 2;
  cfg.page_payload_bytes = kPagePayloadBytes;
  cfg.state_dir = root.path.string();
  cfg.state_disk_gib = 1;
  cfg.state_disk_write_gib_per_day = 100;
  cfg.spill_identity = "kv-spill-policy-evict";

  KvSegmentController<FakeKvStorage, FifoAdmissionController, DummyOffGrid> ctrl(
      FakeKvStorage{}, cfg, kCkptBytes, 8 * kCkptBytes);
  const PoolClock clk = ctrl.NowClock();
  const auto tokens = MakePrompt(kKvPageTokens, 300);
  PageKey key{};
  uint32_t node = kInvalidTreeNode;
  PopulateProvenColdPage(ctrl.Pool(), tokens, clk, key, node);

  const uint64_t cid_old = ctrl.Checkpoints().NextGridId();
  assert(ctrl.Checkpoints().StoreGrid(cid_old, std::vector<uint8_t>(kCkptBytes, 0x33), node, kKvPageTokens));
  assert(ctrl.Pool().AttachGdpCheckpointByKey(key, kKvPageTokens, cid_old, kCkptBytes));
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  ctrl.EnqueueProvenWriteThroughs(64);
  ctrl.SpillStore()->Flush();
  ctrl.DrainSpillCompletions();

  const uint64_t cid_new = ctrl.Checkpoints().NextGridId();
  assert(ctrl.Checkpoints().StoreGrid(cid_new, std::vector<uint8_t>(kCkptBytes, 0x44), node, kKvPageTokens));
  ctrl.Checkpoints().Upgraded().insert(cid_new);
  assert(ctrl.Pool().AttachGdpCheckpointByKey(key, kKvPageTokens, cid_new, kCkptBytes));
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);

  // Pause worker so we can evict cid_new from HostCheckpointStore while the upgrade write is in flight.
  ctrl.SpillStore()->SetWorkerPausedForTest(true);
  assert(ctrl.EnqueueProvenWriteThroughs(64) == 1);
  assert(!ctrl.Checkpoints().Upgraded().contains(cid_new));
  assert(ctrl.Checkpoints().InFlightUpgrades().size() == 1);

  // Also verify duplicate Proven while first upgrade is in flight does not re-queue a second upgrade write.
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  assert(ctrl.EnqueueProvenWriteThroughs(64) == 0);

  // Evict cid_new from host grid before the paused write fails.
  ctrl.Checkpoints().EraseGrid(cid_new);
  assert(ctrl.Checkpoints().FindGrid(cid_new) == nullptr);

  {
    DirPermsGuard ro(ctrl.SpillStore()->PageDirectory(), fs::perms::owner_read | fs::perms::owner_exec);
    ctrl.SpillStore()->SetWorkerPausedForTest(false);
    ctrl.SpillStore()->Flush();
    ctrl.DrainSpillCompletions();
  }

  assert(ctrl.Checkpoints().InFlightUpgrades().empty());
  assert(!ctrl.Checkpoints().Upgraded().contains(cid_new));
}

// PR-T1a: OOM inside upgrades->insert(cid) during CompleteSpills must not leak auxiliary spill
// reservations, leave spilling pages stuck, skip RestoreDailyWrittenBytes, or strand in_flight_upgrades.
void TestCompleteSpillsOomOnUpgradeRestoreStillCompletesBatch() {
  constexpr size_t kCkptBytes = 512;
  constexpr uint64_t kDayWritten = 4096;
  const PoolClock clk{1.0, 20261228, 40.0};
  bool saw_oom = false;

  for (long after = 0; after <= 8; ++after) {
    KvPagePool pool(SmallPoolConfig());
    FifoAdmissionController admission(pool);
    HostCheckpointStore<DummyOffGrid> store_ckpts(pool, kCkptBytes, 8 * kCkptBytes);

    const auto tokens = MakePrompt(kKvPageTokens, 400);
    PageKey key{};
    uint32_t node = kInvalidTreeNode;
    PopulateProvenColdPage(pool, tokens, clk, key, node);

    const uint64_t cid1 = store_ckpts.NextGridId();
    assert(store_ckpts.StoreGrid(cid1, std::vector<uint8_t>(kCkptBytes, 0x11), node, kKvPageTokens));
    const uint64_t cid2 = store_ckpts.NextGridId();
    assert(store_ckpts.StoreGrid(cid2, std::vector<uint8_t>(kCkptBytes, 0x22), node, kKvPageTokens));
    assert(store_ckpts.Upgraded().empty());

    SpillTicket aux1{}, aux2{};
    assert(pool.TryReserveAuxiliarySpill(kCkptBytes, clk, aux1) == SpillDecision::Enqueue);
    assert(pool.TryReserveAuxiliarySpill(kCkptBytes, clk, aux2) == SpillDecision::Enqueue);
    store_ckpts.InFlightUpgrades()[aux1.ticket_id] = cid1;
    store_ckpts.InFlightUpgrades()[aux2.ticket_id] = cid2;
    assert(pool.GetSpillBudget().PendingBytes() == 2 * kCkptBytes);

    const auto ev = pool.EvictOneColdLeaf(clk, /*allow_spill=*/true);
    assert(ev.evicted && ev.spill_decision == SpillDecision::Enqueue && pool.Counts().spilling_pages == 1);
    assert(pool.GetSpillBudget().PendingBytes() == 2 * kCkptBytes + kPagePayloadBytes);

    std::vector<nemochonk::CompletedSpill> done;
    done.push_back(nemochonk::CompletedSpill{kInvalidPageId, /*is_gdp=*/true, aux1, /*succeeded=*/false, 0, {}});
    done.push_back(nemochonk::CompletedSpill{ev.page_id, /*is_gdp=*/false, SpillTicket{}, /*succeeded=*/true,
                                             kPagePayloadBytes, KvDayWrites{clk.day_id, kDayWritten}});
    done.push_back(nemochonk::CompletedSpill{kInvalidPageId, /*is_gdp=*/true, aux2, /*succeeded=*/false, 0, {}});

    bool threw = false;
    allocations_failed = 0;
    allocations_left = after;
    try {
      CompleteSpills(pool, admission, std::move(done), clk, &store_ckpts.InFlightUpgrades(), &store_ckpts.Upgraded(),
                     &store_ckpts.Grid());
    } catch (const std::bad_alloc&) {
      threw = true;
      saw_oom = true;
    }
    allocations_left = -1;

    assert(pool.GetSpillBudget().PendingBytes() == 0);
    assert(pool.Counts().spilling_pages == 0);
    assert(store_ckpts.InFlightUpgrades().empty());
    assert(pool.GetSpillBudget().DayWrittenBytes() == kDayWritten);
    if (!threw) {
      assert(store_ckpts.Upgraded().contains(cid1) && store_ckpts.Upgraded().contains(cid2));
    }
  }
  assert(saw_oom);
}

// PR-T1a R1 H-1: OOM inside admission.CompleteSpill (TryAdmitFront on a non-empty FIFO queue)
// must not skip RestoreDailyWrittenBytes, leak later spilling/aux completions, or strand earlier
// in_flight_upgrades entries; first_error must also propagate when in_flight_upgrades is null.
void TestCompleteSpillsOomInAdmissionStillCompletesAllSpillsAndUpgrades() {
  constexpr size_t kCkptBytes = 512;
  constexpr uint64_t kDayWritten = 8192;
  const PoolClock clk{1.0, 20261228, 40.0};

  for (const bool with_upgrades : {true, false}) {
    KvPagePoolConfig cfg = SmallPoolConfig();
    cfg.total_pages = 4;
    cfg.pages_per_segment = 4;
    cfg.max_active_sequences = 2;
    KvPagePool pool(cfg);
    FifoAdmissionController admission(pool);
    HostCheckpointStore<DummyOffGrid> store_ckpts(pool, kCkptBytes, 8 * kCkptBytes);

    const StateTenant tenant{};
    const auto cold_tokens_1 = MakePrompt(kKvPageTokens, 500);
    const auto cold_tokens_2 = MakePrompt(kKvPageTokens, 700);
    assert(pool.OpenSequence(1, tenant, cold_tokens_1, {}, clk, 1));
    assert(pool.ReleaseSequence(1, /*keep_in_cache=*/true));
    assert(pool.OpenSequence(2, tenant, cold_tokens_2, {}, clk, 2));
    assert(pool.ReleaseSequence(2, /*keep_in_cache=*/true));

    const PrefixPlan p1 = pool.PlanPrefix(tenant, cold_tokens_1);
    const PrefixPlan p2 = pool.PlanPrefix(tenant, cold_tokens_2);
    assert(p1.matched_nodes.size() == 1 && p2.matched_nodes.size() == 1);

    const uint64_t cid1 = store_ckpts.NextGridId();
    assert(store_ckpts.StoreGrid(cid1, std::vector<uint8_t>(kCkptBytes, 0x11), p1.matched_nodes[0], kKvPageTokens));
    const uint64_t cid2 = store_ckpts.NextGridId();
    assert(store_ckpts.StoreGrid(cid2, std::vector<uint8_t>(kCkptBytes, 0x22), p2.matched_nodes[0], kKvPageTokens));

    SpillTicket aux1{}, aux2{};
    assert(pool.TryReserveAuxiliarySpill(kCkptBytes, clk, aux1) == SpillDecision::Enqueue);
    assert(pool.TryReserveAuxiliarySpill(kCkptBytes, clk, aux2) == SpillDecision::Enqueue);
    if (with_upgrades) {
      store_ckpts.InFlightUpgrades()[aux1.ticket_id] = cid1;
      store_ckpts.InFlightUpgrades()[aux2.ticket_id] = cid2;
    }

    const auto ev1 = pool.EvictOneColdLeaf(clk, /*allow_spill=*/true);
    const auto ev2 = pool.EvictOneColdLeaf(clk, /*allow_spill=*/true);
    assert(ev1.evicted && ev1.spill_decision == SpillDecision::Enqueue);
    assert(ev2.evicted && ev2.spill_decision == SpillDecision::Enqueue);
    assert(pool.Counts().spilling_pages == 2);

    // Occupy the remaining 2 free pages so the next submission queues in admission.
    const auto active_tokens = MakePrompt(2 * kKvPageTokens, 900);
    SequenceRequest req_active{};
    req_active.request_id = 100;
    req_active.tenant = tenant;
    req_active.prompt_tokens = active_tokens;
    assert(admission.Submit(req_active, clk).status == AdmitStatus::Admitted);
    assert(pool.Counts().free_pages == 0 && pool.Counts().cold_cached_pages == 0);

    // Waiting request shares active_tokens' first page so PlanPrefix allocates matched_nodes immediately.
    SequenceRequest req_wait{};
    req_wait.request_id = 101;
    req_wait.tenant = tenant;
    req_wait.prompt_tokens.assign(active_tokens.begin(), active_tokens.begin() + kKvPageTokens);
    const auto wait_tail = MakePrompt(kKvPageTokens, 1300);
    req_wait.prompt_tokens.insert(req_wait.prompt_tokens.end(), wait_tail.begin(), wait_tail.end());
    assert(admission.Submit(req_wait, clk).status == AdmitStatus::Queued);
    assert(admission.QueueSize() == 1);

    std::vector<nemochonk::CompletedSpill> done;
    done.push_back(nemochonk::CompletedSpill{kInvalidPageId, /*is_gdp=*/true, aux1, /*succeeded=*/false, 0, {}});
    done.push_back(nemochonk::CompletedSpill{ev1.page_id, /*is_gdp=*/false, SpillTicket{}, /*succeeded=*/true,
                                             kPagePayloadBytes, KvDayWrites{clk.day_id, kDayWritten}});
    done.push_back(nemochonk::CompletedSpill{ev2.page_id, /*is_gdp=*/false, SpillTicket{}, /*succeeded=*/true,
                                             kPagePayloadBytes, KvDayWrites{clk.day_id, kDayWritten + kPagePayloadBytes}});
    done.push_back(nemochonk::CompletedSpill{kInvalidPageId, /*is_gdp=*/true, aux2, /*succeeded=*/false, 0, {}});

    bool threw = false;
    allocations_failed = 0;
    allocations_left = 0;
    try {
      if (with_upgrades) {
        CompleteSpills(pool, admission, std::move(done), clk, &store_ckpts.InFlightUpgrades(), &store_ckpts.Upgraded(),
                       &store_ckpts.Grid());
      } else {
        CompleteSpills(pool, admission, std::move(done), clk);
      }
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    allocations_left = -1;

    assert(threw);
    assert(pool.Counts().spilling_pages == 0);
    assert(pool.GetSpillBudget().PendingBytes() == 0);
    assert(pool.GetSpillBudget().DayWrittenBytes() >= kDayWritten);
    assert(store_ckpts.InFlightUpgrades().empty());
    admission.CheckInvariants();
  }
}

// The full-attention controller credits the old host allocation to its reserve at eviction.
// Its writer needs an independent copy until the write ends, even if the host keeps its entry.
struct ReserveStorage : FakeKvStorage {
  std::optional<uint64_t> AvailableHostBytes() const { return 0; }
};

template<class Storage, bool share>
void TestQueuedCheckpointOwnership() {
  TempRoot root("kv_spill_policy_owner");
  KvPagePool pool(SmallPoolConfig());
  HostCheckpointStore<DummyOffGrid> host(pool, 4096, 16384);
  Storage storage{};
  const PoolClock clk{1.0, 20261228, 40.0};
  const std::vector<uint8_t> expected(4096, 0xab);
  assert(host.StoreGrid(1, expected, kInvalidTreeNode, 0));
  static const uint8_t* original;
  original = host.FindGrid(1)->data();
  auto config = MakeStoreConfig(root.path, 16384);
  config.checkpoint_mtp_valid = [](const std::vector<uint8_t>& bytes) {
    assert((bytes.data() == original) == share);
    return true;
  };
  KvPageSpillStore spill(config);
  spill.SetWorkerPausedForTest(true);
  KvSpillWriter writer{pool, spill, clk, storage, host.Grid()};
  EnqueuedSpillDesc item{0, {}, GdpCheckpointMeta{1, 64, expected.size()}, true};
  assert(writer.Checkpoint(item) == decltype(writer)::Result::Queued);
  assert(*host.FindGrid(1) == expected);
  auto recycle = host.ArmBufferRecycle();
  host.EraseGrid(1);
  auto replacement = host.TakeCheckpointBuffer();
  assert((replacement.data() != original) == share);
  std::fill(replacement.begin(), replacement.end(), 0x77);
  assert(host.StoreGrid(1, std::move(replacement), kInvalidTreeNode, 0));
  spill.SetWorkerPausedForTest(false);
  spill.Flush();
  std::vector<uint8_t> loaded;
  assert(spill.TryReloadGdpCheckpoint(item.key, loaded, expected.size()) && loaded == expected);
  assert(host.FindGrid(1)->front() == 0x77);
}

// The last writer returns the buffer to the controller, including on an enqueue failure.
void TestRecycleAfterLastSpill() {
  CheckpointPayload payload(std::vector<uint8_t>(4096, 17));
  const auto* original = payload.data();
  auto first = payload.Share();
  auto second = payload.Share();
  first.reset();
  assert(payload.Recycle().empty());
  assert(second->front() == 17);
  second.reset();
  allocations_left = 0;
  bool refused = false;
  try {
    (void)payload.Share();
  } catch (const std::bad_alloc&) {
    refused = true;
  }
  allocations_left = -1;
  assert(refused);
  auto bytes = payload.Recycle();
  assert(bytes.data() == original);
}

}  // namespace

int main() {
  TestRecycleAfterLastSpill();
  TestQueuedCheckpointOwnership<ReserveStorage, false>();
  TestQueuedCheckpointOwnership<FakeKvStorage, true>();
  TestMaxDiskBytesFailureRestoresUpgradedAndRetriesOnNextProven();
  TestSegmentControllerRestoresUpgradedOnFailedWriteAndOverwritesStaleGdp();
  TestEvictedCheckpointDuringFailedUpgradeIsNotRestored();
  TestCompleteSpillsOomOnUpgradeRestoreStillCompletesBatch();
  TestCompleteSpillsOomInAdmissionStillCompletesAllSpillsAndUpgrades();
  std::puts("kv_spill_policy_test passed");
  return 0;
}
