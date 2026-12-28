// Tests for KvSpillWriter upgrade retry on failed disk spill completion (PR-ISM-2 Q5).
#include "../engine/runtime/kv_segment_controller.h"
#include "../engine/runtime/kv_spill_policy.h"
#include "support/disk_test_dir.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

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

  // Directory writable again -> next Proven pass overwrites stale .gdp with 0x22.
  ctrl.Pool().QueueShutdownWriteThroughs(/*include_probation=*/false);
  assert(ctrl.EnqueueProvenWriteThroughs(64) == 1);
  ctrl.SpillStore()->Flush();
  ctrl.DrainSpillCompletions();

  assert(!ctrl.Checkpoints().Upgraded().contains(cid_new));
  assert(ctrl.SpillStore()->TryReloadGdpCheckpoint(key, disk_bytes, kCkptBytes) && disk_bytes == refreshed_payload);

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

}  // namespace

int main() {
  TestMaxDiskBytesFailureRestoresUpgradedAndRetriesOnNextProven();
  TestSegmentControllerRestoresUpgradedOnFailedWriteAndOverwritesStaleGdp();
  TestEvictedCheckpointDuringFailedUpgradeIsNotRestored();
  std::puts("kv_spill_policy_test passed");
  return 0;
}
