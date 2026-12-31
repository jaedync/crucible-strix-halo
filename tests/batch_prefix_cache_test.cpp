// Security review M-4: BatchPrefixCacheT frees the zeroed pair (stk_, carry_) that it allocates, when it ends and when its
// constructor throws. The class needs an engine: this test uses the fake device memory of tail_incr_test.cpp and counts
// each allocation of Zeros and each hipFree.
#define TAIL_INCR_TEST_NO_MAIN
#include "tail_incr_test.cpp"
#include "support/disk_test_dir.h"
#include <atomic>
#include <filesystem>
#include <future>
#include <numeric>
#include <optional>
#include <set>

// The device memory of Zeros (engine/exl3/plans.h).
struct DeviceMemory {
  std::set<void*> live;
  int allocated = 0, freed = 0;
  int fail_at = 0;  // this allocation fails (1: the first; 0: none)
} device;
int hipFree(float* pointer) {
  assert(device.live.erase(pointer) == 1);  // allocated, and not free already
  ++device.freed;
  std::free(pointer);
  return 0;
}
int hipMemsetAsync(void* pointer, int value, size_t bytes, int) { std::memset(pointer, value, bytes); return 0; }
template<class T> T* Zeros(size_t count) {
  if (++device.allocated == device.fail_at) throw std::runtime_error("no device memory");  // crucible::HipFailed throws here
  T* pointer = static_cast<T*>(std::calloc(count, sizeof(T)));
  device.live.insert(pointer);
  return pointer;
}
std::atomic<uint64_t> g_host_baseline{uint64_t(1) << 40};
namespace crucible {
double GenerationNow() { return 0; }
std::optional<uint64_t> AvailableHostMemory() {
  const uint64_t base = g_host_baseline.load();
  const uint64_t used = PinnedBytesTotal();
  return base > used ? base - used : 0;
}
}  // namespace crucible
#include "../engine/serve/batch_prefix_cache.h"

namespace {

struct FakeEngine : Engine {
  FakeEngine() { sequences_.push_back(std::make_unique<SequenceState>(4096, false, false)); }
  int PrefillRows() const { return 128; }
  int PrefillJoinRows() const { return 0; }
  int ActiveStream() const { return 0; }
  void SelectStream(int) {}
  size_t Length() const { return sequences_[0]->hist.size(); }
  void Truncate(size_t n) { sequences_[0]->hist.resize(n); }
  int StreamMtpRows(int) const { return 0; }
  size_t MaxSlotPooledExtraGdn() const { return 0; }
  size_t MaxSlotPooledExtraQsa() const { return 0; }
  SequenceState& ActiveSequence() { return *sequences_[0]; }
};
using PrefixCache = BatchPrefixCacheT<FakeEngine>;
constexpr size_t kBudget = size_t(64) << 20;
constexpr uint64_t kReserve = uint64_t(1) << 30;

StateTenant MakeTenant(uint8_t byte) {
  StateTenant t = kLocalTenant;
  t.fill(byte);
  return t;
}

std::vector<int> SeqTokens(int first, size_t count) {
  std::vector<int> out(count);
  std::iota(out.begin(), out.end(), first);
  return out;
}

void PopulateSequence(SequenceState& seq, std::span<const int> tokens) {
  seq.Reset();
  seq.hist.assign(tokens.begin(), tokens.end());
  assert(seq.retained.Forward(tokens.size(), 0, tokens.size()).empty());
}

ServeRequest MakePromptRequest(std::vector<int> ids, const StateTenant& tenant, size_t boundary = 0) {
  ServeRequest r;
  r.ids = std::move(ids);
  r.tenant = tenant;
  r.cache_prefix_tokens = int(boundary ? boundary : (r.ids.size() > 1 ? r.ids.size() - 1 : 0));
  r.cache_control = "auto";
  return r;
}

void FrontierKeys() {
  auto r = MakePromptRequest(SeqTokens(10, 512), kLocalTenant, 256);
  std::vector<int> storage;
  for (const size_t n : {128u, 256u, 512u}) {
    const auto key = BatchPromptKey(r, n, storage);
    assert(key.data() == r.ids.data() && key.size() == n && storage.empty());
  }
  r.images.resize(1);
  auto& image = r.images.front();
  image.offset = 126;
  image.height = image.width = kVisionUnit * 3;
  image.digest.assign(64, 'b');
  const auto full = RequestCacheKey(r, r.ids);
  for (size_t n = 1; n <= r.ids.size(); ++n) {
    const auto key = BatchPromptKey(r, n, storage);
    assert(key.size() == n && std::equal(key.begin(), key.end(), full.begin()));
  }

  FakeEngine engine;
  PrefixCache cache(engine, kBudget, true, 1, true, true, kReserve);
  auto hooks = cache.Hooks();
  assert(hooks.frontier);
  r.shared_prefix_tokens = 128;
  for (size_t cursor : {128u, 256u}) {
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(r.ids).first(cursor));
    assert(!hooks.frontier(r, cursor, [](const SlotFrontier&) { return false; }));
    hooks.capture(r, cursor);
    assert(hooks.status().last.saved);
  }
  assert(hooks.frontier(r, 256, [](const SlotFrontier&) { return true; }));
  auto retry = r;
  image.digest.assign(64, 'c');
  assert(hooks.restore(r).tokens == 0);
  assert(hooks.restore(retry).tokens == 256);
  assert(engine.ActiveSequence().hist == SeqTokens(10, 256));
  retry.ids[200]++;
  assert(hooks.restore(retry).tokens == 128);
  assert(engine.ActiveSequence().hist == SeqTokens(10, 128));
}

StateDiskOptions MakeDiskOptions(const std::filesystem::path& root, size_t min_tokens = 128) {
  StateDiskOptions opts;
  opts.root = root;
  opts.identity = std::string(64, 'a');
  opts.directory = std::string(16, 'a') + "-" + std::string(16, 'a') + "-" + std::string(16, 'a');
  opts.min_tokens = min_tokens;
  opts.free_reserve = uint64_t(1) << 20;
  opts.free_space = [] { return uint64_t(1) << 40; };
  opts.log = [](const std::string&) {};
  return opts;
}

size_t SnapshotPayloadBytes(FakeEngine& engine, size_t rows) {
  PopulateSequence(engine.ActiveSequence(), SeqTokens(1, rows));
  ConversationResume state;
  state.length = rows;
  state.prompt_only = true;
  state.prompt_boundary = rows;
  std::vector<float> zero_stk(size_t(kMaxRows + 1) * kWide, 0.0f);
  std::vector<float> zero_carry(kWide, 0.0f);
  return ConversationStateIO::Bytes(engine, engine.ActiveSequence(), state, zero_stk.data(), zero_carry.data());
}

// CRU-H4: Tenant B staging a read for a shared token prefix P must not be refused "protected" by
// Tenant A's live cache entry for P, must not receive Tenant A's state_disk_tag, and must not erase
// Tenant A's read-ahead tracking entry when Tenant B opens or restores.
void CrossTenantStageProtectedAndTagIsolation() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  const auto home = PickDiskTestDir("bpc_tenant_stage").path;
  ::setenv("HOME", home.c_str(), 1);

  const StateTenant tenant_a = MakeTenant(0x11);
  const StateTenant tenant_b = MakeTenant(0x22);
  // Shared 128-token prefix P; Tenant B's disk state is a 256-token frontier extending P.
  auto prefix_p = SeqTokens(100, 128);
  auto prompt_a = prefix_p;
  prompt_a.push_back(9001);
  auto prompt_b = prefix_p;
  auto suffix_b = SeqTokens(500, 128);
  prompt_b.insert(prompt_b.end(), suffix_b.begin(), suffix_b.end());
  prompt_b.push_back(9002);

  FakeEngine engine;
  const size_t payload_128 = SnapshotPayloadBytes(engine, 128);
  const size_t payload_256 = SnapshotPayloadBytes(engine, 256);
  const size_t entry_128 = payload_128 + kConversationPolicyBytes;
  const size_t entry_256 = payload_256 + kConversationPolicyBytes;
  const auto disk_root = home / "states";

  // Phase 1: seed Tenant B's 256-token frontier onto disk using a flush.
  {
    PrefixCache seeder(engine, entry_256 * 2, /*session_replay=*/true, /*streams=*/1,
                       /*slot_resume=*/false, /*checkpoints=*/false, kReserve,
                       MakeDiskOptions(disk_root, 128), /*probation=*/false);
    auto hooks = seeder.Hooks();
    auto req_b = MakePromptRequest(prompt_b, tenant_b, 256);
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_b).first(256));
    hooks.capture(req_b, 256);
    assert(hooks.status().entries == 1);
    seeder.FlushToDisk(10.0);
  }

  // Phase 2: budget fits Tenant A's 128-token live entry, NOT both A(128) and B's read(256).
  // Budget = max(entry_128, entry_256) + 1024 so B's read fits in budget ONLY by evicting A to disk.
  const size_t tight_budget = std::max(entry_128, entry_256) + 1024;
  assert(entry_128 + payload_256 > tight_budget);
  {
    PrefixCache cache(engine, tight_budget, /*session_replay=*/true, /*streams=*/1,
                      /*slot_resume=*/false, /*checkpoints=*/false, kReserve,
                      MakeDiskOptions(disk_root, 128), /*probation=*/false);
    auto hooks = cache.Hooks();
    auto req_a = MakePromptRequest(prompt_a, tenant_a, 128);
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_a).first(128));
    hooks.capture(req_a, 128);
    assert(hooks.status().entries == 1);

    // Tenant B stages a read for prompt_b (which shares prefix P with Tenant A's live entry).
    // Tenant A's entry is NOT Tenant B's own prefix, so Tenant B must evict A to disk (read-ahead)
    // and start reading instead of failing with reason=protected!
    auto req_b = MakePromptRequest(prompt_b, tenant_b, 256);
    BatchStageQueue q_b{0, true, {}, 1};
    BatchStage st_b = hooks.stage(req_b, 0, q_b);
    assert(st_b.reason != "protected");
    assert(st_b.state == "reading" || st_b.state == "ready");
    // Tenant B's stage must NOT receive Tenant A's read-ahead tag!
    assert(st_b.tag == 0);

    // Wait for Tenant B's read to become ready.
    while (st_b.state == "reading") {
      for (int spin = 0; spin < 100; ++spin) std::this_thread::yield();
      st_b = hooks.stage(req_b, 0, q_b);
      assert(st_b.tag == 0);
    }
    assert(st_b.state == "ready" && st_b.tokens == 256 && st_b.tag == 0);

    // Tenant B opens (restoring from disk) and also opens a bypass request with prefix P:
    // neither must erase Tenant A's read-ahead tag!
    auto restored_b = hooks.restore(req_b);
    assert(restored_b.tokens == 256 && restored_b.tier == BatchCacheTier::Disk);
    auto bypass_b = MakePromptRequest(prompt_a, tenant_b, 128);
    bypass_b.cache_control = "bypass";
    hooks.restore(bypass_b);

    // Now Tenant A stages its turn for prompt_a: Tenant A MUST still observe its own tag (>= 1)!
    BatchStageQueue q_a{0, true, {}, 2};
    BatchStage st_a = hooks.stage(req_a, 0, q_a);
    assert(st_a.tag > 0);
    while (st_a.state == "reading") {
      for (int spin = 0; spin < 100; ++spin) std::this_thread::yield();
      st_a = hooks.stage(req_a, 0, q_a);
    }
    assert(st_a.state == "ready" && st_a.tokens == 128);
    auto restored_a = hooks.restore(req_a);
    assert(restored_a.tokens == 128 && restored_a.tier == BatchCacheTier::Disk);
    // After Tenant A restores, Tenant A's tag is consumed (0 on next Stage).
    assert(hooks.stage(req_a, 0, q_a).tag == 0);
  }

  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  std::filesystem::remove_all(home);
}

// CRU-H4: BatchConversationCache::Hold scoped to StateTenant so Tenant B opening a shared prefix P
// does not pin Tenant A's waiting entry for P against eviction.
void CrossTenantOpenHoldDoesNotPinOtherTenant() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);

  const StateTenant tenant_a = MakeTenant(0x31);
  const StateTenant tenant_b = MakeTenant(0x32);
  const StateTenant tenant_c = MakeTenant(0x33);
  auto prompt_p = SeqTokens(1000, 129);
  auto prompt_c = SeqTokens(2000, 129);
  auto prompt_d = SeqTokens(3000, 129);

  FakeEngine engine;
  const size_t entry_128 = SnapshotPayloadBytes(engine, 128) + kConversationPolicyBytes;
  // Budget holds 2 entries, live=1: after capturing A(P) then C, C is live and A(P) is kWaiting.
  PrefixCache cache(engine, entry_128 * 2, /*session_replay=*/false, /*streams=*/1,
                    /*slot_resume=*/false, /*checkpoints=*/false, kReserve, std::nullopt,
                    /*probation=*/false);
  auto hooks = cache.Hooks();

  auto req_a = MakePromptRequest(prompt_p, tenant_a, 128);
  auto req_b = MakePromptRequest(prompt_p, tenant_b, 128);
  auto req_c = MakePromptRequest(prompt_c, tenant_c, 128);
  auto req_d = MakePromptRequest(prompt_d, tenant_c, 128);

  PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_p).first(128));
  hooks.capture(req_a, 128);
  PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_c).first(128));
  hooks.capture(req_c, 128);
  assert(hooks.status().entries == 2);

  // Tenant B opens with the same tokens P: hooks.hold(&req_b) must NOT pin Tenant A's entry!
  hooks.hold(&req_b);
  PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_d).first(128));
  hooks.capture(req_d, 128);
  hooks.hold(nullptr);
  // Capture of D must have evicted Tenant A's waiting entry and succeeded!
  assert(hooks.status().last.saved);
  assert(hooks.restore(req_a).tokens == 0);
  assert(hooks.restore(req_d).tokens == 128);

  // Contrast: holding Tenant D's own request MUST protect Tenant D's waiting entry from eviction.
  auto prompt_e = SeqTokens(4000, 129);
  auto req_e = MakePromptRequest(prompt_e, tenant_c, 128);
  // Touch C by restoring C so C becomes live and D becomes kWaiting.
  assert(hooks.restore(req_c).tokens == 128);
  hooks.hold(&req_d);
  PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_e).first(128));
  hooks.capture(req_e, 128);
  hooks.hold(nullptr);
  assert(!hooks.status().last.saved && hooks.status().last.refused == "protected");
  assert(hooks.restore(req_d).tokens == 128);

  SnapshotChunkPool::Instance().SetPinnedLimit(0);
}

// Finding 1 (sync-unalloc-save): Capture, Tail, Release, and Handover must subtract
// StateDisk::UnallocatedReadBytes() from HostAvailable() so concurrent saves cannot breach kStageKeepFree.
void SaveAdmissionSubtractsUnallocatedReadBytes() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  const auto home = PickDiskTestDir("bpc_unalloc_save").path;
  ::setenv("HOME", home.c_str(), 1);
  const auto disk_root = home / "states";

  FakeEngine engine;
  const size_t payload = SnapshotPayloadBytes(engine, 128);
  const size_t entry_bytes = payload + kConversationPolicyBytes;
  const auto p3 = SeqTokens(10000, 129);
  const auto p4 = SeqTokens(20000, 129);
  const auto p5 = SeqTokens(30000, 129);

  // Seed p3 onto disk.
  {
    PrefixCache seeder(engine, entry_bytes * 2, true, 1, false, false, kReserve,
                       MakeDiskOptions(disk_root, 128), false);
    auto hooks = seeder.Hooks();
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p3).first(128));
    hooks.capture(MakePromptRequest(p3, kLocalTenant, 128), 128);
    seeder.FlushToDisk(10.0);
  }

  // Gate the reader thread before allocation so UnallocatedReadBytes() == payload.
  std::promise<void> release_read;
  std::shared_future<void> gate = release_read.get_future().share();
  std::atomic<int> reader_waiting{0};
  auto opts = MakeDiskOptions(disk_root, 128);
  opts.before_read = [&] {
    ++reader_waiting;
    gate.wait();
  };

  {
    SnapshotChunkPool::Instance().SetPinnedLimit(0);
    // Use 8x budget so slot checkpoints stay enabled (they require <= half of cache budget).
    PrefixCache cache(engine, entry_bytes * 8, /*session_replay=*/true, /*streams=*/1,
                      /*slot_resume=*/true, /*checkpoints=*/true, kReserve, opts,
                      /*probation=*/false);
    assert(cache.CheckpointsOn());
    auto hooks = cache.Hooks();

    // Set baseline so HostAvailable() = kStageKeepFree + entry_bytes + 1024:
    // enough for ONE snapshot (the staged disk read p3), NOT for both p3 and a host save!
    const uint64_t active_pinned = PinnedBytesTotal() - SnapshotChunkPool::Instance().IdleBytes();
    g_host_baseline = kStageKeepFree + active_pinned + entry_bytes + 1024;

    BatchStageQueue q{0, true, {}, 1};
    auto st = hooks.stage(MakePromptRequest(p3, kLocalTenant, 128), 0, q);
    assert(st.state == "reading" && st.reason == "start");
    while (reader_waiting.load() == 0) std::this_thread::yield();

    // 1) Capture must refuse ("host") because available - unallocated < kStageKeepFree + entry_bytes.
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p4).first(128));
    hooks.capture(MakePromptRequest(p4, kLocalTenant, 128), 128);
    assert(!hooks.status().last.saved && hooks.status().last.refused == "host");
    assert(hooks.status().entries == 0);

    // 2) Tail (resident, 128 tokens -> same byte size as entry_bytes) must refuse ("resident")
    //    because available - unallocated < kStageKeepFree + entry_bytes, leaving held tail for Release.
    auto tail_prompt = SeqTokens(40000, 119);
    auto generated = SeqTokens(41000, 10);  // logical tail length = 119 + 9 = 128
    auto tail_forwarded = tail_prompt;
    tail_forwarded.insert(tail_forwarded.end(), generated.begin(), generated.end() - 1);
    PopulateSequence(engine.ActiveSequence(), tail_forwarded);
    auto tail_req = MakePromptRequest(tail_prompt, kLocalTenant, 119);
    auto res = hooks.tail(tail_req, generated, 0, BatchTailSource{false, false, 0});
    assert(res.has_value());
    assert(!hooks.status().last.saved && hooks.status().last.refused == "resident");
    assert(hooks.status().entries == 0);

    // 3) Release must refuse ("host") when trying to save the held tail to host cache.
    hooks.release(0, false);
    assert(!hooks.status().last.saved && hooks.status().last.refused == "host");
    assert(hooks.status().entries == 0);

    // 4) Handover must refuse ("host") when copying a slot Frontier point while p3 is unallocated.
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p5).first(128));
    hooks.checkpoint_save(0, 0);
    SlotCheckpoint cp;
    cp.hist.assign(p5.begin(), p5.begin() + 128);
    cp.key = cp.hist;
    cp.kind = CheckpointKind::Frontier;
    cp.frontier = SlotFrontier{128, false, false};
    cp.tenant = kLocalTenant;
    hooks.handover(0, 0, cp);
    assert(!hooks.status().last.saved && hooks.status().last.refused == "host");
    assert(hooks.status().entries == 0);

    release_read.set_value();
  }

  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  std::filesystem::remove_all(home);
}

// Finding 2 (sync-unalloc-read): Stage must subtract UnallocatedReadBytes() before calling
// cache_.MakeRoom so MakeRoom evicts evictable RAM entries instead of ReadRoom spuriously refusing.
void StageMakeRoomSubtractsUnallocatedReadBytes() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  const auto home = PickDiskTestDir("bpc_unalloc_read").path;
  ::setenv("HOME", home.c_str(), 1);
  const auto disk_root = home / "states";

  FakeEngine engine;
  const size_t payload = SnapshotPayloadBytes(engine, 128);
  const size_t entry_bytes = payload + kConversationPolicyBytes;
  const auto p1 = SeqTokens(50000, 129);
  const auto p3 = SeqTokens(60000, 129);
  const auto p4 = SeqTokens(70000, 129);

  // Seed p3 and p4 onto disk.
  {
    PrefixCache seeder(engine, entry_bytes * 4, true, 1, false, false, kReserve,
                       MakeDiskOptions(disk_root, 128), false);
    auto hooks = seeder.Hooks();
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p3).first(128));
    hooks.capture(MakePromptRequest(p3, kLocalTenant, 128), 128);
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p4).first(128));
    hooks.capture(MakePromptRequest(p4, kLocalTenant, 128), 128);
    seeder.FlushToDisk(10.0);
  }

  std::promise<void> release_read, release_write;
  std::shared_future<void> read_gate = release_read.get_future().share();
  std::shared_future<void> write_gate = release_write.get_future().share();
  std::atomic<int> reader_waiting{0};
  auto opts = MakeDiskOptions(disk_root, 128);
  opts.before_read = [&] {
    ++reader_waiting;
    read_gate.wait();
  };
  opts.before_write = [&] { write_gate.wait(); };

  {
    SnapshotChunkPool::Instance().SetPinnedLimit(0);
    // probation=true so p1 is an evictable kProbation entry in RAM; budget holds 4 snapshots.
    PrefixCache cache(engine, entry_bytes * 4, /*session_replay=*/true, /*streams=*/1,
                      /*slot_resume=*/false, /*checkpoints=*/false, kReserve, opts,
                      /*probation=*/true);
    auto hooks = cache.Hooks();

    // Save unproven p1 into host RAM.
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p1).first(128));
    hooks.capture(MakePromptRequest(p1, kLocalTenant, 128), 128);
    assert(hooks.status().entries == 1);

    // Set baseline so HostAvailable() while p1 sits in RAM is kStageKeepFree + payload + 1024.
    const uint64_t active_pinned = PinnedBytesTotal() - SnapshotChunkPool::Instance().IdleBytes();
    assert(active_pinned >= payload);
    g_host_baseline = kStageKeepFree + active_pinned + payload + 1024;

    // Stage p3: fits immediately without evicting p1, leaving unallocated = payload.
    BatchStageQueue q{0, true, {}, 1};
    auto st3 = hooks.stage(MakePromptRequest(p3, kLocalTenant, 128), 0, q);
    assert(st3.state == "reading" && st3.reason == "start");
    while (reader_waiting.load() == 0) std::this_thread::yield();
    assert(hooks.status().entries == 1);

    // Stage p4 while p3 is still unallocated: MakeRoom MUST subtract UnallocatedReadBytes() once,
    // evict unproven p1, and spill p1 cleanly to disk (NO double subtraction!), so ReadRoom returns
    // Wait ("freeing") instead of spuriously refusing "room" or silently dropping p1.
    auto st4 = hooks.stage(MakePromptRequest(p4, kLocalTenant, 128), 0, BatchStageQueue{0, true, {}, 2});
    assert(st4.state == "reading" && st4.reason == "freeing" && st4.wait_cause == "room");
    assert(hooks.status().entries == 0);
    // Release writer gate: once p1 finishes writing to disk, p1 is durable and p4 starts reading!
    release_write.set_value();
    const auto p1_key = std::span<const int>(p1).first(128);
    while (!hooks.durable(0, p1_key, kLocalTenant)) std::this_thread::yield();
    st4 = hooks.stage(MakePromptRequest(p4, kLocalTenant, 128), 0, BatchStageQueue{0, true, {}, 2});
    assert(st4.state == "reading" && st4.reason == "start");

    release_read.set_value();
  }

  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  std::filesystem::remove_all(home);
}

// H1: Single subtraction of UnallocatedReadBytes() along MakeRoom -> SpillVictims -> BatchDiskTier::Spill.
// With HostAvailable in [kStageKeepFree + U, kStageKeepFree + 2*U), staging a second read while an
// unallocated read U is pending must evict and SPILL a live kReadAhead victim cleanly (returning
// Reading "freeing"), never double-subtracting 2*U and spuriously refusing with "room".
void StageSpillsReadAheadVictimDuringUnallocatedRead() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  const auto home = PickDiskTestDir("bpc_h1_ra_spill").path;
  ::setenv("HOME", home.c_str(), 1);
  const auto disk_root = home / "states";

  FakeEngine engine;
  const size_t payload = SnapshotPayloadBytes(engine, 128);
  const size_t entry_bytes = payload + kConversationPolicyBytes;
  const auto p1 = SeqTokens(80000, 129);
  const auto p3 = SeqTokens(90000, 129);
  const auto p4 = SeqTokens(95000, 129);

  // Seed p3 and p4 onto disk; p1 is NOT on disk.
  {
    PrefixCache seeder(engine, entry_bytes * 4, true, 1, false, false, kReserve,
                       MakeDiskOptions(disk_root, 128), false);
    auto hooks = seeder.Hooks();
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p3).first(128));
    hooks.capture(MakePromptRequest(p3, kLocalTenant, 128), 128);
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p4).first(128));
    hooks.capture(MakePromptRequest(p4, kLocalTenant, 128), 128);
    seeder.FlushToDisk(10.0);
  }

  std::promise<void> release_read, release_write;
  std::shared_future<void> read_gate = release_read.get_future().share();
  std::shared_future<void> write_gate = release_write.get_future().share();
  std::atomic<int> reader_waiting{0};
  auto opts = MakeDiskOptions(disk_root, 128);
  opts.before_read = [&] {
    ++reader_waiting;
    read_gate.wait();
  };
  opts.before_write = [&] { write_gate.wait(); };

  {
    SnapshotChunkPool::Instance().SetPinnedLimit(0);
    // probation=false so p1 is a live kKept resume point (must spill via kReadAhead to leave RAM).
    PrefixCache cache(engine, entry_bytes * 4, /*session_replay=*/true, /*streams=*/1,
                      /*slot_resume=*/false, /*checkpoints=*/false, kReserve, opts,
                      /*probation=*/false);
    auto hooks = cache.Hooks();

    PopulateSequence(engine.ActiveSequence(), std::span<const int>(p1).first(128));
    hooks.capture(MakePromptRequest(p1, kLocalTenant, 128), 128);
    assert(hooks.status().entries == 1);

    // HostAvailable while p1 is live in RAM: kStageKeepFree + payload + 1024 (strictly < kStageKeepFree + 2*payload).
    const uint64_t active_pinned = PinnedBytesTotal() - SnapshotChunkPool::Instance().IdleBytes();
    assert(active_pinned >= payload);
    g_host_baseline = kStageKeepFree + active_pinned + payload + 1024;

    // Stage p3: starts reading and blocks before allocation -> UnallocatedReadBytes() == payload.
    auto st3 = hooks.stage(MakePromptRequest(p3, kLocalTenant, 128), 0, BatchStageQueue{0, true, {}, 1});
    assert(st3.state == "reading" && st3.reason == "start");
    while (reader_waiting.load() == 0) std::this_thread::yield();

    // Stage p4: MakeRoom evicts live p1 as kReadAhead; BatchDiskTier::Spill must NOT re-subtract
    // UnallocatedReadBytes(), so p1 spills cleanly to disk and ReadRoom returns Wait ("freeing")!
    auto st4 = hooks.stage(MakePromptRequest(p4, kLocalTenant, 128), 0, BatchStageQueue{0, true, {}, 2});
    assert(st4.state == "reading" && st4.reason == "freeing" && st4.wait_cause == "room");
    assert(hooks.status().entries == 0);

    // Release writer gate, confirm p1 durability on disk, then re-stage p4 -> Start.
    release_write.set_value();
    const auto p1_key = std::span<const int>(p1).first(128);
    while (!hooks.durable(0, p1_key, kLocalTenant)) std::this_thread::yield();
    st4 = hooks.stage(MakePromptRequest(p4, kLocalTenant, 128), 0, BatchStageQueue{0, true, {}, 2});
    assert(st4.state == "reading" && st4.reason == "start");

    release_read.set_value();
  }

  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  std::filesystem::remove_all(home);
}

// M1: BatchPrefixCacheT::Stage passes the evicted entry's policy.tenant to BatchStageQueue::in_slot.
// Tenant B holding a slot with prefix P (< min_tokens) must not make Tenant A's unspilled point P look in-slot.
void CrossTenantInSlotDoesNotBlockReadAhead() {
  device = {};
  g_host_baseline = uint64_t(1) << 40;
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  const auto home = PickDiskTestDir("bpc_m1_inslot").path;
  ::setenv("HOME", home.c_str(), 1);
  const auto disk_root = home / "states";

  const StateTenant tenant_a = MakeTenant(0x61);
  const StateTenant tenant_b = MakeTenant(0x62);
  const StateTenant tenant_c = MakeTenant(0x63);
  const auto prompt_p = SeqTokens(110000, 129);
  const auto prompt_c = SeqTokens(120000, 257);

  FakeEngine engine;
  const size_t entry_128 = SnapshotPayloadBytes(engine, 128) + kConversationPolicyBytes;
  const size_t entry_256 = SnapshotPayloadBytes(engine, 256) + kConversationPolicyBytes;

  // Seed Tenant C's 256-token frontier onto disk (min_tokens = 256).
  {
    PrefixCache seeder(engine, entry_256 * 2, true, 1, false, false, kReserve,
                       MakeDiskOptions(disk_root, 256), false);
    auto hooks = seeder.Hooks();
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_c).first(256));
    hooks.capture(MakePromptRequest(prompt_c, tenant_c, 256), 256);
    seeder.FlushToDisk(10.0);
  }

  const size_t tight_budget = std::max(entry_128, entry_256) + 1024;
  {
    PrefixCache cache(engine, tight_budget, true, 1, false, false, kReserve,
                      MakeDiskOptions(disk_root, 256), false);
    auto hooks = cache.Hooks();
    // Tenant A holds a live 128-token (< min_tokens = 256) point P in host cache.
    PopulateSequence(engine.ActiveSequence(), std::span<const int>(prompt_p).first(128));
    hooks.capture(MakePromptRequest(prompt_p, tenant_a, 128), 128);
    assert(hooks.status().entries == 1);

    // Tenant B occupies a slot with prefix P, while Tenant A does NOT.
    size_t in_slot_calls = 0;
    auto in_slot_b_only = [&](std::span<const int> prefix, const StateTenant& tenant) {
      ++in_slot_calls;
      assert(tenant == tenant_a);
      return tenant == tenant_b && prefix.size() <= 128 &&
             std::equal(prefix.begin(), prefix.end(), prompt_p.begin());
    };
    // Because Tenant A is NOT in a slot, MayTakeFor returns true (kReadAhead), MakeRoom tries to spill A,
    // disk refuses "short", and Stage returns "spill" (NOT "protected").
    auto st = hooks.stage(MakePromptRequest(prompt_c, tenant_c, 256), 0,
                          BatchStageQueue{0, true, in_slot_b_only, 1});
    assert(in_slot_calls == 1);
    assert(st.state == "none" && st.reason == "spill");

    // Contrast: when Tenant A itself IS in a slot and 128 < min_tokens (256), MayTakeFor returns false ("protected").
    auto in_slot_a = [&](std::span<const int> prefix, const StateTenant& tenant) {
      return tenant == tenant_a && prefix.size() <= 128 &&
             std::equal(prefix.begin(), prefix.end(), prompt_p.begin());
    };
    auto st_a = hooks.stage(MakePromptRequest(prompt_c, tenant_c, 256), 0,
                            BatchStageQueue{0, true, in_slot_a, 2});
    assert(st_a.state == "none" && st_a.reason == "protected");
  }

  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  std::filesystem::remove_all(home);
}

void EndFreesThePair() {
  device = {};
  FakeEngine engine;
  {
    PrefixCache cache(engine, kBudget);
    assert(device.allocated == 2 && device.live.size() == 2);
  }
  if (!device.live.empty()) std::fprintf(stderr, "batch_prefix_cache_test: %zu buffers leaked\n", device.live.size());
  assert(device.live.empty() && device.freed == 2);
}

void FailedAllocationFreesTheFirst() {
  for (const int fail_at : {1, 2}) {
    device = {};
    device.fail_at = fail_at;
    FakeEngine engine;
    bool thrown = false;
    try {
      PrefixCache cache(engine, kBudget);
    } catch (const std::runtime_error&) {
      thrown = true;
    }
    assert(thrown && device.live.empty() && device.freed == fail_at - 1);
  }
}

// The disk tier refuses its folder after the pair exists: the constructor body throws, and no destructor of the class runs.
void RefusedDiskFreesThePair() {
  device = {};
  const auto home = PickDiskTestDir("batch_prefix_cache_test").path;
  ::setenv("HOME", home.c_str(), 1);
  FakeEngine engine;
  StateDiskOptions disk;
  disk.root = home / "states";
  disk.identity = std::string(64, '7');
  disk.directory = "no-identity-folder";
  bool thrown = false;
  try {
    PrefixCache cache(engine, kBudget, /*session_replay=*/true, 1, true, false, kReserve, disk);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  std::filesystem::remove_all(home);
  assert(thrown && device.allocated == 2 && device.live.empty() && device.freed == 2);
}

}  // namespace

int main() {
  EndFreesThePair();
  FailedAllocationFreesTheFirst();
  RefusedDiskFreesThePair();
  FrontierKeys();
  CrossTenantStageProtectedAndTagIsolation();
  CrossTenantOpenHoldDoesNotPinOtherTenant();
  SaveAdmissionSubtractsUnallocatedReadBytes();
  StageMakeRoomSubtractsUnallocatedReadBytes();
  StageSpillsReadAheadVictimDuringUnallocatedRead();
  CrossTenantInSlotDoesNotBlockReadAhead();
  std::puts("batch_prefix_cache_test passed");
}
