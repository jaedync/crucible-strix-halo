// Lifecycle tests of the Qwen4 paged KV controller. A refused or failed step must leave the leases, the shared blocks, the
// checkpoints and the segments in a state that the next step can use. The model is tests/formal/qsa-kv-slab.
#include "../engine/runtime/qwen4_kv_pool.h"
#include "../engine/runtime/retained_prefix.h"
#include "mock_qsa_kv_slab.h"
#include "spill_test_helpers.h"

#include <array>
#include <filesystem>
#include <random>
#include <unistd.h>

using namespace crucible;

namespace {

constexpr size_t kPageBytes = 64, kStateBytes = 32;

// The host store holds 4 checkpoints, the least that the controller allows.
QsaKvPoolOptions SmallPool(int slots, uint32_t pages_per_segment, uint32_t max_segments) {
  QsaKvPoolOptions opts;
  opts.max_slots = slots;
  opts.pages_per_segment = pages_per_segment;
  opts.min_segments = 1;
  opts.max_segments = max_segments;
  opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kStateBytes;
  opts.cache_budget_bytes = 4 * kStateBytes;
  return opts;
}

nemochonk::HostPressureSample HostWith(uint64_t available_bytes) {
  nemochonk::HostPressureSample sample;
  sample.host_available_bytes = available_bytes;
  sample.valid = true;
  return sample;
}

struct Rig {
  MockQsaKvSlab slab;
  QsaUnifiedKvController ctrl;
  explicit Rig(const QsaKvPoolOptions& opts) : slab(kPageBytes, kStateBytes, opts.max_slots), ctrl(slab, opts) {
    ctrl.SetHostPressureOverrideForTest(HostWith(64ULL << 30));
  }
  QsaOpenResult Open(uint64_t id, int slot, const std::vector<int32_t>& ids, const char* cache = "auto") {
    return ctrl.OpenRequest(id, slot, id, kLocalTenant, ids, {}, cache);
  }
  // A pass wrote the rows below `rows`. At a page end the state gets a checkpoint.
  void Write(int slot, size_t rows, uint8_t state = 0) {
    ctrl.CanonicalizeCompleted(slot, rows);
    slab.StampGdn(slot, state);
    ctrl.SaveRecurrentCheckpointAt(slot, rows);
  }
  void Seed(uint64_t id, const std::vector<int32_t>& ids, uint8_t state) {
    CHECK(Open(id, 0, ids).ok);
    Write(0, ids.size(), state);
    ctrl.ReleaseSlot(0, ids.size(), /*keep_in_cache=*/true);
  }
};

// A pool with an SSD tier in a folder that ends with the test.
struct DiskRig {
  struct Folder {
    std::filesystem::path path;
    explicit Folder(const char* name)
        : path(std::filesystem::temp_directory_path() / (std::string(name) + "-" + std::to_string(::getpid()))) {
      std::filesystem::remove_all(path);
    }
    ~Folder() { std::filesystem::remove_all(path); }
  };
  Folder folder;  // Before the rig: the writer thread of the rig must end before the folder goes.
  Rig rig;
  explicit DiskRig(QsaKvPoolOptions opts, const char* name) : folder(name), rig(WithDisk(std::move(opts), folder.path)) {}
  static QsaKvPoolOptions WithDisk(QsaKvPoolOptions opts, const std::filesystem::path& dir) {
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.runtime_identity_key = "qwen4-lifecycle";
    return opts;
  }
};

template <class Error, class F>
bool Throws(F f) {
  try {
    f();
  } catch (const Error&) {
    return true;
  }
  return false;
}

// ISM-03: the stop wrote "refresh", which is also the mode of a PD open that waits for its promotion.
void TestNoPromotionAfterAStop() {
  const auto ids = MakeTokens(10, 129);
  for (const bool shared : {true, false}) {
    Rig rig(SmallPool(2, 8, 1));
    CHECK(rig.Open(1, 0, ids, shared ? "auto" : "refresh").ok);
    rig.Write(0, 64);
    rig.ctrl.StopSharing(0);
    rig.ctrl.PromotePdRestoredSlot(0);
    rig.Write(0, 128);
    rig.ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/true);
    CHECK(rig.Open(2, 0, ids).matched_tokens == (shared ? 64u : 0u));
  }
  Rig rig(SmallPool(2, 8, 1));
  CHECK(rig.Open(1, 0, ids, "bypass").ok);
  rig.ctrl.StopSharing(0);
  rig.ctrl.PromotePdRestoredSlot(0);
  rig.ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/true);
  CHECK(rig.ctrl.Pool().Counts().free_pages == 8);
}

// ISM-03: other slots could push a matched checkpoint out of the host store before its slot loaded it. The slot then ran
// with a reset state behind its matched pages.
void TestMatchedCheckpointStaysUntilTheFirstRow() {
  Rig rig(SmallPool(5, 64, 1));
  std::array<std::vector<int32_t>, 4> prompts;
  for (int i = 0; i < 4; ++i) {
    prompts[size_t(i)] = MakeTokens(1000 * (i + 1), 64);
    rig.Seed(uint64_t(i + 1), prompts[size_t(i)], uint8_t(10 + i));
    prompts[size_t(i)].push_back(7);
  }
  for (int i = 0; i < 4; ++i) CHECK(rig.Open(uint64_t(10 + i), i, prompts[size_t(i)]).matched_tokens == 64);
  CHECK(rig.slab.restore_gdn_calls == 0);  // the caller resets the slot after the open, so an earlier load is lost work
  CHECK(rig.Open(20, 4, MakeTokens(9000, 192)).ok);
  rig.Write(4, 64, 50);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 5);  // the 4 older ones are in use
  for (int i = 0; i < 4; ++i) {
    rig.slab.StampGdn(i, 0);
    rig.ctrl.RestoreSlotRecurrentCheckpoint(i);
    CHECK(rig.slab.ReadGdn(i)[0] == uint8_t(10 + i));
  }
  CHECK(rig.slab.restore_gdn_calls == 4);
  rig.ctrl.CanonicalizeCompleted(0, 65);
  CHECK(Throws<std::logic_error>([&] { rig.ctrl.RestoreSlotRecurrentCheckpoint(0); }));
  rig.Write(4, 128, 51);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && rig.ctrl.CheckpointLruSizeForTest() == 4);
  for (int i = 1; i < 4; ++i) rig.ctrl.RestoreSlotRecurrentCheckpoint(i);
  CHECK(Throws<std::logic_error>([&] { rig.ctrl.RestoreSlotRecurrentCheckpoint(0); }));
  rig.ctrl.Pool().CheckInvariants();
}

// ISM-03: a release uploaded the page table that it was about to drop. When the upload failed, the lease stayed.
void TestReleaseUploadsNoPageTable() {
  Rig rig(SmallPool(2, 8, 1));
  const auto ids = MakeTokens(10, 128);
  rig.Seed(1, ids, 1);
  CHECK(rig.ctrl.OpenRequest(2, 0, 2, kLocalTenant, ids, {}, "auto", /*max_safe_match_tokens=*/0).ok);
  rig.slab.fail_next_upload_ = true;
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);  // its private blocks give way to the cached ones
  CHECK(rig.slab.fail_next_upload_);
  CHECK(!rig.ctrl.SlotActive(0) && rig.slab.BoundPages(0).empty() && rig.ctrl.Pool().ActiveSequenceCount() == 0);
  CHECK(rig.ctrl.Pool().Counts().cold_cached_pages == 2 && rig.ctrl.Pool().Counts().free_pages == 6);
  rig.ctrl.Pool().CheckInvariants();
}

// ISM-03: the pool dropped a retired segment before the slab freed it. After a failed free the pool could not grow again,
// because the slab refused the segment number.
void TestFailedSegmentFreeCanRunAgain() {
  Rig rig(SmallPool(2, 2, 2));
  const auto& pool = rig.ctrl.Pool();
  CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok && rig.Open(2, 1, MakeTokens(500, 128)).ok);
  CHECK(pool.AllocatedSegments() == 2);
  rig.ctrl.ReleaseSlot(1, 128, /*keep_in_cache=*/false);
  rig.slab.fail_next_free_ = true;
  CHECK(Throws<std::runtime_error>([&] { rig.ctrl.ShrinkTailSegmentNow(false); }));
  CHECK(pool.AllocatedSegments() == 2 && pool.HasRetiringSegment());
  CHECK(rig.ctrl.ShrinkTailSegmentNow(false));
  CHECK(pool.AllocatedSegments() == 1 && rig.slab.free_calls == 1);
  CHECK(rig.Open(3, 1, MakeTokens(500, 128)).ok && pool.AllocatedSegments() == 2);
  pool.CheckInvariants();
}

// ISM-03: an appended prompt contains the earlier output, and the status counted that output twice.
void TestAppendedPromptCountsItsTokensOnce() {
  Rig rig(SmallPool(2, 8, 1));
  CHECK(rig.Open(1, 0, MakeTokens(10, 60)).ok);
  rig.ctrl.CanonicalizeCompleted(0, 60);
  CHECK(rig.ctrl.CommitDecodeTokens(0, MakeTokens(70, 3)).outcome == QsaCommitOutcome::Ok);
  CHECK(rig.ctrl.ExtendPrompt(0, MakeTokens(73, 10)));
  CHECK(rig.ctrl.KvPoolStatusJson().find(R"("state":"prefill","prompt_tokens":73,"generated_tokens":0,)") !=
        std::string::npos);
  // A cold run of the longer prompt computes the earlier output in prefill rows, so a fork is not the same request.
  rig.ctrl.CanonicalizeCompleted(0, 73);
  CHECK(!rig.ctrl.CanForkSlot(0, 1));
  CHECK(rig.ctrl.CommitDecodeTokens(0, MakeTokens(83, 1)).outcome == QsaCommitOutcome::Ok);
  CHECK(rig.ctrl.KvPoolStatusJson().find(R"("prompt_tokens":73,"generated_tokens":1,)") != std::string::npos);
}

// FV4 F1: a failed page read left the page in the Spilling state for ever, and its checkpoint in the host store.
void TestFailedSpillReturnsItsPages() {
  DiskRig disk(SmallPool(2, 4, 1), "qwen4-spill-fault");
  Rig& rig = disk.rig;
  rig.Seed(1, MakeTokens(10, 128), 1);
  rig.slab.fail_next_extract_ = true;
  CHECK(Throws<std::runtime_error>([&] { rig.ctrl.SpillColdPages(2); }));
  const auto counts = rig.ctrl.Pool().Counts();
  CHECK(counts.spilling_pages == 0 && counts.free_pages == 3 && counts.cold_cached_pages == 1);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == rig.ctrl.Pool().GdpCheckpointCount());
  rig.ctrl.FlushSpills();
  CHECK(rig.ctrl.Pool().GetSpillBudget().PendingBytes() == 0);
  rig.ctrl.Pool().CheckInvariants();
}

// FV4 F1: a page read or a page upload can fail in a shrink. The active page that moved keeps its rows, the next pass can
// bind it, and the evicted pages come back.
void TestFailedShrinkKeepsMovedPages() {
  for (const bool upload : {false, true}) {
    DiskRig disk(SmallPool(2, 4, 2), "qwen4-shrink-fault");
    Rig& rig = disk.rig;
    const auto& pool = rig.ctrl.Pool();
    const auto ids = MakeTokens(500, 192);
    CHECK(rig.Open(1, 0, MakeTokens(10, 256)).ok && rig.Open(2, 1, ids).ok);
    CHECK(pool.AllocatedSegments() == 2 && rig.ctrl.SlotPages(1) == (std::vector<int32_t>{4, 5, 6}));
    rig.slab.StampPage(4, 0xAA);
    const auto rows = rig.slab.ReadPage(4);
    rig.Write(1, 64, 1);
    rig.Write(1, 192, 2);
    rig.ctrl.ReleaseSlot(0, 256, /*keep_in_cache=*/false);
    rig.ctrl.ReleaseSlot(1, 192, /*keep_in_cache=*/true);
    // The tail segment now has one active page and two cold pages.
    CHECK(rig.Open(3, 0, std::vector<int32_t>(ids.begin(), ids.begin() + 65)).matched_tokens == 64);
    CHECK(rig.ctrl.SlotPages(0).front() == 4 && pool.Counts().cold_cached_pages == 2);
    (upload ? rig.slab.fail_next_bind_ : rig.slab.fail_next_extract_) = true;
    CHECK(Throws<std::runtime_error>([&] { rig.ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true); }));
    const int32_t moved = rig.ctrl.SlotPages(0).front();
    CHECK(moved < 4 && rig.slab.ReadPage(moved) == rows);
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 1 && pool.GdpCheckpointCount() == 1);
    if (upload) rig.ctrl.PrepareSlotForDecode(0);
    CheckBinding(rig.ctrl, rig.slab, 0);
    CHECK(pool.Counts().spilling_pages == 0);
    rig.ctrl.TickMaintenance();
    CHECK(pool.AllocatedSegments() == 1 && !pool.HasRetiringSegment());
    pool.CheckInvariants();
  }
}

// FV4 F3: a slot that outgrew the pool paused its peers one by one and then ended anyway.
void TestNoPeerPausesForASlotThatOutgrewThePool() {
  for (const int slot : {0, 1}) {
    Rig rig(SmallPool(2, 2, 1));
    CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok);
    rig.ctrl.CanonicalizeCompleted(0, 128);
    CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2));
    const auto result = rig.ctrl.CommitDecodeTokens(slot, MakeTokens(900, 1));
    CHECK(result.outcome == QsaCommitOutcome::SingleSessionCeiling && result.paused_slots.empty());
    CHECK(rig.ctrl.SlotActive(0) && rig.ctrl.SlotActive(1) && rig.ctrl.Pool().Stats().preemptions == 0);
  }
}

// The pool can still grow when the host has memory again. So the newest slot pauses and can resume, and does not end.
void TestABlockedPoolPausesTheNewestSlot() {
  Rig rig(SmallPool(2, 2, 2));
  const auto prompt = MakeTokens(10, 128);
  rig.ctrl.SetHostPressureOverrideForTest(HostWith(0));
  CHECK(rig.Open(1, 0, prompt).ok);
  rig.ctrl.CanonicalizeCompleted(0, 128);
  CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2) && rig.ctrl.Pool().AllocatedSegments() == 1);
  const auto result = rig.ctrl.CommitDecodeTokens(0, MakeTokens(900, 1));
  CHECK(result.outcome == QsaCommitOutcome::SingleSessionCeiling);
  CHECK(result.paused_slots.size() == 1 && result.paused_slots.front().slot == 1);
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  rig.ctrl.SetHostPressureOverrideForTest(HostWith(64ULL << 30));
  CHECK(rig.Open(2, 1, prompt).ok);
  CHECK(rig.ctrl.CommitDecodeTokens(1, MakeTokens(900, 1)).outcome == QsaCommitOutcome::Ok);
}

// FV4 F7b: an open gave up while the last write of a retiring segment kept the pool from growing.
void TestOpenWaitsForARetiringSegment() {
  DiskRig disk(SmallPool(2, 2, 3), "qwen4-retire-wait");
  Rig& rig = disk.rig;
  auto& pool = rig.ctrl.Pool();
  CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok && rig.Open(2, 1, MakeTokens(500, 64)).ok);
  rig.ctrl.CanonicalizeCompleted(1, 64);
  rig.ctrl.ReleaseSlot(1, 64, /*keep_in_cache=*/true);
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
  CHECK(rig.Open(3, 0, MakeTokens(900, 64)).ok);
  rig.ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
  CHECK(pool.HasRetiringSegment() && pool.Counts().spilling_pages == 1 && pool.Counts().active_unique_pages == 1);
  const auto ids = MakeTokens(3000, 256);  // 4 pages: the free one and two new segments
  const auto plan = pool.PlanPrefix(kLocalTenant, ids);
  // 6 pages do not fit beside the active one, so no write can help and the open does not wait.
  const auto large = pool.PlanPrefix(kLocalTenant, MakeTokens(7000, 384));
  CHECK(!WaitForAdmissionSpills(pool, *rig.ctrl.SpillStore(), large, [] { CHECK(false); }));
  CHECK(WaitForAdmissionSpills(pool, *rig.ctrl.SpillStore(), plan, [&] { rig.ctrl.TickMaintenance(); }));
  CHECK(rig.Open(4, 1, ids).ok && pool.AllocatedSegments() == 3);
  pool.CheckInvariants();
}

// FV4 F7e: a refused fork marked the prefix as shared by two requests, and the SSD tier then wrote it early.
void TestRefusedForkLeavesThePrefixUnproven() {
  using Tiers = std::pair<uint32_t, uint32_t>;  // probation and protected cold pages
  for (const bool full : {true, false}) {
    Rig rig(SmallPool(2, 2, 1));
    const size_t prompt = full ? 100 : 64;
    CHECK(rig.Open(1, 0, MakeTokens(10, prompt)).ok);
    rig.ctrl.CanonicalizeCompleted(0, prompt);
    rig.slab.refuse_state_copy = !full;
    CHECK(!rig.ctrl.ForkSlot(2, 0, 1, 2));  // no page for the open tail, or no copy of the state
    rig.ctrl.ReleaseSlot(0, prompt, /*keep_in_cache=*/true);
    CHECK((Tiers(rig.ctrl.Pool().ColdTierPageCounts()) == Tiers(1, 0)));
  }
  Rig rig(SmallPool(2, 2, 1));
  CHECK(rig.Open(1, 0, MakeTokens(10, 64)).ok);
  rig.ctrl.CanonicalizeCompleted(0, 64);
  CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2));
  for (const int slot : {0, 1}) rig.ctrl.ReleaseSlot(slot, 64, /*keep_in_cache=*/true);
  CHECK((Tiers(rig.ctrl.Pool().ColdTierPageCounts()) == Tiers(0, 1)));
}

// The key of a checkpoint on disk covers its tokens, images and tenant, so the state of an equal prompt is still valid.
// A second write for each repeat would use the daily write budget: a Qwen4 checkpoint has 83 MiB.
void TestRepeatedPromptWritesItsCheckpointOnce() {
  DiskRig disk(SmallPool(1, 8, 1), "qwen4-repeat");
  Rig& rig = disk.rig;
  const auto ids = MakeTokens(10, 128);
  rig.Seed(1, ids, 1);
  rig.ctrl.FlushSpills();
  const auto written = rig.ctrl.Pool().GetSpillBudget().DayWrittenBytes();
  CHECK(written == 2 * kPageBytes + kStateBytes);
  for (uint64_t id = 2; id < 6; ++id) {
    rig.Seed(id, ids, uint8_t(id));
    rig.ctrl.FlushSpills();
  }
  CHECK(rig.ctrl.Pool().GetSpillBudget().DayWrittenBytes() == written);
}

// FV4 F5: a saved state after a rejected draft has more pending rows than its length, and the loader refused it. The
// loader also took counters that no pass can produce.
void TestRetainedPrefixFieldsRoundTrip() {
  std::mt19937 rng(0x5eed);
  for (int trace = 0; trace < 200; ++trace) {
    RetainedPrefix state;
    for (int step = 0; step < 20; ++step) {
      const auto [length, committed, window_start, pending] = state.Fields();
      const int rows = 1 + int(rng() % 16), commit = 1 + int(rng() % unsigned(rows));
      CHECK(state.Forward(rows, int(length - committed), commit).empty());
      const auto wide = state.Fields();
      CHECK(state.Truncate(wide[1] + rng() % (wide[0] - wide[1] + 1)).empty());
      RetainedPrefix loaded;
      CHECK(RetainedPrefix::FromFields(state.Fields(), loaded) && loaded.Fields() == state.Fields());
    }
  }
  RetainedPrefix untouched;
  for (const std::array<size_t, 4>& bad : {std::array<size_t, 4>{68, 60, 58, 4}, {10, 11, 5, 1}, {10, 8, 9, 2}, {4, 3, 5, 1}})
    CHECK(!RetainedPrefix::FromFields(bad, untouched) && untouched.Clean());
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"NoPromotionAfterAStop", TestNoPromotionAfterAStop},
      {"MatchedCheckpointStaysUntilTheFirstRow", TestMatchedCheckpointStaysUntilTheFirstRow},
      {"ReleaseUploadsNoPageTable", TestReleaseUploadsNoPageTable},
      {"FailedSegmentFreeCanRunAgain", TestFailedSegmentFreeCanRunAgain},
      {"AppendedPromptCountsItsTokensOnce", TestAppendedPromptCountsItsTokensOnce},
      {"FailedSpillReturnsItsPages", TestFailedSpillReturnsItsPages},
      {"FailedShrinkKeepsMovedPages", TestFailedShrinkKeepsMovedPages},
      {"NoPeerPausesForASlotThatOutgrewThePool", TestNoPeerPausesForASlotThatOutgrewThePool},
      {"ABlockedPoolPausesTheNewestSlot", TestABlockedPoolPausesTheNewestSlot},
      {"OpenWaitsForARetiringSegment", TestOpenWaitsForARetiringSegment},
      {"RefusedForkLeavesThePrefixUnproven", TestRefusedForkLeavesThePrefixUnproven},
      {"RepeatedPromptWritesItsCheckpointOnce", TestRepeatedPromptWritesItsCheckpointOnce},
      {"RetainedPrefixFieldsRoundTrip", TestRetainedPrefixFieldsRoundTrip},
  };
  // With CRUCIBLE_TEST_ONLY, one test runs: a failed CHECK ends the process, so this shows each failure of an old tree.
  const char* const only = std::getenv("CRUCIBLE_TEST_ONLY");
  size_t ran = 0;
  for (const auto& [name, run] : tests) {
    if (only && std::string_view(only) != name) continue;
    run();
    ++ran;
    std::printf("PASS %s\n", name);
  }
  CHECK(ran == (only ? 1 : std::size(tests)));
  return 0;
}
