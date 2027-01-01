// The host transport exercises the same plane, slot and checkpoint transfers as HIP.
#include "../../engine/ffi/hy4flash_paged_kv.h"
#include "../../engine/ffi/hy4flash_backend.h"
#include "../../engine/model/hy4flash/arena_plan.h"
#include "../spill_test_helpers.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
namespace hy = crucible::hy4flash;
namespace f = crucible::ffi::hy4flash;
namespace fs = std::filesystem;
using crucible::ImageSpanDesc;
using crucible::kLocalTenant;
using f::Hy4FlashPagedKvManager;
using f::Hy4FlashPagedKvOptions;
using Bytes = std::vector<uint8_t>;
using Ids = std::vector<int>;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

struct HostStorage final : f::Hy4FlashPagedStorage {
  explicit HostStorage(const Hy4FlashPagedKvOptions& opts)
      : Hy4FlashPagedStorage(opts), stage(Geom().page_payload_bytes) {
    InitTables(&tables, stage.data());
    Allocate(hy::kHy4FlashKvOverflowSeg, opts.max_slots);
    for (uint32_t i = 0; i < opts.initial_segments; ++i) CHECK(TryAllocateSegment(i));
  }
  bool TryAllocateSegment(uint32_t id) override {
    if (id >= hy::kHy4FlashKvMaxSegments || HasSegment(id)) return false;
    Allocate(id, PagesPerSegment());
    return true;
  }
  void FreeSegment(uint32_t id) override {
    CHECK(id < hy::kHy4FlashKvMaxSegments && HasSegment(id));
    SetSegment(id, nullptr);
    Bytes{}.swap(memory.at(id));
  }
  void Synchronize() override {}
  hy::Hy4FlashKvSegTables tables{};
  bool fail_restore = false;
  bool fail_page_upload = false;
  bool fail_table_upload = false;

 private:
  void Allocate(uint32_t id, uint32_t pages) {
    memory.at(id).resize(Geom().SegmentAllocBytes(pages));
    SetSegment(id, memory.at(id).data());
  }
  void CopyPlane(void* dst, size_t dp, const void* src, size_t sp, size_t width) override {
    for (int s = 0; s < hy::kSparseLayers; ++s) {
      std::memcpy(static_cast<uint8_t*>(dst) + s * dp, static_cast<const uint8_t*>(src) + s * sp, width);
    }
  }
  void Download(void* dst, const void* src, size_t n) override { std::memcpy(dst, src, n); }
  void Upload(void* dst, const void* src, size_t n) override {
    if (fail_restore && n == hy::kSwaRingBytes) throw std::runtime_error("injected restore failure");
    if (fail_table_upload && dst == &tables) throw std::runtime_error("injected table upload failure");
    if (fail_page_upload && dst != &tables && dst != stage.data()) {
      throw std::runtime_error("injected page table upload failure");
    }
    std::memcpy(dst, src, n);
  }
  Bytes stage;
  std::array<Bytes, hy::kHy4FlashKvTableSlots> memory;
};

struct Slot {
  Slot(HostStorage& storage, int id, bool draft = true) : bytes(hy::PlanHy4Slot(draft).bytes) {
    const auto plan = hy::PlanHy4Slot(draft);
    device.swa = reinterpret_cast<hy::Hy4KvRow*>(bytes.data() + plan.swa);
    device.tails = reinterpret_cast<hy::Hy4GroupTail*>(bytes.data() + plan.tails);
    device.page_ids = reinterpret_cast<int32_t*>(bytes.data() + plan.page_ids);
    device.rotary = &device_rotary;
    device.pos_dev = &position;
    if (draft) {
      device.draft_indices = reinterpret_cast<int32_t*>(bytes.data() + plan.indices);
      device.accepted_hidden = hidden.data();
    }
    storage.AttachSlot(id, device, history, rotary);
  }
  void Commit(std::span<const int> ids, hy::Hy4RotaryState state, int seed) {
    history = {};
    for (int token : ids) history.Advance(token);
    rotary = state;
    std::memset(device.swa, seed, hy::kSwaRingBytes);
    std::memset(device.tails, seed + 1, hy::kGroupTailBytes);
    if (device.draft_indices) {
      std::iota(device.draft_indices, device.draft_indices + hy::kDraftIndexBytes / sizeof(int32_t), seed);
      std::iota(hidden.begin(), hidden.end(), float(seed + 3));
    }
  }
  void CheckRestore(std::span<const int> ids, hy::Hy4RotaryState expected, int seed) const {
    CHECK(position == int(ids.size()));
    CHECK(history.previous == ids.back());
    CHECK(history.older == (ids.size() == 1 ? hy::kPad : ids[ids.size() - 2]));
    for (const auto& st : {rotary, device_rotary}) {
      CHECK(st.next_time == expected.next_time && st.group_start == expected.group_start);
    }
    const auto* start = bytes.data();
    CHECK(std::all_of(start, start + hy::kSwaRingBytes, [=](auto b) { return b == seed; }));
    start += hy::kSwaRingBytes;
    CHECK(std::all_of(start, start + hy::kGroupTailBytes, [=](auto b) { return b == seed + 1; }));
    if (!device.draft_indices) return;
    for (int i = 0; i < hy::kDflyLayers * hy::kIdxTokens; ++i) CHECK(device.draft_indices[i] == seed + i);
    for (int i = 0; i < hy::kHidden; ++i) CHECK(hidden[i] == float(seed + 3 + i));
  }
  Bytes bytes;
  std::array<float, hy::kHidden> hidden{};
  int32_t position = -1;
  hy::Hy4DeviceSlot device;
  hy::Hy4EngramHistory history;
  hy::Hy4RotaryState rotary{}, device_rotary{};
};

Hy4FlashPagedKvOptions Options() {
  Hy4FlashPagedKvOptions o;
  o.max_slots = 2;
  o.pages_per_segment = 4;
  o.reserve_bytes = 0;
  o.idle_shrink_seconds = 0;
  o.spill_identity = "fixture|engram=k4|map=7|draft=embedded";
  return o;
}

Bytes Pattern(size_t bytes, int seed) {
  Bytes data(bytes);
  for (size_t i = 0; i < bytes; ++i) data[i] = uint8_t(i * 71 + i / 251 + seed);
  return data;
}

// Independent reference: partial pages contain all KV rows, only complete groups,
// and (for compact index pages) a separate, shortened array of group scales.
Bytes Prefix(const hy::Hy4FlashPagedKvGeometry& g, const Bytes& page, int rem) {
  Bytes out;
  const size_t groups = rem / 4;
  auto append = [&](size_t offset, size_t bytes) {
    out.insert(out.end(), page.data() + offset, page.data() + offset + bytes);
  };
  for (int s = 0; s < 12; ++s) {
    append(g.flat_kv_off[s], rem * g.kv_row_bytes);
    append(g.flat_index_off[s], groups * (g.compact_index ? 128 : 512));
    if (g.compact_index) append(g.flat_index_off[s] + 16 * 128, groups * 4);
  }
  return out;
}

void TestPlanes() {
  auto o = Options();
  o.initial_segments = o.max_segments = 2;
  o.draft_enabled = false;
  for (auto tier : {hy::Hy4KvTier::kBf16, hy::Hy4KvTier::kQ8Latent, hy::Hy4KvTier::kFp8Latent}) {
    for (bool compact : {false, true}) {
      o.tier = tier;
      o.compact_index = compact;
      HostStorage store(o);
      Slot slot(store, 1, false);
      const auto& g = store.Geom();
      const Bytes page = Pattern(g.page_payload_bytes, 31);
      store.RestoreKvPage(6, page.data());
      store.CopyPageRows(3, 6, 64);
      Bytes output(page.size());
      store.ExtractKvPage(3, output.data());
      CHECK(output == page);
      store.BindSlotPages(1, std::array<int32_t, 2>{6, 3});
      CHECK(slot.device.page_ids[0] == (1 << 10) + 2 && slot.device.page_ids[1] == 3);
      CHECK(slot.device.page_ids[2] == (256 << 10) + 1);
      for (int rem = 1; rem < 64; ++rem) {
        Bytes tail(g.PartialTailBytes(rem));
        store.TransferPartialTail(1, 0, rem, tail.data(), false);
        CHECK(tail == Prefix(g, page, rem));
        std::fill(output.begin(), output.end(), 0);
        store.RestoreKvPage(3, output.data());
        store.TransferPartialTail(1, 1, rem, tail.data(), true);
        store.ExtractKvPage(3, output.data());
        CHECK(Prefix(g, output, rem) == tail);
        CHECK(std::ranges::count(output, 0) == std::ranges::count(tail, 0) + std::ptrdiff_t(page.size() - tail.size()));
      }
      store.BindSlotPages(1, std::array<int32_t, 1>{3});
      CHECK(slot.device.page_ids[0] == 3 && slot.device.page_ids[1] == hy::Hy4FlashOverflowGpuPageId(1));
    }
  }
}

void TestCheckpoints() {
  auto o = Options();
  o.pages_per_segment = 8;
  HostStorage store(o);
  Slot first(store, 0), second(store, 1);
  Hy4FlashPagedKvManager m(store, o);
  CHECK(m.Geom().page_payload_bytes == 983040 && m.SegmentBytes() == 8 * 983040);
  CHECK(m.StoredCheckpointBytes() >= 17713160 + sizeof(hy::Hy4RotaryState) + hy::kDraftIndexBytes + 3072 * 4);
  Ids ids(208, 8);
  std::array<ImageSpanDesc, 1> images{{{60, 66, 64, 64, {5}}}};
  std::fill(ids.begin() + 60, ids.begin() + 66, hy::kImage);
  ids[126] = hy::kPad;
  const std::array<int, 3> bp{74, 129, 194};
  crucible::PrefillCheckpointPlan plan{.range_end = ids.size(), .prompt_len = ids.size(),
      .shared_prefix_tokens = 128, .cache_breakpoints = bp, .periodic_interval = 64, .images = images};
  CHECK(m.PrefillCheckpoints(plan) == std::vector<size_t>({128, 192}));
  plan.cache_control = "bypass";
  CHECK(m.PrefillCheckpoints(plan).empty());
  const auto opened = m.OpenSequence(0, 11, 1, kLocalTenant, "fast", ids, images);
  CHECK(opened.admitted && !opened.matched_tokens);
  const auto& tenant = opened.effective_tenant;
  auto capture = [&](size_t n) {
    return m.CaptureCheckpoint(0, 1, tenant, std::span(ids).first(n), images, false, n);
  };
  const auto key = std::span(ids);
  CHECK(!capture(64));
  m.MarkWrittenTokens(1, 64);
  m.CanonicalizeCompletedBlocks(0, 1, 3);
  first.Commit(key.first(64), {{60, 61, 61}, 60}, 90);
  CHECK(!capture(64));  // Splits the image.
  CHECK(!m.Pool().SequenceBlockKey(1, 1));  // Unwritten pages cannot be shared.
  auto page = Pattern(m.Geom().page_payload_bytes, 29);
  store.RestoreKvPage(m.PageSpan(1)[1], page.data());
  m.MarkWrittenTokens(1, 66);
  first.history.older = hy::kPad;
  CHECK(!capture(66));  // The host still carries history for the wrong prefix.
  const hy::Hy4RotaryState partial{{60, 61, 61}, 63};
  first.Commit(key.first(66), partial, 35);
  CHECK(capture(66) && capture(66));
  CHECK(m.Checkpoints().OffGrid().front().record.shared_use == 2);
  CHECK(m.Checkpoints().OffGridCount() == 1);
  auto changed = images;
  changed[0].digest[0]++;
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", ids, changed) == 0);
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", ids, images) == 66);
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", key.first(66), images) == 0);  // Rerun the last input.
  const hy::Hy4RotaryState grid{{125, 125, 125}, 125};
  m.MarkWrittenTokens(1, 128);
  m.CanonicalizeCompletedBlocks(0, 1, 2);
  first.Commit(key.first(128), grid, 61);
  CHECK(!capture(66) && capture(128));
  CHECK(m.Checkpoints().Grid().begin()->second.record.shared_use == 3);
  CHECK(!m.CaptureCheckpoint(1, 1, tenant, key.first(128), images));
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", ids, images) == 128);
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", ids, images, "bypass") == 0);
  CHECK(m.PeekMatchTokens(kLocalTenant, "fast", ids, images, "refresh") == 0);
  CHECK(m.PeekMatchTokens(kLocalTenant, "other-map", ids, images) == 0);
  auto foreign = kLocalTenant;
  foreign[0] ^= 12;
  CHECK(m.PeekMatchTokens(foreign, "fast", ids, images) == 0);
  auto branch = Ids(key.begin(), key.begin() + 130);
  branch[66]++;
  auto tail = m.OpenSequence(1, 12, 2, kLocalTenant, "fast", branch, images);
  CHECK(tail.admitted && tail.matched_tokens == 66);
  CHECK(m.Pool().ActiveSharedPageCount() == 1);
  CHECK(m.PageSpan(2)[1] != m.PageSpan(1)[1]);
  second.CheckRestore(key.first(66), partial, 35);
  Bytes restored(page.size());
  store.ExtractKvPage(m.PageSpan(2)[1], restored.data());
  CHECK(Prefix(m.Geom(), restored, 2) == Prefix(m.Geom(), page, 2));
  m.ReleaseSequence(1, 2, true);
  m.ReleaseSequence(0, 1, true);
  crucible::ffi::OpenRequest request;
  request.ids = ids;
  request.shared_prefix_tokens = 131;
  f::Turn turn(13, 3, 1, 256, request, false, {});
  turn.images.assign(images.begin(), images.end());
  CHECK(turn.SharedStart() == 128);
  auto hit = m.OpenSequence(1, 13, 3, kLocalTenant, "fast", ids, images, "auto", true,
                            crucible::PrefixUse::Prompt, turn.SharedStart());
  CHECK(m.Checkpoints().Grid().begin()->second.record.shared_use == 4);
  CHECK(hit.admitted && hit.matched_tokens == 128 && m.WrittenTokens(3) == 128);
  second.CheckRestore(key.first(128), grid, 61);
  m.ReleaseSequence(1, 3, true);
  store.fail_restore = true;
  bool threw = false;
  try {
    (void)m.OpenSequence(1, 14, 4, kLocalTenant, "fast", ids, images);
  } catch (const std::runtime_error& e) {
    threw = std::string_view(e.what()) == "injected restore failure";
  }
  CHECK(threw && !m.IsSequenceActive(4));
  CHECK(second.device.page_ids[0] == hy::Hy4FlashOverflowGpuPageId(1));
  store.fail_restore = false;
  CHECK(m.OpenSequence(1, 15, 5, kLocalTenant, "fast", ids, images, "bypass").admitted);
  m.ReleaseSequence(1, 5, false);
  m.Pool().CheckInvariants();
}

// Issue #375: one stream saves 40 checkpoints of a long conversation. The store holds 8. The checkpoint of an idle
// conversation and the one at the start that two conversations share must stay.
void TestBusyStreamKeepsIdleAndSharedCheckpoints() {
  auto o = Options();
  o.pages_per_segment = 256;
  o.draft_enabled = false;
  HostStorage store(o);
  o.cache_budget_bytes = 8 * store.TurnCheckpointBytes();
  Slot slot(store, 0, false);
  Hy4FlashPagedKvManager m(store, o);
  uint64_t seq = 0;
  // Computes ids after its longest match and saves a checkpoint at each multiple of `step` and at the end.
  const auto run = [&](const Ids& ids, size_t step) {
    ++seq;
    const auto open = m.OpenSequence(0, seq, seq, kLocalTenant, "", ids);
    CHECK(open.admitted);
    for (size_t n = open.matched_tokens; n < ids.size();) {
      n = std::min(ids.size(), (n / step + 1) * step);
      m.MarkWrittenTokens(seq, n);
      m.CanonicalizeCompletedBlocks(0, seq, n / 64);
      slot.Commit(std::span(ids).first(n), {}, 5);
      CHECK(m.CaptureCheckpoint(0, seq, open.effective_tenant, std::span(ids).first(n)));
    }
    m.ReleaseSequence(0, seq, true);
    CHECK(m.Checkpoints().TotalBytes() <= o.cache_budget_bytes);
    return open.matched_tokens;
  };
  const auto text = [](size_t tokens, int seed) {
    Ids ids(tokens);
    std::iota(ids.begin(), ids.end(), seed);
    return ids;
  };
  const auto after = [&](Ids start, size_t tokens, int seed) {
    const auto more = text(tokens, seed);
    start.insert(start.end(), more.begin(), more.end());
    return start;
  };
  const auto idle = text(2560, 1000), start = text(2048, 4000), busy = text(40 * 64, 20000);
  CHECK(run(idle, 4096) == 0);
  CHECK(run(after(start, 40, 7000), 2048) == 0 && run(after(start, 50, 8000), 2048) == 2048);
  CHECK(run(busy, 64) == 0);
  CHECK(m.Pool().Stats().cold_evictions == 0);
  CHECK(m.PeekMatchTokens(kLocalTenant, "", after(idle, 9, 9000)) == 2560);
  CHECK(m.PeekMatchTokens(kLocalTenant, "", after(start, 9, 9000)) == 2048);
  CHECK(m.PeekMatchTokens(kLocalTenant, "", after(busy, 9, 9000)) == 40 * 64);
  m.Pool().CheckInvariants();
}

void TestExactAndPeriodic() {
  auto o = Options();
  o.pages_per_segment = 16;
  o.exact_mode = true;
  o.tier = hy::Hy4KvTier::kFp8Latent;
  o.compact_index = true;
  o.draft_enabled = false;
  HostStorage store(o);
  Slot slot(store, 0, false);
  Hy4FlashPagedKvManager m(store, o);
  CHECK(m.Geom().tier == hy::Hy4KvTier::kBf16 && !m.Geom().compact_index);
  crucible::PrefillCheckpointPlan plan{};
  plan.prompt_len = plan.range_end = 510;
  plan.periodic_interval = 64;
  CHECK(m.PrefillCheckpoints(plan).empty());
  Ids ids(510, 9);
  const auto first = m.OpenSequence(0, 1, 1, kLocalTenant, "test", ids);
  CHECK(first.admitted);
  const auto& tenant = first.effective_tenant;
  slot.Commit(std::span(ids).first(64), {{64, 64, 64}, 64}, 2);
  m.MarkWrittenTokens(1, 64);
  m.CanonicalizeCompletedBlocks(0, 1, 1);
  CHECK(!m.CaptureCheckpoint(0, 1, tenant, std::span(ids).first(64)));
  m.MarkWrittenTokens(1, ids.size());
  m.CanonicalizeCompletedBlocks(0, 1, 7);
  const std::array<int, 4> extra{1, 5, hy::kPad, hy::kImage};
  CHECK(m.CommitDecodeTokens(0, 1, extra, true, false, [](uint64_t) {}) == crucible::PagedCommitOutcome::Ok);
  ids.insert(ids.end(), extra.begin(), extra.end());
  slot.Commit(ids, {{512, 512, 512}, 514}, 47);
  CHECK(!m.MaybeCaptureDecodeCheckpoint(0, 1, tenant, ids, 2));
  CHECK(m.MaybeCaptureDecodeCheckpoint(0, 1, tenant, ids, extra.size()));
  m.ReleaseSequence(0, 1, true);
  ids.push_back(12);
  CHECK(m.OpenSequence(0, 2, 2, kLocalTenant, "test", ids).matched_tokens == 514);
  slot.CheckRestore(std::span(ids).first(514), {{512, 512, 512}, 514}, 47);
  m.ReleaseSequence(0, 2, false);
  m.Pool().CheckInvariants();
}

void TestLifoAndForks() {
  auto o = Options();
  o.pages_per_segment = 2;
  HostStorage store(o);
  Slot a(store, 0), b(store, 1);
  Hy4FlashPagedKvManager m(store, o);
  CHECK(m.OpenSequence(0, 1, 1, kLocalTenant, "", Ids(64, 1)).admitted);
  CHECK(m.OpenSequence(1, 2, 2, kLocalTenant, "", Ids(64, 2)).admitted);
  std::vector<uint64_t> paused;
  const auto pause = [&](uint64_t seq) { paused.push_back(seq); };
  CHECK(m.EnsureCapacityForStep(1, 1, true, pause) == crucible::PagedCommitOutcome::Ok);
  CHECK(paused == std::vector<uint64_t>{2} && !m.IsSequenceActive(2));
  CHECK(m.Pool().Stats().preemptions == 1);
  CHECK(m.CommitDecodeTokens(0, 1, Ids(64, 8), true, false, pause) == crucible::PagedCommitOutcome::Ok);
  CHECK(m.EnsureCapacityForStep(1, 1, true, pause) == crucible::PagedCommitOutcome::SingleSessionCeiling);
  m.ReleaseSequence(0, 1, false);
  std::mt19937 rng(891);
  for (uint64_t i = 10; i < 90; ++i) {
    const int rem = int(rng() % 63) + 1;
    CHECK(m.OpenSequence(0, i, i, kLocalTenant, "", Ids(rem, int(i))).admitted);
    const auto page = Pattern(m.Geom().page_payload_bytes, int(i));
    store.RestoreKvPage(m.PageSpan(i).front(), page.data());
    m.MarkWrittenTokens(i, rem);
    CHECK(m.Pool().ForkSequence(i, i + 100, i + 100));
    CHECK(m.MakeTailPrivate(0, i));
    const auto pid = m.PageSpan(i).front();
    CHECK(pid != m.PageSpan(i + 100).front());
    Bytes actual(page.size());
    store.ExtractKvPage(pid, actual.data());
    CHECK(Prefix(m.Geom(), actual, rem) == Prefix(m.Geom(), page, rem));
    CHECK(m.Pool().ReleaseSequence(i + 100, false));
    CHECK(m.CommitDecodeTokens(0, i, Ids(rng() % 8 + 1, 44), true, false, pause) == crucible::PagedCommitOutcome::Ok);
    m.Pool().CheckInvariants();
    m.ReleaseSequence(0, i, rng() & 1);
  }
  bool threw = false;
  try {
    f::Hy4FlashPagedKvPolicy(store).OnDecodeCowCopy({});
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK(threw);
  m.Pool().CheckInvariants();
}

void TestResize() {
  auto o = Options();
  o.pages_per_segment = 2;
  o.max_segments = 3;
  HostStorage store(o);
  Slot a(store, 0), b(store, 1);
  Hy4FlashPagedKvManager m(store, o);
  m.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{95ULL << 30, 0.0, true, {}});
  CHECK(m.OpenSequence(0, 1, 1, kLocalTenant, "", Ids(128, 1)).admitted);
  CHECK(m.OpenSequence(1, 2, 2, kLocalTenant, "", Ids(80, 2)).admitted);
  CHECK(m.Pool().AllocatedSegments() == 3 && b.device.page_ids[0] == 1024);
  auto page = Pattern(m.Geom().page_payload_bytes, 97);
  store.RestoreKvPage(m.PageSpan(2)[1], page.data());
  m.ReleaseSequence(0, 1, false);
  (void)m.ReleaseSegmentsJson(1);
  CHECK(m.Pool().AllocatedSegments() == 1 && !store.HasSegment(1));
  CHECK(m.Pool().Stats().page_relocations == 2 && b.device.page_ids[0] < 2);
  Bytes after(page.size());
  store.ExtractKvPage(m.PageSpan(2)[1], after.data());
  CHECK(after == page);
  m.Pool().CheckInvariants();
  m.ReleaseSequence(1, 2, false);
}

struct Scratch {
  Scratch() {
    auto path = (fs::temp_directory_path() / "hy4flash-test-XXXXXX").string();
    if (!::mkdtemp(path.data())) throw std::runtime_error("mkdtemp failed");
    root = path;
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(root, ec);
    if (ec) std::fprintf(stderr, "cannot remove spill fixture: %s\n", ec.message().c_str());
  }
  fs::path root;
};

void ToggleByte(const fs::path& path) {
  std::fstream io(path, std::ios::in | std::ios::out | std::ios::binary);
  io.seekg(4096);
  char byte = 0;
  CHECK(io.get(byte));
  io.seekp(4096);
  CHECK(io.put(char(byte ^ 0x45)));
}

void TestSpill() {
  Scratch scratch;
  auto o = Options();
  o.state_dir = scratch.root.string();
  const auto page = Pattern(983040, 73);
  const hy::Hy4RotaryState rotary{{61, 61, 61}, 61};
  Ids prompt(64, 21);
  std::array<ImageSpanDesc, 1> images{{{40, 46, 64, 64, {14}}}};
  std::fill(prompt.begin() + 40, prompt.begin() + 46, hy::kImage);
  fs::path file;
  {
    HostStorage store(o);
    Slot slot(store, 0);
    Hy4FlashPagedKvManager m(store, o);
    const auto opened = m.OpenSequence(0, 1, 1, kLocalTenant, "steady", prompt, images);
    CHECK(opened.admitted);
    slot.Commit(prompt, rotary, 41);
    store.RestoreKvPage(m.PageSpan(1).front(), page.data());
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    CHECK(m.CaptureCheckpoint(0, 1, opened.effective_tenant, prompt, images));
    const auto key = m.Pool().SequenceBlockKey(1, 0);
    CHECK(key && m.SpillStore());
    file = m.SpillStore()->PageDirectory() / m.SpillStore()->PageFileStem(*key);
    m.ReleaseSequence(0, 1, true);
    CHECK(m.SpillColdPages(1) == 1);
    m.FlushSpills();
    CHECK(m.SpillStore()->HasPage(*key) && m.SpillStore()->HasGdpCheckpoint(*key));
    m.Pool().CheckInvariants();
  }
  prompt.push_back(9);
  auto reload = [&](const Hy4FlashPagedKvOptions& opts, bool hit) {
    HostStorage store(opts);
    Slot slot(store, 1);
    Hy4FlashPagedKvManager m(store, opts);
    CHECK(m.PeekMatchTokens(kLocalTenant, "steady", prompt, images) == 0);
    const auto result = m.OpenSequence(1, 2, 2, kLocalTenant, "steady", prompt, images);
    CHECK(result.admitted && result.matched_tokens == (hit ? 64 : 0));
    if (hit) {
      CHECK(m.SpillStore()->PagesReloadedTotal() == 1);
      Bytes actual(page.size());
      store.ExtractKvPage(m.PageSpan(2).front(), actual.data());
      CHECK(page == actual);
      slot.CheckRestore(std::span(prompt).first(64), rotary, 41);
    }
    m.ReleaseSequence(1, 2, false);
    m.Pool().CheckInvariants();
  };
  reload(o, true);
  auto changed = o;
  changed.exact_mode = true;
  reload(changed, false);
  changed = o;
  changed.spill_identity = "fixture|engram=bf16|map=7|draft=embedded";
  reload(changed, false);
  Scratch backup;
  for (auto ext : {".kvp", ".gdp"}) {
    const auto path = file.string() + ext;
    const auto copy = backup.root / "clean";
    fs::copy_file(path, copy);
    ToggleByte(path);
    reload(o, false);  // Same size and header. Only the SHA-256 check detects this change.
    CHECK(!fs::exists(path));
    fs::rename(copy, path);
  }
}

// Exercise the production loop in reversed packed order with a target whose
// next token and first draft mismatch are known independently.
struct SequenceTarget {
  struct Input {
    int physical;
    std::span<const int> tokens;
    std::span<const hy::Hy4Axes> axes;
    bool image;
  };
  struct State : Slot {
    using Slot::Slot;
    int pos = 0;
    void Reset(int) { pos = 0; history = {}; rotary = {}; }
  };
  std::vector<std::unique_ptr<State>> slots;
  State& a;
  State& b;
  Ids commits, image_offsets;
  bool sampled = false;
  int expected_screen = 0;
  int propose_calls = 0;
  int propose_batch_calls = 0;
  std::vector<hy::Hy4DflyBatchSlotReq> last_batch_reqs;
  explicit SequenceTarget(HostStorage& device, int count = 2)
      : slots([&] {
          std::vector<std::unique_ptr<State>> out;
          out.reserve(size_t(count));
          for (int i = 0; i < count; ++i) out.push_back(std::make_unique<State>(device, i));
          return out;
        }()),
        a(*slots.at(0)),
        b(*slots.at(1)) {}
  State& Slot(int index) { return *slots.at(size_t(index)); }
  int Stream() const { return 0; }
  Ids MakeDrafts(int physical, int anchor, int limit) const {
    Ids ids(limit);
    std::iota(ids.begin(), ids.end(), anchor + 1);
    if ((physical & 1) && limit > 2) ids[2] += 1;
    return ids;
  }
  Ids Propose(int physical, int anchor, int limit) {
    ++propose_calls;
    return MakeDrafts(physical, anchor, limit);
  }
  std::vector<Ids> ProposeBatch(std::span<const hy::Hy4DflyBatchSlotReq> reqs) {
    ++propose_batch_calls;
    last_batch_reqs.assign(reqs.begin(), reqs.end());
    std::vector<Ids> out;
    out.reserve(reqs.size());
    for (const auto& req : reqs) out.push_back(MakeDrafts(req.physical, req.anchor, req.limit));
    return out;
  }
  std::vector<float> Forward(std::span<const Input> batch, crucible::engram::PassKind kind, bool score, int top) {
    CHECK(top == (score && kind != crucible::engram::PassKind::kVerify ? expected_screen : 0));
    std::vector<float> values;
    for (const auto& in : batch) {
      const auto& slot = Slot(in.physical);
      CHECK(!in.tokens.empty());
      CHECK(slot.rotary.next_time == (in.axes.empty() ? slot.pos : in.axes.front().time));
      if (in.image) {
        CHECK(std::ranges::all_of(in.tokens, [](int token) { return token == hy::kImage; }));
        CHECK(in.axes.size() == 3 && in.axes[2].width == 3);
      }
      if (!score) continue;
      const auto rows = kind == crucible::engram::PassKind::kVerify ? in.tokens : in.tokens.last(1);
      for (int id : rows) {
        const auto start = values.size();
        values.resize(start + hy::kVocab, -100.f);
        values[start + id + 1] = 1.f;
        if (sampled) values[start + id + 2] = .75f;
      }
    }
    return values;
  }
  void CommitVerify(std::span<const int> accepted) { commits.assign(accepted.begin(), accepted.end()); }
  std::vector<float> Encode(std::span<const uint8_t> rgb, int height, int width, bool split) {
    CHECK(split && height == 64 && width == 64 && rgb.size() == 3 * 64 * 64);
    CHECK(rgb[0] == 60 && rgb.back() == 60);
    return {6.f};
  }
  void StageImage(std::span<const float> saved, int first, int rows) {
    CHECK(saved.size() == 1 && saved.front() == 6.f && rows == 3);
    image_offsets.push_back(first);
  }
};

struct ScreenGrammar : crucible::GrammarState {
  bool Accept(int) override { return true; }
  void Rollback(int) override {}
  void FillMask(std::span<uint32_t> mask) override { std::ranges::fill(mask, UINT32_MAX); }
  bool Terminated() const override { return false; }
};

void TestDraftLimit() {
  f::Options options{};
  crucible::ffi::OpenRequest req;
  req.ids = {4};
  req.max_tokens = 12;
  for (int depth = 0; depth <= hy::kDflyMaxDraft; ++depth) {
    req.spec = depth;
    for (bool sampled : {false, true}) {
      req.temperature = sampled ? .7 : 0.;
      f::Turn t(1, 1, 0, 128, req, false, {});
      for (bool exact : {false, true}) {
        options.numerics.exact_mode = exact;
        for (int generated = 1; generated < req.max_tokens; ++generated) {
          t.generated = generated;
          const int available = std::min(depth, req.max_tokens - generated - 1);
          for (int slots = 1; slots <= hy::kMaxBatchSlots; ++slots) {
            const int expected = exact || sampled || slots <= 2 ? available : std::min(3, available);
            CHECK(t.DraftLimit(options, slots) == expected);
          }
        }
      }
      t.generated = 1;
      t.limited = true;
      CHECK(t.DraftLimit(options, 4) == 0);
    }
  }
}

void TestScreenPolicy() {
  f::Options options;
  options.numerics.head_screen = true;
  crucible::ffi::OpenRequest req;
  req.ids = {4};
  const auto blocks = [&] {
    return f::Turn(1, 1, 0, 128, req, false, {}).Screen(options, 6, 1);
  };
  CHECK(blocks() == 32);  // Default greedy has no top-k filter.
  req.top_k = 40;
  CHECK(blocks() == 32);
  req.spec = 7;
  CHECK(blocks() == 32);  // Ordinary target pass with a drafter available.
  req.temperature = .7;
  req.top_k = 20;
  CHECK(blocks() == 64);
  req.top_k = 0;
  CHECK(blocks() == 0);
  req.top_k = 20;
  req.top_logprobs = 1;
  CHECK(blocks() == 0);
  req.top_logprobs = 0;
  req.presence_penalty = .1;
  CHECK(blocks() == 0);
  req.presence_penalty = 0;
  f::Turn turn(1, 1, 0, 128, req, false, {});
  turn.grammar = std::make_shared<crucible::Constraint>(std::make_unique<ScreenGrammar>(), hy::kVocab, f::kEos, false);
  CHECK(turn.Screen(options, 6, 1) == 0);
  options.numerics.exact_mode = true;
  CHECK(blocks() == 0);
  options.numerics = {};
  CHECK(blocks() == 0);
}

// Each anchor fits in the last row of its page. The drafts need two
// additional pages, but the initial segment has only one free page.
void TestDraftGrowth(bool allow_growth) {
  auto config = f::ParseFlags({"test", {"--streams", "2", "--ctx", "192", "--prefill", "128"}});
  config.numerics.head_screen = false;
  auto options = Options();
  options.max_segments = allow_growth ? 2 : 1;
  auto storage = std::make_unique<HostStorage>(options);
  auto& pages = *storage;
  auto compute = std::make_unique<SequenceTarget>(pages);
  auto& target = *compute;
  std::vector<float> last;
  f::RuntimeSession<SequenceTarget> session(config, f::ModelInfo(config, false, true), config.session,
      std::move(compute), std::move(storage), options, {}, last, 6);
  for (int id : {1, 2}) {
    crucible::ffi::OpenRequest r;
    r.ids.assign(64 * id - 1, id);
    r.max_tokens = 10;
    r.spec = 7;
    r.cache_control = "bypass";
    size_t cursor = 0;
    CHECK(session.Open(id, r).size() == 1);
    CHECK(session.Chunk(id, cursor).at(0).token == id + 1);
  }
  CHECK(!pages.HasSegment(1));
  const auto events = session.VerifyStep({1, 2});
  CHECK(pages.HasSegment(1) == allow_growth);
  CHECK(target.commits == Ids({8, allow_growth ? 3 : 1}));
  CHECK(std::ranges::any_of(events, [](const auto& e) {
    return e.request_id == 1 && e.has_draft && e.draft_steps == 1 && e.draft_proposed == 7 && e.draft_accepted == 7;
  }));
  CHECK(std::ranges::all_of(events, [](const auto& e) { return e.kind == CRUCIBLE_EVENT_TOKEN; }));
  session.Close(1);
  session.Close(2);
  session.Settle();
}

void TestSession() {
  auto config = f::ParseFlags({"test", {"--streams", "2", "--ctx", "128", "--prefill", "3"}});
  config.numerics = {.exact_mode = false, .head_screen = true, .draft_confidence = true, .mid_prompt_checkpoints = true};
  auto options = Options();
  auto storage = std::make_unique<HostStorage>(options);
  auto compute = std::make_unique<SequenceTarget>(*storage);
  auto& target = *compute;
  std::vector<float> last;
  f::RuntimeSession<SequenceTarget> session(config, f::ModelInfo(config, true, true), config.session,
      std::move(compute), std::move(storage), options, {}, last, 6);
  CHECK(f::ParseOpenFields(R"({"ids":[2,5],"cache_breakpoints":[1,2]})").cache_breakpoints == Ids({1, 2}));
  auto req = f::ParseOpenFields(R"({"ids":[2,120002,120120,5,6],"max_tokens":11,"spec":7,"top_logprobs":2})");
  size_t cursor = 0;
  for (uint64_t id : {4, 9}) {
    CHECK(session.Open(id, req).at(0).kind == CRUCIBLE_EVENT_OPENED);
    CHECK(session.Chunk(id, cursor).empty() && cursor == 3);
    const auto events = session.Chunk(id, cursor);
    CHECK(cursor == 5 && events.size() == 1 && events.front().token == 7);
    CHECK(events.front().logprobs.size() == 2);
  }
  const auto verified = session.VerifyStep({9, 4});
  CHECK(verified.size() == 11);
  CHECK(target.commits == Ids({3, 8}));
  CHECK(target.b.pos == 8 && target.b.history.older == 8 && target.b.history.previous == 9);
  CHECK(target.a.pos == 13 && target.a.history.older == 13 && target.a.history.previous == 14);
  const auto final = session.SpecStep(4);
  CHECK(final.size() == 3 && final.front().token == 16 && final.back().kind == CRUCIBLE_EVENT_DONE);
  CHECK(final.back().completion_tokens == 11 && final.back().draft_accepted == 8);
  CHECK(session.Step({9}).at(0).token == 11);
  session.Close(9);
  req.ids = {2, 3};
  req.max_tokens = 9;
  req.stop_ids = {6};
  CHECK(session.Open(11, req).size() == 1);
  CHECK(session.Chunk(11, cursor).at(0).token == 4);
  const auto stop = session.SpecStep(11);
  CHECK(stop.size() == 3 && stop.back().stopped && target.a.pos == 4);
  CHECK(target.a.history.previous == 5 && target.a.history.older == 4);

  Scratch scratch;
  const auto path = scratch.root / "image.rgb";
  Bytes rgb(64 * 64 * 3, 60);
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
  crucible::Sha256 sha;
  const uint8_t shape[] = {64, 0, 0, 0, 64, 0, 0, 0};
  sha.Update(shape, sizeof(shape));
  sha.Update(rgb.data(), rgb.size());
  req.images = {{1, 64, 64, std::string(64, '0'), path.string()}};
  req.ids = {120118, hy::kImage, hy::kImage, hy::kImage, hy::kImage, hy::kImage, hy::kImage, 120119, 30};
  req.max_tokens = 1;
  try {
    (void)session.Open(12, req);
    CHECK(false);
  } catch (const crucible::ffi::Failure& e) {
    CHECK(e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && !session.Poisoned());
  }
  // The serve loop closes a request whose open failed. This answer tells it that the session did not take the request.
  try {
    session.Close(12);
    CHECK(false);
  } catch (const crucible::ffi::UnknownRequest& e) {
    CHECK(e.Status() == CRUCIBLE_E_INVALID_ARGUMENT && !session.Poisoned());
  }
  req.images[0].digest = sha.HexDigest();
  CHECK(session.Open(12, req).at(0).cached_tokens == 0);
  for (int n : {1, 4, 7}) CHECK(session.Chunk(12, cursor).empty() && int(cursor) == n);
  CHECK(session.Chunk(12, cursor).at(0).token == 31 && cursor == 9);
  CHECK(target.a.rotary.next_time == 6 && target.image_offsets == Ids({0, 3}));
  req.ids.push_back(31);
  CHECK(session.Open(13, req).at(0).cached_tokens == 9);
  CHECK(session.Chunk(13, cursor).at(0).token == 32 && cursor == 10);
  CHECK(target.a.rotary.next_time == 7 && target.image_offsets.size() == 2);
  req.tenant[2] ^= 1;
  CHECK(session.Open(14, req).at(0).cached_tokens == 0);
  session.Close(14);

  // The prefill uses the shortlist. The very next call verifies all eight rows
  // against the full vocabulary, despite an identical sampling configuration.
  target.expected_screen = 32;
  crucible::ffi::OpenRequest greedy;
  greedy.ids = {5, 6};
  greedy.max_tokens = 9;
  greedy.spec = 7;
  CHECK(session.Open(16, greedy).size() == 1);
  CHECK(session.Chunk(16, cursor).at(0).token == 7);
  CHECK(session.SpecStep(16).back().draft_accepted == 7);
  target.expected_screen = 0;

  // A mismatch consumes one target draw, not the whole speculative block.
  // Vary the request length so that verification also ends on a clipped chain.
  target.sampled = true;
  const auto generate = [&](int depth, int seed) {
    crucible::ffi::OpenRequest r;
    r.ids = {1, 2, 3};
    r.max_tokens = 8 + seed;
    r.cache_control = "bypass";
    r.spec = depth;
    r.seed = seed;
    r.temperature = .8;
    r.top_k = 2;
    r.repetition_penalty = 1.2;
    CHECK(session.Open(15, r).at(0).cached_tokens == 0);
    Ids tokens;
    auto events = session.Chunk(15, cursor);
    for (;;) {
      CHECK(!events.empty());
      for (const auto& event : events) {
        if (event.kind == CRUCIBLE_EVENT_TOKEN) tokens.push_back(event.token);
        else CHECK(event.kind == CRUCIBLE_EVENT_DONE);
      }
      CHECK(int(tokens.size()) <= r.max_tokens);
      if (events.back().kind == CRUCIBLE_EVENT_DONE) break;
      events = depth ? session.SpecStep(15) : session.Step({15});
    }
    CHECK(int(tokens.size()) == r.max_tokens);
    CHECK(target.a.pos == int(r.ids.size()) + r.max_tokens - 1);
    CHECK(target.a.history.previous == tokens[tokens.size() - 2]);
    return tokens;
  };
  for (int seed = 0; seed < 5; ++seed) {
    const auto single = generate(0, seed);
    CHECK(generate(7, seed) == single);
  }
  session.Settle();
  CHECK(!session.Poisoned());
}
}  // namespace

void TestBindAtomicityAndTableSafety() {
  auto o = Options();
  o.pages_per_segment = 2;
  o.initial_segments = o.max_segments = 2;
  HostStorage store(o);
  Slot slot(store, 0);
  // An invalid second page ID must not poison the host shadow cache for entry 0.
  bool threw = false;
  try {
    store.BindSlotPages(0, std::array<int32_t, 2>{0, 999});
  } catch (const std::out_of_range&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(slot.device.page_ids[0] == hy::Hy4FlashOverflowGpuPageId(0));
  store.BindSlotPages(0, std::array<int32_t, 1>{0});
  CHECK(slot.device.page_ids[0] == 0);

  // A failed page-table upload must not suppress a retry that moves the slot off a retiring segment.
  store.BindSlotPages(0, std::array<int32_t, 1>{2});
  CHECK(slot.device.page_ids[0] == (1 << 10));
  store.fail_page_upload = true;
  threw = false;
  try {
    store.BindSlotPages(0, std::array<int32_t, 1>{0});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw && slot.device.page_ids[0] == (1 << 10));
  store.fail_page_upload = false;
  store.BindSlotPages(0, std::array<int32_t, 1>{0});
  CHECK(slot.device.page_ids[0] == 0);

  // A failed segment-table upload during FreeSegment must leave HasSegment(1) coherent.
  store.fail_table_upload = true;
  threw = false;
  try {
    store.FreeSegment(1);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw && store.HasSegment(1));
  store.fail_table_upload = false;
  store.FreeSegment(1);
  CHECK(!store.HasSegment(1));
}

// The tails of a conversation stay while its pages are on disk. The second one still saves only the tokens after the first.
void TestCheckpointPlacesWithPagesOnDisk(bool lose_first_pages) {
  Scratch scratch;
  auto o = Options();
  o.initial_segments = o.max_segments = 1;
  o.state_dir = scratch.root.string();
  HostStorage store(o);
  o.cache_budget_bytes = 8 * store.TurnCheckpointBytes();
  Slot slot(store, 0);
  Hy4FlashPagedKvManager m(store, o);
  Ids ids(200);
  std::iota(ids.begin(), ids.end(), 100);
  const auto open = m.OpenSequence(0, 1, 1, kLocalTenant, "", ids);
  CHECK(open.admitted);
  for (const size_t n : {128, 130, 200}) {
    m.MarkWrittenTokens(1, n);
    m.CanonicalizeCompletedBlocks(0, 1, n / 64);
    slot.Commit(std::span(ids).first(n), {}, 5);
    CHECK(m.CaptureCheckpoint(0, 1, open.effective_tenant, std::span(ids).first(n)));
  }
  m.ReleaseSequence(0, 1, true);
  CHECK(crucible::spill_test::RanksGridAt(m.Checkpoints(), 128));
  // Another request takes all pages. A hot drive gets no more writes, so then only the third page is on disk.
  m.SpillColdPages(lose_first_pages ? 1 : 4);
  m.FlushSpills();
  if (lose_first_pages) m.SetNvmeTempOverrideForTest(75);
  CHECK(m.OpenSequence(0, 2, 2, kLocalTenant, "", Ids(256, 77), {}, "bypass").admitted);
  m.ReleaseSequence(0, 2, false);
  if (lose_first_pages) {  // The first tail is out of reach and leaves. The second one links to nothing.
    const auto left = m.Checkpoints().Rank();
    CHECK(left.size() == 1 && left[0].saved_tokens == 200 && left[0].record->before == 0);
    return;
  }
  CHECK(m.Checkpoints().GridCount() == 0 && m.Checkpoints().OffGridCount() == 2);
  for (const auto& c : m.Checkpoints().Rank()) {
    CHECK(c.at.node == crucible::kInvalidTreeNode && c.saved_tokens == (c.at.tokens == 200 ? 70 : 130));
  }
  // A prompt that ends before the tails gets the grid checkpoint from disk.
  const auto hit = m.OpenSequence(0, 3, 3, kLocalTenant, "", std::span(ids).first(129));
  CHECK(hit.admitted && hit.matched_tokens == 128);
  CHECK(crucible::spill_test::RanksGridAt(m.Checkpoints(), 128));
  m.ReleaseSequence(0, 3, false);
  m.Pool().CheckInvariants();
}

void TestAdmitWaitEvictsMatchedPrefix() {
  for (const bool use_tail : {true, false}) {
    Scratch scratch;
    auto o = Options();
    o.max_slots = 3;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    o.state_dir = scratch.root.string();
    o.state_disk_write_delay_ms = 40;
    HostStorage store(o);
    Slot s0(store, 0), s1(store, 1);
    Hy4FlashPagedKvManager m(store, o);
    struct WaitAccess : Hy4FlashPagedKvManager {
      using Hy4FlashPagedKvManager::SetAdmissionWaitBudgetForTest;
    };
    // Allow extra headroom for 6 async page writes under TSan instrumentation.
    static_cast<WaitAccess&>(m).SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));

    // Tenant 1 writes and caches block 0 (plus a tail checkpoint at 66 tokens when use_tail is true).
    Ids t1_ids(67, 11);
    const auto open1 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", t1_ids);
    CHECK(open1.admitted);
    const Bytes t1_page = Pattern(m.Geom().page_payload_bytes, 11);
    const Bytes t1_tail = Pattern(m.Geom().page_payload_bytes, 22);
    store.RestoreKvPage(m.PageSpan(1)[0], t1_page.data());
    store.RestoreKvPage(m.PageSpan(1)[1], t1_tail.data());
    const size_t ckpt_pos = use_tail ? 66 : 64;
    s0.Commit(std::span(t1_ids).first(ckpt_pos), {{int(ckpt_pos), int(ckpt_pos), int(ckpt_pos)}, int(ckpt_pos)}, 51);
    m.MarkWrittenTokens(1, ckpt_pos);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    CHECK(m.CaptureCheckpoint(0, 1, open1.effective_tenant, std::span(t1_ids).first(ckpt_pos)));
    m.PauseSequence(0, 1, true);
    // Re-hit block 0 once so it promotes to Protected; Tenant 2's Probation pages then spill first.
    const auto promote1 = m.OpenSequence(0, 3, 3, kLocalTenant, "fast", t1_ids);
    CHECK(promote1.admitted && promote1.matched_tokens == ckpt_pos);
    m.PauseSequence(0, 3, true);

    // Tenant 2 fills the other 3 pages with distinct bytes and spills them asynchronously.
    auto t2 = kLocalTenant;
    t2[0] ^= 0x55;
    Ids t2_ids(192, 99);
    const auto open2 = m.OpenSequence(0, 2, 2, t2, "fast", t2_ids);
    CHECK(open2.admitted);
    const Bytes t2_page = Pattern(m.Geom().page_payload_bytes, 99);
    for (int32_t pid : m.PageSpan(2)) store.RestoreKvPage(pid, t2_page.data());
    m.MarkWrittenTokens(2, 192);
    m.CanonicalizeCompletedBlocks(0, 2, 3);
    m.PauseSequence(0, 2, true);
    CHECK(m.SpillColdPages(3) == 3);
    CHECK(m.Pool().Counts().spilling_pages == 3 && m.Pool().Counts().cold_cached_pages == 1);

    // Queue a 2-page Tenant 2 request in the FIFO admission queue. When the first spill completes,
    // TryAdmitFront admits it and evicts Tenant 1's cold block 0 before OpenSequence retries.
    crucible::SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = Ids(128, 77);
    CHECK(m.Admission().Submit(queued, m.NowClock()).status == crucible::AdmitStatus::Queued);

    const auto reopen = m.OpenSequence(1, 10, 10, kLocalTenant, "fast", t1_ids);
    CHECK(reopen.admitted);
    if (reopen.matched_tokens > 0) {
      CHECK(m.Pool().SequenceBlockKey(10, 0).has_value());
      Bytes got(t1_page.size());
      store.ExtractKvPage(m.PageSpan(10)[0], got.data());
      CHECK(got == t1_page);
    } else {
      CHECK(m.WrittenTokens(10) == 0);
    }
    m.ReleaseSequence(1, 10, false);
    if (m.Pool().HasSequence(50)) m.Pool().ReleaseSequence(50, false);
    m.FlushSpills();
    m.Pool().CheckInvariants();
  }
}

void TestNoUselessPausePastMaxPool() {
  auto o = Options();
  o.max_slots = 2;
  o.pages_per_segment = 4;
  o.initial_segments = o.max_segments = 1;
  HostStorage store(o);
  Slot a(store, 0), b(store, 1);
  Hy4FlashPagedKvManager m(store, o);
  // Case 1: seq 1 holds 3 pages and seq 2 holds 1 page in a 4-page pool.
  // Asking for 65 more tokens needs 5 pages > MaxTotalPages(4): seq 2 must not pause.
  CHECK(m.OpenSequence(0, 1, 1, kLocalTenant, "", Ids(192, 7)).admitted);
  CHECK(m.OpenSequence(1, 2, 2, kLocalTenant, "", Ids(64, 8)).admitted);
  std::vector<uint64_t> paused;
  const auto pause = [&](uint64_t seq) { paused.push_back(seq); };
  CHECK(m.EnsureCapacityForStep(1, 65, true, pause) == crucible::PagedCommitOutcome::SingleSessionCeiling);
  CHECK(paused.empty() && m.IsSequenceActive(2));
  m.ReleaseSequence(1, 2, false);
  m.ReleaseSequence(0, 1, false);

  // Case 2: seq 1 fills all 4 pages and is forked to seq 2 (zero new pages).
  // Growing seq 1 by 1 token needs 5 pages > MaxTotalPages(4): seq 2 must not pause.
  CHECK(m.OpenSequence(0, 3, 3, kLocalTenant, "", Ids(256, 9)).admitted);
  m.MarkWrittenTokens(3, 256);
  m.CanonicalizeCompletedBlocks(0, 3, 4);
  CHECK(m.Pool().ForkSequence(3, 4, 4));
  CHECK(m.EnsureCapacityForStep(3, 1, true, pause) == crucible::PagedCommitOutcome::SingleSessionCeiling);
  CHECK(paused.empty() && m.IsSequenceActive(4));
  CHECK(m.CommitDecodeTokens(0, 3, std::array<int, 1>{10}, true, true, pause) ==
        crucible::PagedCommitOutcome::SingleSessionCeiling);
  CHECK(paused.empty() && m.IsSequenceActive(4));
  CHECK(m.Pool().ReleaseSequence(4, false));
  m.ReleaseSequence(0, 3, false);
  m.Pool().CheckInvariants();
}

void TestAdmitPartialPrefixEvictionAndRestoreFalse() {
  // Part A: 2-block prefix B0 -> B1 where slot 0 keeps B0 active and B1 is evicted during WaitForAdmissionSpills.
  {
    Scratch scratch;
    auto o = Options();
    o.max_slots = 4;
    o.pages_per_segment = 8;
    o.initial_segments = o.max_segments = 1;
    o.state_dir = scratch.root.string();
    o.state_disk_write_delay_ms = 35;
    HostStorage store(o);
    Slot s0(store, 0), s1(store, 1);
    Hy4FlashPagedKvManager m(store, o);
    struct WaitAccess : Hy4FlashPagedKvManager {
      using Hy4FlashPagedKvManager::SetAdmissionWaitBudgetForTest;
    };
    // Allow extra headroom for 6 async page writes under TSan instrumentation.
    static_cast<WaitAccess&>(m).SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));

    Ids b0(64, 11);
    Ids b01(128, 11);
    for (size_t i = 64; i < 128; ++i) b01[i] = 22;
    Ids p = b01;
    p.push_back(33);
    p.push_back(34);  // 130 tokens = 3 pages

    const auto o0 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", b0);
    CHECK(o0.admitted);
    const Bytes b0_bytes = Pattern(m.Geom().page_payload_bytes, 11);
    store.RestoreKvPage(m.PageSpan(1)[0], b0_bytes.data());
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    const int32_t slot0_b0 = m.PageSpan(1)[0];

    const auto o1 = m.OpenSequence(1, 2, 2, kLocalTenant, "fast", p);
    CHECK(o1.admitted);
    s1.Commit(std::span(p).first(128), {{128, 128, 128}, 128}, 55);
    m.MarkWrittenTokens(2, 128);
    m.CanonicalizeCompletedBlocks(1, 2, 2);
    CHECK(m.CaptureCheckpoint(1, 2, o1.effective_tenant, std::span(p).first(128)));
    m.PauseSequence(1, 2, true);
    // Promote B1 to Protected so Tenant 2's Probation pages spill first.
    const auto prom = m.OpenSequence(1, 3, 3, kLocalTenant, "fast", p);
    CHECK(prom.admitted && prom.matched_tokens == 128);
    m.PauseSequence(1, 3, true);

    auto t2 = kLocalTenant;
    t2[0] ^= 0x55;
    const auto o2 = m.OpenSequence(1, 4, 4, t2, "fast", Ids(384, 77));  // 6 pages
    CHECK(o2.admitted);
    m.MarkWrittenTokens(4, 384);
    m.CanonicalizeCompletedBlocks(1, 4, 6);
    m.PauseSequence(1, 4, true);
    CHECK(m.SpillColdPages(6) == 6);
    CHECK(m.Pool().Counts().spilling_pages == 6 && m.Pool().Counts().cold_cached_pages == 1);

    crucible::SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = Ids(128, 88);  // 2 pages
    CHECK(m.Admission().Submit(queued, m.NowClock()).status == crucible::AdmitStatus::Queued);

    const auto reopen = m.OpenSequence(1, 10, 10, kLocalTenant, "fast", p);
    CHECK(reopen.admitted);
    CHECK(reopen.matched_tokens == 0 && m.WrittenTokens(10) == 0);
    CHECK(m.PageSpan(10)[0] != slot0_b0);
    CHECK(!m.Pool().SequenceBlockKey(10, 0).has_value());
    // Overwriting slot 1's private page 0 from token 0 must not corrupt slot 0's live B0.
    const Bytes dirty = Pattern(m.Geom().page_payload_bytes, 0xee);
    store.RestoreKvPage(m.PageSpan(10)[0], dirty.data());
    Bytes check_b0(b0_bytes.size());
    store.ExtractKvPage(slot0_b0, check_b0.data());
    CHECK(check_b0 == b0_bytes);

    m.ReleaseSequence(1, 10, false);
    if (m.Pool().HasSequence(50)) m.Pool().ReleaseSequence(50, false);
    m.ReleaseSequence(0, 1, false);
    m.FlushSpills();
    m.Pool().CheckInvariants();
  }

  // Part B: Restore returns false (missing grid checkpoint) while B0 is active on slot 0 -> must reopen private.
  {
    auto o = Options();
    o.max_slots = 2;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    HostStorage store(o);
    Slot s0(store, 0), s1(store, 1);
    Hy4FlashPagedKvManager m(store, o);
    struct WaitAccess : Hy4FlashPagedKvManager {
      using Hy4FlashPagedKvManager::SetAdmissionWaitBudgetForTest;
    };
    // Allow extra headroom for 6 async page writes under TSan instrumentation.
    static_cast<WaitAccess&>(m).SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));
    const Ids ids(128, 42);
    const auto o0 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", ids);
    CHECK(o0.admitted);
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    const int32_t slot0_b0 = m.PageSpan(1)[0];
    // Simulate a matched block whose checkpoint is absent at Restore time via coordinator AdmitAndBind.
    struct TestAccess : Hy4FlashPagedKvManager {
      using Hy4FlashPagedKvManager::AdmitAndBind;
    };
    size_t matched = 64;
    std::string err;
    CHECK(static_cast<TestAccess&>(m).AdmitAndBind(1, 2, 2, o0.effective_tenant, ids, {}, matched, err,
                                                   [] { return false; }));
    CHECK(matched == 0 && m.WrittenTokens(2) == 0);
    CHECK(m.PageSpan(2)[0] != slot0_b0);
    CHECK(!m.Pool().SequenceBlockKey(2, 0).has_value());
    m.ReleaseSequence(1, 2, false);
    m.ReleaseSequence(0, 1, false);
    m.Pool().CheckInvariants();
  }
}

struct RejectTokenGrammar : crucible::GrammarState {
  int blocked;
  explicit RejectTokenGrammar(int token) : blocked(token) {}
  bool Accept(int token) override { return token != blocked; }
  void Rollback(int) override {}
  void FillMask(std::span<uint32_t> mask) override {
    std::ranges::fill(mask, UINT32_MAX);
    if (blocked >= 0 && blocked < hy::kVocab) mask[size_t(blocked / 32)] &= ~(uint32_t{1} << (blocked % 32));
  }
  bool Terminated() const override { return false; }
};

void TestProposeBatch() {
  // Pure eligibility predicate: requires >= 2 active slots with equal positive limit and !exact_mode.
  CHECK(!f::CanBatchDflyPropose({}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{3}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{0, 0}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{3, 0}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{0, 3, 0}, false));
  CHECK(f::CanBatchDflyPropose(std::array{3, 3}, false));
  CHECK(f::CanBatchDflyPropose(std::array{3, 0, 3}, false));
  CHECK(f::CanBatchDflyPropose(std::array{3, 3, 3, 3}, false));
  CHECK(f::CanBatchDflyPropose(std::array{7, 7}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{3, 2}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{7, 3}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{3, 0, 2}, false));
  CHECK(!f::CanBatchDflyPropose(std::array{3, 3, 3, 3}, true));

  const auto make_session = [](bool exact, uint32_t pages_per_seg, uint32_t max_segs,
                               crucible::ConstraintFactory grammar,
                               SequenceTarget*& target_out, std::vector<float>& last) {
    auto config = f::ParseFlags({"test", {"--streams", "4", "--ctx", "256", "--prefill", "128"}});
    config.numerics.exact_mode = exact;
    config.numerics.head_screen = false;
    auto options = Options();
    options.max_slots = 4;
    options.pages_per_segment = pages_per_seg;
    options.initial_segments = 1;
    options.max_segments = max_segs;
    options.exact_mode = exact;
    auto storage = std::make_unique<HostStorage>(options);
    auto compute = std::make_unique<SequenceTarget>(*storage, 4);
    target_out = compute.get();
    return f::RuntimeSession<SequenceTarget>(config, f::ModelInfo(config, false, true), config.session,
        std::move(compute), std::move(storage), options, std::move(grammar), last, 6);
  };

  // 1. Equal limits across S=4 slots in shuffled order dispatch ONE ProposeBatch preserving request order.
  {
    SequenceTarget* target = nullptr;
    std::vector<float> last;
    auto session = make_session(false, 16, 1, {}, target, last);
    for (int id = 1; id <= 4; ++id) {
      crucible::ffi::OpenRequest r;
      r.ids = {10 * id, 10 * id + 1};
      r.max_tokens = 20;
      r.spec = 7;
      r.cache_control = "bypass";
      size_t cursor = 0;
      CHECK(session.Open(id, r).size() == 1);
      CHECK(session.Chunk(id, cursor).at(0).token == 10 * id + 2);
    }
    const auto events = session.VerifyStep({4, 2, 1, 3});
    CHECK(target->propose_batch_calls == 1 && target->propose_calls == 0);
    CHECK(target->last_batch_reqs.size() == 4);
    // Physical slots were assigned 0,1,2,3 to requests 1,2,3,4 -> order {4,2,1,3} is physical {3,1,0,2}, limit 3 each.
    const std::array<int, 4> expected_phys{3, 1, 0, 2};
    const std::array<int, 4> expected_anchor{42, 22, 12, 32};
    for (size_t i = 0; i < 4; ++i) {
      CHECK(target->last_batch_reqs[i].physical == expected_phys[i]);
      CHECK(target->last_batch_reqs[i].anchor == expected_anchor[i]);
      CHECK(target->last_batch_reqs[i].limit == 3);
    }
    // Odd physical slots (3, 1) mismatch at draft index 2 (commit 3); even (0, 2) accept all 3 (commit 4).
    CHECK(target->commits == Ids({3, 3, 4, 4}));
    CHECK(events.size() == 14);

    // Single-slot SpecStep falls back to serial Propose.
    target->propose_batch_calls = target->propose_calls = 0;
    (void)session.SpecStep(1);
    CHECK(target->propose_batch_calls == 0 && target->propose_calls == 1);
    for (int id = 1; id <= 4; ++id) session.Close(id);
  }

  // 2. Mixed spec>0 and spec=0: 2 active equal slots batch ONLY the active slots; 1 active falls back to serial.
  {
    SequenceTarget* target = nullptr;
    std::vector<float> last;
    auto session = make_session(false, 16, 1, {}, target, last);
    for (int id = 1; id <= 3; ++id) {
      crucible::ffi::OpenRequest r;
      r.ids = {20 * id};
      r.max_tokens = 20;
      r.spec = id == 2 ? 0 : 7;
      r.cache_control = "bypass";
      size_t cursor = 0;
      CHECK(session.Open(id, r).size() == 1);
      CHECK(session.Chunk(id, cursor).at(0).token == 20 * id + 1);
    }
    (void)session.VerifyStep({1, 2, 3});
    CHECK(target->propose_batch_calls == 1 && target->propose_calls == 0);
    CHECK(target->last_batch_reqs.size() == 2);
    CHECK(target->last_batch_reqs[0].physical == 0 && target->last_batch_reqs[0].limit == 3);
    CHECK(target->last_batch_reqs[1].physical == 2 && target->last_batch_reqs[1].limit == 3);
    CHECK(target->commits == Ids({4, 1, 4}));
    target->propose_batch_calls = target->propose_calls = 0;
    (void)session.VerifyStep({1, 2});
    CHECK(target->propose_batch_calls == 0 && target->propose_calls == 1);
    for (int id = 1; id <= 3; ++id) session.Close(id);
  }

  // 3. Uneven limits fall back to serial Propose WITHOUT double-debiting KV extra pages.
  {
    SequenceTarget* target = nullptr;
    std::vector<float> last;
    // 1 segment of 4 pages (256 tokens): 3 slots hold 3 pages, leaving extra == 1 page.
    // Slot 1 (63 tokens, spec=7 -> limit=3) needs 1 extra page for drafts; Slot 2 (60 tokens, spec=2 -> limit=2)
    // needs 0 extra pages; Slot 3 (1 token, spec=0 -> limit=0) holds the 3rd page.
    // Uneven limits {3, 2, 0} trigger serial fallback. If ClampSpeculativeDraftsToCapacity ran twice,
    // extra would drop 1 -> 0 and Slot 1 would wrongly clamp to 0 drafts.
    auto session = make_session(false, 4, 1, {}, target, last);
    const auto open_prefill = [&](int id, int len, int spec) {
      crucible::ffi::OpenRequest r;
      r.ids.assign(size_t(len), id);
      r.max_tokens = 12;
      r.spec = spec;
      r.cache_control = "bypass";
      size_t cursor = 0;
      CHECK(session.Open(id, r).size() == 1);
      CHECK(session.Chunk(id, cursor).at(0).token == id + 1);
    };
    open_prefill(1, 63, 7);
    open_prefill(2, 60, 2);
    open_prefill(3, 1, 0);
    (void)session.VerifyStep({1, 2, 3});
    CHECK(target->propose_batch_calls == 0 && target->propose_calls == 2);
    // Slot 1 kept all 3 drafts (4 committed); Slot 2 kept 2 drafts (3 committed); Slot 3 had 0 drafts (1 committed).
    CHECK(target->commits == Ids({4, 3, 1}));
    for (int id = 1; id <= 3; ++id) session.Close(id);
  }

  // 4. Exact mode disables ProposeBatch even with equal limits across 4 slots.
  {
    SequenceTarget* target = nullptr;
    std::vector<float> last;
    auto session = make_session(true, 16, 1, {}, target, last);
    for (int id = 1; id <= 4; ++id) {
      crucible::ffi::OpenRequest r;
      r.ids = {5 * id};
      r.max_tokens = 12;
      r.spec = 7;
      r.cache_control = "bypass";
      size_t cursor = 0;
      CHECK(session.Open(id, r).size() == 1);
      CHECK(session.Chunk(id, cursor).at(0).token == 5 * id + 1);
    }
    (void)session.VerifyStep({1, 2, 3, 4});
    CHECK(target->propose_batch_calls == 0 && target->propose_calls == 4);
    for (int id = 1; id <= 4; ++id) session.Close(id);
  }

  // 5. Grammar CutDrafts trims batched proposals per slot (partial cut and cut-to-zero) and counts steps/proposed.
  {
    int created = 0;
    crucible::ConstraintFactory factory = [&](const crucible::ConstraintSpec&) {
      // Slot 1 (anchor=31, drafts={32,33,34}) blocks 33 -> cuts 2 drafts, leaves {32}.
      // Slot 2 (anchor=61, drafts={62,63,64}) blocks 62 -> cuts all 3 drafts, leaves {}.
      const int blocked = (created++ == 0) ? 33 : 62;
      return std::make_shared<crucible::Constraint>(
          std::make_unique<RejectTokenGrammar>(blocked), hy::kVocab, f::kEos, false);
    };
    SequenceTarget* target = nullptr;
    std::vector<float> last;
    auto session = make_session(false, 16, 1, factory, target, last);
    for (int id = 1; id <= 3; ++id) {
      crucible::ffi::OpenRequest r;
      r.ids = {30 * id};
      // Equal max_tokens=5 leaves remaining=3 for every slot so DraftLimit={3,3,3} enters ProposeBatch.
      r.max_tokens = 5;
      r.spec = 7;
      r.cache_control = "bypass";
      if (id <= 2) r.constraint = crucible::ConstraintSpec{.kind = "json_object"};
      size_t cursor = 0;
      CHECK(session.Open(id, r).size() == 1);
      CHECK(session.Chunk(id, cursor).at(0).token == 30 * id + 1);
    }
    auto events = session.VerifyStep({1, 2, 3});
    CHECK(target->propose_batch_calls == 1 && target->propose_calls == 0);
    CHECK(target->commits == Ids({2, 1, 4}));
    // Finish slots 1 and 2 via plain Step (spec=false) so draft_steps/draft_proposed stay from the single VerifyStep.
    for (int step = 0; step < 4; ++step) {
      for (int id : {1, 2}) {
        const bool already_done = std::ranges::any_of(events, [&](const auto& e) {
          return e.kind == CRUCIBLE_EVENT_DONE && e.request_id == uint64_t(id);
        });
        if (already_done) continue;
        auto more = session.Step({uint64_t(id)});
        events.insert(events.end(), more.begin(), more.end());
      }
    }
    int done_count = 0;
    for (const auto& e : events) {
      if (e.kind != CRUCIBLE_EVENT_DONE) continue;
      ++done_count;
      CHECK(e.draft_steps == 1);
      if (e.request_id == 1) {
        CHECK(e.draft_proposed == 1 && e.constraint_counts.has_value() && e.constraint_counts->cut_drafts == 2);
      } else if (e.request_id == 2) {
        CHECK(e.draft_proposed == 0 && e.constraint_counts.has_value() && e.constraint_counts->cut_drafts == 3);
      } else if (e.request_id == 3) {
        CHECK(e.draft_proposed == 3);
      }
    }
    CHECK(done_count == 3);
  }
}

int main() try {
  TestDraftLimit();
  TestScreenPolicy();
  TestProposeBatch();
  TestDraftGrowth(false);
  TestDraftGrowth(true);
  TestSession();
  TestPlanes();
  TestCheckpoints();
  TestBusyStreamKeepsIdleAndSharedCheckpoints();
  TestExactAndPeriodic();
  TestLifoAndForks();
  TestResize();
  TestSpill();
  for (const bool lose_first_pages : {false, true}) TestCheckpointPlacesWithPagesOnDisk(lose_first_pages);
  TestBindAtomicityAndTableSafety();
  TestAdmitWaitEvictsMatchedPrefix();
  TestNoUselessPausePastMaxPool();
  TestAdmitPartialPrefixEvictionAndRestoreFalse();
  std::puts("hy4flash paged KV: all host tests passed");
} catch (const std::exception& e) {
  std::fprintf(stderr, "hy4flash paged KV: %s\n", e.what());
  return 1;
}
