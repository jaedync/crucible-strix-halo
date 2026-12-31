// Exercise the production segment tables and rollback TU without a target model.
#include "../../engine/exl3/host_exl3.h"
#include "../../engine/ffi/hy4flash_gpu_paged_storage.h"
#include "../../engine/model/hy4flash/gpu_state.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
namespace hy = crucible::hy4flash;
namespace f = crucible::ffi::hy4flash;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Ids = std::vector<int>;
using crucible::kLocalTenant;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

struct Scratch {
  Scratch() {
    auto path = (fs::temp_directory_path() / "hy4flash-kv-gpu-XXXXXX").string();
    if (!::mkdtemp(path.data())) throw std::runtime_error("cannot create spill fixture");
    root = path;
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(root, ec);
    if (ec) std::fprintf(stderr, "cannot remove spill fixture: %s\n", ec.message().c_str());
  }
  std::string root;
};

Bytes Pattern(size_t size, unsigned seed) {
  Bytes result(size);
  for (size_t i = 0; i < size; ++i) result[i] = uint8_t(1 + (i * 13 + i / 137 + seed) % 255);
  return result;
}

template<class T>
T Read(const T* src, hipStream_t stream) {
  T result;
  HIP_OK(hipMemcpyWithStream(&result, src, sizeof(result), hipMemcpyDeviceToHost, stream));
  return result;
}

void Upload(void* dst, const void* src, size_t bytes, hipStream_t stream) {
  HIP_OK(hipMemcpyWithStream(dst, src, bytes, hipMemcpyHostToDevice, stream));
}

hy::Hy4ArenaPlan Plan(const f::Hy4FlashPagedKvOptions& o) {
  hy::Hy4ArenaRequest request;
  request.slots = int(o.max_slots);
  request.context_tokens = 192;
  request.prefill_rows = 8;
  // Price the whole pool of the fixture. Without a pool budget, the plan prices one context and lets the pool grow.
  request.pooled_tokens = int(o.max_segments * o.pages_per_segment) * hy::kHy4FlashKvPageTokens;
  request.pages_per_segment = o.pages_per_segment;
  request.kv_tier = o.tier;
  request.exact_mode = o.exact_mode;
  request.vision_bytes = 0;
  request.head_screen = false;
  const auto plan = hy::PlanArena(request);
  CHECK(plan.fits() && plan.segments == o.max_segments && plan.max_segments == o.max_segments);
  return plan;
}

struct Fixture {
  hy::Hy4StreamOwner owner;
  hipStream_t stream = owner.value;
  hy::Hy4Wait wait{stream};
  hy::Hy4ArenaPlan plan;
  hy::Hy4Buffer arena;
  hy::Hy4Workspace workspace;
  hy::Hy4GpuSlot first, second;
  f::Hy4FlashGpuPagedStorage storage;
  f::Hy4FlashPagedKvManager manager;

  explicit Fixture(const f::Hy4FlashPagedKvOptions& o)
      : plan(Plan(o)), arena(plan.workspace.total_bytes), workspace{arena.At(), plan.workspace},
        first(0, plan, workspace), second(1, plan, workspace), storage(o, stream, &wait), manager(storage, o) {
    manager.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{95ULL << 30, 0., true, {}});
    CHECK(manager.SegmentBytes() == plan.segment_bytes);
    wait.Begin(true);
    storage.AttachSlot(0, first.device, first.history, first.rotary);
    storage.AttachSlot(1, second.device, second.history, second.rotary);
    CHECK(wait.Pending());
    wait.Begin(false);
    CHECK(first.device.tables && first.device.tables == second.device.tables);
    CHECK(first.device.accepted_hidden == workspace.AcceptedHidden(0));
    CHECK(second.device.accepted_hidden == workspace.AcceptedHidden(1));
    CHECK(first.device.accepted_hidden != second.device.accepted_hidden);
    CHECK(Read(first.device.page_ids, stream) == (256 << 10));
    CHECK(Read(second.device.page_ids + hy::kHy4PageTableEntries - 1, stream) == (256 << 10) + 1);
    first.Reset(stream);
    second.Reset(stream);
  }

  Bytes Page(int32_t pool_pid) {
    Bytes bytes(plan.geometry.page_payload_bytes);
    storage.ExtractKvPage(pool_pid, bytes.data());
    return bytes;
  }
  void CheckTable(uint32_t id, bool present) const {
    const auto table = Read(first.device.tables, stream);
    const auto pages = id == 256 ? 2 : storage.PagesPerSegment();
    auto* base = table.kv[0][id];
    for (int s = 0; s < 12; ++s) {
      CHECK(table.kv[s][id] == (present ? base + plan.geometry.SegmentKvOffset(s, pages) : nullptr));
      CHECK(table.index[s][id] == (present ? base + plan.geometry.SegmentIndexOffset(s, pages) : nullptr));
    }
  }
};

void TestSpill(Fixture& f) {
  auto& m = f.manager;
  Ids ids(64, 71);
  const auto opened = m.OpenSequence(0, 10, 10, kLocalTenant, "ssd", ids);
  CHECK(opened.admitted && m.SpillStore());
  const auto page = Pattern(m.Geom().page_payload_bytes, 14);
  f.storage.RestoreKvPage(m.PageSpan(10).front(), page.data());
  f.first.history = {71, 71};
  f.first.rotary = {{64, 64, 64}, 64};
  HIP_OK(hipMemsetAsync(f.first.device.swa, 12, hy::kSwaRingBytes, f.stream));
  m.MarkWrittenTokens(10, 64);
  m.CanonicalizeCompletedBlocks(0, 10, 1);
  CHECK(m.CaptureCheckpoint(0, 10, opened.effective_tenant, ids));
  const auto state = f.storage.ExtractTurnCheckpoint(0);
  m.ReleaseSequence(0, 10, true);
  CHECK(m.SpillColdPages(1) == 1);
  m.FlushSpills();
  ids.push_back(2);
  const auto hit = m.OpenSequence(1, 11, 11, kLocalTenant, "ssd", ids);
  CHECK(hit.admitted && hit.matched_tokens == 64 && m.SpillStore()->PagesReloadedTotal() == 1);
  CHECK(f.Page(m.PageSpan(11).front()) == page);
  CHECK(f.storage.ExtractTurnCheckpoint(1) == state);
  m.ReleaseSequence(1, 11, false);
  (void)m.ReleaseSegmentsJson(1);
  m.Pool().CheckInvariants();
}

// Fill segment zero, then make space for the other slot's active page to move back.
void TestSegments(Fixture& f) {
  auto& m = f.manager;
  f.CheckTable(0, true);
  f.CheckTable(1, false);
  f.CheckTable(256, true);
  CHECK(!f.storage.TryAllocateSegment(0) && !f.storage.TryAllocateSegment(256));
  CHECK(m.OpenSequence(0, 1, 1, kLocalTenant, "", Ids(128, 12)).admitted);
  CHECK(m.OpenSequence(1, 2, 2, kLocalTenant, "", Ids(61, 18)).admitted);
  f.CheckTable(1, true);
  CHECK(m.Pool().AllocatedSegments() == 2);
  CHECK(Read(f.second.device.page_ids, f.stream) == 1 << 10);
  const auto source = Pattern(m.Geom().page_payload_bytes, 39);
  f.storage.RestoreKvPage(m.PageSpan(2)[0], source.data());
  m.ReleaseSequence(0, 1, false);
  const auto* fixed_table = f.second.device.tables;
  CHECK(m.ShrinkTailSegmentNow(false));
  CHECK(m.Pool().Stats().page_relocations == 1);
  CHECK(f.second.device.tables == fixed_table && m.Pool().AllocatedSegments() == 1);
  f.CheckTable(1, false);
  CHECK(Read(f.second.device.page_ids, f.stream) == m.PageSpan(2).front());
  CHECK(Read(f.second.device.page_ids + 1, f.stream) == hy::Hy4FlashOverflowGpuPageId(1));
  CHECK(f.Page(m.PageSpan(2).front()) == source);
  m.MarkWrittenTokens(2, 61);
  m.Pool().CheckInvariants();
}

void ClearRejected(Bytes& bytes, const hy::Hy4FlashPagedKvGeometry& g, int slot, int token) {
  // The old page is serialized. Overflow holds two physical pages per plane.
  const bool overflow = token >= 64;
  const int row = token & 63, group = row / 4;
  for (int s = 0; s < 12; ++s) {
    const size_t kv_base = overflow ? g.SegmentKvOffset(s, 2) + slot * g.KvPageBytes() : g.flat_kv_off[s];
    const size_t idx_base = overflow ? g.SegmentIndexOffset(s, 2) + slot * g.IndexPageBytes() : g.flat_index_off[s];
    std::memset(bytes.data() + kv_base + row * g.kv_row_bytes, 0, g.kv_row_bytes);
    if (row % 4 != 3) continue;
    const size_t key = g.compact_index ? 128 : 512;
    std::memset(bytes.data() + idx_base + group * key, 0, key);
    if (g.compact_index) std::memset(bytes.data() + idx_base + 16 * 128 + group * 4, 0, 4);
  }
}

// The packed slot index is zero. The physical slot and its overflow page are one.
void TestRollback(Fixture& f, bool exact) {
  auto& st = f.second;
  const auto& g = f.plan.geometry;
  const auto& w = f.workspace.layout;
  st.Reset(f.stream);
  st.pos = 61;
  st.rotary = {{60, 60, 60}, 61};
  st.UploadPosition(f.stream);
  hy::Hy4Pass pass;
  pass.batch.slots = 1;
  pass.batch.rows = pass.batch.row_count[0] = 8;
  pass.batch.slot[0] = st.device;
  pass.paging = g;
  pass.workspace = f.workspace;
  pass.index_limit = 32;
  pass.exact_mode = exact;
  pass.verify = true;
  pass.stream = f.stream;
  const auto table = Read(st.device.tables, f.stream);
  auto* overflow = table.kv[0][hy::kHy4FlashKvOverflowSeg];
  const int32_t page = f.manager.PageSpan(2).front();
  const auto seed = Pattern(g.page_payload_bytes, 17);
  const auto scratch = Pattern(f.plan.overflow_bytes, 23);
  hy::Hy4Buffer committed(sizeof(int32_t));
  HIP_OK(hipMemsetAsync(st.device.rollback, 0, sizeof(hy::Hy4VerifyRollbackSpec), f.stream));
  HIP_OK(hipMemsetAsync(f.arena.At(w.verify_groups.offset), 0xff, w.verify_groups.bytes, f.stream));
  HIP_OK(hipMemsetAsync(f.arena.At(w.normalized.offset), 0x3e, w.normalized.bytes, f.stream));
  for (int32_t keep = 0; keep <= 8; ++keep) {
    f.storage.RestoreKvPage(page, seed.data());
    Upload(overflow, scratch.data(), scratch.size(), f.stream);
    hy::RunHy4VerifySnapshotTu(pass);
    Upload(committed.At(), &keep, sizeof(keep), f.stream);
    hy::RunHy4VerifyRollbackTu(pass, committed.At<int32_t>());
    HIP_OK(hipGetLastError());
    Bytes expected = seed, next = scratch, actual(next.size());
    for (int token = 61 + keep; token < 69; ++token) ClearRejected(token < 64 ? expected : next, g, 1, token);
    CHECK(f.Page(page) == expected);
    HIP_OK(hipMemcpyWithStream(actual.data(), overflow, actual.size(), hipMemcpyDeviceToHost, f.stream));
    CHECK(actual == next);
  }
  // All eight inputs survived the last verify. Move the five overflow rows,
  // including exactly one group and its four scales in compact mode.
  const auto extra = Ids{31, 32, 33, 34, 35, hy::kPad, 37, 38};
  CHECK(f.manager.CommitDecodeTokens(1, 2, extra, true, false, [](uint64_t) {}) == crucible::PagedCommitOutcome::Ok);
  const auto pages = f.manager.PageSpan(2);
  CHECK(pages.size() == 2 && Read(st.device.page_ids + 1, f.stream) == hy::EncodeHy4FlashGpuPageId(pages[1], 2));
  CHECK(Read(st.device.page_ids + 2, f.stream) == hy::Hy4FlashOverflowGpuPageId(1));
  const auto result = f.Page(pages[1]);
  for (int s = 0; s < 12; ++s) {
    const auto* kv = scratch.data() + g.SegmentKvOffset(s, 2) + g.KvPageBytes();
    const auto* keys = scratch.data() + g.SegmentIndexOffset(s, 2) + g.IndexPageBytes();
    const auto* dst = result.data() + g.flat_index_off[s];
    CHECK(!std::memcmp(kv, result.data() + g.flat_kv_off[s], 5 * g.kv_row_bytes));
    CHECK(!std::memcmp(keys, dst, g.compact_index ? 128 : 512));
    if (g.compact_index) CHECK(!std::memcmp(keys + 16 * 128, dst + 16 * 128, 4));
  }
}

void TestRestore(Fixture& f) {
  auto& m = f.manager;
  auto& slot = f.second;
  Ids ids(61, 18);
  ids.insert(ids.end(), {31, 32, 33, 34, 35, hy::kPad, 37, 38});
  const auto view = m.Pool().GetSequenceView(2);
  CHECK(view && m.WrittenTokens(2) == ids.size());
  slot.history = {38, 37};
  slot.rotary = {{68, 68, 68}, 69};
  HIP_OK(hipMemsetAsync(slot.device.tails, 42, hy::kGroupTailBytes, f.stream));
  HIP_OK(hipMemsetAsync(slot.device.draft_indices, 29, hy::kDraftIndexBytes, f.stream));
  HIP_OK(hipMemsetAsync(slot.device.accepted_hidden, 33, hy::kHidden * sizeof(float), f.stream));
  CHECK(m.CaptureCheckpoint(1, 2, view->tenant, ids));
  const auto bytes = f.storage.ExtractTurnCheckpoint(1);
  const auto& g = m.Geom();
  Bytes tail(g.PartialTailBytes(5)), restored(tail.size());
  f.storage.TransferPartialTail(1, 1, 5, tail.data(), false);
  ids.push_back(39);
  const auto hit = m.OpenSequence(0, 3, 3, kLocalTenant, "", ids);
  CHECK(hit.admitted && hit.matched_tokens == 69);
  CHECK(m.PageSpan(2)[0] == m.PageSpan(3)[0] && m.PageSpan(2)[1] != m.PageSpan(3)[1]);
  CHECK(f.storage.ExtractTurnCheckpoint(0) == bytes);
  CHECK(f.first.history.previous == 38 && f.first.history.older == 37);
  CHECK(Read(f.first.device.pos_dev, f.stream) == 69);
  CHECK(Read(f.first.device.rotary, f.stream).group_start == slot.rotary.group_start);
  CHECK(f.first.rotary.next_time == 69);
  CHECK(Read(f.first.device.draft_indices, f.stream) == 0x1d1d1d1d);
  f.storage.TransferPartialTail(0, 1, 5, restored.data(), false);
  CHECK(tail == restored);
  m.ReleaseSequence(0, 3, false);
  m.ReleaseSequence(1, 2, false);
  m.Pool().CheckInvariants();
}

// A release moves the cold page of the tail segment. The next turn finds the page with the same bytes.
void TestColdMove(Fixture& f) {
  auto& m = f.manager;
  Ids ids(64, 52);
  CHECK(m.OpenSequence(0, 20, 20, kLocalTenant, "", Ids(128, 51)).admitted);
  const auto opened = m.OpenSequence(1, 21, 21, kLocalTenant, "", ids);
  CHECK(opened.admitted && m.Pool().AllocatedSegments() == 2);
  const auto page = Pattern(m.Geom().page_payload_bytes, 63);
  f.storage.RestoreKvPage(m.PageSpan(21).front(), page.data());
  f.second.history = {52, 52};
  f.second.rotary = {{64, 64, 64}, 64};
  m.MarkWrittenTokens(21, 64);
  m.CanonicalizeCompletedBlocks(1, 21, 1);
  CHECK(m.CaptureCheckpoint(1, 21, opened.effective_tenant, ids));
  m.ReleaseSequence(1, 21, true);
  m.ReleaseSequence(0, 20, false);
  const auto before = m.Pool().Stats();
  CHECK(m.ShrinkTailSegmentNow(false) && m.Pool().AllocatedSegments() == 1);
  CHECK(m.Pool().Stats().cold_evictions == before.cold_evictions);
  CHECK(m.Pool().Stats().page_relocations > before.page_relocations);
  ids.push_back(2);
  const auto hit = m.OpenSequence(0, 22, 22, kLocalTenant, "", ids);
  CHECK(hit.admitted && hit.matched_tokens == 64 && f.Page(m.PageSpan(22).front()) == page);
  m.ReleaseSequence(0, 22, false);
  m.Pool().CheckInvariants();
}
// Only the last vocabulary block has nonzero output scales. Its reference
// logits plus 943 zero blocks give the exact full-head argmax without decoding
// 16 copies of 279 MB on the CPU. Use the real 3072 x 120832 front layout.
void TestHeadScreen() {
  using namespace crucible::exl3_host;
  constexpr int width = 128, first = hy::kVocab - width, k = 6;
  constexpr int rows = hy::kMaxBatchSlots;
  hy::Hy4StreamOwner owner;
  const auto stream = owner.value;
  auto head = hy::Hy4Exl3Shape(hy::kHidden, hy::kVocab, k);
  std::mt19937 rng(120832);
  const size_t bytes = size_t(hy::kHidden) * hy::kVocab * k / 8;
  hy::Hy4Buffer tiles(bytes), scales((hy::kHidden + hy::kVocab) * sizeof(uint16_t));
  HIP_OK(hipMemsetAsync(tiles.At(), 0, bytes, stream));
  std::vector<uint16_t> gains(hy::kHidden + hy::kVocab, 0);
  std::fill_n(gains.begin(), hy::kHidden, F32ToHalfBits(1.f));
  std::fill_n(gains.end() - width, width, F32ToHalfBits(1.f / 64));
  Upload(scales.At(), gains.data(), gains.size() * sizeof(uint16_t), stream);
  head.in_scale = scales.At<uint16_t>();
  head.out_scale = head.in_scale + hy::kHidden;
  head.tiles = tiles.At<uint32_t>();
  const size_t words = size_t(hy::kHidden) * width * k / 32;
  std::vector<uint32_t> raw(words), engine(words), front(words);
  for (auto& word : raw) word = rng();
  const auto* src = reinterpret_cast<const uint8_t*>(raw.data());
  RepackTrellisToCrucible(src, hy::kHidden, width, k, engine.data());
  RepackTrellisToFront(src, hy::kHidden, width, k, 1, front.data());
  const size_t strip = crucible::kFrontTiles * crucible::kFrontCols * crucible::TileDwords(k) * sizeof(uint32_t);
  const size_t pitch = strip * (hy::kVocab / width);
  HIP_OK(hipMemcpy2DAsync(tiles.At(pitch - strip), pitch, front.data(), strip, strip, words * 4 / strip,
                           hipMemcpyHostToDevice, stream));
  hy::Hy4Screen screen(crucible::HeadScreenTotalBytes(hy::kHidden, hy::kVocab), head, stream);
  hy::Hy4Buffer xh(rows * hy::kHidden * sizeof(uint16_t));
  std::vector<float> input(rows * hy::kHidden), reference(width);
  for (auto& x : input) x = (int(rng() % 129) - 64) / 64.f;
  Upload(screen.saved, input.data(), input.size() * sizeof(float), stream);
  for (int count : {1, rows}) {
    const int top = count == 1 ? crucible::kHeadScreenTopBGreedy : crucible::kHeadScreenTopBSampled;
    screen.Score(head, xh.At<uint16_t>(), count, top, stream);
    std::vector<float> logits(count * hy::kVocab);
    screen.Read(logits, count, top, stream);
    for (int r = 0; r < count; ++r) {
      HostMul1MatVec(engine.data(), gains.data(), gains.data() + hy::kHidden + first, nullptr,
                     input.data() + r * hy::kHidden, hy::kHidden, width, k, reference.data());
      const auto winner = std::ranges::max_element(reference);
      const auto row = std::span(logits).subspan(r * hy::kVocab, hy::kVocab);
      CHECK(*winner > 0 && std::ranges::max_element(row) - row.begin() == first + (winner - reference.begin()));
      CHECK(std::ranges::count_if(row, [](float x) { return std::isfinite(x); }) == top * width);
    }
  }
  std::puts("Hy4Screen K6: 17/17 full-head argmax matches at 32 and 64 blocks");
}

}  // namespace

int main() try {
  const bool exact = crucible::NumericsExact();
  if (crucible::HeadScreenFromEnv()) TestHeadScreen();
  Scratch scratch;
  for (auto tier : {hy::Hy4KvTier::kBf16, hy::Hy4KvTier::kFp8Latent, hy::Hy4KvTier::kQ8Latent}) {
    if (exact && tier != hy::Hy4KvTier::kBf16) continue;
    f::Hy4FlashPagedKvOptions o;
    o.pages_per_segment = o.max_slots = 2;
    o.max_segments = 3;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.tier = tier;
    o.exact_mode = exact;
    if (tier == hy::Hy4KvTier::kBf16) {
      o.state_dir = scratch.root;
      o.spill_identity = "synthetic-gpu-paged-v1";
    }
    Fixture f(o);
    if (!o.state_dir.empty()) TestSpill(f);
    TestSegments(f);
    TestRollback(f, exact);
    TestRestore(f);
    TestColdMove(f);
    f.storage.Synchronize();
    std::printf("hy4flash unified KV: exact=%d tier=%d bytes/page=%zu passed\n", exact, int(tier),
                f.plan.geometry.page_payload_bytes);
  }
} catch (const std::exception& e) {
  std::fprintf(stderr, "hy4flash unified KV: %s\n", e.what());
  return 1;
}
