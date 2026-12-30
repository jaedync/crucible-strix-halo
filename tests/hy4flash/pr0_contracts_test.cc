// Host-only checks. The cache probes use real positional reads on an anonymous file.
#include "../../engine/exl3/head_screen_policy.h"
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/layers/engram_prefetch.h"
#include "../../engine/layers/engram_row_cache.h"
#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"
#include "../../engine/model/hy4flash/prefill_policy.h"
#include "../../engine/model/hy4flash/weights.h"

#include <unistd.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cstdio>
#include <random>
#include <string_view>
#include <thread>

namespace hy = crucible::hy4flash;
namespace eg = crucible::engram;

static_assert(std::string_view(CRUCIBLE_PLUGIN_FAMILY_HY4FLASH) == "hy4flash");
static_assert(std::string_view(CRUCIBLE_PLUGIN_FAMILY_HY4) == "hy4");
static_assert(crucible::HeadScreenSupportsLinear(3072, 120832, 6, 1));
static_assert(!crucible::HeadScreenSupportsLinear(3072, 120832, 6, 2));
static_assert(!crucible::HeadScreenSupportsLinear(3072, 120832, 5, 1));
static_assert(!crucible::HeadScreenSupportsLinear(3072, 120704, 6, 1));
static_assert(crucible::HeadScreenWeightBytes(3072, 120832) == 104398848);
static_assert(crucible::kHeadScreenMaxRows == 32);
static_assert(crucible::HeadScreenScratchBytes(3072, 120832) == 5773312);

static void Reject(auto fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  assert(false && "expected rejection");
}

static void CheckWidths(const std::string& json) {
  const auto parse = [&](const std::string& bits) {
    auto data = json;
    data.replace(data.find("4.07"), 4, bits);
    return hy::ParseConfig(data).bits;
  };
  assert(parse("5.25") == 5.25 && parse("3") == 3 && parse("8") == 8);
  for (auto bad : {"2.99", "8.01", "-1"}) Reject([&] { parse(bad); });
  hy::TensorSpec spec{"projection.trellis", "I16", {192, 40, 64}};
  st::TensorInfo actual;
  actual.dtype = spec.dtype;
  actual.shape = spec.shape;
  for (int k = 3; k <= 8; ++k) {
    actual.shape[2] = 16 * k;
    assert(hy::CheckPackTensor(spec, actual) == k);
    if (k != 4) Reject([&] { hy::CheckTensor(spec, actual); });
  }
  actual.shape[2] = 56;
  assert(hy::CheckPackTensor(spec, actual) == 35);
  Reject([&] { hy::CheckTensor(spec, actual); });
  for (auto shape : std::vector<hy::Shape>{{}, {192, 40}, {192, 40, 48, 1}, {192, 40, 32},
                                            {192, 40, 40}, {192, 40, 72}, {192, 40, 144}, {191, 40, 64}, {192, 36, 64}}) {
    actual.shape = shape;
    Reject([&] { hy::CheckPackTensor(spec, actual); });
  }
  actual.shape = spec.shape;
  actual.dtype = "F16";
  Reject([&] { hy::CheckPackTensor(spec, actual); });
  spec = {"projection.suh", "F16", {3072}};
  Reject([&] { hy::CheckPackTensor(spec, actual); });
  actual.shape = spec.shape;
  assert(hy::CheckPackTensor(spec, actual) == 0);
}

template <size_t Bytes>
static void CheckCache() {
  using Cache = eg::RawRowCache<Bytes>;
  static_assert(sizeof(typename Cache::Row) == Bytes && sizeof(Cache) <= (254u << 20));
  static_assert(Cache::kWays == 4 && Cache::kStripes == 4096);
  auto cache = std::make_unique_for_overwrite<Cache>();
  constexpr int64_t stride = Cache::kSets;
  typename Cache::Row raw{};
  for (int i = 0; i < 5; ++i) cache->Insert(0, i * stride, raw);
  assert(!cache->Find(0, 0, nullptr));
  for (int i = 1; i < 5; ++i) assert(cache->Find(0, i * stride, nullptr));
  std::barrier ready(16);
  std::vector<std::jthread> threads;
  for (int id = 0; id < 16; ++id) {
    threads.emplace_back([&, id] {
      typename Cache::Row row, hit;
      row.fill(uint8_t(id + 1));
      ready.arrive_and_wait();
      for (int pass = 0; pass < 1024; ++pass) {
        const auto key = (id + 8) * stride;
        cache->Insert(0, key, row);
        if (cache->Find(0, key, &hit)) assert(hit == row);
      }
    });
  }
}

struct Buffer {
  std::vector<float> storage;
  float* ptr = nullptr;
  bool pinned = false;
  void Resize(size_t bytes) {
    storage.resize(bytes / sizeof(float));
    ptr = storage.data();
  }
};

struct Table {
  struct Layer { int head_dim = 96; };
  std::array<Layer, 4> layers{};
  struct Close { void operator()(FILE* f) const { assert(std::fclose(f) == 0); } };
  std::unique_ptr<FILE, Close> file{std::tmpfile()};
  mutable std::atomic<int> hints{}, reads{};
  mutable std::barrier<> first_read{16};

  Table() {
    assert(file);
    for (int i = 0; i < 256; ++i) assert(std::fputc(i, file.get()) == i);
    assert(std::fflush(file.get()) == 0);
  }
  bool IsOpen() const { return bool(file); }
  const auto& Layers() const { return layers; }
  bool AdviseRow(int, int64_t) const noexcept { ++hints; return true; }
  void LookupSingleRow(int layer, int64_t hash, float* dst) const {
    // All sixteen workers must read before any one of them can claim another item.
    if (reads.fetch_add(1) < 16) first_read.arrive_and_wait();
    unsigned char value;
    if (::pread(fileno(file.get()), &value, 1, hash) != 1) throw std::runtime_error("row read");
    std::fill_n(dst, 96, float(layer * 256 + value));
  }
};

static void CheckPrefetch() {
  Table table;
  eg::EngramPrefetchPool<Buffer, 16> pool;
  static_assert(decltype(pool)::kAhead == 512 && eg::EngramPrefetchPool<Buffer>::kAhead == 256);
  Reject([&] { pool.Start(&table, 4, 16, 95); });
  pool.Start(&table, 4, 16, 96);
  Reject([&] { pool.EnqueuePass({}, 1); });
  Reject([&] { pool.WaitSlot(0); });
  std::mt19937 rng(4267);
  for (int pass = 0; pass < 100; ++pass) {
    if (pass % 23 == 0) pool.Start(&table, 4, 16, 96);
    const int rows = pass < 2 ? 127 + pass : 1 + int(rng() % 8);
    const bool bad = pass % 9 == 4;
    std::vector<int64_t> hashes(rows * 4 * 16);
    for (auto& hash : hashes) hash = rng() % 256;
    if (bad) hashes[0] = 256;
    table.hints = 0;
    const auto before = table.reads.load();
    pool.EnqueuePass(hashes, rows);
    {
      bool fenced = false;
      {
        eg::PrefetchDrainGuard guard(&pool, [&]() noexcept { fenced = true; });
        guard.pending = bad;
        if (bad) Reject([&] { pool.WaitSlot(0); });
        else {
          const int l = int(rng() % 4);
          const float* data = pool.WaitSlot(l);
          assert(!pool.Pinned(l));
          for (int r = 0; r < rows; ++r) for (int h = 0; h < 16; ++h)
            assert(data[(r * 16 + h) * 96 + 95] == float(l * 256 + hashes[(r * 4 + l) * 16 + h]));
        }
      }
      assert(fenced == bad);
    }
    assert(table.reads - before == int(hashes.size()));
    assert(table.hints == (rows >= 128 ? (rows * 16 - 512) * 4 : 0));
  }
  table.hints = 0;
  pool.EnqueuePass(std::vector<int64_t>(128 * 4 * 16), 128, eg::PassKind::kVerify);
  pool.DrainAll();
  assert(table.hints == 0);
  pool.Stop();
  assert(!pool.Active());
}

static_assert(hy::kNope == 192 && hy::kVHead == 256 && hy::kQLora == 1024);
static_assert(hy::kLatentMoe == 1536 && hy::kMoeInter == 1536 && hy::kDenseInter == 13824);
static_assert(hy::kMaxBatchSlots == 16 && hy::kMaxBatchRows == 128);
static_assert(sizeof(hy::Hy4VerifyRollbackSpec) == 442368);
static_assert(offsetof(hy::Hy4VerifyRollbackSpec, initial) == 276480);
static_assert(offsetof(hy::Hy4VerifyRollbackSpec, steps) == 294912);
static_assert(sizeof(hy::Hy4FlashKvSegTables) == 49344);
static_assert(std::is_trivially_copyable_v<hy::Hy4BatchPlan>);
static_assert(std::is_trivially_copyable_v<hy::Hy4DeviceWeights>);
static_assert(std::is_function_v<decltype(hy::RunHy4DeviceLinearTu)>);

static void CheckMapping() {
  int sparse = 0, swa = 0;
  for (int layer = 0; layer < 42; ++layer) {
    const bool indexed = layer == 0 || layer % 4 == 1;
    assert(hy::Sparse(layer) == indexed);
    assert(hy::kSparseSource[layer] == (indexed ? sparse++ : -1));
    assert(hy::kSwaRing[layer] == (indexed ? -1 : swa++));
  }
  assert(sparse == 12 && swa == 30);
  for (int i = 0; i < 4; ++i) assert(hy::kEngramSlot[1 + 10 * i] == i);
  for (int i = 0; i < 5; ++i) assert(hy::kSparseSource[hy::kDraftSources[i]] == i + 7);
  for (unsigned pps = 1; pps <= 1024; pps *= 2) {
    for (unsigned seg = 0; seg < 256; ++seg) for (unsigned local : {0u, pps - 1}) {
      const auto id = hy::EncodeHy4FlashGpuPageId(int(seg * pps + local), pps);
      assert(id == int((seg << 10) | local));
      assert(hy::Hy4FlashGpuSegment(id) == seg && hy::Hy4FlashLocalPage(id) == local);
    }
    assert(hy::EncodeHy4FlashGpuPageId(256 * pps, pps) == -1);
  }
  for (auto pps : {0u, 3u, 257u, 1025u, 2048u}) assert(hy::EncodeHy4FlashGpuPageId(0, pps) == -1);
  assert(hy::EncodeHy4FlashGpuPageId(-1, 256) == -1);
  assert(hy::Hy4FlashOverflowGpuPageId(15) == ((256 << 10) | 15));
  assert(hy::Hy4FlashOverflowGpuPageId(16) == -1);
  for (int row = 0; row < hy::kMaxContext; ++row) {
    const auto kv = hy::ResolveHy4FlashPagedRow(row, 6);
    const auto idx = hy::ResolveHy4FlashPagedRow(row / 4, 4);
    assert(kv.page_idx == row / 64 && kv.page_idx == idx.page_idx);
    assert(kv.row_in_page == row % 64 && idx.row_in_page == row / 4 % 16);
  }
}

static void CheckPages() {
  const auto g = hy::ComputeHy4FlashPagedKvGeometry();
  assert(g.kv_rows_shift == 6 && g.idx_rows_shift == 4);
  assert(g.KvPageBytes() == 73728 && g.IndexPageBytes() == 8192);
  assert(g.page_payload_bytes == 983040 && g.SegmentAllocBytes(256) == 251658240);
  assert(g.checkpoint_bytes == 17713160);
  for (int s = 0; s < 12; ++s) {
    assert(g.flat_kv_off[s] == size_t(s) * 81920);
    assert(g.flat_index_off[s] == g.flat_kv_off[s] + 73728);
    assert(g.SegmentKvOffset(s, 256) == g.flat_kv_off[s] * 256);
    assert(g.SegmentIndexOffset(s, 256) == g.flat_index_off[s] * 256);
  }
  for (size_t r = 0; r < 64; ++r) assert(g.PartialTailBytes(r) == 12 * (r * 1152 + r / 4 * 512));
  assert(g.PartialTailBytes(64) == 0);
  for (auto tier : {hy::Hy4KvTier::kFp8Latent, hy::Hy4KvTier::kQ8Latent}) {
    const auto c = hy::ComputeHy4FlashPagedKvGeometry(tier);
    assert(c.page_payload_bytes == 529152 && c.SegmentAllocBytes(256) == 529152 * 256);
    assert(c.SegmentAllocBytes(1) == (41984 + 2304) * 12);
    assert(c.IndexKeyOffset(2, 15) == 2 * 2112 + 15 * 128);
    assert(c.IndexScaleOffset(2, 15) == 3 * 2112 - 4);
    assert(c.PartialTailBytes(7) == 12 * (7 * 656 + 132));
  }
  Reject([&] { g.SegmentAllocBytes(1025); });
}

static void CheckArena() {
  hy::Hy4ArenaRequest r;
  auto plan = hy::PlanArena(r);
  assert(plan.fits() && plan.slab_bytes == 16106127360 && plan.segments == 64);
  assert(plan.slab_bytes + hy::kSwaRingBytes == 16123822080);
  assert(plan.slot_bytes == 17860352 && plan.rollback_bytes == 442368);
  assert(plan.screen_bytes == 110172160 && plan.engram_gpu_bytes == 0);
  assert(plan.staging_bytes == (96u << 20) && plan.cache_bytes == (256u << 20));
  assert(plan.uma_bytes == plan.resident_bytes + plan.screen_bytes + plan.workspace.total_bytes +
         plan.cache_bytes + plan.staging_bytes + (6ull << 30));
  assert(plan.workspace.streams.stride_bytes == 4 * 3072 * 4 + 256);
  assert(plan.workspace.moe_packed.bytes == (192u << 20));
  assert(plan.workspace.moe_packed.offset == plan.workspace.query.offset);
  assert(plan.workspace.vision.offset == 0 && plan.workspace.vision.bytes <= plan.workspace.total_bytes);
  assert(plan.resident_bytes == 98965240966ull);
  r.budget_bytes = plan.uma_bytes;
  assert(hy::PlanArena(r).fits());
  --r.budget_bytes;
  assert(!hy::PlanArena(r).fits());
  r = {};
  for (auto [slots, exl3, bf16] : std::array<std::array<uint64_t, 3>, 4>{{
           {1, 98965240966, 100163311752}, {4, 99023098246, 100221169032},
           {8, 99100241286, 100298312072}, {16, 99254527366, 100452598152}}}) {
    r.slots = int(slots);
    r.context_tokens = hy::kMaxContext / r.slots;
    r.pooled_tokens = hy::kMaxContext;
    r.draft_bytes = hy::kExl3DraftBytes;
    plan = hy::PlanArena(r);
    assert(plan.fits() && plan.resident_bytes == exl3);
    r.draft_bytes = hy::kBf16DraftBytes;
    plan = hy::PlanArena(r);
    assert(plan.fits() && plan.resident_bytes == bf16);
  }
  r.context_tokens = r.pooled_tokens = hy::kMaxContext;
  assert(hy::PlanArena(r).resident_bytes == 100452598152ull);
  r.context_tokens /= 4;
  r.draft_bytes = hy::kExl3DraftBytes;
  r.pooled_tokens = 0;
  plan = hy::PlanArena(r);
  assert(plan.fits() && plan.segments == 16);
  r.pooled_tokens = 4 * hy::kMaxContext;
  plan = hy::PlanArena(r);
  assert(!plan.fits() && !plan.refusal.empty());
  assert(plan.weights_bytes + plan.slab_bytes == 147263304902ull && plan.resident_bytes == 147572909446ull);
}

// The last accepted row can precede a group boundary crossed by verification.
static void CheckAcceptedState() {
  hy::Hy4VerifySelections selections{};
  for (int layer = 0; layer < 5; ++layer) {
    for (int row = 0; row < 8; ++row) selections.groups[layer][row][511] = (2048 + row) / 4;
    assert(!selections.Committed(layer, 0));
    for (int committed = 1; committed <= 8; ++committed) {
      const auto* selected = selections.Committed(layer, committed);
      assert(selected == selections.groups[layer][committed - 1]);
      assert(selected[511] == (committed <= 4 ? 512 : 513));
    }
  }
  auto w = hy::PlanArena({}).workspace;
  assert(w.verify_groups.bytes == 81920 && w.verify_groups.offset + 81920 <= w.query.offset);
  assert(w.accepted_hidden.offset + w.accepted_hidden.bytes <= w.vision.offset ||
         w.accepted_hidden.offset >= w.vision.bytes);
  hy::Hy4BatchPlan batch;
  batch.slots = 1;
  batch.rows = batch.row_count[0] = 8;
  assert(hy::Hy4CanCapture(batch));
  batch.slots = 2;
  for (int first : {1, 4}) {
    batch.row_count[0] = first;
    batch.row_count[1] = 8 - first;
    assert(!hy::Hy4CanCapture(batch));
  }
}

// A compacted batch skips physical slot 1. Zero commits must preserve both
// the old hidden row and the old DFly selection for the corresponding slot.
static void CheckReorderedVerify() {
  hy::Hy4ArenaRequest r;
  r.slots = 4;
  r.pooled_tokens = hy::kMaxContext;
  hy::Hy4Workspace ws;
  ws.layout = hy::PlanArena(r).workspace;
  const size_t stride = ws.layout.accepted_hidden.stride_bytes / sizeof(float);
  assert(stride == 3136 && ws.layout.accepted_hidden.bytes == 4 * stride * sizeof(float));
  ws.layout.accepted_hidden.offset = 0;  // Map only this region for the host check.
  std::vector<float> storage(4 * stride, -1.f);
  ws.base = reinterpret_cast<uint8_t*>(storage.data());
  hy::Hy4BatchPlan b;
  b.slots = 3;
  b.rows = 24;
  const int physical[] = {0, 2, 3};
  const int commits[] = {8, 1, 0};
  for (int i = 0; i < b.slots; ++i) {
    b.row_off[i] = i * 8;
    b.row_count[i] = 8;
    b.slot[i].accepted_hidden = ws.AcceptedHidden(physical[i]);
    const int row = b.CommittedRow(i, commits[i]);
    if (row >= 0) b.slot[i].accepted_hidden[0] = float(row);
  }
  assert(storage[0] == 7 && storage[stride] == -1 && storage[2 * stride] == 8 && storage[3 * stride] == -1);
  assert(!ws.AcceptedHidden(4) && !ws.AcceptedHidden(-1));
}

static void CheckRotarySplits() {
  // A 512x512 image spans 16 rows of 16 patches plus one newline each.
  std::array<hy::Hy4Axes, 272> image;
  for (int i = 0; i < 272; ++i) image[i] = {2048, 2048 + i / 17, 2048 + i % 17};
  for (int cut = 1; cut < 272; ++cut) {
    const hy::Hy4RotaryState state{image[cut - cut % 4], 2048};
    for (int i = cut; i < 272; ++i) {
      const auto start = state.GroupStart(2048 + cut, i - cut, image.data() + cut);
      assert(start == image[i - i % 4]);
    }
  }
  const hy::Hy4RotaryState text{{}, 2048 + 17};
  const hy::Hy4Axes next{2065, 2065, 2065};
  assert(text.GroupStart(2048 + 272, 0, nullptr) == next);
}

static void CheckLayouts() {
  const auto shape = hy::Hy4Exl3Shape(3072, 120832, 6, 2);
  assert(shape.front_s == 1 && shape.logical_out == 120832 && shape.exl3_k == 6);
  const auto kva = hy::Hy4Exl3Shape(3072, 576, 8);
  assert(kva.out_dim == 640 && kva.logical_out == 576);
  const auto k35 = hy::Hy4Exl3Shape(1536, 1536, 35);
  assert(k35.exl3_k == 35 && k35.front_s == 0);
  Reject([] { hy::Hy4Exl3Shape(3072, 576, 25); });
  Reject([] { hy::Hy4Exl3Shape(3072, 576, 45); });
  Reject([] { hy::Hy4Exl3Shape(3072, 576, 3, 32); });
  hy::Hy4DecodeGraphKey key{.allocation_id = 1, .index_limit = 4096};
  auto other = key;
  other.mrope = true;
  assert(other != key);
  other = key;
  other.allocation_id++;
  assert(other != key);
  other = key;
  other.exact_mode = true;
  assert(other != key);
  other = key;
  other.index_limit *= 2;
  assert(other != key);
  hy::Hy4EngramHistory history;
  for (int id : {12, hy::kPad, 120025, hy::kImage, 53}) {
    const int last = history.previous;
    history.Advance(id);
    assert(history.previous == id && history.older == last);
  }
  for (int slots : {1, 4, 16}) for (int rows : {8, 128, 4096}) {
    hy::Hy4ArenaRequest r;
    r.prefill_rows = rows;
    r.slots = slots;
    r.pooled_tokens = hy::kMaxContext;
    const auto p = hy::PlanArena(r);
    const auto& w = p.workspace;
    assert(p.fits());
    assert(w.index_radix.bytes <= 822 * 1024);
    assert(w.index_decode_scores.bytes >= 8 * (hy::kMaxContext / 4) * sizeof(float));
    assert(w.index_scores.offset == w.index_decode_scores.offset);
    assert(w.index_merge.bytes >= size_t(std::min(w.rows, 512)) * 8192);
    assert(p.staging_bytes == size_t(w.rows) * 4 * 1536 * sizeof(float));
    assert(w.linear_partial.offset == w.head_partial.offset);
    assert(w.head_partial.bytes >= size_t(w.output_rows) * hy::kVocab * sizeof(float));
    assert(w.linear_partial.stride_bytes == 16384 * 4 + 256);
    assert(w.verify_groups.bytes == size_t(slots) * 81920);
    assert(w.draft_hidden.offset + w.draft_hidden.bytes <= w.query.offset);
    assert(w.vision.bytes <= w.vision_embeddings.offset);
    assert(w.vision_embeddings.offset + w.vision_embeddings.bytes <= w.total_bytes);
  }
}

static void CheckOptions() {
  hy::Hy4ArenaRequest r;
  r.text_bytes = hy::kXylolabsTextBytes;
  r.draft_bytes = r.vision_bytes = 0;
  r.prefill_rows = 8;
  r.kv_tier = hy::Hy4KvTier::kFp8Latent;
  auto plan = hy::PlanArena(r);
  assert(plan.fits() && plan.weights_bytes == 81284273648ull && plan.rollback_bytes == 0);
  assert(plan.slab_bytes + hy::kSwaRingBytes == 8687321088ull && plan.staging_bytes == 196608);
  r.compact_index = false;
  assert(hy::PlanArena(r).slab_bytes == 12ull * (64 * 656 + 16 * 512) * 16384);
  r.exact_mode = true;
  plan = hy::PlanArena(r);
  assert(plan.slab_bytes == 16106127360ull && plan.screen_bytes == 0);
  r.context_tokens = 16385;
  assert(hy::PlanArena(r).segments == 2);
  r.pages_per_segment = 3;
  assert(!hy::PlanArena(r).fits());
  r = {};
  r.text_bytes = UINT64_MAX;
  assert(!hy::PlanArena(r).fits());
  r = {};
  r.slots = 17;
  assert(!hy::PlanArena(r).fits());
  r.slots = 16;
  r.pages_per_segment = 1;
  assert(!hy::PlanArena(r).fits());
}

static void CheckPolicy() {
  for (int rows : {1, 8, 16, 63, 64, 127, 128, 255, 256, 1023, 1024, 4096}) {
    const auto p = hy::PlanPrefill(rows, 2048, true, false);
    assert(p.pass_wait == (rows >= 256) && p.engram_ahead == (rows >= 128 ? 512 : 0));
    assert(p.route_height == (rows < 1024 ? 32 : 128));
    assert(p.expanded_flash == (rows >= 64));
    assert(!hy::PlanPrefill(rows, 2049, true, false).expanded_flash);
    assert(hy::PlanPrefill(rows, 2049, false, false).expanded_flash == (rows >= 64));
    const auto exact = hy::PlanPrefill(rows, 2048, true, true);
    assert(!exact.expanded_flash && !exact.packed_moe && !exact.fast_index && exact.ihc_splits == 1);
  }
  assert(hy::PlanPrefill(1024, 2049, false, false, true).route_height == 96);
  assert(hy::PrefillChunk(5000) == 4096 && hy::PrefillChunk(3, 128) == 3);
  Reject([] { hy::PrefillChunk(1, 0); });
  hy::Hy4ScreenRequest request;
  assert(hy::ScreenBlocks(request) == 32);
  request.top_k = 32;
  assert(hy::ScreenBlocks(request) == 64);
  request.top_k = 0;
  assert(hy::ScreenBlocks(request) == 0);
  for (auto flag : {&hy::Hy4ScreenRequest::grammar, &hy::Hy4ScreenRequest::logprobs,
                    &hy::Hy4ScreenRequest::lora, &hy::Hy4ScreenRequest::logit_correction}) {
    request = {};
    request.*flag = true;
    assert(!hy::ScreenBlocks(request));
  }
  assert(setenv("CRUCIBLE_HEAD_SCREEN", "1", 1) == 0 && setenv("CRUCIBLE_EXACT", "1", 1) == 0);
  const auto exact = hy::Hy4NumericsFromEnv();
  assert(exact.exact_mode && !exact.head_screen && !exact.draft_confidence && !exact.mid_prompt_checkpoints);
  assert(setenv("CRUCIBLE_EXACT", "bad", 1) == 0);
  Reject([] { hy::Hy4NumericsFromEnv(); });
  assert(setenv("CRUCIBLE_EXACT", "0", 1) == 0 && setenv("CRUCIBLE_HEAD_SCREEN", "0", 1) == 0);
  assert(!hy::Hy4NumericsFromEnv().head_screen);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  CheckWidths(hy::ReadConfig(argv[1]));
  CheckMapping();
  CheckPages();
  CheckArena();
  CheckAcceptedState();
  CheckReorderedVerify();
  CheckRotarySplits();
  CheckLayouts();
  CheckOptions();
  CheckPolicy();
  CheckCache<192>();
  CheckCache<50>();
  CheckPrefetch();
}
