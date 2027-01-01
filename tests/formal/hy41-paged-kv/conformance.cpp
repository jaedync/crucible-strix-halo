// Conformance replay harness for Hy4.1-flash paged KV formal verification.
// Replays ITF traces generated from hy41PagedKv.qnt step-by-step against the REAL C++ headers:
//   - engine/ffi/hy4flash_paged_kv.h
//   - engine/model/hy4flash/kv_pool_layout.h
//   - engine/runtime/paged_kv_coordinator.h
//   - engine/runtime/host_checkpoint_store.h
//   - engine/runtime/kv_segment_controller.h
//   - engine/runtime/kv_page_pool*.h
//   - engine/runtime/kv_spill_policy.h / kv_spill_io.h
// Built and invoked by replay.py and code_mutants.py (CPU-only, ASan+UBSan).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Include real headers via -I <engine> so code_mutants.py can substitute a mutated copy of engine/.
#define private public
#define protected public
#include <ffi/hy4flash_paged_kv.h>
#include <model/hy4flash/arena_plan.h>
#include <model/hy4flash/kv_pool_layout.h>
#include <runtime/prefill_checkpoints.h>
#undef protected
#undef private

namespace {
namespace hy = crucible::hy4flash;
namespace hf = crucible::ffi::hy4flash;
namespace fs = std::filesystem;
using namespace crucible;
using Bytes = std::vector<uint8_t>;
using Ids = std::vector<int>;

std::string g_where = "init";

[[noreturn]] void Fail(const std::string& msg) {
  std::cerr << "MISMATCH " << g_where << ": " << msg << "\n";
  std::exit(1);
}

#define CONF_CHECK(cond, msg)                                                                      \
  do {                                                                                             \
    if (!(cond)) Fail(msg);                                                                        \
  } while (0)

template <class T>
void ExpectEq(const char* what, const T& model, const T& code) {
  if (model == code) return;
  std::ostringstream os;
  os << what << ": model=" << model << " code=" << code;
  Fail(os.str());
}

#include "store_guards.h"

int BlockTokenTag(int branch, int block_idx) {
  return (branch == 1 && block_idx == 0) ? 0 : branch;
}

Ids MakeTokens(int branch, int img_mode, size_t count) {
  Ids out(count);
  for (size_t i = 0; i < count; ++i) {
    if (img_mode > 0 && i >= 60 && i < 65) {
      out[i] = hy::kImage;
    } else {
      const int tag = BlockTokenTag(branch, int(i / kKvPageTokens));
      out[i] = (tag + 1) * 1000 + int(i % kKvPageTokens);
    }
  }
  return out;
}

std::vector<ImageSpanDesc> MakeImages(int img_mode, size_t prompt_len) {
  if (img_mode == 0 || prompt_len < 65) return {};
  BlockDigest d{};
  d[0] = uint8_t(img_mode);
  return {ImageSpanDesc{60, 65, 64, 64, d}};
}

StateTenant MakeBaseTenant(int base_tenant) {
  StateTenant t = kLocalTenant;
  if (base_tenant != 0) t[0] ^= uint8_t(base_tenant * 37);
  return t;
}

std::string_view MakePolicy(int policy) {
  return policy == 0 ? "fast" : "alt";
}

// As format(cost, '.12g') in replay.py.
std::string FormatCost(double cost) {
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%.12g", cost);
  return text.data();
}

std::string FormatIntList(std::span<const int32_t> xs) {
  if (xs.empty()) return "-";
  std::ostringstream os;
  for (size_t i = 0; i < xs.size(); ++i) {
    if (i) os << ',';
    os << xs[i];
  }
  return os.str();
}

// Host transport exercising the real Hy4FlashPagedStorage plane/slot/table logic on CPU.
struct ConfStorage final : hf::Hy4FlashPagedStorage {
  explicit ConfStorage(const hf::Hy4FlashPagedKvOptions& opts)
      : Hy4FlashPagedStorage(opts), stage(Geom().page_payload_bytes) {
    InitTables(&tables, stage.data());
    Allocate(hy::kHy4FlashKvOverflowSeg, opts.max_slots);
    for (uint32_t i = 0; i < opts.initial_segments; ++i) {
      CONF_CHECK(TryAllocateSegment(i), "initial segment allocation failed");
    }
  }
  bool TryAllocateSegment(uint32_t id) override {
    if (oom_expand || id >= hy::kHy4FlashKvMaxSegments || HasSegment(id)) return false;
    Allocate(id, PagesPerSegment());
    return true;
  }
  void FreeSegment(uint32_t id) override {
    CONF_CHECK(synced, "FreeSegment called before Synchronize");
    synced = false;
    if (fail_next_free) {
      fail_next_free = false;
      throw std::runtime_error("injected free failure");
    }
    CONF_CHECK(id < hy::kHy4FlashKvMaxSegments && HasSegment(id), "FreeSegment on absent segment");
    SetSegment(id, nullptr);
    Bytes{}.swap(memory.at(id));
  }
  void Synchronize() override { synced = true; }

  // Write a deterministic 8-byte row signature into source 0 KV row of physical GPU page.
  void StampRow(int32_t gpu_page_id, int row_in_page, uint64_t sig) {
    const uint32_t seg = hy::Hy4FlashGpuSegment(uint32_t(gpu_page_id));
    const uint32_t local = hy::Hy4FlashLocalPage(uint32_t(gpu_page_id));
    uint8_t* ptr = tables.kv[0][seg] + Geom().KvOffset(local, uint32_t(row_in_page));
    std::memcpy(ptr, &sig, sizeof(sig));
  }
  uint64_t ReadRowSig(int32_t gpu_page_id, int row_in_page) const {
    const uint32_t seg = hy::Hy4FlashGpuSegment(uint32_t(gpu_page_id));
    const uint32_t local = hy::Hy4FlashLocalPage(uint32_t(gpu_page_id));
    const uint8_t* ptr = tables.kv[0][seg] + Geom().KvOffset(local, uint32_t(row_in_page));
    uint64_t sig = 0;
    std::memcpy(&sig, ptr, sizeof(sig));
    return sig;
  }

  hy::Hy4FlashKvSegTables tables{};
  bool oom_expand = false;
  bool fail_restore = false;
  bool fail_extract = false;
  bool fail_page_upload = false;
  bool fail_table_upload = false;
  bool fail_next_free = false;
  bool synced = false;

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
  void Download(void* dst, const void* src, size_t n) override {
    if (fail_extract && n == Geom().page_payload_bytes) {
      fail_extract = false;
      throw std::runtime_error("injected extract failure");
    }
    std::memcpy(dst, src, n);
  }
  void Upload(void* dst, const void* src, size_t n) override {
    if (fail_restore && n == hy::kSwaRingBytes) {
      fail_restore = false;
      throw std::runtime_error("injected restore failure");
    }
    if (fail_table_upload && dst == &tables) {
      fail_table_upload = false;
      throw std::runtime_error("injected table upload failure");
    }
    if (fail_page_upload && dst != &tables && dst != stage.data()) {
      fail_page_upload = false;
      throw std::runtime_error("injected page upload failure");
    }
    std::memcpy(dst, src, n);
  }
  Bytes stage;
  std::array<Bytes, hy::kHy4FlashKvTableSlots> memory;
};

struct ConfSlot {
  ConfSlot(ConfStorage& storage, int id) : bytes(hy::PlanHy4Slot(false).bytes) {
    const auto plan = hy::PlanHy4Slot(false);
    device.swa = reinterpret_cast<hy::Hy4KvRow*>(bytes.data() + plan.swa);
    device.tails = reinterpret_cast<hy::Hy4GroupTail*>(bytes.data() + plan.tails);
    device.page_ids = reinterpret_cast<int32_t*>(bytes.data() + plan.page_ids);
    device.rotary = &device_rotary;
    device.pos_dev = &position;
    storage.AttachSlot(id, device, history, rotary);
  }
  void CommitHost(std::span<const int> ids, uint64_t stamp) {
    history = {};
    for (int tok : ids) history.Advance(tok);
    rotary = {{int(ids.size()), int(ids.size()), int(ids.size())}, int(ids.size())};
    std::memcpy(device.swa, &stamp, sizeof(stamp));
  }
  uint64_t ReadStamp() const {
    uint64_t v = 0;
    std::memcpy(&v, device.swa, sizeof(v));
    return v;
  }
  Bytes bytes;
  int32_t position = -1;
  hy::Hy4DeviceSlot device;
  hy::Hy4EngramHistory history;
  hy::Hy4RotaryState rotary{}, device_rotary{};
};

uint64_t RowSignature(const StateTenant& eff, int branch, int img_mode, size_t pos) {
  uint64_t h = 0;
  std::memcpy(&h, eff.data(), sizeof(h));
  const int tag = BlockTokenTag(branch, int(pos / kKvPageTokens));
  return h ^ (uint64_t(tag + 1) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(img_mode + 1) << 40) ^ uint64_t(pos);
}

void ToggleFileByte(const fs::path& path) {
  std::fstream io(path, std::ios::in | std::ios::out | std::ios::binary);
  io.seekg(4096);
  char b = 0;
  CONF_CHECK(bool(io.get(b)), "failed to read disk file for corruption");
  io.seekp(4096);
  CONF_CHECK(bool(io.put(char(b ^ 0x5a))), "failed to write disk file for corruption");
}

// Direct C++ guard probes (covering exact_mode cross-manager identity, H1/H2/H3/H3b, corrupt SSD,
// and image-straddling boundaries) that run before the ITF traces.
void RunDirectGuardChecks(const fs::path& scratch_root) {
  g_where = "direct-guards";
  const fs::path dir = scratch_root / "direct_guards";
  fs::create_directories(dir);

  // Guard 1: BindSlotPages atomicity (H3) and SetSegment atomicity (H3b).
  {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 2;
    o.pages_per_segment = 2;
    o.initial_segments = o.max_segments = 2;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    ConfStorage store(o);
    ConfSlot s0(store, 0);
    bool threw = false;
    try {
      store.BindSlotPages(0, std::array<int32_t, 2>{0, 999});
    } catch (const std::out_of_range&) {
      threw = true;
    }
    CONF_CHECK(threw, "guard1: invalid page ID did not throw");
    store.BindSlotPages(0, std::array<int32_t, 1>{0});
    ExpectEq("guard1.dev_page0_after_bad_id", int32_t(0), s0.device.page_ids[0]);

    store.BindSlotPages(0, std::array<int32_t, 1>{2});
    store.fail_page_upload = true;
    threw = false;
    try {
      store.BindSlotPages(0, std::array<int32_t, 1>{0});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CONF_CHECK(threw, "guard1: page upload fault did not throw");
    ExpectEq("guard1.dev_page0_still_old", int32_t(1 << 10), s0.device.page_ids[0]);
    store.BindSlotPages(0, std::array<int32_t, 1>{0});
    ExpectEq("guard1.dev_page0_repaired", int32_t(0), s0.device.page_ids[0]);

    store.Synchronize();
    store.fail_table_upload = true;
    threw = false;
    try {
      store.FreeSegment(1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CONF_CHECK(threw && store.HasSegment(1), "guard1: failed SetSegment broke HasSegment");
    store.Synchronize();
    store.FreeSegment(1);
    CONF_CHECK(!store.HasSegment(1), "guard1: FreeSegment retry failed");
  }

  // Guard 2: LIFO max-pool ceiling check (H2).
  {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 2;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1);
    hf::Hy4FlashPagedKvManager m(store, o);
    CONF_CHECK(m.OpenSequence(0, 1, 1, kLocalTenant, "", MakeTokens(0, 0, 192)).admitted, "guard2 open 1");
    CONF_CHECK(m.OpenSequence(1, 2, 2, kLocalTenant, "", MakeTokens(1, 0, 64)).admitted, "guard2 open 2");
    std::vector<uint64_t> paused;
    const auto cb = [&](uint64_t v) { paused.push_back(v); };
    ExpectEq("guard2.ensure_ceiling", int(PagedCommitOutcome::SingleSessionCeiling),
             int(m.EnsureCapacityForStep(1, 65, true, cb)));
    CONF_CHECK(paused.empty() && m.IsSequenceActive(2), "guard2: peer paused for ungrowable slot");
    m.ReleaseSequence(1, 2, false);
    m.MarkWrittenTokens(1, 192);
    m.CanonicalizeCompletedBlocks(0, 1, 3);
    CONF_CHECK(m.Pool().ForkSequence(1, 3, ++m.last_admit_order_), "guard2 fork");
    m.admit_order_[3] = m.last_admit_order_;
    m.written_tokens_[3] = 192;
    m.storage_.Attach(1, 3, m.PageSpan(3));
    ExpectEq("guard2.grow1", int(PagedCommitOutcome::Ok),
             int(m.CommitDecodeTokens(0, 1, Ids(1, 10), true, false, cb)));
    ExpectEq("guard2.commit_ceiling", int(PagedCommitOutcome::SingleSessionCeiling),
             int(m.CommitDecodeTokens(0, 1, Ids(64, 10), true, true, cb)));
    CONF_CHECK(paused.empty() && m.IsSequenceActive(3), "guard2: commit paused peer for ungrowable slot");
    m.ReleaseSequence(1, 3, false);
    m.ReleaseSequence(0, 1, false);
    m.Pool().CheckInvariants();
  }

  // Guard 3: AdmitAndBind stale-match guard after WaitForAdmissionSpills (H1) & exact_mode identity isolation.
  {
    const fs::path spill_dir = dir / "h1_spill";
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 3;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.state_dir = spill_dir.string();
    o.state_disk_write_delay_ms = 40;
    o.spill_identity = "hy41-conformance-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1);
    hf::Hy4FlashPagedKvManager m(store, o);
    m.SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));
    const Ids t1_ids = MakeTokens(0, 0, 67);
    const auto o1 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", t1_ids);
    CONF_CHECK(o1.admitted, "guard3 open1");
    s0.CommitHost(std::span(t1_ids).first(66), 111);
    m.MarkWrittenTokens(1, 66);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    CONF_CHECK(m.CaptureCheckpoint(0, 1, o1.effective_tenant, std::span(t1_ids).first(66)), "guard3 ckpt");
    m.PauseSequence(0, 1, true);
    const auto prom = m.OpenSequence(0, 3, 3, kLocalTenant, "fast", t1_ids);
    CONF_CHECK(prom.admitted && prom.matched_tokens == 66, "guard3 promote");
    m.PauseSequence(0, 3, true);
    const StateTenant t2 = MakeBaseTenant(1);
    const auto o2 = m.OpenSequence(0, 2, 2, t2, "fast", MakeTokens(1, 0, 192));
    CONF_CHECK(o2.admitted, "guard3 open2");
    m.MarkWrittenTokens(2, 192);
    m.CanonicalizeCompletedBlocks(0, 2, 3);
    m.PauseSequence(0, 2, true);
    ExpectEq("guard3.spill_3", uint32_t(3), m.SpillColdPages(3));
    SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = MakeTokens(1, 0, 128);
    ExpectEq("guard3.queued", int(AdmitStatus::Queued), int(m.Admission().Submit(queued, m.NowClock()).status));
    const auto reopen = m.OpenSequence(1, 10, 10, kLocalTenant, "fast", t1_ids);
    CONF_CHECK(reopen.admitted, "guard3 reopen: " + reopen.error);
    ExpectEq("guard3.stale_match_cleared", size_t(0), reopen.matched_tokens);
    ExpectEq("guard3.written_zero", size_t(0), m.WrittenTokens(10));
    m.ReleaseSequence(1, 10, false);
    if (m.Pool().HasSequence(50)) m.Pool().ReleaseSequence(50, false);
    m.FlushSpills();
    m.Pool().CheckInvariants();
  }

  // Guard 3b: 2-block partial prefix eviction (B0 active on slot 0, B1 evicted) must open private pages.
  {
    const fs::path spill_dir = dir / "h1b_partial";
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 4;
    o.pages_per_segment = 8;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.state_dir = spill_dir.string();
    o.state_disk_write_delay_ms = 40;
    o.spill_identity = "hy41-h1b-partial-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1);
    hf::Hy4FlashPagedKvManager m(store, o);
    m.SetAdmissionWaitBudgetForTest(std::chrono::seconds(5));
    const Ids b0 = MakeTokens(0, 0, 64);
    const Ids p = MakeTokens(0, 0, 130);
    const auto o0 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", b0);
    CONF_CHECK(o0.admitted, "guard3b open0");
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    const int32_t slot0_b0 = m.PageSpan(1)[0];
    const auto o1 = m.OpenSequence(1, 2, 2, kLocalTenant, "fast", p);
    CONF_CHECK(o1.admitted, "guard3b open1");
    s1.CommitHost(std::span(p).first(128), 55);
    m.MarkWrittenTokens(2, 128);
    m.CanonicalizeCompletedBlocks(1, 2, 2);
    CONF_CHECK(m.CaptureCheckpoint(1, 2, o1.effective_tenant, std::span(p).first(128)), "guard3b ckpt");
    m.PauseSequence(1, 2, true);
    const auto prom = m.OpenSequence(1, 3, 3, kLocalTenant, "fast", p);
    CONF_CHECK(prom.admitted && prom.matched_tokens == 128, "guard3b promote");
    m.PauseSequence(1, 3, true);
    const StateTenant t2 = MakeBaseTenant(1);
    const auto o2 = m.OpenSequence(1, 4, 4, t2, "fast", MakeTokens(1, 0, 384));
    CONF_CHECK(o2.admitted, "guard3b open2");
    m.MarkWrittenTokens(4, 384);
    m.CanonicalizeCompletedBlocks(1, 4, 6);
    m.PauseSequence(1, 4, true);
    ExpectEq("guard3b.spill_6", uint32_t(6), m.SpillColdPages(6));
    SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = MakeTokens(1, 0, 128);
    ExpectEq("guard3b.queued", int(AdmitStatus::Queued), int(m.Admission().Submit(queued, m.NowClock()).status));
    const auto reopen = m.OpenSequence(1, 10, 10, kLocalTenant, "fast", p);
    CONF_CHECK(reopen.admitted, "guard3b reopen: " + reopen.error);
    ExpectEq("guard3b.matched", size_t(0), reopen.matched_tokens);
    ExpectEq("guard3b.written", size_t(0), m.WrittenTokens(10));
    CONF_CHECK(m.PageSpan(10)[0] != slot0_b0 && !m.Pool().SequenceBlockKey(10, 0).has_value(),
               "guard3b: unmatched reopen kept shared B0");
    m.ReleaseSequence(1, 10, false);
    if (m.Pool().HasSequence(50)) m.Pool().ReleaseSequence(50, false);
    m.ReleaseSequence(0, 1, false);
    m.FlushSpills();
    m.Pool().CheckInvariants();
  }

  // Guard 3c: Restore returning false on shared B0 must reopen with private pages.
  {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 2;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1);
    hf::Hy4FlashPagedKvManager m(store, o);
    const Ids ids = MakeTokens(0, 0, 128);
    const auto o0 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", ids);
    CONF_CHECK(o0.admitted, "guard3c open0");
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    const int32_t slot0_b0 = m.PageSpan(1)[0];
    size_t matched = 64;
    std::string err;
    CONF_CHECK(m.AdmitAndBind(1, 2, 2, o0.effective_tenant, ids, {}, matched, err, [] { return false; }),
               "guard3c admit");
    CONF_CHECK(matched == 0 && m.WrittenTokens(2) == 0, "guard3c matched zero");
    CONF_CHECK(m.PageSpan(2)[0] != slot0_b0 && !m.Pool().SequenceBlockKey(2, 0).has_value(),
               "guard3c: restore false kept shared B0");
    m.ReleaseSequence(1, 2, false);
    m.ReleaseSequence(0, 1, false);
    m.Pool().CheckInvariants();
  }

  // Guard 3d: M1 single steady_clock admission deadline across WaitForAdmissionSpills loop iterations.
  {
    const fs::path spill_dir = dir / "m1_deadline";
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 3;
    o.pages_per_segment = 4;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.state_dir = spill_dir.string();
    o.state_disk_write_delay_ms = 120;
    o.spill_identity = "hy41-m1-deadline-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1);
    hf::Hy4FlashPagedKvManager m(store, o);
    m.SetAdmissionWaitBudgetForTest(std::chrono::milliseconds(300));
    const Ids p = MakeTokens(0, 0, 67);
    const auto o1 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", p);
    CONF_CHECK(o1.admitted, "guard3d open1");
    s0.CommitHost(std::span(p).first(64), 77);
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    CONF_CHECK(m.CaptureCheckpoint(0, 1, o1.effective_tenant, std::span(p).first(64)), "guard3d ckpt");
    m.PauseSequence(0, 1, true);
    const auto prom = m.OpenSequence(0, 2, 2, kLocalTenant, "fast", p);
    CONF_CHECK(prom.admitted && prom.matched_tokens == 64, "guard3d promote");
    m.PauseSequence(0, 2, true);
    const StateTenant t2 = MakeBaseTenant(1);
    const auto o2 = m.OpenSequence(0, 3, 3, t2, "fast", MakeTokens(1, 0, 192));
    CONF_CHECK(o2.admitted, "guard3d open2");
    m.MarkWrittenTokens(3, 192);
    m.CanonicalizeCompletedBlocks(0, 3, 3);
    m.PauseSequence(0, 3, true);
    ExpectEq("guard3d.spill_3", uint32_t(3), m.SpillColdPages(3));
    SequenceRequest queued;
    queued.request_id = 50;
    queued.tenant = t2;
    queued.prompt_tokens = MakeTokens(1, 0, 128);
    ExpectEq("guard3d.queued", int(AdmitStatus::Queued), int(m.Admission().Submit(queued, m.NowClock()).status));
    const auto reopen = m.OpenSequence(1, 10, 10, kLocalTenant, "fast", p);
    CONF_CHECK(!reopen.admitted && reopen.error.find("kv_pool_busy") != std::string::npos,
               "guard3d: admission wait exceeded total deadline");
    if (m.Pool().HasSequence(50)) m.Pool().ReleaseSequence(50, false);
    m.FlushSpills();
    m.Pool().CheckInvariants();
  }

  // Guard 3e: three texts with equal tokens and equal images in the third page, and different images before it. Two of them
  // have equal tokens everywhere. Each text gets its own pages.
  {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 3;
    o.pages_per_segment = 16;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    ConfStorage store(o);
    ConfSlot s0(store, 0), s1(store, 1), s2(store, 2);
    hf::Hy4FlashPagedKvManager m(store, o);
    std::vector<PageKey> third;
    for (int img_mode : {0, 1, 2}) {
      const uint64_t seq = uint64_t(img_mode) + 1;
      const auto open = m.OpenSequence(img_mode, seq, seq, kLocalTenant, "fast", MakeTokens(0, img_mode, 193), MakeImages(img_mode, 193));
      CONF_CHECK(open.admitted, "guard3e open");
      m.MarkWrittenTokens(seq, 192);
      m.CanonicalizeCompletedBlocks(img_mode, seq, 3);
      const auto key = m.Pool().SequenceBlockKey(seq, 2);
      CONF_CHECK(key.has_value(), "guard3e key");
      for (const PageKey& other : third) {
        CONF_CHECK(key->image_digest == other.image_digest && !(*key == other), "guard3e: one key for two images before the page");
      }
      third.push_back(*key);
    }
  }

  // Guard 4: policy, exact_mode mid-prompt/written-tokens/bypass/refresh guards and exact spill_identity isolation.
  {
    const fs::path exact_dir = dir / "exact_spill";
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 1;
    o.pages_per_segment = 8;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.tier = hy::Hy4KvTier::kBf16;
    o.compact_index = false;
    o.exact_mode = true;
    o.state_dir = exact_dir.string();
    o.spill_identity = "hy41-exact-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0);
    hf::Hy4FlashPagedKvManager m(store, o);
    const Ids ids = MakeTokens(0, 0, 128);
    // Bypass opens must use distinct ephemeral tenants, never PolicyTenant.
    const auto b1 = m.OpenSequence(0, 90, 90, kLocalTenant, "fast", ids, {}, "bypass");
    CONF_CHECK(b1.admitted, "guard4 bypass1");
    m.ReleaseSequence(0, 90, false);
    const auto b2 = m.OpenSequence(0, 91, 91, kLocalTenant, "fast", ids, {}, "bypass");
    CONF_CHECK(b2.admitted && b2.effective_tenant != b1.effective_tenant, "guard4: bypass reused tenant");
    m.ReleaseSequence(0, 91, false);
    const auto o1 = m.OpenSequence(0, 1, 1, kLocalTenant, "fast", ids);
    CONF_CHECK(o1.admitted && o1.effective_tenant != b1.effective_tenant, "guard4: bypass matched policy tenant");
    m.MarkWrittenTokens(1, 64);
    m.CanonicalizeCompletedBlocks(0, 1, 1);
    s0.CommitHost(std::span(ids).first(64), 222);
    CONF_CHECK(!m.CaptureCheckpoint(0, 1, o1.effective_tenant, std::span(ids).first(64)),
               "guard4: exact_mode allowed mid-prompt checkpoint");
    m.MarkWrittenTokens(1, 128);
    m.CanonicalizeCompletedBlocks(0, 1, 2);
    s0.CommitHost(ids, 333);
    CONF_CHECK(m.CaptureCheckpoint(0, 1, o1.effective_tenant, ids), "guard4: exact_mode full-prompt capture failed");
    m.ReleaseSequence(0, 1, true);
    const Ids longer = MakeTokens(0, 0, 129);
    CONF_CHECK(m.PeekMatchTokens(kLocalTenant, "fast", longer) == 128, "guard4: the same policy missed its prefix");
    CONF_CHECK(m.PeekMatchTokens(kLocalTenant, "alt", longer) == 0, "guard4: another policy matched the prefix");
    // CaptureCheckpoint before MarkWrittenTokens on a 10-token prompt (blocks==0, n==token_count) must be refused.
    const Ids short_ids = MakeTokens(0, 0, 10);
    const auto o_short = m.OpenSequence(0, 93, 93, kLocalTenant, "fast", short_ids);
    CONF_CHECK(o_short.admitted, "guard4 short open");
    s0.CommitHost(short_ids, 223);
    CONF_CHECK(!m.CaptureCheckpoint(0, 93, o_short.effective_tenant, short_ids),
               "guard4: captured before MarkWrittenTokens");
    m.ReleaseSequence(0, 93, false);
    // cache_control="refresh" must not hit cached prefix.
    const auto ref = m.OpenSequence(0, 92, 92, kLocalTenant, "fast", longer, {}, "refresh");
    CONF_CHECK(ref.admitted && ref.matched_tokens == 0, "guard4: refresh hit cached prefix");
    m.ReleaseSequence(0, 92, false);
    m.SpillColdPages(2);
    m.FlushSpills();
    m.Pool().CheckInvariants();

    // Non-exact manager with identical Bf16/non-compact geometry must not hit exact_mode spilled pages.
    o.exact_mode = false;
    ConfStorage store2(o);
    ConfSlot s0b(store2, 0);
    hf::Hy4FlashPagedKvManager m2(store2, o);
    const auto o2 = m2.OpenSequence(0, 2, 2, kLocalTenant, "fast", MakeTokens(0, 0, 129));
    CONF_CHECK(o2.admitted && o2.matched_tokens == 0 && o2.effective_tenant != o1.effective_tenant,
               "guard4: non-exact manager matched exact_mode spill or identity");
    m2.ReleaseSequence(0, 2, false);
  }

  // Guard 5: HostCheckpointStore budget cap (StoreGrid EvictFor floor = 4) and spill-extract failure recovery.
  {
    const fs::path g5_dir = dir / "guard5_spill";
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 1;
    o.pages_per_segment = 8;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.cache_budget_bytes = 0;  // Uses StoreGrid floor = 4 * grid_entry_bytes_.
    o.state_dir = g5_dir.string();
    o.spill_identity = "hy41-guard5-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0);
    hf::Hy4FlashPagedKvManager m(store, o);
    for (int t = 0; t < 5; ++t) {
      const StateTenant ten = MakeBaseTenant(t + 1);
      const Ids ids = MakeTokens(0, 0, 64);
      const auto res = m.OpenSequence(0, uint64_t(t + 1), uint64_t(t + 1), ten, "fast", ids);
      CONF_CHECK(res.admitted, "guard5 open");
      s0.CommitHost(ids, uint64_t(t + 10));
      m.MarkWrittenTokens(uint64_t(t + 1), 64);
      m.CanonicalizeCompletedBlocks(0, uint64_t(t + 1), 1);
      CONF_CHECK(m.CaptureCheckpoint(0, uint64_t(t + 1), res.effective_tenant, ids), "guard5 capture");
      m.ReleaseSequence(0, uint64_t(t + 1), true);
    }
    CONF_CHECK(m.Checkpoints().GridCount() <= 4, "guard5: StoreGrid exceeded 4-entry floor budget");
    store.fail_extract = true;
    bool threw = false;
    try {
      (void)m.SpillColdPages(1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CONF_CHECK(threw, "guard5: injected extract failure did not throw");
    ExpectEq("guard5.spilling_zero_after_fail", uint32_t(0), m.Pool().Counts().spilling_pages);
    m.Pool().CheckInvariants();
  }

  // Guard 6: the disk and the store together. A matched tail stays while its text gets a longer payload from the disk, and a
  // tail that PruneOrphans drops passes its link on.
  for (const bool corrupt : {false, true}) {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 1;
    o.pages_per_segment = 8;
    o.initial_segments = o.max_segments = 1;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    o.cache_budget_bytes = 0;  // Only the floors: 4 grid payloads or 2 tails.
    o.state_dir = (dir / (corrupt ? "guard6_prune" : "guard6_keep")).string();
    o.spill_identity = "hy41-guard6-v1";
    ConfStorage store(o);
    ConfSlot s0(store, 0);
    hf::Hy4FlashPagedKvManager m(store, o);
    uint64_t seq = 0;
    std::optional<PageKey> first_page;
    const auto save = [&](const StateTenant& tenant, size_t tokens) {
      const Ids ids = MakeTokens(0, 0, tokens);
      ++seq;
      const auto res = m.OpenSequence(0, seq, seq, tenant, "fast", ids);
      CONF_CHECK(res.admitted, "guard6 open");
      s0.CommitHost(ids, seq);
      m.MarkWrittenTokens(seq, tokens);
      m.CanonicalizeCompletedBlocks(0, seq, tokens / kKvPageTokens);
      if (!first_page) first_page = m.Pool().SequenceBlockKey(seq, 0);
      CONF_CHECK(m.CaptureCheckpoint(0, seq, res.effective_tenant, ids), "guard6 capture");
      m.ReleaseSequence(0, seq, true);
    };
    save(kLocalTenant, 66);
    save(kLocalTenant, corrupt ? 130 : 128);
    m.SpillColdPages(8);
    m.FlushSpills();
    if (corrupt) {
      const auto& tails = m.Checkpoints().OffGrid();
      CONF_CHECK(tails.size() == 2 && tails.front().record.before == tails.back().record.id, "guard6 link");
      ToggleFileByte(m.SpillStore()->PageDirectory() / (m.SpillStore()->PageFileStem(*first_page) + ".kvp"));
    } else {
      for (const int tenant : {2, 3}) save(MakeBaseTenant(tenant), 128);
      CONF_CHECK(m.Checkpoints().GridCount() == 2 && m.Checkpoints().OffGridCount() == 1, "guard6 setup");
    }
    ++seq;
    const auto res = m.OpenSequence(0, seq, seq, kLocalTenant, "fast", MakeTokens(0, 0, 130));
    CONF_CHECK(res.admitted, "guard6 reopen");
    m.PruneOrphans();
    ExpectEq("guard6.matched", size_t(corrupt ? 0 : 128), res.matched_tokens);
    ExpectEq("guard6.tails", size_t(1), m.Checkpoints().OffGridCount());
    ExpectEq("guard6.grid", size_t(corrupt ? 0 : 2), m.Checkpoints().GridCount());
    if (corrupt) ExpectEq("guard6.link", uint64_t(0), m.Checkpoints().OffGrid().front().record.before);
    m.Pool().CheckInvariants();
  }
}

// Guards 7 to 10: idle contraction, the scan for stranded pages, the choice between the two lists of cold leaves, and the
// price of a leaf after a partial state.
void RunIdleGuardChecks(const fs::path& scratch_root) {
  g_where = "idle-guards";
  const auto options = [&](uint32_t pages, const std::string& spill) {
    hf::Hy4FlashPagedKvOptions o;
    o.max_slots = 1;
    o.pages_per_segment = pages;
    o.max_segments = 2;
    o.reserve_bytes = 0;
    o.idle_shrink_seconds = 0;
    o.draft_enabled = false;
    if (!spill.empty()) o.state_dir = (scratch_root / "direct_guards" / spill).string();
    o.spill_identity = "hy41-idle-guards-v1";
    return o;
  };
  struct Rig {
    ConfStorage store;
    ConfSlot slot;
    hf::Hy4FlashPagedKvManager m;
    uint64_t seq = 0;
    explicit Rig(const hf::Hy4FlashPagedKvOptions& o) : store(o), slot(store, 0), m(store, o) {
      m.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{95ULL << 30, 0.0, true, {}});
    }
    // Computes a text of one tenant, with or without a checkpoint at its end, and leaves its pages cold.
    void Save(int tenant, size_t tokens, bool capture, int branch = 0) {
      const Ids ids = MakeTokens(branch, 0, tokens);
      ++seq;
      const auto open = m.OpenSequence(0, seq, seq, MakeBaseTenant(tenant), "fast", ids);
      CONF_CHECK(open.admitted, "idle guard: open");
      slot.CommitHost(ids, seq);
      m.MarkWrittenTokens(seq, tokens);
      m.CanonicalizeCompletedBlocks(0, seq, tokens / kKvPageTokens);
      if (capture) CONF_CHECK(m.CaptureCheckpoint(0, seq, open.effective_tenant, ids), "idle guard: capture");
      m.ReleasePages(seq, true);
      m.ForgetSequence(0, seq);
    }
    size_t Peek(int tenant, size_t tokens) {
      return m.PeekMatchTokens(MakeBaseTenant(tenant), "fast", MakeTokens(0, 0, tokens + 1));
    }
  };

  // Guard 7: while pages with a write in flight fill the first segment, an idle contraction keeps the cold page of the last
  // one. When the writes finish first, it moves that page.
  {
    auto o = options(2, "guard7_idle");
    o.state_disk_write_delay_ms = 200;
    Rig rig(o);
    rig.Save(1, 128, false);
    rig.Save(2, 64, true);
    CONF_CHECK(rig.m.Pool().AllocatedSegments() == 2 && rig.m.Pool().TailSegmentColdPages() == 1, "guard7 setup");
    ExpectEq("guard7.spilled", uint32_t(2), rig.m.SpillColdPages(2));
    (void)rig.m.ShrinkTailSegmentNow(false, ShrinkReason::Idle);
    ExpectEq("guard7.match", size_t(64), rig.Peek(2, 64));
    rig.m.FlushSpills();
    CONF_CHECK(rig.m.Pool().AllocatedSegments() == 1 || rig.m.ShrinkTailSegmentNow(false, ShrinkReason::Idle), "guard7 release");
    ExpectEq("guard7.match_after_move", size_t(64), rig.Peek(2, 64));
    rig.m.Pool().CheckInvariants();
  }

  // Guard 8: the maintenance call expires a page that no checkpoint can reach, and keeps the pages of a grid payload and of a
  // tail. With a disk it expires none: here the disk has the only payload after the first page of tenant 1.
  for (const bool disk : {false, true}) {
    Rig rig(options(8, disk ? "guard8_scan" : ""));
    rig.Save(1, 128, true);
    rig.Save(2, 66, true);
    rig.Save(3, 64, false);
    if (disk) {
      ExpectEq("guard8.spilled", uint32_t(1), rig.m.SpillColdPages(1));
      rig.m.FlushSpills();
    }
    rig.m.MaybeContractSegments();
    ExpectEq("guard8.expired", uint32_t(disk ? 0 : 1), rig.m.Pool().ExpiredColdPages());
    if (!disk) ExpectEq("guard8.grid_match", size_t(128), rig.Peek(1, 128));
    ExpectEq("guard8.tail_match", size_t(66), rig.Peek(2, 66));
    rig.m.Pool().CheckInvariants();
  }

  // Guard 9: tenant 1 has the older page, and a second request used it, so it is proven. The page of tenant 2 is newer and
  // unproven. An allocation takes the page of tenant 2, and a contraction takes the page of tenant 1.
  for (const bool contraction : {false, true}) {
    Rig rig(options(2, ""));
    rig.Save(1, 64, true);
    rig.Save(1, 66, false);
    rig.Save(2, 64, true);
    if (contraction) {
      rig.Save(3, 64, true);
      CONF_CHECK(rig.m.Pool().AllocatedSegments() == 2 && rig.m.Pool().TailSegmentColdPages() == 1, "guard9 setup");
      (void)rig.m.ShrinkTailSegmentNow(false, ShrinkReason::Pressure);
      ExpectEq("guard9.newest_match", size_t(64), rig.Peek(3, 64));
    } else {
      rig.Save(3, 192, false);
    }
    ExpectEq("guard9.proven_match", size_t(contraction ? 0 : 64), rig.Peek(1, 64));
    ExpectEq("guard9.unproven_match", size_t(contraction ? 64 : 0), rig.Peek(2, 64));
    rig.m.Pool().CheckInvariants();
  }

  // Guard 10: tenant 1 has a payload at 192 tokens and a tail at 66. The first page of the text stays for the tail, so the
  // payload keeps two pages alone. A tail of the same text also shortens the replay to 126 tokens. A tail with other tokens
  // in the second page, or a tail of tenant 3, does not. Tenant 2 has the payload that costs more, less or the same.
  struct PriceCase {
    const char* name;
    int tail_tenant, tail_branch;
    size_t other_tokens;
    bool other_first, evicts_other;
  };
  for (const PriceCase& c : {PriceCase{"guard10.same_text", 1, 0, 128, true, false},
                             PriceCase{"guard10.other_suffix", 1, 1, 128, true, true},
                             PriceCase{"guard10.exclusive_pages", 1, 1, 192, false, true},
                             PriceCase{"guard10.other_tenant", 3, 0, 128, true, true}}) {
    Rig rig(options(16, ""));
    if (c.other_first) rig.Save(2, c.other_tokens, true);
    rig.Save(c.tail_tenant, 66, true, c.tail_branch);
    if (c.tail_tenant != 1) rig.Save(c.tail_tenant, 66, false);  // A second use: an allocation takes this page last.
    rig.Save(1, 192, true);
    if (!c.other_first) rig.Save(2, c.other_tokens, true);
    CONF_CHECK(rig.m.Pool().EvictOneColdLeaf({}, false).evicted, std::string(c.name) + ": no victim");
    rig.m.Checkpoints().ReclaimEvicted(rig.m.Pool());
    ExpectEq(c.name, size_t(c.evicts_other ? 0 : c.other_tokens), rig.Peek(2, c.other_tokens));
    const size_t kept = c.evicts_other ? 192 : 66;
    ExpectEq(c.name, kept, rig.Peek(1, 192));
    rig.m.Pool().CheckInvariants();
  }
}

struct SlotShadow {
  bool active = false;
  uint64_t seq_id = 0;
  StateTenant eff_tenant{};
  int branch = 0;
  int img_mode = 0;
  std::string cache_ctrl = "auto";
  Ids tokens;
  std::vector<ImageSpanDesc> images;
  size_t written = 0;
};

struct TraceRunner {
  static constexpr double kAgeLimit = 1e6;  // seconds: no page goes over it by itself
  int num_slots;
  uint32_t pages_per_seg;
  uint32_t max_segs;
  fs::path spill_dir;
  hf::Hy4FlashPagedKvOptions opts;
  std::unique_ptr<ConfStorage> storage;
  std::vector<std::unique_ptr<ConfSlot>> slots;
  std::unique_ptr<hf::Hy4FlashPagedKvManager> mgr;
  std::vector<SlotShadow> sh;
  uint64_t next_seq = 0;

  TraceRunner(int ns, uint32_t pps, uint32_t init_s, uint32_t max_s, size_t cache_budget, bool disk, fs::path dir)
      : num_slots(ns), pages_per_seg(pps), max_segs(max_s), spill_dir(std::move(dir)), sh(size_t(ns)) {
    opts.max_slots = uint32_t(ns);
    opts.pages_per_segment = pps;
    opts.min_segments = 1;
    opts.initial_segments = init_s;
    opts.max_segments = max_s;
    opts.reserve_bytes = 0;
    opts.idle_shrink_seconds = 0;
    opts.cold_max_idle_seconds = kAgeLimit;
    opts.draft_enabled = false;
    opts.cache_budget_bytes = cache_budget;
    if (disk) opts.state_dir = spill_dir.string();
    opts.spill_identity = "hy41-replay-v1";
    storage = std::make_unique<ConfStorage>(opts);
    for (int i = 0; i < ns; ++i) slots.push_back(std::make_unique<ConfSlot>(*storage, i));
    mgr = std::make_unique<hf::Hy4FlashPagedKvManager>(*storage, opts);
    mgr->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{95ULL << 30, 0.0, true, {}});
  }

  // Record model-keyed PageKey using model's effective tenant integer so corruptDiskPage/Ckpt finds exact file.
  // A key of the model (encode_key in replay.py): tenant, depth, tag of the tokens, image rows in the block, image rows from
  // the start of the text to the end of the block.
  using ModelKey = std::array<int, 5>;
  static ModelKey ParseModelKey(const std::vector<std::string>& args) {
    ModelKey key{};
    for (size_t i = 0; i < key.size(); ++i) key[i] = std::stoi(args.at(i));
    return key;
  }
  std::map<ModelKey, PageKey> model_key_map;
  const PageKey& RealKey(const ModelKey& key) const {
    const auto found = model_key_map.find(key);
    CONF_CHECK(found != model_key_map.end(), "the step names a page that the code never made");
    return found->second;
  }
  void RecordModelKeys(int slot, int model_tenant) {
    const auto& s = sh[size_t(slot)];
    if (!s.active) return;
    const size_t blocks = s.written / kKvPageTokens;
    for (size_t b = 0; b < blocks; ++b) {
      if (const auto key = mgr->Pool().SequenceBlockKey(s.seq_id, b)) {
        const int tag = BlockTokenTag(s.branch, int(b));
        const int img_tag = b * kKvPageTokens < 65 ? s.img_mode : 0;  // the image rows [60, 65) are in two pages
        const ModelKey model_key{model_tenant, int(b), tag, img_tag, s.img_mode};  // block 0 has the first image row
        const auto [known, added] = model_key_map.emplace(model_key, *key);
        CONF_CHECK(added || known->second == *key, "one key of the model names two pages of the code");
        if (added) {
          const auto sig = [&](size_t row) { return RowSignature(s.eff_tenant, s.branch, s.img_mode, b * kKvPageTokens + row); };
          block_rows.push_back({*key, sig(0), sig(kKvPageTokens - 1)});
        }
      }
    }
  }
  std::vector<int> slot_model_tenant;

  // The first and the last row of each block that entered the tree. A move, a reload or an eviction never changes them.
  struct BlockRows {
    PageKey key;
    uint64_t first, last;
  };
  std::vector<BlockRows> block_rows;
  void CheckTreeRows() {
    for (const auto& node : mgr->Pool().nodes_) {
      if (!node.alive) continue;
      const auto rows = std::ranges::find(block_rows, node.key, &BlockRows::key);
      CONF_CHECK(rows != block_rows.end(), "the tree has a page that no step made");
      const int32_t gpu = hy::EncodeHy4FlashGpuPageId(node.page_id, pages_per_seg);
      CONF_CHECK(storage->ReadRowSig(gpu, 0) == rows->first && storage->ReadRowSig(gpu, int(kKvPageTokens) - 1) == rows->last,
                 "page " + std::to_string(node.page_id) + " of the tree has the rows of another block");
    }
  }

  // The eviction order as replay.py writes it (encode_eviction). A use is the rank of the stamp among the cold pages.
  void VerifyEviction(std::span<const std::string> exp) {
    const auto& pool = mgr->Pool();
    std::set<uint64_t> stamps;
    std::map<int32_t, const KvPagePool::TreeNode*> cold;
    for (const auto& node : pool.nodes_) {
      if (!node.alive || pool.pages_[size_t(node.page_id)].state != PageState::ColdCached) continue;
      cold[node.page_id] = &node;
      if (node.last_use) stamps.insert(node.last_use);
    }
    const auto rank = [&](uint64_t stamp) { return size_t(std::distance(stamps.begin(), stamps.upper_bound(stamp))); };
    const auto pages_of = [&](const std::list<uint32_t>& leaves) {
      std::vector<int32_t> out;
      for (const uint32_t id : leaves) out.push_back(pool.nodes_[id].page_id);
      return FormatIntList(out);
    };
    std::string all;
    for (const auto& [pid, node] : cold) {
      all += (all.empty() ? "" : ",") + std::to_string(pid) + ":" + std::to_string(rank(node->last_use)) + ":" +
             std::to_string(int(pool.pages_[size_t(pid)].expired)) + ":" + std::to_string(int(node->proven));
    }
    ExpectEq("evict.probation", exp[0], pages_of(pool.probation_leaves_));
    ExpectEq("evict.protected", exp[1], pages_of(pool.protected_leaves_));
    ExpectEq("evict.coldPages", exp[2], all.empty() ? std::string("-") : all);
    ExpectEq("evict.clock", exp[3], std::to_string(stamps.size() + (stamps.contains(pool.use_clock_) ? 0 : 1)));
  }

  void CheckWrittenRows(int slot) {
    const auto& s = sh[size_t(slot)];
    if (!s.active) return;
    const auto* dev_ids = slots[size_t(slot)]->device.page_ids;
    const size_t full = s.written / kKvPageTokens;
    for (size_t b = 0; b < full; ++b) {
      const uint64_t expected = RowSignature(s.eff_tenant, s.branch, s.img_mode, b * kKvPageTokens);
      const uint64_t got = storage->ReadRowSig(dev_ids[b], 0);
      if (got != expected) {
        Fail("KV row signature mismatch on slot " + std::to_string(slot) + " block " + std::to_string(b));
      }
    }
    if (const size_t rem = s.written % kKvPageTokens; rem > 0) {
      const uint64_t expected = RowSignature(s.eff_tenant, s.branch, s.img_mode, full * kKvPageTokens);
      const uint64_t got = storage->ReadRowSig(dev_ids[full], 0);
      if (got != expected) {
        Fail("KV partial tail row signature mismatch on slot " + std::to_string(slot));
      }
    }
  }

  void WriteRowsRange(int slot, size_t from, size_t to) {
    const auto& s = sh[size_t(slot)];
    const auto* dev_ids = slots[size_t(slot)]->device.page_ids;
    for (size_t pos = from; pos < to; ++pos) {
      const size_t b = pos / kKvPageTokens;
      const int r = int(pos % kKvPageTokens);
      storage->StampRow(dev_ids[b], r, RowSignature(s.eff_tenant, s.branch, s.img_mode, pos));
    }
  }

  // The calls of DeepSeek-V4.1 when it reads a state from the disk (deepseekv41_paged_kv.h:550-564): the payload of the
  // page and the best match so far must stay. That match is the newest tail, or the last used payload of another page.
  void StoreOptional(const ModelKey& model_key, bool keep_tail) {
    const PageKey& key = RealKey(model_key);
    auto& store = mgr->checkpoints_;
    const uint32_t node = mgr->Pool().FindNode(key);
    CONF_CHECK(node != kInvalidTreeNode, "storeOptional names a page outside the tree");
    const auto meta = mgr->Pool().GetNodeGdpCheckpoint(node);
    const uint64_t resident = meta && store.FindGrid(meta->checkpoint_id) ? meta->checkpoint_id : 0;
    uint64_t best = 0, last_use = 0;
    for (const auto& [cid, entry] : store.Grid()) {
      if (cid != resident && entry.record.use.order > last_use) best = cid, last_use = entry.record.use.order;
    }
    const auto* keep = keep_tail ? &store.OffGrid().front() : nullptr;
    const std::array<uint64_t, 2> pinned{keep_tail ? 0 : best, resident};
    const size_t tokens = size_t(model_key[1] + 1) * kKvPageTokens;
    const uint64_t id = store.NextGridId();
    // A later capture checks the two preceding tokens, even when this optional load
    // supplied the resume state. Use the actual canonical page, not a zero history.
    Bytes payload(store.GridEntryBytes());
    hy::Hy4EngramHistory history{};
    for (int token : mgr->Pool().NodeTokens(node)) history.Advance(token);
    std::memcpy(payload.data() + payload.size() - sizeof(hy::Hy4RotaryState) - sizeof(history), &history, sizeof(history));
    if (!store.StoreGrid(id, std::move(payload), node, tokens, pinned, /*optional=*/true, keep)) return;
    CONF_CHECK(mgr->Pool().AttachGdpCheckpointByKey(key, uint32_t(tokens), id, store.GridEntryBytes()), "attach failed");
    if (resident) store.EraseGrid(resident);
  }

  // The store as replay.py writes it (encode_store): each checkpoint with its place, link and age, the order of use, the
  // links, distances and costs that Rank() gives now, and the payloads that must replace a file.
  void VerifyStore(std::span<const std::string> exp) {
    auto& store = mgr->checkpoints_;
    std::map<uint64_t, std::string> label{{0, "0"}};
    std::map<uint64_t, uint64_t> grid_ids;  // sorted, to print them in order
    for (const auto& [cid, entry] : store.Grid()) {
      label[entry.record.id] = "g" + std::to_string(cid);
      grid_ids[cid] = entry.record.id;
    }
    size_t index = 0;
    for (const auto& entry : store.OffGrid()) label[entry.record.id] = "t" + std::to_string(index++);
    const auto name = [&](uint64_t id) { return label.contains(id) ? label.at(id) : "gone" + std::to_string(id); };
    const auto join = [](const std::vector<std::string>& xs) {
      std::string out;
      for (const auto& x : xs) out += (out.empty() ? "" : ",") + x;
      return out.empty() ? std::string("-") : out;
    };
    const auto link = [&](const CheckpointRecord& record) {
      return name(record.before) + ":" + std::to_string(store.saves_ - record.use.save);
    };
    std::vector<std::string> grid, tails, uses, ranks;
    std::map<uint64_t, std::string> by_use;
    std::map<uint64_t, std::string, std::greater<>> by_hint;
    for (const auto& [cid, record_id] : grid_ids) {
      const auto& entry = store.Grid().at(cid);
      const auto meta = mgr->Pool().GetNodeGdpCheckpoint(entry.node);
      const size_t place = meta && meta->checkpoint_id == cid ? meta->token_pos : 0;
      grid.push_back(std::to_string(cid) + ":" + std::to_string(place) + ":" + link(entry.record));
      by_use[entry.record.use.order] = name(record_id);
      if (entry.record.shared_use) by_hint[entry.record.shared_use] = name(record_id);
    }
    for (const auto& entry : store.OffGrid()) {
      tails.push_back(std::to_string(entry.tokens) + ":" + std::to_string(entry.charge) + ":" + link(entry.record));
      by_use[entry.record.use.order] = name(entry.record.id);
      if (entry.record.shared_use) by_hint[entry.record.shared_use] = name(entry.record.id);
    }
    for (const auto& [order, who] : by_use) uses.push_back(who);
    const auto ranked = store.Rank();
    for (const auto& c : ranked) {
      ranks.push_back(name(c.id) + ":" + (c.before == store.kNone ? "0" : name(ranked[c.before].id)) + ":" +
                      std::to_string(c.saved_tokens) + ":" + std::to_string(c.to_end) + ":" + FormatCost(c.cost));
    }
    std::ranges::sort(ranks);
    ExpectEq("store.grid", exp[0], join(grid));
    ExpectEq("store.tails", exp[1], join(tails));
    ExpectEq("store.uses", exp[2], join(uses));
    ExpectEq("store.ranks", exp[3], join(ranks));
    const size_t tail_bytes = std::stoull(exp[4]);
    ExpectEq("store.tailBytes", tail_bytes, store.OffGridBytes());
    ExpectEq("store.totalBytes", tail_bytes + size_t(std::stoull(exp[5])) * store.GridEntryBytes(), store.TotalBytes());
    const std::set<uint64_t> upgraded(store.Upgraded().begin(), store.Upgraded().end());
    std::vector<std::string> replaced;
    for (const uint64_t cid : upgraded) replaced.push_back(std::to_string(cid));
    ExpectEq("store.upgraded", exp[6], join(replaced));
    std::vector<std::string> shared;
    for (const auto& [order, who] : by_hint) shared.push_back(who);
    ExpectEq("store.shared", exp[7], join(shared));
  }

  void Step(const std::string& action, const std::vector<std::string>& args) {
    if (slot_model_tenant.size() != size_t(num_slots)) slot_model_tenant.assign(size_t(num_slots), 0);

    if (action == "openSeq") {
      const int slot = std::stoi(args[0]);
      const int branch = std::stoi(args[1]);
      const size_t prompt_len = size_t(std::stoi(args[2]));
      const int base_tenant = std::stoi(args[3]);
      const int policy = std::stoi(args[4]);
      const int img_mode = std::stoi(args[5]);
      const int eff_img_mode = (prompt_len >= 65) ? img_mode : 0;
      const std::string& ctrl = args[6];
      const bool exact_mode = std::stoi(args[7]) != 0;
      const bool allow_hit = std::stoi(args[8]) != 0;
      const bool inject_restore_fail = std::stoi(args[9]) != 0;
      (void)exact_mode;
      const uint64_t seq = ++next_seq;
      const Ids ids = MakeTokens(branch, eff_img_mode, prompt_len);
      const auto images = MakeImages(eff_img_mode, prompt_len);
      const StateTenant base = MakeBaseTenant(base_tenant);
      const std::string_view pol = MakePolicy(policy);
      const bool had_match = allow_hit && ctrl != "bypass" && ctrl != "refresh" &&
                             (mgr->PeekMatchTokens(base, pol, ids, images, ctrl) > 0 ||
                              (mgr->SpillStore() && !model_key_map.empty()));
      if (inject_restore_fail && had_match) storage->fail_restore = true;
      bool threw = false;
      hf::Hy4FlashPagedOpenResult res;
      try {
        res = mgr->OpenSequence(slot, seq, seq, base, pol, ids, images, ctrl, allow_hit, PrefixUse::Prompt,
                                std::stoull(args[10]));
      } catch (const std::runtime_error&) {
        threw = true;
      }
      storage->fail_restore = false;
      if (threw || !res.admitted) {
        CONF_CHECK(!mgr->IsSequenceActive(seq), "failed open left sequence active");
        sh[size_t(slot)] = {};
      } else {
        auto& s = sh[size_t(slot)];
        s.active = true;
        s.seq_id = seq;
        s.eff_tenant = res.effective_tenant;
        s.branch = branch;
        s.img_mode = eff_img_mode;
        s.cache_ctrl = ctrl;
        s.tokens = ids;
        s.images = images;
        s.written = res.matched_tokens;
        slot_model_tenant[size_t(slot)] = (ctrl == "bypass") ? -1 : (base_tenant * 4 + policy * 2);
        if (res.matched_tokens > 0) {
          CheckWrittenRows(slot);
          CONF_CHECK(storage->HistoryMatches(slot, std::span(ids).first(s.written)), "restored history mismatch");
          CONF_CHECK(slots[size_t(slot)]->position == int(res.matched_tokens), "restored pos_dev mismatch");
        }
        RecordModelKeys(slot, slot_model_tenant[size_t(slot)]);
      }
    } else if (action == "prefillWrite") {
      const int slot = std::stoi(args[0]);
      const size_t target = size_t(std::stoi(args[1]));
      const bool do_canon = std::stoi(args[2]) != 0;
      auto& s = sh[size_t(slot)];
      CONF_CHECK(s.active, "prefillWrite on inactive slot");
      WriteRowsRange(slot, s.written, target);
      s.written = target;
      slots[size_t(slot)]->CommitHost(std::span(s.tokens).first(target), uint64_t(target));
      mgr->MarkWrittenTokens(s.seq_id, target);
      if (do_canon && s.cache_ctrl != "bypass") {
        mgr->CanonicalizeCompletedBlocks(slot, s.seq_id, target / kKvPageTokens);
        RecordModelKeys(slot, slot_model_tenant[size_t(slot)]);
      }
    } else if (action == "captureCheckpoint") {
      const int slot = std::stoi(args[0]);
      auto& s = sh[size_t(slot)];
      CONF_CHECK(s.active, "captureCheckpoint on inactive slot");
      const bool refresh = s.cache_ctrl == "refresh";
      (void)mgr->CaptureCheckpoint(slot, s.seq_id, s.eff_tenant, std::span(s.tokens).first(s.written), s.images,
                                   refresh, std::stoull(args[1]));
    } else if (action == "storeOptional") {
      StoreOptional(ParseModelKey(args), std::stoi(args[5]) != 0);
    } else if (action == "decodeStep") {
      const int slot = std::stoi(args[0]);
      const size_t add = size_t(std::stoi(args[1]));
      const bool allow_preempt = std::stoi(args[2]) != 0;
      auto& s = sh[size_t(slot)];
      CONF_CHECK(s.active, "decodeStep on inactive slot");
      const auto pause_cb = [&](uint64_t victim_seq) {
        for (int i = 0; i < num_slots; ++i) {
          if (sh[size_t(i)].active && sh[size_t(i)].seq_id == victim_seq) {
            mgr->PauseSequence(i, victim_seq, true);
            sh[size_t(i)] = {};
            break;
          }
        }
      };
      const auto cap = mgr->EnsureCapacityForStep(s.seq_id, add, allow_preempt, pause_cb);
      if (cap == PagedCommitOutcome::Ok) {
        CONF_CHECK(mgr->MakeTailPrivate(slot, s.seq_id), "MakeTailPrivate failed after EnsureCapacity");
        const size_t old_n = s.tokens.size();
        const Ids extra = MakeTokens(s.branch, 0, old_n + add);
        const std::span<const int> added = std::span(extra).subspan(old_n, add);
        // Write into tail + overflow through device page_ids before CommitDecodeTokens.
        const auto* dev_ids = slots[size_t(slot)]->device.page_ids;
        for (size_t i = 0; i < add; ++i) {
          const size_t pos = old_n + i;
          storage->StampRow(dev_ids[pos / kKvPageTokens], int(pos % kKvPageTokens),
                            RowSignature(s.eff_tenant, s.branch, s.img_mode, pos));
        }
        const auto outcome = mgr->CommitDecodeTokens(slot, s.seq_id, added, s.cache_ctrl != "bypass", allow_preempt, pause_cb);
        ExpectEq("decode.commit_ok", int(PagedCommitOutcome::Ok), int(outcome));
        s.tokens.insert(s.tokens.end(), added.begin(), added.end());
        s.written = s.tokens.size();
        slots[size_t(slot)]->CommitHost(s.tokens, uint64_t(s.written));
        RecordModelKeys(slot, slot_model_tenant[size_t(slot)]);
        CheckWrittenRows(slot);
      }
    } else if (action == "forkSeq") {
      const int src = std::stoi(args[0]);
      const int dst = std::stoi(args[1]);
      const uint64_t new_seq = ++next_seq;
      const uint64_t new_order = ++mgr->last_admit_order_;
      CONF_CHECK(mgr->Pool().ForkSequence(sh[size_t(src)].seq_id, new_seq, new_order), "ForkSequence failed");
      mgr->admit_order_[new_seq] = new_order;
      mgr->written_tokens_[new_seq] = mgr->WrittenTokens(sh[size_t(src)].seq_id);
      mgr->storage_.Attach(dst, new_seq, mgr->PageSpan(new_seq));
      sh[size_t(dst)] = sh[size_t(src)];
      sh[size_t(dst)].seq_id = new_seq;
      slot_model_tenant[size_t(dst)] = slot_model_tenant[size_t(src)];
      slots[size_t(dst)]->CommitHost(std::span(sh[size_t(dst)].tokens).first(sh[size_t(dst)].written),
                                     uint64_t(sh[size_t(dst)].written));
    } else if (action == "releaseSeq") {
      const int slot = std::stoi(args[0]);
      const bool keep = std::stoi(args[1]) != 0;
      auto& s = sh[size_t(slot)];
      CONF_CHECK(s.active, "releaseSeq on inactive slot");
      // ReleasePages + Forget + Prune (PauseSequence without SpillAfterRelease matches model releaseSeq exact cold count)
      mgr->ReleasePages(s.seq_id, keep);
      mgr->ForgetSequence(slot, s.seq_id);
      mgr->PruneOrphans();
      s = {};
    } else if (action == "spillCold") {
      const bool inject_fail = std::stoi(args[0]) != 0;
      if (inject_fail) storage->fail_extract = true;
      try {
        (void)mgr->SpillColdPages(1);
      } catch (const std::runtime_error&) {
        CONF_CHECK(inject_fail, "unexpected SpillColdPages throw");
      }
      storage->fail_extract = false;
    } else if (action == "completeSpill") {
      if (mgr->SpillStore()) {
        mgr->SpillStore()->Flush();
        mgr->DrainSpillCompletions();
      }
    } else if (action == "corruptDiskPage" || action == "corruptDiskCkpt") {
      CONF_CHECK(mgr->SpillStore(), "the model has a page on the disk, and the code has no disk");
      const std::string stem = mgr->SpillStore()->PageFileStem(RealKey(ParseModelKey(args)));
      const fs::path target = mgr->SpillStore()->PageDirectory() / (stem + (action == "corruptDiskPage" ? ".kvp" : ".gdp"));
      CONF_CHECK(fs::exists(target), "the code has no file for a page that the model has on the disk");
      ToggleFileByte(target);
    } else if (action == "shrinkTail") {
      const bool idle = std::stoi(args[0]) != 0;
      const bool allow_spill = std::stoi(args[1]) != 0;
      const bool inject_bind = std::stoi(args[2]) != 0;
      const bool inject_free = std::stoi(args[3]) != 0;
      const bool inject_table = std::stoi(args[4]) != 0;
      const auto reason = idle ? ShrinkReason::Idle : allow_spill ? ShrinkReason::Manual : ShrinkReason::Pressure;
      storage->fail_page_upload = inject_bind;
      storage->fail_next_free = inject_free;
      storage->fail_table_upload = inject_table;
      try {
        (void)mgr->ShrinkTailSegmentNow(allow_spill, reason);
      } catch (const std::runtime_error&) {
        CONF_CHECK(inject_bind || inject_free || inject_table, "unexpected ShrinkTailSegmentNow throw");
      }
      storage->fail_page_upload = storage->fail_next_free = storage->fail_table_upload = false;
    } else if (action == "expireStrandedPages") {
      // The host has free memory and the idle timer is off, so this call only runs the two scans. No page is over the age
      // limit. With a disk the call must not look for stranded pages.
      mgr->Pool().last_stranded_scan_s_ = mgr->Pool().last_expire_scan_s_ = -std::numeric_limits<double>::infinity();
      mgr->MaybeContractSegments();
    } else if (action == "expireAgedPages") {
      // Gives the pages of the step an age over the limit, and each other cold page an age of zero. A negative time means that no
      // scan saw the page (kv_page_pool_segments.h:73), so the scan runs at a late time.
      auto& pool = mgr->Pool();
      const double now = 2 * kAgeLimit;
      std::set<std::string> old;
      std::istringstream list(args[0]);
      for (std::string pid; std::getline(list, pid, ',');) old.insert(pid);
      for (size_t pid = 0; pid < pool.pages_.size(); ++pid) {
        auto& page = pool.pages_[pid];
        if (page.state != PageState::ColdCached || page.expired) continue;
        page.cold_since_s = old.contains(std::to_string(pid)) ? 0.0 : now;
      }
      pool.last_expire_scan_s_ = -std::numeric_limits<double>::infinity();
      pool.ExpireColdPages(now);
      pool.last_expire_scan_s_ = -std::numeric_limits<double>::infinity();
      for (auto& page : pool.pages_) {
        if (page.state == PageState::ColdCached && !page.expired) page.cold_since_s = -1.0;
      }
    } else if (action == "retryBind") {
      const int slot = std::stoi(args[0]);
      mgr->storage_.BindSlotPages(slot, mgr->PageSpan(sh[size_t(slot)].seq_id));
    } else if (action == "toggleOom") {
      storage->oom_expand = !storage->oom_expand;
    } else if (action == "rest") {
    } else {
      Fail("unknown action " + action);
    }
  }

  void Verify(const std::vector<std::string>& exp) {
    mgr->Pool().CheckInvariants();
    const auto counts = mgr->Pool().Counts();
    const int exp_segs = std::stoi(exp[0]);
    const int exp_ret = std::stoi(exp[1]);
    const int exp_free = std::stoi(exp[2]);
    const int exp_act = std::stoi(exp[3]);
    const int exp_cold = std::stoi(exp[4]);
    const int exp_spill = std::stoi(exp[5]);
    const int exp_grid = std::stoi(exp[6]);
    const int exp_tail = std::stoi(exp[7]);
    ExpectEq("allocSegs", exp_segs, int(mgr->Pool().AllocatedSegments()));
    ExpectEq("retiringSeg", exp_ret, mgr->Pool().RetiringSegmentId() ? int(*mgr->Pool().RetiringSegmentId()) : -1);
    ExpectEq("freePages", exp_free, int(counts.free_pages));
    ExpectEq("activePages", exp_act, int(counts.active_unique_pages));
    ExpectEq("coldPages", exp_cold, int(counts.cold_cached_pages));
    ExpectEq("spillingPages", exp_spill, int(counts.spilling_pages));
    ExpectEq("gridCkpts", exp_grid, int(mgr->Checkpoints().GridCount()));
    ExpectEq("tailCkpts", exp_tail, int(mgr->Checkpoints().OffGridCount()));

    for (uint32_t seg = 0; seg < max_segs; ++seg) {
      ExpectEq("hasSegment", seg < uint32_t(exp_segs), storage->HasSegment(seg));
    }

    size_t idx = 9;
    const size_t table_len = size_t(max_segs * pages_per_seg + 1);
    for (int i = 0; i < num_slots; ++i) {
      const bool exp_active = std::stoi(exp[idx++]) != 0;
      const int exp_toks = std::stoi(exp[idx++]);
      const int exp_written = std::stoi(exp[idx++]);
      const int exp_matched = std::stoi(exp[idx++]);
      const int exp_canon = std::stoi(exp[idx++]);
      const int exp_partial = std::stoi(exp[idx++]);
      const std::string& exp_pids = exp[idx++];
      const std::string& exp_dev = exp[idx++];
      (void)exp_matched;

      ExpectEq("slot.active", exp_active, sh[size_t(i)].active);
      if (exp_active) {
        const uint64_t seq = sh[size_t(i)].seq_id;
        ExpectEq("slot.tokenCount", exp_toks, int(mgr->SequencePoolTokenCount(seq)));
        ExpectEq("slot.writtenTokens", exp_written, int(mgr->WrittenTokens(seq)));
        const int full_blocks = exp_toks / int(kKvPageTokens);
        for (int b = 0; b < full_blocks; ++b) {
          const bool has_key = mgr->Pool().SequenceBlockKey(seq, size_t(b)).has_value();
          ExpectEq("slot.canonBlock", b < exp_canon, has_key);
        }
        const auto view = mgr->Pool().GetSequenceView(seq);
        CONF_CHECK(view.has_value(), "missing active sequence view");
        ExpectEq("slot.partialTokens", exp_partial, int(view->partial_tokens));
        ExpectEq("slot.pageIds", exp_pids, FormatIntList(mgr->PageSpan(seq)));
      }
      std::vector<int32_t> dev_prefix(slots[size_t(i)]->device.page_ids,
                                      slots[size_t(i)]->device.page_ids + table_len);
      ExpectEq("slot.devPageIds", exp_dev, FormatIntList(dev_prefix));
    }
    CheckTreeRows();
    VerifyEviction(std::span(exp).subspan(idx, 4));
    VerifyStore(std::span(exp).subspan(idx + 4));
  }
};

std::vector<std::string> Split(const std::string& line) {
  std::istringstream iss(line);
  std::vector<std::string> out;
  for (std::string tok; iss >> tok;) out.push_back(std::move(tok));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: conformance <scratch_dir>\n";
    return 2;
  }
  const fs::path scratch_root(argv[1]);
  RunDirectGuardChecks(scratch_root);
  RunIdleGuardChecks(scratch_root);

  std::unique_ptr<TraceRunner> runner;
  fs::path trace_dir;
  size_t traces = 0, total_steps = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const auto tok = Split(line);
    if (tok[0] == "TRACE") {
      const int tidx = std::stoi(tok[1]);
      const std::string& label = tok[2];
      const int num_slots = std::stoi(tok[3]);
      const uint32_t pps = uint32_t(std::stoi(tok[4]));
      const uint32_t init_s = uint32_t(std::stoi(tok[5]));
      const uint32_t max_s = uint32_t(std::stoi(tok[6]));
      const size_t cache_budget = std::stoull(tok[7]);
      const bool disk = std::stoi(tok[8]) != 0;
      g_where = "trace " + std::to_string(tidx) + " (" + label + ") init";
      trace_dir = scratch_root / ("trace_" + std::to_string(tidx));
      fs::remove_all(trace_dir);
      runner = std::make_unique<TraceRunner>(num_slots, pps, init_s, max_s, cache_budget, disk, trace_dir);
      ++traces;
    } else if (tok[0] == "STEP") {
      const int step_i = std::stoi(tok[1]);
      const std::string& action = tok[2];
      const size_t nargs = size_t(std::stoi(tok[3]));
      std::vector<std::string> args(tok.begin() + 4, tok.begin() + 4 + std::ptrdiff_t(nargs));
      CONF_CHECK(tok[4 + nargs] == "|", "malformed STEP delimiter");
      std::vector<std::string> exp(tok.begin() + 5 + std::ptrdiff_t(nargs), tok.end());
      g_where = "trace " + std::to_string(traces - 1) + " step " + std::to_string(step_i) + " (" + action + ")";
      runner->Step(action, args);
      runner->Verify(exp);
      ++total_steps;
    } else if (tok[0] == "ENDTRACE") {
      runner.reset();
      fs::remove_all(trace_dir);  // the spill files of all traces take gigabytes
    }
  }
  RunStoreGuardChecks();  // last, so that code_mutants.py shows which store mutants the traces catch
  std::cout << "hy41-paged-kv conformance: replayed " << traces << " traces (" << total_steps
            << " steps) + 15 direct guard suites: ALL MATCHED\n";
  return 0;
}
