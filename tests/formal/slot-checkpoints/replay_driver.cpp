// The CPU fixture supplies one PLE slab and one compact trunk QSA layer.
// Keep the production checkpoint definitions intact, including the paged fragment.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <engine/gfx1151/limits.h>
#include <engine/model/flashnext/fixed_state.h>
#include <engine/model/flashnext/prefill_launch.h>
#include <engine/runtime/bounds.h>
#include <engine/runtime/draft_policy.h>
#include <engine/runtime/engine_start_switches.h>
#include <engine/runtime/prefill_checkpoints.h>
#include <engine/runtime/retained_prefix.h>
#include <engine/runtime/slot_checkpoints.h>
#include <engine/runtime/spec_span.h>

using namespace crucible;
using __half = uint16_t;
struct DeviceSpan { const void* pointer; size_t bytes; };
static std::string where;
[[noreturn]] static void Mismatch(const std::string& field) {
  std::cerr << "MISMATCH " << where << ": " << field << '\n';
  std::exit(42);
}
static void Check(bool ok, const char* field) {
  if (!ok) Mismatch(field);
}

// Like tests/tail_incr_test.cpp:26-50, keep allocation visible to ASan. Fail
// only the actual history allocation, after all span and row lists exist.
static thread_local size_t fail_bytes = 0;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (fail_bytes && bytes == fail_bytes) {
    fail_bytes = 0;
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

// Null-stream transfers complete in order. Failure rejects one enqueue before
// it writes. HIP_OK below uses the production FatalScope throw path.
using hipError_t = int;
constexpr int hipSuccess = 0, hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1, hipMemcpyDeviceToDevice = 2;
const char* hipGetErrorString(int) { return "injected"; }
struct Injection {
  bool alloc = false, fill = false;
  int fail_copy = -1, copies = 0, fences = 0;
};
static Injection hip;
static std::map<void*, size_t> live;
int hipMalloc(uint8_t** out, size_t bytes) {
  if (hip.alloc) return 1;
  *out = static_cast<uint8_t*>(std::malloc(bytes));
  if (!*out) throw std::bad_alloc();
  Check(live.emplace(*out, bytes).second, "duplicate allocation");
  return 0;
}
int hipFree(void* ptr) {
  Check(live.erase(ptr) == 1, "unknown free");
  std::free(ptr);
  return 0;
}
int hipMemset(void* ptr, int value, size_t bytes) {
  if (hip.fill) return 1;
  std::memset(ptr, value, bytes);
  return 0;
}
int hipMemcpyAsync(void* dst, const void* src, size_t bytes, int direction, int stream) {
  Check(stream == 0 && direction == hipMemcpyDeviceToDevice, "device transfer");
  if (hip.copies == hip.fail_copy) return 1;
  ++hip.copies;
  std::memcpy(dst, src, bytes);
  return 0;
}
int hipMemcpy(void* dst, const void* src, size_t bytes, int direction) {
  Check(direction == hipMemcpyDeviceToHost, "cut read direction");
  std::memcpy(dst, src, bytes);
  return 0;
}
int hipStreamSynchronize(int stream) {
  Check(stream == 0, "copy fence stream");
  ++hip.fences;
  return 0;
}
// Declarations for unused host snapshot paths. A call is a link error.
template<class T> int hipHostMalloc(T**, size_t);
int hipHostFree(void*);
#include <slot_cpu.inc>

// With zero GDN layers this loop has zero launches (prefill_gdn.h:183-190).
namespace crucible::prefill {
void LaunchGdnMaterialize(const std::vector<float*>& states) {
  Check(states.empty(), "unexpected GDN materialization");
}
}  // namespace crucible::prefill

struct Engine {
  std::vector<std::unique_ptr<SequenceState>> sequences_;
  SequenceState* sequence_ = nullptr;
  std::vector<DeviceSpan> buffers_;
  ScopedFixedSlab paged_cut_;
  const SequenceState* paged_cut_owner_ = nullptr;
  size_t paged_cut_pos_ = 0;
  int pf_join_rows_ = 128;
  bool CopyPagedSlotState(int, int);
  size_t PagedCutBytes() const;
  void AllocatePagedCut();
  bool PagedCutAvailable() const;
  std::vector<PrefillCutCopy> PagedCutCopies(size_t);
  bool SavePagedCut(int, uint8_t*, size_t);
  void ReportMemory(const char*) const {
    Check(buffers_.size() == 1 && buffers_[0].pointer == paged_cut_.ptr && buffers_[0].bytes == paged_cut_.bytes,
          "cut allocation registry");
  }
  float* logits_ = nullptr;
  OverlapLogitsState overlap_logits_;
  struct { bool active = false; } head_screen_ws_;
  const void* head_screen_plan_ = nullptr;
  void EnsureMtpCache(SequenceState&, int);
};
#include <engine/runtime/paged_slot_state.inc>
#include <engine/runtime/slot_checkpoint_io.h>

namespace {
using IO = SlotCheckpointIO;
constexpr size_t Page = 64, Capacity = 4 * Page, KeyPage = Page * 1024;
constexpr size_t Fixed = kPleRingBytes, Raw = 8192, Tile = 16384;
constexpr size_t Tail = kWide * sizeof(float), Spare = 8, Bytes = Fixed + Raw + Tile + Spare + Tail;
static_assert(Fixed == 655360 && kQsaRawSlots * kQsaRawDim * sizeof(float) == Raw && kQsaPoolTileBytes == Tile);
static_assert(kSlotCheckpoints == 3 && kGeneralCheckpoints == 2 && kKvPageTokens == Page);

struct Command {
  std::string family, op;
  int id, arg;
};
struct Outcome {
  std::string status;
  int index = -1;
  std::vector<size_t> cuts{};
};
struct Bank {
  size_t n, owner, pos;
  std::string kind;
  bool speculative, valid;
  int fixed, raw, tile;
};
struct Slot {
  size_t n;
  int origin;
  bool lazy;
  int fixed, raw, lo, hi, k, v;
  std::array<Bank, 3> banks;
};
struct Expected {
  Outcome reply;
  int allocations, seal, cut, host;
  std::array<Slot, 2> slots;
};
Expected Parse(std::istream& in) {
  Expected e{};
  size_t count = 0;
  in >> e.reply.status >> e.reply.index >> count;
  if (count > 3) throw std::runtime_error("invalid cut count");
  e.reply.cuts.resize(count);
  for (auto& n : e.reply.cuts) in >> n;
  in >> e.allocations >> e.seal >> e.cut >> e.host;
  for (auto& s : e.slots) {
    in >> s.n >> s.origin >> s.lazy >> s.fixed >> s.raw >> s.lo >> s.hi >> s.k >> s.v;
    for (auto& b : s.banks)
      in >> b.n >> b.kind >> b.owner >> b.speculative >> b.pos >> b.valid >> b.fixed >> b.raw >> b.tile;
  }
  std::string extra;
  if (!in || in >> extra) throw std::runtime_error("malformed expected state");
  return e;
}

// Distinct values for every slot, page and span. Compare every byte, including
// stale regions in invalidated buffers, the unused suffix and the carry tail.
constexpr int FixedSalt = 0, RawSalt = 32, PoolSalt = 64, KeySalt = 96, ValueSalt = 128;
void BytesEqual(const void* data, size_t length, int value, const char* field) {
  static std::map<int, std::vector<uint8_t>> reference;
  auto& bytes = reference[value];
  if (bytes.size() < length) bytes.resize(length, uint8_t(value));
  if (std::memcmp(data, bytes.data(), length) != 0) {
    const auto* p = static_cast<const uint8_t*>(data);
    const auto* diff = std::mismatch(p, p + length, bytes.data()).first;
    Mismatch(std::string(field) + " byte " + std::to_string(diff - p) + " expected " +
             std::to_string(value) + " got " + std::to_string(*diff));
  }
}
std::vector<int> Tokens(int origin, size_t count) {
  std::vector<int> result(count);
  std::iota(result.begin(), result.end(), origin * 1000);
  return result;
}
void Retained(const RetainedPrefix& value, size_t pages) {
  const size_t n = pages * Page;
  Check(value.Fields() == std::array<size_t, 4>{n, n, n ? n - Page : 0, 0}, "retained prefix");
}
struct Storage {
  std::vector<__half> k, v;
  std::vector<float> raw, pool;
  void Bind(SequenceState& s, int origin, bool paged) {
    const auto plan = PlanFixedStateSlab({}, SequenceState::PendBytes());
    Check(plan.total_bytes == Fixed, "slab size");
    auto* mem = static_cast<uint8_t*>(std::aligned_alloc(kFixedStateSlabAlign, Fixed));
    if (!mem) throw std::bad_alloc();
    std::memset(mem, 0, Fixed);
    s.fixed_slab_ = ScopedFixedSlab(mem, Fixed, &std::free);
    BindFixedStateSlab(s, mem, plan);
    raw.resize(Raw / sizeof(float));
    auto& q = s.qc[kQsaPeriod - 1];
    q.ik_raw = raw.data();
    q.raw_slots = kQsaRawSlots;
    if (paged) return;
    k.resize(4 * KeyPage / sizeof(__half));
    v.resize(k.size());
    pool.resize(2 * Tile / sizeof(float));
    std::memset(k.data(), KeySalt + origin, 4 * KeyPage);
    std::memset(v.data(), ValueSalt + origin, 4 * KeyPage);
    q.k = k.data();
    q.v = v.data();
    q.ik_pool = pool.data();
  }
  void Verify(const Slot& s, int id) const {
    BytesEqual(raw.data(), Raw, s.raw ? RawSalt + s.raw : 0, "raw");
    if (pool.empty()) return;
    BytesEqual(pool.data(), Tile, s.lo ? PoolSalt + s.lo : 0, "low pool tile");
    BytesEqual(pool.data() + Tile / sizeof(float), Tile, s.hi ? PoolSalt + s.hi : 0, "high pool tile");
    BytesEqual(k.data(), KeyPage, KeySalt + s.k, "K prefix");
    BytesEqual(v.data(), KeyPage, ValueSalt + s.v, "V prefix");
    BytesEqual(k.data() + KeyPage / sizeof(__half), 3 * KeyPage, KeySalt + id + 1, "K suffix");
    BytesEqual(v.data() + KeyPage / sizeof(__half), 3 * KeyPage, ValueSalt + id + 1, "V suffix");
  }
};
const std::map<std::string, CheckpointKind> Kinds{
    {"start", CheckpointKind::Start}, {"pre", CheckpointKind::Pre}, {"end", CheckpointKind::End},
    {"grid", CheckpointKind::Grid}, {"frontier", CheckpointKind::Frontier}};

void VerifyBuffer(const IO::Buffer& b, const Bank& m) {
  Check(b.device && live.at(b.device) == Bytes && b.bytes == Bytes && b.tail == Tail, "buffer ownership");
  const size_t used = Fixed + Raw + (m.pos % 2 ? Tile : 0);
  Check(b.position == m.pos * Page && b.saved_bytes == (m.valid ? used : 0), "buffer publication");
  Check(!b.pool_bf16 && b.kv_layout == kQsaKvLayoutFp16, "saved layout");
  Retained(b.retained, m.pos);
  BytesEqual(b.device, Fixed, m.fixed ? m.fixed : 255, "saved fixed");
  BytesEqual(b.device + Fixed, Raw, m.raw ? RawSalt + m.raw : 255, "saved raw");
  BytesEqual(b.device + Fixed + Raw, Tile, m.tile ? PoolSalt + m.tile : 255, "saved tile");
  BytesEqual(b.device + Fixed + Raw + Tile, Spare + Tail, 255, "reserved tail");
}
void VerifyPoint(const SlotCheckpoint& point, const Bank& m, int origin) {
  Check(m.n && point.hist == Tokens(origin, m.n * Page) && point.key == point.hist, "saved tokens and key");
  Check(point.kind == Kinds.at(m.kind) && point.owner == m.owner && point.tenant == kLocalTenant &&
        point.addons == AddonSet::Stock() && !point.replay && !point.guarded && !point.cold, "point metadata");
  Check(point.frontier.speculative == m.speculative && !point.frontier.proven &&
        point.frontier.boundary == (m.kind == "frontier" ? m.n * Page : 0), "frontier metadata");
  Check(bool(point.outputs) == (m.kind == "end"), "output presence");
  if (point.outputs) {
    const auto& out = *point.outputs;
    Check(point.outputs.use_count() == 1 && out.logits.use_count() == 1, "shared output references");
    Check(!out.carry && out.greedy == int(m.n) && *out.logits == std::vector<float>(2, float(m.n)), "output bytes");
  }
}

Outcome Plan(const Command& c) {
  const int p = c.arg;
  const std::array<int, 3> hints{192, 64, 64};
  ImageSpanDesc image{};
  image.offset = 90;
  image.end = 145;
  PrefillCheckpointPlan plan;
  plan.range_start = c.id * Page;
  plan.range_end = p == 2 ? 100 : (p >= 5 && p <= 7 ? 128 : 200);
  plan.prompt_len = 200;
  plan.min_tail_rows = p == 1 ? 8 : 0;
  plan.shared_prefix_tokens = p <= 1 || p == 8 ? 131 : 0;
  plan.shared_min_tokens = p == 8 ? 128 : 64;
  if (p <= 1) plan.cache_breakpoints = hints;
  if (p == 7) plan.cache_breakpoints = std::span(hints).first(1);
  if (p >= 2 && p <= 6) plan.periodic_interval = 128;
  if (p == 2 || p == 8) plan.images = {&image, 1};
  plan.exact_mode = p == 3;
  if (p == 4) plan.cache_control = "bypass";
  plan.allow_range_end = p == 5;
  return {"ok", -1, CollectPrefillCheckpoints(plan)};
}

// Return only the actual exception classification. The expected result never
// determines whether to call the header or when to stop the copy stream.
template<class Call>
Outcome Try(int index, Call call) {
  try {
    return call();
  } catch (const FatalError& e) {
    Check(e.Kind() == FatalKind::kDevice, "unexpected fatal kind");
    return {"device", index};
  } catch (const std::bad_alloc&) {
    if (fail_bytes) throw;
    return {"oom", index};
  } catch (const std::out_of_range&) {
    throw;
  } catch (const std::logic_error&) {
    return {"reject", index};
  } catch (const std::runtime_error&) {
    return {"reject", index};
  }
}

struct Fixture {
  std::array<Storage, 2> storage;
  Engine engine;
  SlotCheckpoints points{2};
  std::array<std::array<std::unique_ptr<IO::Buffer>, 3>, 2> banks;
  std::unique_ptr<IO::Buffer> extra;
  std::vector<std::weak_ptr<const PromptOutputs>> outputs;
  std::vector<uint8_t> host;
  SequenceState& Seq(int id) { return *engine.sequences_.at(id); }
  IO::Buffer& Buffer(int id, int i) { return *banks.at(id).at(i); }

  explicit Fixture(const std::string& mode) {
    if (mode == "plans" || mode == "alloc") return;
    const bool paged = mode == "paged";
    for (int i : {0, 1}) {
      engine.sequences_.push_back(std::make_unique<SequenceState>(int(Capacity), int(Capacity), true, false, 0));
      storage[i].Bind(Seq(i), i + 1, paged);
      if (!paged) {
        Check(IO::Bytes(Seq(i)) == Fixed + Raw + Tile, "largest checkpoint");
        for (auto& b : banks[i]) b = std::make_unique<IO::Buffer>(Bytes, Tail);
      }
      if (mode != "policy") Forward(i);
    }
    if (paged) {
      host.resize(Fixed);
      engine.AllocatePagedCut();
    }
  }
  void Forward(int id) {
    auto& s = Seq(id);
    const size_t n = s.hist.size() + Page;
    Check(n <= Capacity && s.retained.Forward(Page, 0, Page).empty(), "append page");
    s.hist = Tokens(id + 1, n);
    const int tag = 10 * (id + 1) + int(n / Page);
    std::memset(s.ple_ring, tag, Fixed);
    auto& layer = storage[id];
    std::memset(layer.raw.data(), RawSalt + tag, Raw);
    if (!layer.pool.empty()) std::memset(layer.pool.data() + ((n - 1) / 128) * kQsaPoolTileElems, PoolSalt + tag, Tile);
    s.gdn_lazy = s.gdn_bf16_unknown = false;
  }
  Outcome Capture(const Command& c) {
    auto& s = Seq(c.id);
    const bool append = c.op != "capture" && c.op != "duplicate";
    if (append) Forward(c.id);
    const auto kind = Kinds.at(append ? c.op : "pre");
    const int owner = c.arg == 2 ? 2 : 1;
    std::optional<int> victim;
    if (kind == CheckpointKind::Frontier) {
      Check(SlotFrontierGrid(s.hist.size(), 128), "frontier grid");
      auto pick = points.FrontierVictim(c.id, s.hist, owner, kLocalTenant);
      if (pick.held) return {"held", pick.index.value()};
      victim = pick.index;
    } else {
      victim = points.Victim(c.id, s.hist, kind, owner, kLocalTenant, c.arg == 1 ? Page : 0);
    }
    if (!victim) return {"skip"};
    IO::Save(s, Buffer(c.id, *victim));
    SlotCheckpoint point;
    point.hist = s.hist;
    point.kind = kind;
    point.owner = owner;
    if (kind == CheckpointKind::Frontier) point.frontier = {s.hist.size(), true, false};
    if (kind == CheckpointKind::End) {
      const int n = int(s.hist.size() / Page);
      point.outputs = std::make_shared<const PromptOutputs>(
          PromptOutputs{n, std::make_shared<const std::vector<float>>(2, float(n)), false});
      outputs.push_back(point.outputs);
    }
    points.Store(c.id, *victim, std::move(point));
    return {"saved", *victim};
  }
  int Best(int id, int arg) {
    auto key = Seq(id).hist;
    if (arg != 1) key.push_back(9);
    if (arg == 4) key[0] = -1;
    auto tenant = kLocalTenant;
    if (arg == 3) tenant[0] ^= 1;
    return points.Best(id, key, tenant, [arg](const SlotCheckpoint& p) {
      return arg != 2 || p.kind != CheckpointKind::Frontier;
    }).value_or(-1);
  }
  Outcome Confirm(int id) {
    const int i = Best(id, 0);
    const auto& point = points.At(id, i);
    IO::Restore(Seq(id), Buffer(id, i), point);
    points.Confirm(id, i);
    points.Keep(id, point.hist.size());
    return {"ok", i};
  }
  Outcome Transfer(const Command& c) {
    const bool copy = c.op == "copy";
    const int target = copy && c.arg != -9 ? 1 - c.id : c.id;
    auto& src = Seq(c.id);
    auto& dst = Seq(target);
    auto& b = Buffer(c.id, 0);
    auto point = points.At(c.id, 0);
    const size_t bytes = b.saved_bytes;
    if (c.arg == -3) --b.saved_bytes;
    if (c.arg == -4) ++b.saved_bytes;
    if (c.arg == -5) b.pool_bf16 = true;
    if (c.arg == -6) point.hist.back() = -1;
    if (c.arg == -7) b.kv_layout = kQsaKvLayoutQ8;
    if (c.arg == -8) dst.borrowed_loop_ctx = Page - 1;
    if (c.arg == -2) fail_bytes = Page * sizeof(int);
    if (c.arg >= 0) hip.fail_copy = c.arg;
    auto out = Try(0, [&]() -> Outcome {
      if (copy) IO::CopyPointTo(src, b, point, dst);
      else IO::Restore(src, b, point);
      points.Keep(target, copy ? 0 : point.hist.size());
      return {"ok", 0};
    });
    if (c.arg == -3 || c.arg == -4) b.saved_bytes = bytes;
    if (c.arg == -5) b.pool_bf16 = false;
    if (c.arg == -7) b.kv_layout = kQsaKvLayoutFp16;
    if (c.arg == -8) dst.borrowed_loop_ctx = 0;
    Check(!fail_bytes, "history allocation not reached");
    Check(hip.fences == int(copy && c.arg == -1), "copy fence");
    Check(hip.copies == (c.arg >= 0 ? c.arg : c.arg == -1 ? (copy ? 7 : 3) : 0), "transfer count");
    return out;
  }
  Outcome Paged(const Command& c) {
    auto& s = Seq(c.id);
    if (c.op == "launch") {
      engine.sequence_ = &s;
      auto copies = engine.PagedCutCopies(Page);
      Check(copies.size() == 1 && copies[0].bytes == Fixed && copies[0].source == s.FixedSlabBase() &&
            copies[0].target == engine.paged_cut_.ptr, "cut span");
      for (auto copy : copies) HIP_OK(hipMemcpyAsync(copy.target, copy.source, copy.bytes, hipMemcpyDeviceToDevice, 0));
      Forward(c.id);
      return {"ok"};
    }
    if (c.op == "read") return {engine.SavePagedCut(c.id, host.data(), c.arg * Page) ? "ok" : "reject"};
    Check(c.op == "fork", "unknown paged action");
    auto& dst = Seq(1 - c.id);
    if (c.arg == -3) dst.rope_mode = RopeMode::Yarn2;
    if (c.arg == -2) {
      Check(dst.hist.capacity() < s.hist.size(), "expected history growth");
      fail_bytes = s.hist.size() * sizeof(int);
    }
    if (c.arg >= 0) hip.fail_copy = c.arg;
    auto out = Try(-1, [&]() -> Outcome { return {engine.CopyPagedSlotState(1 - c.id, c.id) ? "ok" : "reject"}; });
    dst.rope_mode = RopeMode::Plain;
    Check(!fail_bytes, "fork history allocation not reached");
    Check(hip.copies == (c.arg >= 0 ? c.arg : c.arg == -1 ? 2 : 0), "fork transfer count");
    return out;
  }
  Outcome Run(const Command& c) {
    hip = {};
    if (c.family == "plans") return Plan(c);
    if (c.family == "alloc") {
      if (c.op == "free") { extra.reset(); return {"ok"}; }
      hip.alloc = c.op == "malloc";
      hip.fill = c.op == "memset";
      return Try(-1, [&]() -> Outcome {
        extra = std::make_unique<IO::Buffer>(128, c.op == "tail" ? 129 : 0);
        return {"ok"};
      });
    }
    if (c.family == "paged") return Paged(c);
    if (c.op == "advance") { Forward(c.id); return {"advanced"}; }
    if (c.op == "close") return {"closed"};  // Request close retains the slot (batch_session_publish.h:262-280).
    if (c.op == "reset" || c.op == "cold") {
      Seq(c.id).Reset();
      points.Keep(c.id, 0);
      return {"reset"};
    }
    if (c.op == "lookup") return {"found", Best(c.id, c.arg)};
    if (c.op == "confirm") return Confirm(c.id);
    if (c.op == "overwrite") {
      hip.fail_copy = 1;
      return Try(0, [&]() -> Outcome { IO::Save(Seq(c.id), Buffer(c.id, 0)); return {"ok", 0}; });
    }
    if (c.op == "restore" || c.op == "copy") return Transfer(c);
    return Capture(c);
  }
  size_t VerifySlot(int id, const Slot& m) {
    const auto& s = Seq(id);
    Check(s.hist == Tokens(m.origin, m.n * Page), "history");
    Retained(s.retained, m.n);
    Check(s.gdn_lazy == m.lazy && s.gdn_bf16_unknown == m.lazy && !s.gdn_bf16, "restore flags");
    Check(!s.borrowed_loop_ctx && s.rope_mode == RopeMode::Plain, "slot layout");
    BytesEqual(s.FixedSlabBase(), Fixed, m.fixed, "fixed slab");
    storage[id].Verify(m, id);
    std::array<bool, 3> seen{};
    std::vector<int> frontiers;
    size_t refs = 0;
    points.ForEach(id, [&](int i, const SlotCheckpoint& p) {
      Check(!seen.at(i), "point repeated");
      seen[i] = true;
      VerifyPoint(p, m.banks.at(i), m.origin);
      if (p.outputs) ++refs;
    });
    for (int i : {0, 1, 2}) {
      const auto& bank = m.banks[i];
      Check(seen[i] == (bank.n > 0), "point presence");
      if (bank.kind == "frontier") frontiers.push_back(i);
      if (banks[id][i]) VerifyBuffer(Buffer(id, i), bank);
      else Check(!bank.pos && !bank.valid, "missing buffer");
    }
    std::sort(frontiers.begin(), frontiers.end(), [&](int a, int b) { return m.banks[a].n > m.banks[b].n; });
    Check(points.Frontiers(id) == frontiers, "frontier order");
    Check(points.FrontierLength(id) == (frontiers.empty() ? 0 : Page * m.banks[frontiers.front()].n), "longest frontier");
    return refs;
  }
  void Verify(const Expected& e) {
    size_t refs = 0;
    for (size_t i = 0; i < engine.sequences_.size(); ++i) refs += VerifySlot(int(i), e.slots.at(i));
    const auto held = std::count_if(outputs.begin(), outputs.end(), [](const auto& p) { return !p.expired(); });
    Check(size_t(held) == refs, "output lifetime after eviction");
    Check(engine.paged_cut_owner_ == (e.seal < 0 ? nullptr : &Seq(e.seal)), "cut owner");
    Check(engine.paged_cut_pos_ == (e.seal < 0 ? 0 : Page), "cut position");
    if (!host.empty()) {
      Check(live.at(engine.paged_cut_.ptr) == Fixed, "cut allocation");
      BytesEqual(engine.paged_cut_.ptr, Fixed, e.cut, "sealed cut");
      BytesEqual(host.data(), Fixed, e.host, "cut on host");
    }
    if (extra) {
      Check(live.at(extra->device) == 128 && !extra->saved_bytes && !extra->position, "new allocation");
      BytesEqual(extra->device, 128, 255, "debug fill");
    }
  }
};

void Match(const Outcome& got, const Expected& e, Fixture* fixture) {
  if (got.status != e.reply.status) Mismatch("status expected " + e.reply.status + " got " + got.status);
  if (got.index != e.reply.index)
    Mismatch("index expected " + std::to_string(e.reply.index) + " got " + std::to_string(got.index));
  Check(got.cuts == e.reply.cuts, "prefill cuts");
  Check(int(live.size()) == e.allocations && !RecordedDeviceFailures(), "live HIP allocations");
  if (fixture) fixture->Verify(e);
}
}  // namespace

int main() {
  FatalScope scope(FatalMode::kThrow);
  std::unique_ptr<Fixture> fixture;
  std::string line, label;
  size_t traces = 0, states = 0;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    int step;
    Command c;
    if (!(in >> label >> step >> c.family >> c.op >> c.id >> c.arg)) return 2;
    where = label + ":" + std::to_string(step) + " " + c.op + " slot=" + std::to_string(c.id) +
            " arg=" + std::to_string(c.arg);
    auto expected = Parse(in);
    if (!step) {
      ++traces;
      fixture.reset();
      Check(live.empty(), "leak at trace end");
    }
    Outcome got;
    if (c.op == "begin") {
      Check(!fixture, "begin with live fixture");
      hip = {};
      fixture = std::make_unique<Fixture>(c.family);
      got = {"ready"};
    } else if (c.op == "release") {
      fixture.reset();
      got = {"released"};
    } else {
      Check(bool(fixture), "operation after destruction");
      got = fixture->Run(c);
    }
    Match(got, expected, fixture.get());
    ++states;
  }
  fixture.reset();
  Check(live.empty() && traces && std::cin.eof(), "final cleanup or input");
  std::cout << "PASS " << traces << " traces, " << states << " states, " << states - traces
            << " steps, " << live.size() << " live HIP allocations\n";
}
