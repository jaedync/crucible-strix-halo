// Conformance replay driver for conv-cache-disk-stage against unmodified
// engine/serve/batch_conversation_cache.h and engine/serve/batch_state_disk.h.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// CPU-only pinned-host stubs for StateDisk / SnapshotBytes (same pattern as tests/batch_state_disk_test.cpp).
static std::mutex g_pinned_mutex;
static std::map<uintptr_t, size_t> g_pinned;
template <class T>
int hipHostMalloc(T** out, size_t n) {
  std::lock_guard lock(g_pinned_mutex);
  *out = static_cast<T*>(std::malloc(n ? n : 1));
  if (!*out) return 1;
  g_pinned[uintptr_t(*out)] = n;
  return 0;
}
int hipHostFree(void* p) {
  std::lock_guard lock(g_pinned_mutex);
  if (g_pinned.erase(uintptr_t(p)) != 1) std::abort();
  std::free(p);
  return 0;
}
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) {
  std::memcpy(out, in, n);
  return 0;
}
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) do { if ((expr) != 0) std::abort(); } while (0)
#define HIP_OK_CLEANUP(expr) HIP_OK(expr)

#include <engine/runtime/rope_policy.h>
#include <engine/serve/batch_conversation_cache.h>
#include <engine/serve/batch_state_disk.h>

using namespace crucible;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kUnit = uint64_t(1) << 30;  // 1 GiB
static_assert(kDefaultHostReserve == 8 * kUnit);
static_assert(kStageKeepFree == 10 * kUnit);
static_assert(kStageCap == 16 * kUnit);
static_assert(kSpillSlack == 2 * kUnit);
static_assert(kDirectMargin == (uint64_t(1088) << 20));

static std::string g_where;
static fs::path g_scratch_root;

[[noreturn]] void Mismatch(const std::string& msg) {
  std::cerr << "MISMATCH " << g_where << ": " << msg << '\n';
  std::exit(42);
}

void Check(bool ok, const std::string& msg) {
  if (!ok) Mismatch(msg);
}

std::string Unescape(const std::string& tok) { return tok == "-" ? "" : tok; }

// Canonical key table matching convCacheDiskStage.qnt keyLen / keyTenant / tokenPrefix.
std::vector<int> KeyTokens(int k) {
  auto iota_from = [](int first, size_t count) {
    std::vector<int> v(count);
    std::iota(v.begin(), v.end(), first);
    return v;
  };
  switch (k) {
    case 0: return iota_from(1, 8);
    case 1: return iota_from(1, 16);
    case 2: return iota_from(1, 21);
    case 3: {
      auto v = iota_from(1, 8);
      auto tail = iota_from(201, 8);
      v.insert(v.end(), tail.begin(), tail.end());
      return v;
    }
    case 4: return iota_from(301, 16);
    case 5: return iota_from(1, 16);
    case 6: return iota_from(1, 21);
    case 7: return iota_from(401, 16);
    case 8: return iota_from(1, 24);
    default: Mismatch("unknown key id " + std::to_string(k));
  }
}

std::vector<int> PromptForKey(int k) {
  // For Capture/Find, provide a prompt at least 1 token longer than the key.
  auto ids = KeyTokens(k);
  ids.push_back(9000 + k);
  return ids;
}

ConversationPolicy KeyPolicy(int k) {
  ConversationPolicy p;
  p.prefill_rows = 8;
  if (k == 5) {
    p.tenant.fill(0);
    p.tenant[0] = 1;
  } else if (k == 6) {
    p.tenant = RopeTenant(kLocalTenant, RopeMode::Yarn2);
  }
  return p;
}

// Physical host-RAM tracker with RAII shared-chunk handles mirroring SnapshotBytes::OwnBytes(kept).
struct RamTracker {
  uint64_t avail = 0;
  std::map<int, std::weak_ptr<const struct ChunkHandle>> live_chunks;
};

struct ChunkHandle {
  int id = 0;
  size_t bytes = 0;
  RamTracker* ram = nullptr;
  ChunkHandle(int id_, size_t bytes_, RamTracker* ram_) : id(id_), bytes(bytes_), ram(ram_) {}
  ChunkHandle(const ChunkHandle&) = delete;
  ChunkHandle& operator=(const ChunkHandle&) = delete;
  ~ChunkHandle() {
    if (ram) ram->avail += bytes;
  }
};

struct ChunkBytes {
  std::vector<std::shared_ptr<const ChunkHandle>> chunks;
  size_t size() const {
    size_t total = 0;
    for (const auto& c : chunks) total += c->bytes;
    return total;
  }
  size_t OwnBytes(std::span<const void* const> kept = {}) const {
    size_t own = 0;
    for (const auto& c : chunks) {
      if (c.use_count() > 1) continue;
      if (std::find(kept.begin(), kept.end(), static_cast<const void*>(c.get())) != kept.end()) continue;
      own += c->bytes;
    }
    return own;
  }
};

struct ChunkSnapshot {
  std::vector<int> hist;
  ConversationResume resume;
  ChunkBytes bytes;
};

struct Ledger : SnapshotMemoryLedger {
  size_t allocated = 0, released = 0;
  void Update(SnapshotMemoryAction action, size_t bytes) noexcept override {
    if (action == SnapshotMemoryAction::Allocate) allocated += bytes;
    else released += bytes;
  }
};

// Real StateDisk / BatchDiskTier snapshot type (matching tests/batch_state_disk_test.cpp).
struct DiskSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};

std::shared_ptr<const DiskSnapshot> MakeDiskSnapshot(std::span<const int> hist, bool tail, size_t boundary) {
  auto s = std::make_shared<DiskSnapshot>();
  s->hist.assign(hist.begin(), hist.end());
  s->resume.length = hist.size();
  s->resume.prompt_only = !tail;
  s->resume.prompt_boundary = tail ? 0 : boundary;
  s->bytes = SnapshotBytes(3000 + hist.size());
  s->bytes.ForEachPiece(0, s->bytes.size(), [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t((at + i + hist.size()) & 0xff);
  });
  return s;
}

struct ExpEntry {
  int key = 0, bytes = 0;
  bool shared = false, promptOnly = false, speculative = false, confirmed = false;
  bool proven = false, superseded = false, stale = false, haveCarry = false;
};
struct ExpQueue { int key = 0, bytes = 0; };
struct ExpStaged { int key = 0, bytes = 0; bool allocated = false, ready = false; };
struct ExpTaken { int key = 0, tag = 0; };

struct Expected {
  std::string status;
  int valOut = 0;
  int avail = 0, ledgerNet = 0, evictions = 0, supEvictions = 0, spilledCount = 0;
  std::string lastRefusal, lastStageState, lastStageReason, lastWaitCause, lastReadRoom;
  int lastDirectRoom = 0, lastFoundKey = -1, directSaveCalls = 0;
  std::string directLastResult;
  std::vector<ExpEntry> entries;
  std::vector<ExpQueue> queue;
  std::vector<ExpStaged> staged;
  std::set<int> onDisk;
  std::vector<ExpTaken> taken;
  bool compatOk = true, compatFits = true;
  std::string compatWord, compatWaitCause;
  std::vector<int> frontiers;
  std::vector<bool> frontierShared, frontierSpec;
};

Expected ParseExpected(std::istream& in) {
  Expected e;
  in >> e.status >> e.valOut >> e.avail >> e.ledgerNet >> e.evictions >> e.supEvictions >> e.spilledCount
     >> e.lastRefusal >> e.lastStageState >> e.lastStageReason >> e.lastWaitCause >> e.lastReadRoom
     >> e.lastDirectRoom >> e.lastFoundKey >> e.directSaveCalls >> e.directLastResult;
  e.lastRefusal = Unescape(e.lastRefusal);
  e.lastStageState = Unescape(e.lastStageState);
  e.lastStageReason = Unescape(e.lastStageReason);
  e.lastWaitCause = Unescape(e.lastWaitCause);
  e.lastReadRoom = Unescape(e.lastReadRoom);
  e.directLastResult = Unescape(e.directLastResult);
  size_t n = 0;
  in >> n;
  e.entries.resize(n);
  for (auto& x : e.entries) {
    int sh, po, sp, cf, pr, su, st, hc;
    in >> x.key >> x.bytes >> sh >> po >> sp >> cf >> pr >> su >> st >> hc;
    x.shared = sh != 0; x.promptOnly = po != 0; x.speculative = sp != 0; x.confirmed = cf != 0;
    x.proven = pr != 0; x.superseded = su != 0; x.stale = st != 0; x.haveCarry = hc != 0;
  }
  in >> n;
  e.queue.resize(n);
  for (auto& q : e.queue) in >> q.key >> q.bytes;
  in >> n;
  e.staged.resize(n);
  for (auto& r : e.staged) {
    int al, rd;
    in >> r.key >> r.bytes >> al >> rd;
    r.allocated = al != 0; r.ready = rd != 0;
  }
  in >> n;
  for (size_t i = 0; i < n; ++i) { int k; in >> k; e.onDisk.insert(k); }
  in >> n;
  e.taken.resize(n);
  for (auto& t : e.taken) in >> t.key >> t.tag;
  int ok, fits;
  in >> ok >> e.compatWord >> fits >> e.compatWaitCause >> n;
  e.compatOk = ok != 0;
  e.compatFits = fits != 0;
  e.compatWord = Unescape(e.compatWord);
  e.compatWaitCause = Unescape(e.compatWaitCause);
  e.frontiers.resize(n);
  e.frontierShared.resize(n);
  e.frontierSpec.resize(n);
  for (size_t i = 0; i < n; ++i) {
    int sh, sp;
    in >> e.frontiers[i] >> sh >> sp;
    e.frontierShared[i] = sh != 0;
    e.frontierSpec[i] = sp != 0;
  }
  std::string extra;
  if (!in || (in >> extra)) throw std::runtime_error("malformed expected trace line");
  return e;
}

struct QueuedItem {
  int key = 0;
  size_t bytes = 0;
  std::shared_ptr<const BatchConversationCache<ChunkSnapshot>::Entry> keep;
  std::shared_ptr<const ChunkSnapshot> direct_snap;
};

struct StagedItem {
  int key = 0;
  size_t bytes = 0;
  bool allocated = false;
  bool ready = false;
  std::optional<BatchDiskTier<DiskSnapshot>::Ready> disk_ready;
};

struct Fixture {
  std::string family;
  RamTracker ram;
  std::shared_ptr<Ledger> ledger;
  std::unique_ptr<BatchConversationCache<ChunkSnapshot>> cache;
  double now_s = 0.0;
  bool spill_accept = true;
  bool disk_keeps_foreign = false;
  int spilled_count = 0;
  std::vector<QueuedItem> writer_queue;
  std::vector<StagedItem> staged_reads;
  std::set<int> on_disk;
  std::shared_ptr<const ChunkSnapshot> pd_lease;
  BatchReadQueue read_queue;
  double queue_now = 0.0;

  // Real BatchDiskTier for "handoff" family (backed by real StateDisk on scratch dir).
  fs::path tier_dir;
  std::unique_ptr<BatchDiskTier<DiskSnapshot>> disk_tier;
  std::unique_ptr<BatchDiskTier<DiskSnapshot>> daily_tier;
  std::shared_ptr<std::promise<void>> write_gate_promise;
  std::shared_future<void> write_gate_future;
  std::atomic<int> write_gate_waiting{0};
  std::atomic<bool> write_gate_hold{false};
  std::shared_ptr<std::promise<void>> read_gate_promise;
  std::shared_future<void> read_gate_future;
  std::atomic<int> read_gate_waiting{0};
  std::atomic<bool> read_gate_hold{false};
  int direct_save_calls = 0;
  std::string direct_last_result;
  std::string last_stage_state = "none";
  std::string last_stage_reason;
  std::string last_wait_cause = "none";
  std::string last_read_room;
  int last_direct_room = 0;
  int last_found_key = -1;
  bool compat_ok = true;
  bool compat_fits = true;
  std::string compat_word;
  std::string compat_wait_cause = "none";
  std::vector<CacheFrontier> last_frontiers;

  ~Fixture() {
    ReleaseWriteGate();
    ReleaseReadGate();
    disk_tier.reset();
    daily_tier.reset();
    for (const auto& q : writer_queue) {
      if (q.direct_snap) ledger->Update(SnapshotMemoryAction::Free, q.bytes);
    }
    writer_queue.clear();
    staged_reads.clear();
    pd_lease.reset();
    cache.reset();
    if (!tier_dir.empty()) {
      std::error_code ec;
      fs::remove_all(tier_dir, ec);
    }
    Check(ledger->allocated == ledger->released, "SnapshotMemoryLedger leak on destruction");
  }

  void ReleaseWriteGate() {
    write_gate_hold.store(false);
    if (write_gate_promise) {
      try { write_gate_promise->set_value(); } catch (const std::future_error&) {}
      write_gate_promise.reset();
    }
  }

  void ReleaseReadGate() {
    read_gate_hold.store(false);
    if (read_gate_promise) {
      try { read_gate_promise->set_value(); } catch (const std::future_error&) {}
      read_gate_promise.reset();
    }
  }

  void ArmWriteGate() {
    write_gate_promise = std::make_shared<std::promise<void>>();
    write_gate_future = write_gate_promise->get_future().share();
    write_gate_waiting.store(0);
    write_gate_hold.store(true);
  }

  void ArmReadGate() {
    read_gate_promise = std::make_shared<std::promise<void>>();
    read_gate_future = read_gate_promise->get_future().share();
    read_gate_waiting.store(0);
    read_gate_hold.store(true);
  }

  uint64_t StagedTotal() const {
    uint64_t total = 0;
    for (const auto& r : staged_reads) total += r.bytes;
    return total;
  }
  uint64_t UnallocTotal() const {
    uint64_t total = 0;
    for (const auto& r : staged_reads) if (!r.allocated) total += r.bytes;
    return total;
  }
  uint64_t QueuedTotal() const {
    uint64_t total = 0;
    for (const auto& q : writer_queue) total += q.bytes;
    return total;
  }

  static int KeyOfTokens(std::span<const int> key, const ConversationPolicy& policy) {
    for (int k = 0; k <= 8; ++k) {
      if (KeyPolicy(k) == policy && std::ranges::equal(KeyTokens(k), key)) return k;
    }
    Mismatch("unknown key/policy in callback");
  }

  explicit Fixture(const std::string& fam, uint64_t trace_seq) : family(fam), ledger(std::make_shared<Ledger>()) {
    size_t budget_u = 4, live = 1;
    uint64_t reserve_u = 8, floor_u = 10;
    int slack_u = 2;
    uint64_t margin_u = 1;
    bool probation = false, spill = true;
    uint64_t ram_u = 15;
    double idle_s = 0.0;

    if (fam == "budget") {
      budget_u = 4; live = 1; reserve_u = 8; floor_u = 10; slack_u = 2; margin_u = 1;
      probation = false; spill = true; ram_u = 18;
    } else if (fam == "retention") {
      budget_u = 2; live = 1; reserve_u = 8; floor_u = 0; slack_u = -1; margin_u = 0;
      probation = true; spill = true; ram_u = 24; idle_s = 10.0;
    } else if (fam == "compat") {
      budget_u = 6; live = 2; reserve_u = 8; floor_u = 0; slack_u = -1; margin_u = 0;
      probation = false; spill = false; ram_u = 24;
    } else if (fam == "stage") {
      budget_u = 6; live = 1; reserve_u = 8; floor_u = 10; slack_u = 2; margin_u = 1;
      probation = true; spill = true; ram_u = 14;
      on_disk = {3, 4, 5};
    } else if (fam == "handoff") {
      budget_u = 4; live = 1; reserve_u = 8; floor_u = 10; slack_u = 2; margin_u = 1;
      probation = false; spill = true; ram_u = 16;
    } else {
      Mismatch("unknown family " + fam);
    }

    ram.avail = ram_u * kUnit;
    cache = std::make_unique<BatchConversationCache<ChunkSnapshot>>(
        budget_u * kUnit, ledger, live, reserve_u * kUnit, probation, idle_s);
    cache->SetClock([this] { return now_s; });
    if (floor_u > 0) cache->SetHostFloor(floor_u * kUnit);
    if (slack_u >= 0) cache->SetSpillSlack(uint64_t(slack_u) * kUnit);
    if (margin_u > 0) cache->SetDirectMargin(margin_u * kUnit);
    cache->SetOutside([this] { return size_t(StagedTotal()); });
    cache->SetQueued([this] { return size_t(cache->Reading() ? 0 : QueuedTotal()); });
    cache->SetDiskKeeps([this](std::span<const int> key, const ConversationPolicy& policy) {
      return disk_keeps_foreign && KeyOfTokens(key, policy) == 4;
    });
    if (spill) {
      cache->SetSpill([this](std::span<const int> key, const ConversationPolicy& policy,
                             const std::shared_ptr<const BatchConversationCache<ChunkSnapshot>::Entry>& entry,
                             int tier, uint64_t room) {
        Check(tier >= 2, "superseded or copy victim reached spill hook");
        const int k = KeyOfTokens(key, policy);
        if (!DiskKeepsRope(policy)) return false;
        // Single-subtraction contract (H1): callers subtract UnallocatedReadBytes once at admission,
        // so BatchDiskTier::Spill does not subtract it a second time.
        const uint64_t disk_room = room;
        if (!spill_accept || entry->memory->bytes > disk_room) return false;
        writer_queue.push_back({k, entry->memory->bytes, entry, {}});
        ++spilled_count;
        return true;
      });
    }

    if (fam == "handoff") {
      tier_dir = g_scratch_root / ("handoff_" + std::to_string(trace_seq));
      fs::create_directories(tier_dir);
      fs::permissions(tier_dir, fs::perms::owner_all);
      auto make_opts = [&](const std::string& sub, uint64_t write_per_day) {
        StateDiskOptions opts;
        opts.root = tier_dir / sub;
        opts.identity = std::string(64, 'a');
        opts.directory = std::string(16, 'a') + "-" + std::string(16, 'a') + "-" + std::string(16, 'a');
        opts.min_tokens = 16;
        opts.free_reserve = uint64_t(1) << 20;
        opts.write_per_day = write_per_day;
        opts.log = [](const std::string&) {};
        opts.free_space = [] { return uint64_t(1) << 40; };
        return opts;
      };
      auto opts = make_opts("main", kUnlimitedWriteBytes);
      opts.before_write = [this] {
        if (write_gate_hold.load()) {
          ++write_gate_waiting;
          write_gate_future.wait();
        }
      };
      opts.before_read = [this] {
        if (read_gate_hold.load()) {
          ++read_gate_waiting;
          read_gate_future.wait();
        }
      };
      disk_tier = std::make_unique<BatchDiskTier<DiskSnapshot>>(std::move(opts), false);
      Check(disk_tier->Enabled(), "BatchDiskTier failed to enable");
      auto d_opts = make_opts("daily", 100);  // smaller than any snapshot -> always OverDailyBudget
      daily_tier = std::make_unique<BatchDiskTier<DiskSnapshot>>(std::move(d_opts), false);
      Check(daily_tier->Enabled(), "daily BatchDiskTier failed to enable");
    }
  }

  std::shared_ptr<const ChunkHandle> GetOrAllocChunk(int cid) {
    if (auto existing = ram.live_chunks[cid].lock()) return existing;
    auto h = std::make_shared<ChunkHandle>(cid, kUnit, &ram);
    ram.avail -= kUnit;
    ram.live_chunks[cid] = h;
    return h;
  }

  std::shared_ptr<const ChunkSnapshot> MakeChunkSnapshot(int k, size_t n_units, bool prompt_only,
                                                         bool shared_base, bool have_carry,
                                                         const std::shared_ptr<const ChunkSnapshot>& base_snap) {
    auto s = std::make_shared<ChunkSnapshot>();
    s->hist = KeyTokens(k);
    s->resume.length = s->hist.size();
    s->resume.prompt_only = prompt_only;
    s->resume.prompt_boundary = prompt_only ? (k == 8 ? 0 : s->hist.size() + 1) : 0;
    if (have_carry) {
      s->resume.have_carry = true;
      s->resume.mpos = int(s->hist.size()) - 1;
    }
    if (n_units == 1) {
      s->bytes.chunks.push_back(GetOrAllocChunk(k * 10 + 1));
    } else if (k == 2 && shared_base) {
      if (base_snap && !base_snap->bytes.chunks.empty()) {
        s->bytes.chunks.push_back(base_snap->bytes.chunks[0]);  // share real chunk 10 handle!
      } else {
        s->bytes.chunks.push_back(GetOrAllocChunk(10));
      }
      s->bytes.chunks.push_back(GetOrAllocChunk(21));
    } else {
      s->bytes.chunks.push_back(GetOrAllocChunk(k * 10));
      s->bytes.chunks.push_back(GetOrAllocChunk(k * 10 + 1));
    }
    return s;
  }

  std::pair<std::string, int> DoSave(int k, int a, int b) {
    const bool shared = (a == 1);
    const bool prompt_only = (a == 0 || a == 1 || a == 2 || a == 8);
    const bool spec = (a == 2 || a == 3 || a == 5);
    const bool resident = (a == 5);
    const bool shared_base = (a == 6 || a == 7);
    const bool oom = (a == 7);
    const bool carry = (a == 8);
    const size_t n_units = (family == "retention" || family == "compat") ? 1 : 2;
    const size_t bytes = n_units * kUnit;
    const uint64_t raw_avail = (b >= 0) ? uint64_t(b) * kUnit : ram.avail;
    const uint64_t available = SaveHostAvailable(raw_avail, UnallocTotal());

    // Look up base snapshot for SharedSave (k == 2 sharing chunk 10 with k == 1).
    SharedSave share;
    std::shared_ptr<const ChunkSnapshot> base_snap;
    if (shared_base && k == 2 && n_units == 2) {
      cache->ForEachEntry([&](std::span<const int> key, const ConversationPolicy& pol,
                              const auto& entry, bool) {
        if (KeyOfTokens(key, pol) == 1) base_snap = entry->snapshot;
      });
      share.host_bytes = 1 * kUnit;
      if (base_snap && !base_snap->bytes.chunks.empty()) {
        share.kept.push_back(base_snap->bytes.chunks[0].get());
      }
    }

    auto create = [&]() -> std::shared_ptr<const ChunkSnapshot> {
      if (oom) throw std::bad_alloc();
      return MakeChunkSnapshot(k, n_units, prompt_only, shared_base, carry, base_snap);
    };

    const auto policy = KeyPolicy(k);
    bool saved = false;
    if (prompt_only) {
      const auto prompt = PromptForKey(k);
      const CacheFrontier frontier{KeyTokens(k).size(), shared ? CacheRetention::Shared : CacheRetention::Session, spec};
      saved = cache->Capture(prompt, policy, frontier, bytes, available, create, prompt, share);
    } else {
      const auto hist = KeyTokens(k);
      saved = cache->CaptureTail(hist, policy, bytes, available, create, !spec, false, resident, hist, share);
    }
    if (saved) return {"saved", 1};
    if (oom && std::string_view(cache->LastRefusal()) == "memory") return {"oom", 0};
    return {"refused", 0};
  }

  std::pair<std::string, int> DoFind(int k, int a, int b) {
    const bool want_tail = (a == 1);
    const bool req_carry = (b == 1);
    const auto prompt = KeyTokens(k);
    const auto policy = KeyPolicy(k);
    std::shared_ptr<const BatchConversationCache<ChunkSnapshot>::Entry> hit;
    if (want_tail) {
      hit = cache->FindTail(prompt, policy);
    } else {
      hit = cache->Find(prompt, policy, prompt.size(), prompt.size(), 8, req_carry);
    }
    if (!hit) {
      last_found_key = -1;
      return {"miss", -1};
    }
    last_found_key = KeyOfTokens(hit->snapshot->hist, policy);
    return {"hit", last_found_key};
  }

  std::pair<std::string, int> DoStageRead(int k, int pos, int flags) {
    const auto policy = KeyPolicy(k);
    if (!DiskKeepsRope(policy)) {
      last_stage_state = "none";
      last_stage_reason = "rope";
      last_wait_cause = StageWaitCause({StageState::None, 0, "rope"});
      last_read_room.clear();
      if (disk_tier) {
        const auto prompt = PromptForKey(k);
        const DiskQuery dq{prompt, policy, prompt.size(), prompt.size(), 8, true};
        const auto st = disk_tier->Stage(dq, 0, UINT64_MAX);
        Check(st.state == StageState::None && st.reason == "rope", "BatchDiskTier YaRN Stage refusal");
      }
      return {"rope", 0};
    }
    for (const auto& r : staged_reads) {
      if (r.key == k) {
        last_stage_state = r.ready ? "ready" : "reading";
        last_stage_reason = r.ready ? "" : "start";
        last_wait_cause = StageWaitCause({r.ready ? StageState::Ready : StageState::Reading,
                                          KeyTokens(k).size(), last_stage_reason});
        last_read_room.clear();
        if (disk_tier && r.ready) {
          const auto prompt = PromptForKey(k);
          const DiskQuery dq{prompt, policy, prompt.size(), prompt.size(), 8, true};
          const auto st = disk_tier->Stage(dq, 0, UINT64_MAX);
          Check(st.state == StageState::Ready && st.tokens == KeyTokens(k).size(), "poll ready stays ready");
        }
        return {last_stage_state, int(r.bytes / kUnit)};
      }
    }
    for (const auto& q : writer_queue) {
      if (q.key == k) {
        last_stage_state = "reading";
        last_stage_reason = "writing";
        last_wait_cause = StageWaitCause({StageState::Reading, KeyTokens(k).size(), "writing"});
        last_read_room.clear();
        if (disk_tier) {
          const auto prompt = PromptForKey(k);
          const DiskQuery dq{prompt, policy, prompt.size(), prompt.size(), 8, true};
          const auto st = disk_tier->Stage(dq, 0, UINT64_MAX);
          Check(st.state == StageState::Reading && st.reason == "writing" && st.tokens == KeyTokens(k).size(),
                "BatchDiskTier StageWith writing status");
          Check(std::string(StageWaitCause(st)) == "writer", "StageWaitCause writing");
        }
        return {"writing", k};
      }
    }
    if (!on_disk.contains(k)) {
      last_stage_state = "none";
      last_stage_reason = "nostate";
      last_wait_cause = StageWaitCause({StageState::None, 0, "nostate"});
      last_read_room.clear();
      return {"nostate", 0};
    }

    const bool in_slot = (flags == 1);
    spill_accept = (flags < 2);
    const bool ra_disk = (flags == 3);
    const size_t payload = 2 * kUnit;
    const auto reader_tokens = KeyTokens(k);

    const auto behind = [&](std::span<const int> point, const ConversationPolicy& pol) {
      return read_queue.MayTakeFor(point, pol.tenant, reader_tokens, policy.tenant, size_t(pos), in_slot, 16);
    };
    const auto taken = [&](std::span<const int> point, const ConversationPolicy& pol, size_t, bool spilled) {
      const int pk = KeyOfTokens(point, pol);
      const bool out = spilled || (ra_disk && on_disk.contains(pk));
      if (out) read_queue.Took(point, pol.tenant);
      return out;
    };

    // Exact production wiring from engine/serve/batch_prefix_disk.h:61-95.
    const bool room_ok = cache->MakeRoom(payload, StageMakeRoomAvailable(ram.avail, QueuedTotal(), UnallocTotal()),
                                         behind, taken, kStageKeepFree, CacheRetention::Session);
    spill_accept = true;
    if (!room_ok) {
      const std::string_view ref = cache->LastRefusal();
      last_stage_state = "none";
      last_stage_reason = (ref == "host") ? "room" : std::string(ref);
      last_wait_cause = StageWaitCause({StageState::None, KeyTokens(k).size(), last_stage_reason});
      last_read_room.clear();
      return {"refused", 0};
    }

    const uint64_t expected_keep = std::max(cache->HostReserve(), kStageKeepFree);
    const uint64_t expected_eff = ram.avail > UnallocTotal() ? ram.avail - UnallocTotal() : 0;
    const uint64_t expected_room =
        std::min(kStageCap, StagedTotal() + (expected_eff > expected_keep ? expected_eff - expected_keep : 0));
    Check(StageRoom(StagedTotal(), ram.avail, cache->HostReserve(), UnallocTotal()) == expected_room,
          "StageRoom unallocated accounting mismatch");

    const auto step = ReadRoom(StagedTotal(), ram.avail, cache->HostReserve(),
                               UnallocTotal(), QueuedTotal(), payload);
    if (step == ReadRoomStep::Start) {
      last_stage_state = "reading";
      last_stage_reason = "start";
      last_wait_cause = StageWaitCause({StageState::Reading, KeyTokens(k).size(), "start"});
      last_read_room = "start";
      StagedItem si{k, payload, false, false, std::nullopt};
      if (disk_tier) {
        ArmReadGate();
        const auto prompt = PromptForKey(k);
        const DiskQuery dq{prompt, policy, prompt.size(), prompt.size(), 8, true};
        const auto st = disk_tier->StageWith(dq, 0, [&](const StateMeta&) {
          return StageAdmit{UINT64_MAX};
        });
        Check(st.state == StageState::Reading && st.reason == "start", "BatchDiskTier Stage start");
        while (read_gate_waiting.load() == 0) std::this_thread::yield();
        Check(disk_tier->Disk().UnallocatedReadBytes() > 0, "StateDisk UnallocatedReadBytes > 0 while gated");
      }
      staged_reads.push_back(std::move(si));
      return {"start", 2};
    }
    if (step == ReadRoomStep::Wait) {
      last_stage_state = "reading";
      last_stage_reason = "freeing";
      last_wait_cause = StageWaitCause({StageState::Reading, KeyTokens(k).size(), "freeing"});
      last_read_room = "wait";
      return {"wait", 2};
    }
    last_stage_state = "none";
    last_stage_reason = "room";
    last_wait_cause = StageWaitCause({StageState::None, KeyTokens(k).size(), "room"});
    last_read_room = "refuse";
    return {"room", 0};
  }

  std::pair<std::string, int> DoDirectSpill(int k, int a, int b) {
    const std::string refused = (a == 0) ? "protected" : (a == 1) ? "policy" : (a == 2) ? "resident" : "host";
    const size_t need_u = (b == 1) ? 12 : 2;
    const bool daily_over = (b == 2);
    const bool queue_full = (b == 3);
    const uint64_t dr = cache->DirectRoom(ram.avail);
    last_direct_room = int(dr / kUnit);

    const auto key = KeyTokens(k);
    const auto policy = KeyPolicy(k);
    const bool is_tail = (k == 2 || k == 6);
    int saves = 0;

    // Run real BatchDiskTier::SpillDirect!
    BatchDiskTier<DiskSnapshot>* target = daily_over ? daily_tier.get() : disk_tier.get();
    if (queue_full) {
      // Populate queue_bytes = 1 on a disposable sub-tier to exercise real StateDisk::QueueFull ("busy").
      StateDiskOptions qopts;
      qopts.root = tier_dir / ("qfull_" + std::to_string(direct_save_calls + 100));
      qopts.identity = std::string(64, 'b');
      qopts.directory = std::string(16, 'b') + "-" + std::string(16, 'b') + "-" + std::string(16, 'b');
      qopts.min_tokens = 16;
      qopts.queue_bytes = 1;
      qopts.free_reserve = uint64_t(1) << 20;
      qopts.log = [](const std::string&) {};
      qopts.free_space = [] { return uint64_t(1) << 40; };
      std::promise<void> rel;
      std::shared_future<void> f = rel.get_future().share();
      std::atomic<int> w{0};
      qopts.before_write = [&] { ++w; f.wait(); };
      BatchDiskTier<DiskSnapshot> qtier(std::move(qopts), false);
      const auto s1 = MakeDiskSnapshot(KeyTokens(4), false, 39);
      const auto s2 = MakeDiskSnapshot(KeyTokens(7), false, 39);
      Check(qtier.Disk().Spill(s1->hist, KeyPolicy(4), false, false, false, s1, *s1).empty(), "seed qfull 1");
      while (w.load() == 0) std::this_thread::yield();
      Check(qtier.Disk().Spill(s2->hist, KeyPolicy(7), false, false, false, s2, *s2).empty(), "seed qfull 2");
      const std::string res = qtier.SpillDirect(
          key, policy, false, refused, 3030, need_u * kUnit, dr,
          [&] { ++saves; return MakeDiskSnapshot(key, is_tail, 39); });
      rel.set_value();
      Check(qtier.Drain(60), "drain qfull");
      direct_last_result = res;
      Check(saves == 0, "SpillDirect busy called save()");
      return {res.empty() ? "ignored" : res, saves};
    }

    if (target == disk_tier.get() && !write_gate_hold.load() &&
        BatchDiskTier<DiskSnapshot>::DirectRefusal(refused) &&
        DiskKeepsRope(policy) && key.size() >= 16 && !on_disk.contains(k) &&
        writer_queue.empty() && need_u * kUnit <= dr) {
      ArmWriteGate();
    }

    const std::string res = target->SpillDirect(
        key, policy, false, refused, 3030, need_u * kUnit, dr,
        [&] {
          ++saves;
          return MakeDiskSnapshot(key, is_tail, 39);
        });
    direct_last_result = res;
    if (res == "queued") {
      while (write_gate_waiting.load() == 0) std::this_thread::yield();
      // Mirror physical RAM & ledger accounting for the queued direct spill.
      auto snap = MakeChunkSnapshot(k, need_u, !is_tail, false, false, nullptr);
      ledger->Update(SnapshotMemoryAction::Allocate, need_u * kUnit);
      writer_queue.push_back({k, need_u * kUnit, {}, std::move(snap)});
      direct_save_calls += saves;
    } else {
      Check(saves == 0, "refused SpillDirect called save()");
      if (target == disk_tier.get() && writer_queue.empty()) ReleaseWriteGate();
    }
    return {res.empty() ? "ignored" : res, saves};
  }

  std::pair<std::string, int> DoCompat(const std::string& op, int a) {
    if (op == "frontiers") {
      const size_t len = (a == 0) ? 25 : (a == 4) ? 7 : 40;
      const size_t bnd = (a == 0) ? 22 : (a == 3) ? 0 : (a == 4) ? 6 : (a == 5) ? 12 : 39;
      const size_t sh = (a == 1) ? 20 : (a == 2) ? 35 : (a == 5) ? 30 : 0;
      last_frontiers = BatchCacheFrontiers(len, bnd, 8, sh);
      return {"ok", int(last_frontiers.size())};
    }
    if (op == "compat_rule") {
      const bool prompt_only = (a != 1 && a != 7 && a != 8);
      const size_t res_len = (a == 2) ? 0 : (a == 3) ? 48 : (a == 5) ? 12 : (a == 7 || a == 8) ? 21 : 16;
      const size_t len = (a == 8) ? 21 : 40;
      const size_t bnd = (a == 4) ? 12 : 39;
      const size_t warm = (a == 4) ? 8 : 40;
      const int rows = (a == 0) ? 0 : 8;
      const bool replay = (a == 7 || a == 8);
      ConversationResume resume;
      resume.length = res_len;
      resume.prompt_only = prompt_only;
      resume.prompt_boundary = prompt_only ? bnd : 0;
      compat_ok = BatchCacheConsumerCompatible(resume, len, bnd, warm, rows);
      compat_word = BatchCacheRejectWord(resume, len, bnd, warm, rows);
      Check(compat_ok == compat_word.empty(), "BatchCacheConsumerCompatible != BatchCacheRejectWord");
      // Also check SlotFrontierFits agreement and warmup_start enforcement for prompt-only profiles.
      if (prompt_only && rows > 0) {
        const bool slot_fits = SlotFrontierFits(res_len, bnd, len, bnd, warm, rows);
        Check(slot_fits == compat_ok, "SlotFrontierFits disagrees with BatchCacheConsumerCompatible");
        if (compat_ok && res_len > 1) {
          Check(!BatchCacheConsumerCompatible(resume, len, bnd, res_len - 1, rows),
                "BatchCacheConsumerCompatible ignored warmup_start");
          Check(std::string_view(BatchCacheRejectWord(resume, len, bnd, res_len - 1, rows)) == "above_limit",
                "BatchCacheRejectWord ignored warmup_start");
        }
      }
      StateMeta meta;
      meta.key.resize(res_len, 1);
      meta.resume = resume;
      std::vector<int> qkey(len, 1);
      DiskQuery dq{qkey, KeyPolicy(1), bnd, warm, rows, replay};
      compat_fits = DiskStateFits(meta, dq);
      return {compat_word.empty() ? "ok" : compat_word, compat_fits ? 1 : 0};
    }
    if (op == "mtp_rule") {
      ConversationResume resume;
      resume.length = 16;
      resume.prompt_only = true;
      resume.prompt_boundary = 39;
      resume.mpos = (a == 0) ? 0 : (a == 1 || a == 4) ? 15 : 4;
      resume.have_carry = (a == 1 || a == 3 || a == 4);
      if (a == 4) resume.pending_tokens.push_back(42);
      const bool valid = BatchCacheMtpState(resume);
      // Verify Capture itself accepts valid and throws runtime_error on invalid MTP state!
      BatchConversationCache<ChunkSnapshot> probe(4 * kUnit, {}, 1, 0, false);
      const auto prompt = PromptForKey(1);
      bool accepted = false;
      try {
        accepted = probe.Capture(prompt, KeyPolicy(1), {16, CacheRetention::Session}, kUnit, 10 * kUnit, [&] {
          auto s = std::make_shared<ChunkSnapshot>();
          s->hist = KeyTokens(1);
          s->resume = resume;
          return std::shared_ptr<const ChunkSnapshot>(s);
        });
      } catch (const std::runtime_error&) {
        accepted = false;
      }
      Check(accepted == valid, "Capture MTP enforcement disagrees with BatchCacheMtpState");
      if (a == 0) {
        Check(probe.Find(prompt, KeyPolicy(1), prompt.size(), prompt.size(), 8, false) != nullptr,
              "Find without require_mtp_carry missed carryless entry");
        Check(probe.Find(prompt, KeyPolicy(1), prompt.size(), prompt.size(), 8, true) == nullptr,
              "Find with require_mtp_carry accepted carryless entry");
      }
      return {accepted ? "ok" : "fault", valid ? 1 : 0};
    }
    if (op == "wait_cause") {
      const StageState st = (a <= 2) ? StageState::Reading
                          : (a == 3) ? StageState::Ready
                          : (a == 4) ? StageState::Failed
                                     : StageState::None;
      const std::string rsn = (a == 0) ? "writing"
                            : (a == 1) ? "freeing"
                            : (a == 2) ? "start"
                            : (a == 5) ? "busy"
                            : (a == 6) ? "room"
                            : (a == 7) ? "protected"
                            : (a == 8) ? "spill"
                                       : "floor";
      const char* wc = StageWaitCause({st, 16, rsn});
      last_stage_state = StageName(st);
      last_stage_reason = rsn;
      last_wait_cause = wc;
      compat_word = rsn;
      compat_wait_cause = wc;
      return {wc, 0};
    }
    if (op == "oversized_check") {
      // Exercise real BatchConversationCache::MakeRoom oversized vs two-normal vs writer-queue rules.
      const auto make_s = [](int k, bool prompt) {
        auto s = std::make_shared<ChunkSnapshot>();
        s->hist = KeyTokens(k);
        s->resume.length = s->hist.size();
        s->resume.prompt_only = prompt;
        s->resume.prompt_boundary = prompt ? 39 : 0;
        return std::shared_ptr<const ChunkSnapshot>(s);
      };
      if (a == 0) {
        // Shared (1 GiB) + Session tail (2 GiB) under budget 4 GiB (room=3 GiB). Oversized read 4 GiB > room.
        BatchConversationCache<ChunkSnapshot> c(4 * kUnit, {}, 2, 8 * kUnit, false);
        Check(c.Capture(PromptForKey(0), KeyPolicy(0), {8, CacheRetention::Shared}, 1 * kUnit, 20 * kUnit,
                        [&] { return make_s(0, true); }), "seed shared");
        Check(c.CaptureTail(KeyTokens(2), KeyPolicy(2), 2 * kUnit, 20 * kUnit,
                            [&] { return make_s(2, false); }), "seed tail");
        // Tight host RAM (8 + 2 = 10 GiB): evicts Session tail (2 GiB), keeps Shared (1 GiB), succeeds!
        const bool ok = c.MakeRoom(4 * kUnit, 10 * kUnit);
        Check(ok && c.Bytes() == 1 * kUnit && c.Find(PromptForKey(0), KeyPolicy(0), 39, 40, 8),
              "oversized MakeRoom keeps Shared and evicts Session");
        return {"ok", 1};
      }
      if (a == 1) {
        // Budget 4 GiB, protected entry 2 GiB, staged 2 GiB -> second normal read 2 GiB MUST refuse "protected".
        BatchConversationCache<ChunkSnapshot> c(4 * kUnit, {}, 2, 0, false);
        size_t st = 0;
        c.SetOutside([&] { return st; });
        Check(c.Capture(PromptForKey(1), KeyPolicy(1), {16, CacheRetention::Session}, 2 * kUnit, 20 * kUnit,
                        [&] { return make_s(1, true); }), "seed protected");
        st = 2 * kUnit;
        const bool ok = c.MakeRoom(2 * kUnit, 20 * kUnit, [](std::span<const int>, const ConversationPolicy&) { return false; });
        Check(!ok && std::string_view(c.LastRefusal()) == "protected", "two normal reads must enforce budget");
        return {"protected", 0};
      }
      // a == 2: writer queue 6 GiB (> budget 4 GiB) must NOT disable budget enforcement for normal read 2 GiB!
      BatchConversationCache<ChunkSnapshot> c(4 * kUnit, {}, 2, 0, false);
      size_t q = 0;
      c.SetQueued([&] { return q; });
      Check(c.Capture(PromptForKey(1), KeyPolicy(1), {16, CacheRetention::Session}, 2 * kUnit, 20 * kUnit,
                      [&] { return make_s(1, true); }), "seed protected q");
      q = 6 * kUnit;
      const bool ok = c.MakeRoom(2 * kUnit, 20 * kUnit, [](std::span<const int>, const ConversationPolicy&) { return false; });
      Check(!ok && std::string_view(c.LastRefusal()) == "protected", "writer queue must not bypass budget");
      // Also check UINT64_MAX available does not wrap refusal classification.
      Check(!c.MakeRoom(3 * kUnit, UINT64_MAX, [](std::span<const int>, const ConversationPolicy&) { return false; }) &&
            std::string_view(c.LastRefusal()) == "protected", "UINT64_MAX refusal");
      return {"protected", 0};
    }
    Mismatch("unknown compat op " + op);
  }

  std::pair<std::string, int> Run(const std::string& op, int k, int a, int b) {
    if (op == "save") return DoSave(k, a, b);
    if (op == "find") return DoFind(k, a, b);
    if (op == "touch") {
      cache->Touch(PromptForKey(k), KeyPolicy(k));
      return {"ok", 0};
    }
    if (op == "set_resident") {
      cache->SetResident(0, KeyTokens(k), 0, KeyPolicy(k));
      return {"ok", k};
    }
    if (op == "clear_resident") {
      cache->ClearResident(0);
      return {"ok", 0};
    }
    if (op == "hold") {
      cache->Hold(KeyTokens(k), KeyPolicy(k).tenant);
      return {"ok", k};
    }
    if (op == "unhold") {
      cache->Hold();
      return {"ok", 0};
    }
    if (op == "keep_in_slot") {
      cache->KeepInSlot(KeyTokens(k), KeyPolicy(k), a == 1);
      return {"ok", 0};
    }
    if (op == "tick_stale") {
      now_s += 15.0;
      return {"ok", 0};
    }
    if (op == "disk_keeps") {
      disk_keeps_foreign = (a == 1);
      return {"ok", a};
    }
    if (op == "pd_lease") {
      pd_lease = cache->FindLongestPrefix(KeyTokens(k), KeyPolicy(k), KeyTokens(k).size());
      return pd_lease ? std::pair<std::string, int>{"leased", k} : std::pair<std::string, int>{"miss", 0};
    }
    if (op == "pd_release") {
      pd_lease.reset();
      return {"ok", 0};
    }
    if (op == "direct_room") {
      const uint64_t dr = cache->DirectRoom(ram.avail);
      last_direct_room = int(dr / kUnit);
      return {"ok", last_direct_room};
    }
    if (op == "writer_finish") {
      if (writer_queue.empty()) return {"empty", 0};
      QueuedItem done = std::move(writer_queue.front());
      writer_queue.erase(writer_queue.begin());
      if (done.direct_snap) {
        ReleaseWriteGate();
        if (disk_tier) {
          Check(disk_tier->Drain(60), "BatchDiskTier Drain failed");
          Check(disk_tier->Disk().Present(KeyTokens(done.key), KeyPolicy(done.key), false),
                "StateDisk Present after Drain");
          Check(disk_tier->Skip(KeyTokens(done.key), KeyPolicy(done.key), 3030) == "present",
                "BatchDiskTier Skip present");
          Check(disk_tier->Skip(KeyTokens(6), KeyPolicy(6), 3030) == "rope", "BatchDiskTier Skip rope");
          Check(daily_tier->Skip(KeyTokens(done.key), KeyPolicy(done.key), 3030) == "daily",
                "BatchDiskTier Skip daily");
        }
        done.direct_snap.reset();
        ledger->Update(SnapshotMemoryAction::Free, done.bytes);
      } else {
        // Release memory FIRST (state_disk_io.h:59), then mark durable.
        done.keep.reset();
      }
      on_disk.insert(done.key);
      return {"written", done.key};
    }
    if (op == "queue_saw") {
      if (b == 1) queue_now += BatchReadQueue::kWaitSeconds + 1.0;
      read_queue.Saw(KeyTokens(k), KeyPolicy(k).tenant, size_t(a), queue_now);
      return {"ok", int(read_queue.Waiting())};
    }
    if (op == "stage_read") return DoStageRead(k, a, b);
    if (op == "makeroom_nospill") {
      // Verify Finding 3 fix on real BatchConversationCache::MakeRoom with spill_ unset!
      writer_queue.clear();
      staged_reads.clear();
      on_disk.clear();
      spilled_count = 0;
      last_stage_state = "none";
      last_stage_reason.clear();
      last_wait_cause = "none";
      last_read_room.clear();
      last_direct_room = 0;
      last_found_key = -1;
      pd_lease.reset();
      cache.reset();
      Check(ledger->allocated == ledger->released, "clean reset before makeroom_nospill");
      ram.avail = 20 * kUnit;
      cache = std::make_unique<BatchConversationCache<ChunkSnapshot>>(4 * kUnit, ledger, 2, 0, false);
      const auto cap_one = [&](int key_id) {
        Check(cache->Capture(PromptForKey(key_id), KeyPolicy(key_id), {16, CacheRetention::Session}, 2 * kUnit, ram.avail,
                             [&] { return MakeChunkSnapshot(key_id, 2, true, false, false, nullptr); },
                             {}, {}, true),
              "seed makeroom_nospill");
      };
      cap_one(1);
      cap_one(3);
      int evicted_cb_calls = 0;
      const auto only_3 = [&](std::span<const int> key, const ConversationPolicy&) {
        return std::ranges::equal(key, KeyTokens(3));
      };
      const auto reject = [&](std::span<const int>, const ConversationPolicy&, size_t, bool) {
        ++evicted_cb_calls;
        return false;
      };
      const bool ok = cache->MakeRoom(2 * kUnit, ram.avail, only_3, reject);
      Check(!ok && std::string_view(cache->LastRefusal()) == "spill" && evicted_cb_calls == 1 &&
                cache->Find(PromptForKey(3), KeyPolicy(3), 39, 40, 8) != nullptr,
            "Finding 3 fix mismatch");
      return {ok ? "ok" : std::string(cache->LastRefusal()), int(cache->Status().entries)};
    }
    if (op == "reader_alloc") {
      for (auto& r : staged_reads) {
        if (r.key == k && !r.allocated) {
          r.allocated = true;
          ram.avail -= r.bytes;
          if (disk_tier) ReleaseReadGate();
          return {"allocated", int(r.bytes / kUnit)};
        }
      }
      return {"none", 0};
    }
    if (op == "reader_finish") {
      for (auto it = staged_reads.begin(); it != staged_reads.end(); ++it) {
        if (it->key == k && !it->ready) {
          if (a == 1 && it->allocated) {
            it->ready = true;
            if (disk_tier) {
              const auto prompt = PromptForKey(k);
              const DiskQuery dq{prompt, KeyPolicy(k), prompt.size(), prompt.size(), 8, true};
              for (int tries = 0; tries < 2000; ++tries) {
                const auto st = disk_tier->Stage(dq, 0, UINT64_MAX);
                if (st.state == StageState::Ready) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
              }
              Check(disk_tier->Peek(dq) == KeyTokens(k).size(), "BatchDiskTier Peek ready");
            }
            last_stage_state = "ready";
            last_stage_reason.clear();
            last_wait_cause = StageWaitCause({StageState::Ready, KeyTokens(k).size(), ""});
            return {"ready", int(it->bytes / kUnit)};
          }
          const size_t refund = it->allocated ? it->bytes : 0;
          ram.avail += refund;
          staged_reads.erase(it);
          last_stage_state = "failed";
          last_stage_reason = "io";
          last_wait_cause = StageWaitCause({StageState::Failed, KeyTokens(k).size(), "io"});
          return {"failed", int(refund / kUnit)};
        }
      }
      return {"none", 0};
    }
    if (op == "consume_read") {
      for (auto it = staged_reads.begin(); it != staged_reads.end(); ++it) {
        if (it->key == k && it->ready) {
          if (disk_tier) {
            const auto prompt = PromptForKey(k);
            const DiskQuery dq{prompt, KeyPolicy(k), prompt.size(), prompt.size(), 8, true};
            auto ready = disk_tier->Take(dq, 0);
            Check(ready.snapshot && ready.meta.key.size() == KeyTokens(k).size(), "BatchDiskTier Take");
            disk_tier->Consume(ready);
            Check(disk_tier->Disk().StagedBytes() == 0, "BatchDiskTier Consume freed StagedBytes");
          }
          ram.avail += it->bytes;
          staged_reads.erase(it);
          const uint64_t tag = read_queue.Restored(KeyTokens(k), KeyPolicy(k).tenant);
          return {"consumed", int(tag)};
        }
      }
      return {"none", 0};
    }
    if (op == "direct_spill") return DoDirectSpill(k, a, b);
    if (op == "stage_room_probe") {
      const uint64_t sr = StageRoom(uint64_t(a) * kUnit, uint64_t(k) * kUnit, kDefaultHostReserve, 0);
      const auto rr = ReadRoom(uint64_t(a) * kUnit, uint64_t(k) * kUnit, kDefaultHostReserve, 0,
                               uint64_t(b) * kUnit, 2 * kUnit);
      last_read_room = (rr == ReadRoomStep::Start) ? "start" : (rr == ReadRoomStep::Wait) ? "wait" : "refuse";
      return {last_read_room, int(sr / kUnit)};
    }
    return DoCompat(op, a);
  }

  void Verify(const Expected& e, const std::string& op, const std::pair<std::string, int>& got) {
    if (got.first != e.status) Mismatch("status expected " + e.status + " got " + got.first);
    if (op != "touch" && got.second != e.valOut) {
      Mismatch("valOut expected " + std::to_string(e.valOut) + " got " + std::to_string(got.second));
    }
    Check(ram.avail == uint64_t(e.avail) * kUnit,
          "avail expected " + std::to_string(e.avail) + " got " + std::to_string(ram.avail / kUnit));
    Check(ledger->allocated - ledger->released == size_t(e.ledgerNet) * kUnit,
          "ledgerNet expected " + std::to_string(e.ledgerNet) + " got " +
          std::to_string((ledger->allocated - ledger->released) / kUnit));
    if (op != "makeroom_nospill") {
      Check(cache->Evictions() == size_t(e.evictions),
            "evictions expected " + std::to_string(e.evictions) + " got " + std::to_string(cache->Evictions()));
      Check(cache->SupersededEvictions() == size_t(e.supEvictions),
            "supersededEvictions expected " + std::to_string(e.supEvictions) + " got " +
            std::to_string(cache->SupersededEvictions()));
    }
    Check(spilled_count == e.spilledCount,
          "spilledCount expected " + std::to_string(e.spilledCount) + " got " + std::to_string(spilled_count));

    // Verify cache entries, bytes, retention, superseded, and proven flags!
    size_t exp_bytes = 0;
    for (const auto& ee : e.entries) exp_bytes += size_t(ee.bytes) * kUnit;
    Check(cache->Bytes() == exp_bytes,
          "cache.Bytes expected " + std::to_string(exp_bytes / kUnit) + " got " + std::to_string(cache->Bytes() / kUnit));
    Check(cache->Status().entries == e.entries.size(),
          "cache.Entries expected " + std::to_string(e.entries.size()) + " got " +
          std::to_string(cache->Status().entries));

    std::map<int, std::tuple<bool, bool, bool>> actual;
    cache->ForEachEntry([&](std::span<const int> key, const ConversationPolicy& pol,
                            const auto& entry, bool superseded) {
      const int k = KeyOfTokens(key, pol);
      actual[k] = {entry->retention == CacheRetention::Shared, superseded, entry->snapshot->resume.have_carry};
    });
    for (const auto& ee : e.entries) {
      auto it = actual.find(ee.key);
      Check(it != actual.end(), "missing expected cache key " + std::to_string(ee.key));
      const auto [sh, sup, hc] = it->second;
      Check(sh == ee.shared, "retention mismatch for key " + std::to_string(ee.key));
      Check(sup == ee.superseded, "superseded mismatch for key " + std::to_string(ee.key));
      Check(hc == ee.haveCarry, "haveCarry mismatch for key " + std::to_string(ee.key));
      Check(cache->Proven(KeyTokens(ee.key), KeyPolicy(ee.key)) == ee.proven,
            "proven mismatch for key " + std::to_string(ee.key));
    }

    // Verify LastRefusal on refusal transitions.
    if (got.first == "refused" || got.first == "oom") {
      Check(std::string_view(cache->LastRefusal()) == e.lastRefusal,
            "LastRefusal expected " + e.lastRefusal + " got " + cache->LastRefusal());
    }

    // Verify writer queue & staged reads & onDisk.
    Check(writer_queue.size() == e.queue.size(), "writer_queue size");
    for (size_t i = 0; i < e.queue.size(); ++i) {
      Check(writer_queue[i].key == e.queue[i].key && writer_queue[i].bytes == size_t(e.queue[i].bytes) * kUnit,
            "writer_queue element mismatch");
    }
    Check(staged_reads.size() == e.staged.size(), "staged_reads size");
    for (size_t i = 0; i < e.staged.size(); ++i) {
      Check(staged_reads[i].key == e.staged[i].key && staged_reads[i].bytes == size_t(e.staged[i].bytes) * kUnit &&
            staged_reads[i].allocated == e.staged[i].allocated && staged_reads[i].ready == e.staged[i].ready,
            "staged_reads element mismatch");
    }
    Check(on_disk == e.onDisk, "onDisk mismatch");

    // Verify stage & direct & compat observables.
    Check(last_stage_state == e.lastStageState, "lastStageState");
    Check(last_stage_reason == e.lastStageReason, "lastStageReason");
    Check(last_wait_cause == e.lastWaitCause, "lastWaitCause");
    Check(last_read_room == e.lastReadRoom, "lastReadRoom");
    Check(last_direct_room == e.lastDirectRoom, "lastDirectRoom");
    Check(last_found_key == e.lastFoundKey, "lastFoundKey");
    Check(direct_save_calls == e.directSaveCalls, "directSaveCalls");
    Check(direct_last_result == e.directLastResult, "directLastResult");
    if (op == "compat_rule") {
      Check(compat_ok == e.compatOk && compat_word == e.compatWord && compat_fits == e.compatFits,
            "compat_rule mismatch");
    }
    if (op == "frontiers") {
      Check(last_frontiers.size() == e.frontiers.size(), "frontiers count");
      for (size_t i = 0; i < e.frontiers.size(); ++i) {
        Check(int(last_frontiers[i].position) == e.frontiers[i] &&
              (last_frontiers[i].retention == CacheRetention::Shared) == e.frontierShared[i] &&
              last_frontiers[i].speculative == e.frontierSpec[i],
              "frontier entry mismatch");
      }
    }
    if (op == "wait_cause") {
      Check(compat_wait_cause == e.compatWaitCause, "wait_cause mismatch");
    }
    for (const auto& t : e.taken) {
      Check(read_queue.TagOf(KeyTokens(t.key), KeyPolicy(t.key).tenant) == uint64_t(t.tag),
            "BatchReadQueue TagOf mismatch");
      // CRU-H4: verify distinct tenant with identical prefix tokens never observes this tag.
      if (t.key == 1) {
        Check(read_queue.TagOf(KeyTokens(5), KeyPolicy(5).tenant) == 0,
              "BatchReadQueue TagOf leaked across tenants");
        Check(read_queue.Missed(KeyTokens(5), KeyPolicy(5).tenant) == std::make_pair(uint64_t(0), size_t(0)),
              "BatchReadQueue Missed erased other tenant tag");
        Check(read_queue.TagOf(KeyTokens(t.key), KeyPolicy(t.key).tenant) == uint64_t(t.tag),
              "BatchReadQueue tag lost after other tenant Missed");
      }
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: replay_driver <scratch_dir>\n";
    return 2;
  }
  g_scratch_root = fs::path(argv[1]);
  fs::create_directories(g_scratch_root);
  fs::permissions(g_scratch_root, fs::perms::owner_all);

  std::unique_ptr<Fixture> fixture;
  std::string line, label;
  uint64_t traces = 0, states = 0;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    int step = 0, k = 0, a = 0, b = 0;
    std::string family, op;
    if (!(in >> label >> step >> family >> op >> k >> a >> b)) return 2;
    g_where = label + ":" + std::to_string(step) + " [" + family + "] " + op +
              "(k=" + std::to_string(k) + ",a=" + std::to_string(a) + ",b=" + std::to_string(b) + ")";
    const Expected expected = ParseExpected(in);
    if (step == 0) {
      ++traces;
      fixture.reset();
      Check(g_pinned.empty(), "pinned host leak between traces");
    }
    std::pair<std::string, int> got;
    if (op == "begin") {
      fixture = std::make_unique<Fixture>(family, traces);
      got = {"ready", 0};
    } else if (op == "release") {
      fixture.reset();
      fixture = std::make_unique<Fixture>(family, traces * 100 + uint64_t(step));
      got = {"released", 0};
    } else {
      Check(bool(fixture), "op without fixture");
      got = fixture->Run(op, k, a, b);
    }
    fixture->Verify(expected, op, got);
    ++states;
  }
  fixture.reset();
  Check(g_pinned.empty() && traces > 0 && std::cin.eof(), "final cleanup check");
  std::cout << "PASS " << traces << " traces, " << states << " states, " << (states - traces)
            << " steps, 0 leaked allocations\n";
  return 0;
}
