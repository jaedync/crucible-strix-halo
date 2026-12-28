// Both controllers run the same inputs. The ITF state supplies expectations, never the next decision.
#include <engine/runtime/kv_segment_controller.h>
#include <tests/mock_qsa_kv_slab.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <set>
#include <sys/syscall.h>
#include <unistd.h>

// Like tests/formal/state-spill/syscall_gate.h:105-108. Only the controller thread sees the model clock.
// kv_segment_controller.h:528-530 and qwen4_kv_pool.h:935-937 read CLOCK_MONOTONIC on Linux.
static thread_local time_t seconds = 0;
extern "C" int clock_gettime(clockid_t id, timespec* ts) noexcept {
  if (id != CLOCK_MONOTONIC || seconds == 0) return int(::syscall(SYS_clock_gettime, id, ts));
  *ts = {seconds, 0};
  return 0;
}

namespace {
using namespace crucible;
using namespace crucible::nemochonk;
namespace fs = std::filesystem;
constexpr int kSlots = 3;
constexpr int kPage = 1024, kReserve = 4096;
constexpr int kCheckpoint = 64;
constexpr int kCold = -1, kExpired = -2, kSpill = -3, kLost = -4, kLapsed = -5, kStranded = -6;
constexpr int kIdle = 3, kAge = 2, kCooldown = 10;
std::string where;
struct Mismatch : std::runtime_error { using std::runtime_error::runtime_error; };

template<class T, class U>
void Eq(const char* field, T expected, U actual) {
  if (expected == actual) return;
  std::ostringstream out;
  out << field << ": expected " << expected << ", got " << actual;
  throw Mismatch(out.str());
}

// host_checkpoint_store.h:45-53. Only a guard stores an off-grid payload.
struct OffGrid {
  std::optional<PageKey> last_full_key;
  size_t charge = 0;
  CheckpointRecord record;
  size_t tokens = 0;
  size_t TokenCount() const { return tokens; }
  std::span<const int32_t> Suffix() const { return {}; }
};

// kv_segment_controller.h:100-111. The shared storage uses the same row and barrier checks as QSA.
struct Storage {
  MockQsaKvSlab& slab;
  bool TryAllocateSegment(uint32_t id) { return slab.TryAllocateKvSegment(id); }
  void FreeSegment(uint32_t id) { slab.FreeKvSegment(id); }
  void Synchronize() { slab.Synchronize(); }
  void CopyRelocatedPage(int32_t dst, int32_t src, int rows) { slab.CopyPageRows(dst, 0, src, 0, rows); }
  void RebindSequences(const KvPagePool& pool, std::span<const uint64_t> ids) {
    for (auto id : ids) slab.BindSlotPages(int(id) - 1, SequencePages(pool, id), false);
  }
  void ExtractKvPage(int32_t pid, uint8_t* dst) { slab.ExtractKvPage(pid, dst); }
  void RestoreKvPage(int32_t pid, const uint8_t* src) { slab.RestoreKvPage(pid, src); }
};
using Shared = KvSegmentController<Storage, FifoAdmissionController, OffGrid>;

// The host input uses the real meminfo and PSI parsers (kv_spill_io.h:253-267).
HostPressureSample Sample(const std::string& kind) {
  const bool low = kind == "deficit" || kind == "recover";
  const int kib = low ? 4 : kind == "atReserve" ? 5 : (kind == "near" || kind == "low") ? 8 : 9;
  auto mem = HostMemoryFromMeminfo("MemAvailable: " + std::to_string(kib) + " kB\nCmaFree: 1 kB\n");
  HostPressureSample s;
  s.valid = kind != "noHost" && mem.has_value();
  s.host_available_bytes = mem.value_or(0);
  std::string psi = kind == "low" ? "some avg10=9.00\n" : "some avg10=10.00\n";
  if (kind == "quiet") psi.clear();
  psi += kind == "full" ? "full avg10=10.00\n" : "full avg10=0.00\n";
  s.psi_some_avg10 = ParsePsiSomeAvg10(psi);
  s.psi_full_avg10 = ParsePsiFullAvg10(psi);
  if (kind != "missing") {
    s.gpu = GpuMemCounters{.gtt_used = uint64_t(kind == "gpu" ? 4 : 3) * kPage,
                           .gtt_total = 9 * kPage, .vram_used = kPage, .vram_total = 3 * kPage};
  }
  s.gpu_stale = kind == "stale";
  return s;
}

template<class Controller>
void Probe(Controller& c, const std::string& kind) {
  if (kind != "recover") return c.SetHostPressureOverrideForTest(Sample(kind));
  c.SetHostPressureOverrideForTest(std::nullopt);
  c.SetHostPressureProbeForTest([first = true]() mutable {
    return Sample(std::exchange(first, false) ? "recover" : "atReserve");
  });
}

template<class Config>
Config Options(uint32_t floor, const fs::path& disk) {
  Config c;
  if (!disk.empty()) c.state_dir = (disk / (std::is_same_v<Config, QsaKvPoolOptions> ? "qsa" : "shared")).string();
  c.pages_per_segment = 1;
  c.min_segments = floor;
  c.max_segments = kSlots;
  c.page_payload_bytes = kPage;
  c.reserve_bytes = kReserve;
  c.idle_shrink_seconds = kIdle;
  c.cold_max_idle_seconds = kAge;
  if constexpr (std::is_same_v<Config, QsaKvPoolOptions>) {
    c.max_slots = kSlots;
    c.page_budget_bytes = kPage;
    c.recurrent_checkpoint_bytes = kCheckpoint;
  } else {
    c.initial_segments = floor;
    c.max_active_sequences = kSlots;
  }
  return c;
}

bool Stored(const Shared& c, uint64_t cid) { return c.Checkpoints().FindGrid(cid) != nullptr; }
bool Stored(const QsaUnifiedKvController& c, uint64_t cid) { return c.ckpt_store_.contains(cid); }
size_t StoredCount(const Shared& c) { return c.Checkpoints().GridCount(); }
size_t StoredCount(const QsaUnifiedKvController& c) { return c.ckpt_store_.size(); }

struct Pair {
  MockQsaKvSlab a{kPage, kCheckpoint, kSlots}, b{kPage, kCheckpoint, kSlots};
  Shared shared;
  QsaUnifiedKvController qsa;
  std::set<int> tickets;

  explicit Pair(uint32_t floor = 1, const fs::path& disk = {})
      : shared(Storage{a}, Options<KvSegmentControllerConfig>(floor, disk), kCheckpoint, 0),
        qsa(b, Options<QsaKvPoolOptions>(floor, disk)) {
    a.ConfigureDynamic(1, floor, kSlots, kSlots);
    forBoth([](auto& c) {
      c.pressure_.StopGpuSampler();
      Probe(c, "quiet");
      Eq("initial growth", true, c.EnsurePagesOrExpand(kSlots - 1, 0));
    });
  }

  template<class F> void forBoth(F f) {
    f(shared);
    f(qsa);
  }

  void Open() {
    for (int slot = 0; slot < kSlots; ++slot) {
      const int id = slot + 1;
      const auto tokens = MakeTokens(100 * id, kKvPageTokens);
      Eq("open", true, shared.Pool().OpenSequence(id, kLocalTenant, tokens, {}, shared.NowClock(), id));
      a.BindSlotPages(slot, shared.PageSpan(id), false);
      Eq("QSA open", true, qsa.OpenRequest(id, slot, id, kLocalTenant, tokens, {}, "auto").ok);
      qsa.CanonicalizeCompleted(slot, tokens.size());
      a.StampPage(slot, uint8_t(id));
      b.StampPage(slot, uint8_t(id));
      // Like qwen4_kv_pool.h:556-575. Each page holds the only stored checkpoint of its conversation.
      auto& store = shared.Checkpoints();
      const auto cid = store.NextGridId();
      Eq("attach", true, shared.Pool().AttachGdpCheckpoint(id, 0, cid, kCheckpoint));
      Eq("store", true, store.StoreGrid(cid, std::vector<uint8_t>(kCheckpoint), shared.Pool().SequenceBlockNode(id, 0),
                                        tokens.size()));
      qsa.SaveRecurrentCheckpointAt(slot, tokens.size());
    }
  }

  void Close(int pid, bool cache) {
    // paged_kv_coordinator.h:282-288 with no queued admissions.
    forBoth([](auto& c) { Probe(c, "quiet"); });
    int id = 1;
    for (; id <= kSlots; ++id) {
      auto pages = shared.PageSpan(id);
      if (!pages.empty() && pages.front() == pid) break;
    }
    Eq("close", true, shared.Pool().ReleaseSequence(id, cache));
    shared.Checkpoints().ReclaimEvicted(shared.Pool());
    a.BindSlotPages(id - 1, {}, false);
    shared.SpillAfterRelease(true);
    shared.MaybeContractSegments();
    qsa.ReleaseSlot(id - 1, kKvPageTokens, cache);
  }

  void Tick(const std::string& kind) {
    forBoth([&](auto& c) { Probe(c, kind); c.TickMaintenance(); });
  }

  // The host drops the payload. The page keeps the checkpoint ID (qwen4_kv_pool.h:978-982).
  void Lose(int pid) {
    forBoth([&](auto& c) {
      auto& pool = c.Pool();
      const auto meta = pool.GetNodeGdpCheckpoint(pool.pages_.at(pid).tree_node);
      Eq("stored checkpoint", true, meta && Stored(c, meta->checkpoint_id));
      if constexpr (std::is_same_v<std::decay_t<decltype(c)>, Shared>) c.Checkpoints().EraseGrid(meta->checkpoint_id);
      else c.RemoveCheckpoint(meta->checkpoint_id);
    });
  }

  void Spill() {
    // Hold the real page ticket instead of starting a disk worker (kv_spill_policy.h:112-124).
    std::vector<int> pages;
    forBoth([&](auto& c) {
      const auto result = c.Pool().EvictOneColdLeaf(c.NowClock(), true);
      auto writes = c.Pool().DrainEnqueuedSpills();
      Eq("enqueued spills", size_t(1), writes.size());
      Eq("ticket address", result.page_id, writes.front().page_id);
      pages.push_back(result.page_id);
    });
    shared.Checkpoints().ReclaimEvicted(shared.Pool());
    qsa.ReclaimEvictedCheckpoints();
    Eq("same ticket", pages[0], pages[1]);
    Eq("new ticket", true, tickets.insert(pages[0]).second);
  }
  void Complete(bool ok) {
    Eq("one ticket", size_t(1), tickets.size());
    Complete(*tickets.begin(), ok);
  }
  void Complete(int ticket, bool ok) {
    Eq("live ticket", size_t(1), tickets.erase(ticket));
    const auto count = [ok](const KvPagePool& p) {
      return ok ? p.Stats().spills_completed : p.Stats().spills_failed;
    };
    const auto before = count(shared.Pool());
    Eq("same spill outcome count", before, count(qsa.Pool()));
    const CompletedSpill done{.page_id = ticket, .succeeded = ok};
    CompleteSpills(shared.Pool(), shared.Admission(), {done}, shared.NowClock());
    CompleteSpills(qsa.Pool(), *qsa.admission_, {done}, qsa.NowClock());
    forBoth([&](auto& c) {
      c.DrainSpillCompletions();
      Eq("spill outcome", before + 1, count(c.Pool()));
    });
  }
};

struct Leaf { int pid = 0, id = 0, age = 0; };
struct State {
  std::vector<int> pages;
  std::vector<Leaf> leaves;  // oldest use first
  std::string pending;
  bool arm = false, scanned = false;
  int psi = 0, idle = 0;
};

State ReadState(std::istream& in) {
  State s;
  int count = 0;
  if (!(in >> count) || count < 1 || count > kSlots) throw std::invalid_argument("segment count");
  s.pages.resize(count);
  for (int& page : s.pages) in >> page;
  if (!(in >> count) || count < 0 || count > kSlots) throw std::invalid_argument("leaf count");
  s.leaves.resize(count);
  for (Leaf& leaf : s.leaves) in >> leaf.pid >> leaf.id >> leaf.age;
  std::string extra;
  if (!(in >> s.pending >> s.arm >> s.psi >> s.idle >> s.scanned) || (in >> extra))
    throw std::invalid_argument("state fields");
  return s;
}

void CheckBytes(MockQsaKvSlab& device, int id, int pid) {
  const auto& data = device.ReadPage(pid);
  for (size_t i = 0; i < data.size(); ++i)
    Eq("relocated byte", int((id + i * 13) & 255), int(data[i]));
}

void CheckRows(MockQsaKvSlab& device, int id, int pid) {
  const auto& bound = device.BoundPages(id - 1);
  Eq("bound slot", true, !bound.empty());
  Eq("device page", pid, bound.front());
  CheckBytes(device, id, pid);
}

template<class Controller>
void CheckPages(Controller& c, MockQsaKvSlab& device, const State& s, double now) {
  auto& pool = c.Pool();
  size_t stored = 0;
  uint32_t expired = 0;
  for (int pid = 0; pid < int(s.pages.size()); ++pid) {
    const int owner = s.pages[pid];
    const auto want = owner > 0 ? PageState::Active : owner == 0 ? PageState::Free :
                      owner == kSpill ? PageState::Spilling : PageState::ColdCached;
    Eq("page state", int(want), int(pool.GetPageState(pid)));
    Eq("active refs", uint32_t(owner > 0), pool.GetPageActiveRef(pid));
    if (owner > 0) {
      auto span = SequencePages(pool, owner);
      Eq("page count", size_t(1), span.size());
      Eq("host page", pid, span.front());
      CheckRows(device, owner, pid);
    }
    if (owner == 0 || owner == kSpill) continue;
    const auto& page = pool.pages_.at(pid);
    const auto& node = pool.nodes_.at(page.tree_node);
    const bool has = node.gdp_checkpoint && Stored(c, node.gdp_checkpoint->checkpoint_id);
    stored += has;
    expired += page.expired;
    Eq("tree page", pid, node.page_id);
    Eq("expired", owner == kExpired || owner == kLapsed || owner == kStranded, page.expired);
    Eq("payload in the store", owner > 0 || owner == kCold || owner == kExpired, has);
    if (owner < 0) Eq("oldest use", owner == kStranded, node.last_use == 0);
  }
  Eq("expired pages", expired, pool.ExpiredColdPages());
  Eq("stored checkpoints", stored, StoredCount(c));

  // kv_page_pool.h:1112-1126. The list holds the cold leaves in the order in which the pool gives them up.
  Eq("protected leaves", size_t(0), pool.ProtectedLeafCount());
  Eq("cold leaves", s.leaves.size(), pool.ProbationLeafCount());
  auto at = pool.probation_leaves_.begin();
  for (const Leaf& leaf : s.leaves) {
    const auto& node = pool.nodes_.at(*at++);
    Eq("eviction order", leaf.pid, node.page_id);
    Eq("cold conversation", 100 * leaf.id, node.tokens.front());
    CheckBytes(device, leaf.id, leaf.pid);
    const auto& page = pool.pages_.at(leaf.pid);
    const int age = page.cold_since_s < 0 ? -1 : std::min(kAge, int(now - page.cold_since_s));
    if (s.pages[leaf.pid] == kStranded) Eq("scanned", true, age >= 0);
    else Eq("cold age", leaf.age, age);
  }
}

template<class Controller>
void Compare(Controller& c, MockQsaKvSlab& device, const State& s) {
  auto& pool = c.Pool();
  const auto count = uint32_t(s.pages.size());
  Eq("segments", count, pool.AllocatedSegments());
  Eq("device allocations", int(count), device.alloc_calls - device.free_calls);
  Eq("synchronizations", device.free_calls, device.sync_calls);
  Eq("free count", uint64_t(device.free_calls), pool.Stats().segment_shrinks);
  Eq("pending", s.pending != "none", pool.HasRetiringSegment());
  Eq("pressure bit", s.arm, c.retiring_from_pressure_);
  if (pool.HasRetiringSegment()) {
    Eq("retiring id", count - 1, *pool.RetiringSegmentId());
    Eq("pinned", false, pool.CanFinalizeRetiringSegment());
    Eq("growth frozen", false, pool.CanExpandSegment());
  }
  const double now = c.ElapsedSeconds();
  Eq("PSI age", double(s.psi), std::min(double(kCooldown), now - c.last_psi_shrink_s_));
  Eq("idle age", double(s.idle), std::min(double(kIdle), now - c.last_high_usage_s_));
  Eq("scan", s.scanned, now == pool.last_expire_scan_s_);
  Eq("checkpoint scan", s.scanned, now == pool.last_stranded_scan_s_);
  CheckPages(c, device, s, now);
  for (int id = 1; id <= kSlots; ++id) {
    const bool active = std::find(s.pages.begin(), s.pages.end(), id) != s.pages.end();
    Eq("sequence", active, pool.HasSequence(id));
    if (!active) Eq("slot clear", true, device.BoundPages(id - 1).empty());
  }
  pool.CheckInvariants();
}

// kv_pool_release.h:21-37. Compare the whole reply, including the clamp and cold evictions.
std::string Reply(uint32_t target, uint32_t floor, uint32_t before, uint32_t left, uint32_t evicted) {
  std::ostringstream s;
  s << R"({"object":"crucible.kv_pool.release","schema_version":1,"supported":true,"target_segments":)"
    << std::max(target, floor) << R"(,"allocated_segments":)" << left << R"(,"min_segments":)" << floor
    << R"(,"released_segments":)" << before - left << R"(,"released_bytes":)" << (before - left) * kPage
    << R"(,"evicted_pages":)" << evicted << '}';
  return s.str();
}

void Apply(Pair& rig, const std::string& action, std::istringstream& input) {
  int arg = 0;
  if (action == "advance") {
    input >> arg;
    seconds += arg;
  } else if (action == "tick") {
    std::string kind;
    input >> kind;
    rig.Tick(kind);
  } else if (action == "closePage") {
    bool keep = false;
    input >> arg >> keep;
    rig.Close(arg, keep);
  } else if (action == "spill") {
    rig.Spill();
  } else if (action == "complete") {
    bool ok = false;
    input >> arg >> ok;
    rig.Complete(arg, ok);
  } else if (action == "loseCheckpoint") {
    input >> arg;
    rig.Lose(arg);
  } else if (action == "expand") {
    rig.forBoth([](auto& c) {
      Probe(c, "quiet");
      Eq("expand", true, c.EnsurePagesOrExpand(c.Pool().AllocatableFreePages(), 0));
    });
  } else if (action != "init") {
    throw std::invalid_argument("unknown action");
  }
}

void Replay() {
  int steps = 0, runs = 0;
  std::unique_ptr<Pair> pair;
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    std::string label, action;
    int step = 0;
    if (!(in >> label >> step >> action)) throw std::invalid_argument("step header");
    where = label + ":" + std::to_string(step) + " " + action;
    if (action == "init") {
      pair = std::make_unique<Pair>();
      pair->Open();
      ++runs;
    } else {
      ++steps;
    }
    if (!pair) throw std::invalid_argument("missing init");
    uint32_t target = 0;
    if (action == "release") in >> target;
    else Apply(*pair, action, in);
    const State expected = ReadState(in);
    if (action == "release") pair->forBoth([&](auto& c) {
      const auto& pool = c.Pool();
      const auto cold = std::count_if(expected.pages.begin(), expected.pages.end(), [](int v) {
        return v < 0 && v != kSpill;
      });
      auto reply = Reply(target, 1, pool.AllocatedSegments(), expected.pages.size(), pool.Counts().cold_cached_pages - cold);
      Eq("release reply", reply, c.ReleaseSegmentsJson(target));
    });
    where += " shared";
    Compare(pair->shared, pair->a, expected);
    where += " / QSA";
    Compare(pair->qsa, pair->b, expected);
  }
  if (!std::cin.eof() || !steps) throw std::invalid_argument("incomplete replay input");
  std::cout << runs << " traces, " << steps << " steps on each controller\n";
}

#include "guards.h"
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    // Keep clock values positive. The test uses the same epoch in the two controllers.
    seconds = 1000000;
    Guards(argv[1]);
    Replay();
    return 0;
  } catch (const Mismatch& error) {
    std::cerr << "MISMATCH " << where << ": " << error.what() << '\n';
    return 42;
  } catch (const std::exception& error) {
    std::cerr << "ERROR " << where << ": " << error.what() << '\n';
    return 2;
  }
}
