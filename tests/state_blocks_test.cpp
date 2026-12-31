// Block storage of the NVMe tier: the block plan, the formats, the
// SHA-256 path, and the store (shared blocks, references, eviction, crash states, damage, pins, prune, limits).
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <vector>

std::mutex pinned_mutex;
std::map<uintptr_t, size_t> pinned;
template<class T> int hipHostMalloc(T** out, size_t n) {
  std::lock_guard lock(pinned_mutex);
  *out = static_cast<T*>(std::aligned_alloc(4096, (n + 4095) / 4096 * 4096));
  pinned[uintptr_t(*out)] = n;
  return 0;
}
int hipHostFree(void* p) {
  std::lock_guard lock(pinned_mutex);
  assert(pinned.erase(uintptr_t(p)) == 1);
  std::free(p);
  return 0;
}
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) { std::memcpy(out, in, n); return 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)  // the destructor form (engine/gfx1151/common.h)
#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/state_disk.h"
#include "../engine/runtime/lazy_snapshot.h"
#include "support/disk_test_dir.h"
#include <atomic>
#include <barrier>
#include <chrono>
#include <fstream>
#include <future>
#include <thread>

#include <sys/syscall.h>

// A slow disk: each fsync of this process takes this much longer.
std::atomic<int> sync_delay_ms{0};
// The sync of the shared ledger that fails, counted down from this number (0: none).
std::atomic<int> ledger_sync_fault{0};
std::function<void()> on_busy_lock;  // runs one time, after the next flock that another holder refuses
extern "C" int flock(int fd, int operation) noexcept {
  const int result = int(::syscall(SYS_flock, fd, operation));
  const int saved = errno;
  if (result != 0 && on_busy_lock) std::exchange(on_busy_lock, nullptr)();
  errno = saved;
  return result;
}
extern "C" int fsync(int fd) {
  if (const int delay = sync_delay_ms.load()) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  if (ledger_sync_fault.load() > 0) {
    std::error_code error;
    const auto name = std::filesystem::read_symlink("/proc/self/fd/" + std::to_string(fd), error).filename().string();
    if (name.starts_with("write-ledger") && ledger_sync_fault.fetch_sub(1) == 1) {
      errno = EIO;
      return -1;
    }
  }
  return int(::syscall(SYS_fsync, fd));
}

using namespace crucible;
namespace fs = std::filesystem;

struct TestSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};
using Disk = StateDisk<TestSnapshot>;
using Layout = std::vector<std::pair<int, int>>;

// Every log line of every disk in this test: the pattern check runs at the end (no token, no tenant byte).
struct Logs {
  std::mutex mutex;
  std::vector<std::string> lines;
  std::function<void(const std::string&)> Sink() {
    return [this](const std::string& line) { std::lock_guard lock(mutex); lines.push_back(line); };
  }
  bool Has(const std::string& text) {
    std::lock_guard lock(mutex);
    for (const auto& line : lines) if (line.find(text) != std::string::npos) return true;
    return false;
  }
} logs;

fs::path Root() {
  static const fs::path root = [] {
    const DiskTestDir dir = PickDiskTestDir("state_blocks_test");
    assert(dir.direct);  // the O_DIRECT path, as state_disk_test
    fs::create_directories(dir.path / "home");
    ::setenv("HOME", (dir.path / "home").c_str(), 1);
    return dir.path / "home";
  }();
  return root;
}

// The test geometry: a fixed-size head, a full layer, a compact layer and the MTP layer, then the stacks.
constexpr uint64_t kHead = 4096 + 100, kTail = 777;
constexpr size_t kRows = 128;  // the block rows of these tests (the engine uses kStateBlockRows)
const Layout kLayout = {{3, 0}, {7, kQsaRawSlots}, {kLayers, 0}};

std::string DirName(char id) {
  const std::string group(16, "0123456789abcdef"[id % 16]);
  return group + "-" + group + "-" + group;
}
StateDiskOptions Options(char id, const std::string& name) {
  StateDiskOptions options;
  options.root = Root() / ".cache" / name;
  options.identity = std::string(64, id);
  options.directory = DirName(id);
  options.min_tokens = 4;
  options.free_reserve = uint64_t(64) << 20;  // the default 16 GiB would make the tests depend on the free space of the host disk
  options.io_threads = 3;
  options.log = logs.Sink();
  options.block_rows = kRows;
  options.block_head_bytes = kHead;
  options.block_tail_bytes = kTail;
  options.verify_digest = true;
  // The tier logic is under test, not the host disk: a fixed 1 TiB of free space, whatever the real filesystem holds.
  // A test of the reserve or the full path sets its own free_space after this.
  options.free_space = [] { return uint64_t(1) << 40; };
  options.nvme_temp_celsius = [] { return std::optional<int>{40}; };
  return options;
}
ConversationPolicy Policy(const StateTenant& tenant = kLocalTenant) {
  ConversationPolicy policy;
  policy.prefill_rows = 16;
  policy.tenant = tenant;
  return policy;
}
std::vector<int> Tokens(size_t n, int salt = 0) {
  std::vector<int> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = int(i * 7 + salt) % 1000;
  return ids;
}
auto Any = [](const StateMeta&) { return true; };

uint64_t SpanBytes(const Layout& layout, size_t rows, size_t mpos, int kvl = 0) {
  uint64_t bytes = 0;
  for (const auto& [layer, slots] : layout)
    for (const auto& span : QsaSnapshotSpans(kvl, slots, layer == kLayers ? mpos : rows)) bytes += span.bytes;
  return bytes;
}
SnapshotGeometry Geometry(const TestSnapshot& s, uint64_t head = kHead, uint64_t tail = kTail) {
  SnapshotGeometry g;
  g.layout = s.qsa_layout;
  g.rows = s.hist.size();
  g.mpos = size_t(std::max(s.resume.mpos, 0));
  g.head = head;
  g.tail = tail;
  g.total = s.bytes.size();
  return g;
}

// The byte of block `index` of `lane` at stream position `at`. Equal functions give equal blocks in two states.
using Fill = std::function<uint8_t(int lane, uint64_t index, uint64_t at)>;
// Not periodic in the stream position: a gather that moves a range gives other bytes.
uint8_t BlockByte(int lane, uint64_t index, uint64_t at) {
  return uint8_t((uint32_t(at) * 0x9E3779B1u) >> 24) + uint8_t(index * 13 + lane * 29 + 1);
}

void SetStream(SnapshotBytes& bytes, std::span<const StreamRange> ranges, const std::function<uint8_t(uint64_t)>& f) {
  ForEachStreamPiece(ranges, 0, RangeBytes(ranges), [&](uint64_t offset, uint64_t at, uint64_t count) {
    bytes.ForEachPiece(size_t(offset), size_t(count), [&](const SnapshotChunk& chunk, size_t inside, size_t n, size_t done) {
      for (size_t i = 0; i < n; ++i) chunk.host[inside + i] = f(at + done + i);
    });
  });
}
// Without `fill`, the block bytes depend on the first token: the turns of one session share their blocks, and
// unrelated sessions (Tokens with another salt) do not.
std::shared_ptr<TestSnapshot> Make(const std::vector<int>& hist, size_t mpos, uint8_t seed, Fill fill = nullptr,
                                   const Layout& layout = kLayout) {
  if (!fill) {
    const uint8_t session = uint8_t(hist[0] * 7);
    fill = [session](int lane, uint64_t index, uint64_t at) { return uint8_t(BlockByte(lane, index, at) + session); };
  }
  auto s = std::make_shared<TestSnapshot>();
  s->hist = hist;
  RetainedPrefix::FromFields({hist.size(), hist.size() - 1, hist.size() - 2, 1}, s->retained);
  s->resume.length = hist.size();
  s->resume.mpos = int(mpos);
  s->resume.prompt_only = true;
  s->resume.next_id = -1;
  s->resume.logits = {1.5f, -2.25f, float(seed)};
  s->resume.pending_tokens = {5, 6};
  s->qsa_layout = layout;
  const uint64_t total = kHead + SpanBytes(layout, hist.size(), mpos) + kTail;
  s->bytes = SnapshotBytes(total);
  s->bytes.ForEachPiece(0, total, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t((at + i) * 131 + seed);
  });
  const auto plan = PlanBlocks(Geometry(*s), kRows);
  assert(!plan.whole);
  for (const auto& block : plan.blocks)
    SetStream(s->bytes, block.ranges, [&](uint64_t at) { return fill(block.lane, block.index, at); });
  return s;
}
// The first `rows` of `hist`'s tokens as a longer turn of the same session (same block bytes).
std::vector<int> Prefix(const std::vector<int>& hist, size_t rows) { return {hist.begin(), hist.begin() + rows}; }

std::string Spill(Disk& disk, const std::shared_ptr<TestSnapshot>& s, bool shared = false,
                  const StateTenant& tenant = kLocalTenant, bool flush = false) {
  return disk.Spill(s->hist, Policy(tenant), false, shared, false, s, *s, flush, UINT64_MAX);
}
void SpillOk(Disk& disk, const std::shared_ptr<TestSnapshot>& s, bool shared = false,
             const StateTenant& tenant = kLocalTenant) {
  assert(Spill(disk, s, shared, tenant).empty());
  assert(disk.Drain(kDrainS));
}
StageStatus StageWait(Disk& disk, const StateMeta& meta) {
  for (int i = 0; i < 5000; ++i) {
    const auto status = disk.Stage(meta, UINT64_MAX);
    if (status.state != StageState::Reading) return status;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  assert(false);
  return {};
}
void Equal(const TestSnapshot& a, const TestSnapshot& b) {
  assert(a.hist == b.hist && a.retained.Fields() == b.retained.Fields());
  assert(a.resume.length == b.resume.length && a.resume.mpos == b.resume.mpos);
  assert(a.resume.logits == b.resume.logits && a.resume.pending_tokens == b.resume.pending_tokens);
  assert(a.qsa_layout == b.qsa_layout);
  assert(a.bytes == b.bytes);
}
// Restores the state with `s`'s key and checks every field and byte.
void Restores(Disk& disk, const TestSnapshot& s, const StateTenant& tenant = kLocalTenant) {
  const auto meta = disk.Best(s.hist, Policy(tenant), false, Any);
  assert(meta && meta->key == s.hist);
  assert(StageWait(disk, *meta).state == StageState::Ready);
  const auto ready = disk.Ready(s.hist, Policy(tenant), false, Any);
  assert(ready.snapshot && ready.meta.name == meta->name);
  Equal(*ready.snapshot, s);
  disk.Consume(ready);
}
std::vector<fs::path> Files(const fs::path& dir, const std::string& suffix) {
  std::vector<fs::path> files;
  for (const auto& item : fs::directory_iterator(dir))
    if (item.path().filename().string().ends_with(suffix)) files.push_back(item.path());
  std::sort(files.begin(), files.end());
  return files;
}
// The bytes of the state and block files on disk: the index's `Bytes()` must equal it after each step.
uint64_t DiskBytes(const fs::path& dir) {
  uint64_t bytes = 0;
  for (const auto& suffix : {".state", ".block"})
    for (const auto& file : Files(dir, suffix)) bytes += fs::file_size(file);
  return bytes;
}
// Train 22's name test: a rollback to it removes every file that matches, so the directory must
// hold no other name than these and `.lock` (Oct 15).
bool Train22Name(const std::string& name) {
  const auto has = [&](const char* part) { return name.find(part) != std::string::npos; };
  return name.size() > 6 && (name.ends_with(".state") || has(".state.tmp.") || has(".state.dead.") ||
                             name.ends_with(".block") || has(".block.tmp.") || has(".block.dead."));
}
void OnlyTrain22Names(const fs::path& dir) {
  for (const auto& item : fs::directory_iterator(dir)) {
    const std::string name = item.path().filename();
    assert(name == ".lock" || Train22Name(name));
  }
}
std::string Find(const std::string& text) {
  std::lock_guard lock(logs.mutex);
  for (auto it = logs.lines.rbegin(); it != logs.lines.rend(); ++it) if (it->find(text) != std::string::npos) return *it;
  return {};
}
uint64_t Field(const std::string& line, const std::string& name) {
  const auto at = line.find(" " + name + "=");
  assert(at != std::string::npos);
  return std::stoull(line.substr(at + name.size() + 2));
}
// The header size of a state or block file (the payload starts there).
uint64_t HeaderBytes(const fs::path& file) {
  uint64_t bytes = 0;
  std::ifstream in(file, std::ios::binary);
  in.seekg(16);
  in.read(reinterpret_cast<char*>(&bytes), 8);
  return bytes;
}
void Corrupt(const fs::path& file, uint64_t offset) {
  std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
  f.seekg(std::streamoff(offset));
  const char c = char(f.get());
  f.seekp(std::streamoff(offset));
  f.put(char(c ^ 0x5a));
}

// ---- the plan ----

// For random layouts and row counts, the plan is a partition of [0, total); blocks exist only for full rows of each
// lane; each block of a lane has the same stream size (two states share it).
void PlanCover() {
  std::mt19937 random(7);
  for (int round = 0; round < 400; ++round) {
    Layout layout;
    for (int layer = 0; layer < 3; ++layer)
      if (random() % 2) layout.emplace_back(layer * 4 + 3, random() % 2 ? kQsaRawSlots : 0);
    if (random() % 2) layout.emplace_back(kLayers, random() % 2 ? kQsaRawSlots : 0);
    const size_t rows = random() % (6 * kRows + 2), mpos = random() % (rows + 1);
    const uint64_t head = random() % 9000, tail = random() % 3000;
    SnapshotGeometry g;
    g.layout = layout;
    g.rows = rows;
    g.mpos = mpos;
    g.head = head;
    g.tail = tail;
    g.total = head + SpanBytes(layout, rows, mpos) + tail;
    const auto plan = PlanBlocks(g, kRows);
    assert(!plan.whole);
    std::vector<std::span<const StreamRange>> lists{plan.rest};
    size_t lanes[2] = {0, 0};
    for (const auto& block : plan.blocks) {
      lists.emplace_back(block.ranges);
      assert(block.index == lanes[block.lane]++);
      const bool trunk = std::any_of(layout.begin(), layout.end(), [](const auto& l) { return l.first != kLayers; });
      const bool mtp = std::any_of(layout.begin(), layout.end(), [](const auto& l) { return l.first == kLayers; });
      assert(block.lane == 0 ? trunk : mtp);
      assert(RangeBytes(block.ranges) == RangeBytes(plan.blocks[block.lane == 0 ? 0 : lanes[0]].ranges));
    }
    const bool trunk = std::any_of(layout.begin(), layout.end(), [](const auto& l) { return l.first != kLayers; });
    const bool mtp = std::any_of(layout.begin(), layout.end(), [](const auto& l) { return l.first == kLayers; });
    assert(lanes[0] == (trunk ? rows / kRows : 0));
    assert(lanes[1] == (mtp ? mpos / kRows : 0));
    assert(RangesCover(lists, g.total));
  }
  // The cover check finds a gap and an overlap.
  const std::vector<StreamRange> a{{0, 10}, {10, 5}}, gap{{0, 10}, {11, 4}}, overlap{{0, 10}, {9, 6}};
  assert(RangesCover({a}, 15) && !RangesCover({gap}, 15) && !RangesCover({overlap}, 15) && !RangesCover({a}, 16));
}

// QsaSnapshotSpans gives the sizes of the formulas that Spans used before (conversation_snapshot.h, train 22).
void PlanSpansMatchSave() {
  for (size_t rows = 0; rows < 3000; rows += rows < 300 ? 1 : 97)
    for (const int slots : {0, kQsaRawSlots}) {
      const auto spans = QsaSnapshotSpans(0, slots, rows);
      assert(spans[0].bytes == rows * 512 * 2 && spans[1].bytes == rows * 512 * 2);
      assert(spans[2].bytes == QsaRawSnapshotBytes(slots, rows));
      assert(spans[3].bytes == (rows + 127) / 128 * 4096 * sizeof(float));  // QsaPoolBytes, FP32 pool
    }
  assert(KvqPositionBytes(0) == 1024);
}

// A total that the spans do not explain, a KV layout that this binary does not know, and block rows that are not a
// multiple of the pool block all give one state file (no blocks), and that state still round-trips.
void PlanWholeOnMismatch() {
  const auto s = Make(Tokens(3 * kRows + 5), 2 * kRows, 1);
  auto g = Geometry(*s);
  assert(!PlanBlocks(g, kRows).whole && !PlanBlocks(g, kRows).blocks.empty());
  for (const uint64_t total : {g.total - 1, g.total + 1}) {
    auto other = g;
    other.total = total;
    const auto plan = PlanBlocks(other, kRows);
    assert(plan.whole && plan.blocks.empty() && plan.rest.size() == 1 && plan.rest[0].bytes == total);
  }
  auto unknown = g;
  unknown.kvl = 7;
  assert(PlanBlocks(unknown, kRows).whole);
  assert(PlanBlocks(g, 0).whole && PlanBlocks(g, 64).whole);
  // The disk tier with another head size: one state file, the same bytes back.
  auto options = Options('a', "whole");
  options.block_head_bytes = kHead + 1;
  Disk disk(options);
  SpillOk(disk, s);
  assert(disk.Blocks() == 0 && Find("result=written").find("plan=whole") != std::string::npos);
  Restores(disk, *s);
}

// Each KV layout that this binary knows gives blocks (fp16=0, q8=1, q8-q4_1=5).
void PlanEachKvLayout() {
  for (const int kvl : {kQsaKvLayoutFp16, kQsaKvLayoutQ8, kQsaKvLayoutQ8Q4_1}) {
    const auto s = Make(Tokens(2 * kRows), kRows, 2);
    auto g = Geometry(*s);
    g.kvl = kvl;
    g.total = kHead + SpanBytes(kLayout, 2 * kRows, kRows, kvl) + kTail;
    const auto plan = PlanBlocks(g, kRows);
    assert(!plan.whole && plan.blocks.size() == 3);
    const uint64_t kv_tot = KvqTotalPositionBytes(kvl);
    assert(RangeBytes(plan.blocks[0].ranges) == kRows * kv_tot + kRows * kQsaRawDim * 4 + 16384 +
                                                 kRows * kv_tot + 16384);
    assert(RangeBytes(plan.blocks[2].ranges) == kRows * kv_tot + kRows * kQsaRawDim * 4 + 16384);
    std::vector<std::span<const StreamRange>> lists{plan.rest};
    for (const auto& b : plan.blocks) lists.push_back(b.ranges);
    assert(RangesCover(lists, g.total));
  }
  // Unknown kvl falls back cleanly to whole-file plan.
  {
    const auto s = Make(Tokens(2 * kRows), kRows, 2);
    auto g = Geometry(*s);
    g.kvl = 99;
    const auto plan = PlanBlocks(g, kRows);
    assert(plan.whole && plan.blocks.empty());
  }
}

// ---- digests and formats ----

// The SHA-NI path gives the plain digest: FIPS 180-2 vectors and random lengths, in random update pieces.
void Sha256Paths() {
  const auto hex = [](const std::string& text, bool ni) {
    Sha256::UseExtensions() = ni;
    Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    return hash.HexDigest();
  };
  for (const bool ni : {false, true}) {
    assert(hex("", ni) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(hex("abc", ni) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert(hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", ni) ==
           "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  }
  std::mt19937 random(3);
  for (int round = 0; round < 60; ++round) {
    std::vector<uint8_t> data(random() % 20000);
    for (auto& b : data) b = uint8_t(random());
    std::array<uint8_t, 32> digests[2];
    for (const bool ni : {false, true}) {
      Sha256::UseExtensions() = ni;
      Sha256 hash;
      for (size_t at = 0; at < data.size();) {
        const size_t n = std::min<size_t>(data.size() - at, random() % 300);
        hash.Update(data.data() + at, n);
        at += n;
      }
      digests[ni] = hash.Digest();
    }
    assert(digests[0] == digests[1]);
  }
  Sha256::UseExtensions() = true;
  std::printf("sha256: extensions %s\n", Sha256::Accelerated() ? "on" : "off");
}

// PR-T1a: Sha256::Update(nullptr, 0) must not invoke memcpy(dst, nullptr, 0) (UBSan nonnull-attribute),
// and concurrent UseExtensions()/Accelerated() toggles must be TSan-clean.
void Sha256NullptrZeroAndConcurrentUseExtensions() {
  const std::string kEmptyHex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
  const std::string kSingleAHex = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb";
  std::array<uint8_t, 64> block64{};
  for (size_t i = 0; i < block64.size(); ++i) block64[i] = uint8_t(i * 3 + 1);
  Sha256 ref64_hash;
  ref64_hash.Update(block64.data(), block64.size());
  const std::string ref64_hex = ref64_hash.HexDigest();

  for (const bool ni : {false, true}) {
    Sha256::UseExtensions() = ni;
    Sha256 empty;
    empty.Update(nullptr, 0);
    assert(empty.HexDigest() == kEmptyHex);

    Sha256 partial;
    const uint8_t a = 'a';
    partial.Update(&a, 1);
    partial.Update(nullptr, 0);
    assert(partial.HexDigest() == kSingleAHex);

    Sha256 exact64;
    exact64.Update(block64.data(), block64.size());
    exact64.Update(nullptr, 0);
    assert(exact64.HexDigest() == ref64_hex);
  }
  Sha256::UseExtensions() = true;

  std::vector<uint8_t> payload(4096);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t((i * 131 + 17) & 0xff);
  Sha256 ref_hash;
  ref_hash.Update(payload.data(), payload.size());
  const auto expected = ref_hash.Digest();

  constexpr int kReaders = 4;
  constexpr int kIters = 2000;
  std::barrier start(kReaders + 1);
  std::atomic<bool> done{false};
  std::vector<std::thread> readers;
  readers.reserve(kReaders);
  for (int t = 0; t < kReaders; ++t) {
    readers.emplace_back([&] {
      start.arrive_and_wait();
      for (int i = 0; i < kIters; ++i) {
        Sha256 h;
        h.Update(payload.data(), payload.size());
        assert(h.Digest() == expected);
      }
    });
  }
  std::thread writer([&] {
    start.arrive_and_wait();
    for (uint64_t i = 0; !done.load(std::memory_order_acquire); ++i) {
      Sha256::UseExtensions() = (i & 1u) != 0;
    }
  });
  for (auto& th : readers) th.join();
  done.store(true, std::memory_order_release);
  writer.join();
  Sha256::UseExtensions() = true;
}

// the digest of a composed snapshot equals the digest of its flat copy.
void ComposedDigestEqualsFlat() {
  const auto base = Make(Tokens(3 * kRows), 2 * kRows, 4);
  std::vector<uint8_t> device = base->bytes.Copy();
  device.back() ^= 0x5a;
  std::vector<SnapshotRange> copies;
  SnapshotBytes composed = SnapshotBytes::Compose({{device.data(), 100}, {device.data() + 100, device.size() - 100,
                                                                         &base->bytes, 100}}, copies);
  CopySnapshotRanges(copies, composed, true);
  assert(composed.Copy() == device);
  SnapshotBytes flat(device.size());
  flat.ForEachPiece(0, device.size(), [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    std::memcpy(chunk.host + inside, device.data() + at, count);
  });
  const auto plan = PlanBlocks(Geometry(*base), kRows);
  for (const auto& block : plan.blocks) assert(DigestRanges(composed, block.ranges) == DigestRanges(flat, block.ranges));
  assert(DigestRanges(composed, plan.rest) == DigestRanges(flat, plan.rest));
}

template<class Parse>
void RejectDamagedHeader(std::vector<uint8_t> bytes, size_t end, std::mt19937& rng, Parse parse) {
  const auto rejected = [&](size_t length) {
    try {
      parse(bytes.data(), length);
      assert(false);
    } catch (const std::runtime_error&) {}
  };
  rejected(rng() % bytes.size());
  bytes[rng() % end] ^= uint8_t(1u << (rng() % 8));
  rejected(bytes.size());
}

void GeneratedHeaders() {
  std::mt19937 rng(31415);
  const auto s = Make(Tokens(16), 0, 5, nullptr, {});
  for (int trial = 0; trial < 2048; ++trial) {
    StateMeta meta;
    meta.key = s->hist = Tokens(4 + rng() % 256, int(rng() % 1000));
    const auto length = s->hist.size();
    assert(RetainedPrefix::FromFields({length, length - 1, length - 2, 1}, s->retained));
    auto& r = s->resume;
    r.length = length;
    r.prompt_boundary = rng() % r.length;
    r.pending_tokens = Tokens(rng() % 9);
    r.logits.resize(rng() % 1025);
    for (auto& logit : r.logits) logit = float(int(rng() % 1000) - 500) / 8;
    auto& p = meta.policy;
    for (auto& byte : p.tenant) byte = uint8_t(rng());
    p.spec = rng() % 8;
    p.sampled = rng() % 2;
    p.margin_bits = rng();
    p.confidence_bits = rng();
    p.draft_selection = Tokens(rng() % 12);
    const size_t size = s->bytes.size(), cut = 1 + rng() % (size - 1);
    const std::vector<StreamRange> rest{{cut, size - cut}};
    StateBlockEntry block{{}, cut, {{0, cut}}};
    for (auto& byte : block.digest) byte = uint8_t(rng());
    const std::vector<uint64_t> sums{rng()};
    const auto bytes = BuildStateHeader("test", meta, *s, kRows, {block}, rest, sums);
    const auto full = ParseStateHeader(bytes.data(), bytes.size());
    const auto index = ParseStateHeader(bytes.data(), full.index_used, false);
    assert(index.meta.policy == p && index.meta.key == meta.key && index.meta.resume.logits.empty());
    assert(index.meta.resume.pending_tokens == r.pending_tokens && index.meta.resume.prompt_boundary == r.prompt_boundary);
    assert(full.hist == s->hist && full.resume.length == r.length && full.resume.logits == r.logits);
    assert(full.retained == s->retained.Fields());
    assert(full.sums == sums && full.rest == rest && full.blocks.size() == 1);
    assert(full.blocks[0].ranges == block.ranges && full.blocks[0].digest == block.digest);
    const auto part = ParseStateFixed(bytes.data(), bytes.size(), kStateMagic, kStateVersion);
    RejectDamagedHeader(bytes, part.used, rng, [](auto data, size_t n) { ParseStateHeader(data, n); });
    const auto encoded = BuildBlockHeader({"test", p.tenant, block.digest, cut, 0, sums});
    const auto parsed = ParseBlockHeader(encoded.data(), encoded.size());
    assert(parsed.tenant == p.tenant && parsed.digest == block.digest && parsed.payload == cut && parsed.sums == sums);
    const auto fixed = ParseStateFixed(encoded.data(), encoded.size(), kBlockMagic, kBlockVersion);
    RejectDamagedHeader(encoded, fixed.used, rng, ParseBlockHeader);
  }
}

void MissingResumeSection() {
  const auto s = Make(Tokens(5), 0, 1);
  StateMeta meta;
  meta.key = s->hist;
  const std::vector<StreamRange> rest{{0, s->bytes.size()}};
  auto bytes = BuildStateHeader("test", meta, *s, 0, {}, rest, {0});
  const auto part = ParseStateFixed(bytes.data(), bytes.size(), kStateMagic, kStateVersion);
  // Even with a valid index checksum, a short resume section must fail at restart.
  const uint64_t minimum = part.used - part.index_used - s->resume.logits.size() * sizeof(float);
  for (uint64_t remaining = 0; remaining < minimum; ++remaining) {
    const uint64_t used = part.index_used + remaining;
    std::memcpy(bytes.data() + 24, &used, 8);
    const auto sum = StateChecksum(bytes.data(), part.index_used - 8);
    std::memcpy(bytes.data() + part.index_used - 8, &sum, 8);
    for (bool full : {false, true}) {
      try {
        ParseStateHeader(bytes.data(), bytes.size(), full);
        assert(false);
      } catch (const std::runtime_error&) {}
    }
  }
}

// The checksum of the file format, written out: a change of the stream form would make every stored block unreadable.
uint64_t PlainChecksum(const uint8_t* p, size_t n) {
  constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
  uint64_t lane[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (int k = 0; k < 4; ++k) {
      uint64_t word;
      std::memcpy(&word, p + i + 8 * k, 8);
      lane[k] = (lane[k] ^ word) * kMul;
      lane[k] ^= lane[k] >> 29;
    }
  uint64_t h = uint64_t(n) * kMul;
  for (const uint64_t v : lane) h = (h ^ v) * kMul, h ^= h >> 31;
  for (; i < n; ++i) h = (h ^ p[i]) * kMul, h ^= h >> 31;
  return h;
}
// Any split of the bytes gives the checksum of the whole, and one pass over a snapshot gives the digest and the chunk
// checksums that separate passes give.
void ChecksumStreams() {
  std::mt19937 rng(31);
  std::vector<uint8_t> bytes(5000);
  for (auto& b : bytes) b = uint8_t(rng());
  for (size_t n = 0; n < bytes.size(); n = n < 200 ? n + 1 : n * 2 + rng() % 7) {
    const uint64_t want = PlainChecksum(bytes.data(), n);
    assert(StateChecksum(bytes.data(), n) == want);
    StateChecksumStream empty;  // an empty piece can have no address
    empty.Update(bytes.data(), n);
    empty.Update(nullptr, 0);
    assert(empty.Value() == want);
    for (int round = 0; round < 8; ++round) {
      StateChecksumStream sum;
      for (size_t at = 0; at < n;) {
        const size_t take = std::min<size_t>(n - at, rng() % (round < 4 ? 40 : 900));
        sum.Update(bytes.data() + at, take);
        at += take;
      }
      assert(sum.Value() == want);
    }
  }
  const auto s = Make(Tokens(3 * kRows + 5), kRows, 77);
  for (const auto& block : PlanBlocks(Geometry(*s), kRows).blocks) {
    const uint64_t total = RangeBytes(block.ranges);
    std::vector<uint8_t> flat(total);
    GatherRanges(s->bytes, block.ranges, 0, total, flat.data());
    for (const size_t chunk : {size_t(1), size_t(4096), size_t(100000), size_t(total), size_t(total + 1), SnapshotChunkPool::kChunkBytes}) {
      if (chunk == 1 && total > (size_t(1) << 16)) continue;
      std::vector<uint64_t> sums = {1, 2, 3}, want;
      assert(DigestAndChecksumRanges(s->bytes, block.ranges, chunk, sums) == DigestRanges(s->bytes, block.ranges));
      for (size_t at = 0; at < total; at += chunk) want.push_back(PlainChecksum(flat.data() + at, std::min<size_t>(chunk, total - at)));
      assert(sums == want);
    }
    bool refused = false;
    std::vector<uint64_t> sums;
    try {
      DigestAndChecksumRanges(s->bytes, block.ranges, 0, sums);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    assert(refused);
  }
}

// Threads charge a counter that sometimes fails. A caller comes back only after an update that holds its bytes, each byte
// counts once, one update runs at a time, also after a failure, and the caller of a failed update gets its exception.
void ChargeGroupCountsOnce() {
  for (uint32_t seed = 0; seed < 6; ++seed) {
    ChargeGroup<uint64_t> group;
    std::atomic<uint64_t> total{0}, accepted{0}, updates{0};
    std::atomic<int> running{0};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < 8; ++t)
      threads.emplace_back([&, t] {
        std::mt19937 rng(seed * 100 + t);
        for (int i = 0; i < 300; ++i) {
          const uint64_t bytes = 1 + rng() % 1000;
          const bool fails = seed % 2 && rng() % 5 == 0;
          const std::thread::id caller = std::this_thread::get_id();
          uint64_t seen = 0;
          try {
            const uint64_t result = group.Run(bytes, [&](uint64_t sum) {
              assert(std::this_thread::get_id() == caller && sum >= bytes);
              assert(running.fetch_add(1) == 0);
              ++updates;
              if (rng() % 8 == 0) std::this_thread::yield();
              running.fetch_sub(1);
              if (fails) throw std::bad_alloc();
              seen = total.fetch_add(sum) + sum;
              return seen;
            });
            accepted += bytes;
            assert(result >= bytes && result <= total.load() && (!seen || seen == result));
          } catch (const std::bad_alloc&) {
            assert(fails);
          }
        }
      });
    for (auto& thread : threads) thread.join();
    assert(total == accepted && updates <= 8 * 300 && updates > 0);
  }
  // An update can also report a failure (a busy lock, a full disk). Then each other member tries for itself, so a result
  // with ok always means that the bytes of that caller are in the count.
  struct Update { bool ok = false; uint64_t total = 0; };
  ChargeGroup<Update> failing;
  std::atomic<uint64_t> total{0}, accepted{0}, calls{0}, refused{0}, failed{0};
  std::atomic<int> running{0};
  std::vector<std::thread> threads;
  for (uint32_t t = 0; t < 8; ++t)
    threads.emplace_back([&, t] {
      for (uint64_t i = 0; i < 300; ++i) {
        const uint64_t bytes = 1 + t * 1000 + i;
        const Update result = failing.Run(bytes, [&](uint64_t sum) {
          assert(running.fetch_add(1) == 0);
          std::this_thread::yield();
          running.fetch_sub(1);
          if (++calls % 4 == 0) return ++failed, Update{false, sum};
          return Update{true, total.fetch_add(sum) + sum};
        });
        if (result.ok) accepted += bytes;
        else ++refused;
      }
    });
  for (auto& thread : threads) thread.join();
  assert(total == accepted && refused == failed && failed > 0);
  ChargeGroup<uint64_t> full;  // the sum of a group stops at the largest value
  assert(full.Run(UINT64_MAX, [](uint64_t sum) { return sum; }) == UINT64_MAX);
}

// A state file whose ranges miss or overlap one byte is refused: the parser checks the cover itself.
void BadCoverRefused() {
  const auto s = Make(Tokens(2 * kRows + 3), kRows, 5);
  const auto plan = PlanBlocks(Geometry(*s), kRows);
  StateMeta meta;
  meta.key = s->hist;
  meta.policy = Policy();
  std::vector<StateBlockEntry> entries;
  for (const auto& block : plan.blocks) entries.push_back({DigestRanges(s->bytes, block.ranges), RangeBytes(block.ranges), block.ranges});
  const auto build = [&](const std::vector<StreamRange>& rest) {
    return BuildStateHeader(std::string(64, 'a'), meta, *s, kRows, entries, rest,
                            std::vector<uint64_t>(StateChunks(RangeBytes(rest))));
  };
  const auto good = build(plan.rest);
  const auto header = ParseStateHeader(good.data(), good.size());
  assert(header.blocks.size() == plan.blocks.size() && header.rest == plan.rest && header.meta.key == s->hist);
  assert(ParseStateHeader(good.data(), good.size(), false).blocks.size() == plan.blocks.size());
  for (const int change : {-1, +1}) {
    auto rest = plan.rest;
    rest.back().bytes += change;  // the last byte missing, or one byte past the snapshot
    const auto bad = build(rest);
    bool threw = false;
    try { ParseStateHeader(bad.data(), bad.size()); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }
  auto overlap = plan.rest;
  overlap[1].offset -= 1;
  const auto bad = build(overlap);
  bool threw = false;
  try { ParseStateHeader(bad.data(), bad.size(), false); } catch (const std::runtime_error&) { threw = true; }
  assert(threw);
}

// ---- the store ----

// Several row counts around the block edges: write, read, every field and byte equal; a restart restores too.
void BlocksRoundTrip() {
  for (const size_t rows : {4 * kRows, 4 * kRows + 1, 5 * kRows - 1, 5 * kRows, 1000 * size_t(1)}) {
    const auto s = Make(Tokens(rows, int(rows)), rows - rows / 3, uint8_t(rows));
    const std::string name = "trip" + std::to_string(rows);
    {
      Disk disk(Options('b', name));
      SpillOk(disk, s);
      assert(disk.Entries() == 1 && disk.Blocks() == rows / kRows + (rows - rows / 3) / kRows);
      assert(disk.Bytes() == DiskBytes(disk.Directory()));
      Restores(disk, *s);
    }
    Disk disk(Options('b', name));
    assert(disk.Entries() == 1 && disk.Blocks() == rows / kRows + (rows - rows / 3) / kRows);
    Restores(disk, *s);
    fs::remove_all(Root() / ".cache" / name);
  }
}

// The restore with blocks equals the restore of the full-state file (block_rows 0) and the saved bytes.
void BlocksEqualWholeFile() {
  const auto s = Make(Tokens(3 * kRows + 17), 2 * kRows + 1, 6);
  auto whole = Options('c', "eq-whole");
  whole.block_rows = 0;
  Disk a(Options('c', "eq-blocks")), b(whole);
  SpillOk(a, s);
  SpillOk(b, s);
  assert(a.Blocks() == 5 && b.Blocks() == 0 && Files(b.Directory(), ".block").empty());
  std::shared_ptr<const TestSnapshot> read[2];
  for (Disk* disk : {&a, &b}) {
    const auto meta = disk->Best(s->hist, Policy(), false, Any);
    assert(StageWait(*disk, *meta).state == StageState::Ready);
    read[disk == &b] = disk->Ready(s->hist, Policy(), false, Any).snapshot;
  }
  Equal(*read[0], *read[1]);
  Equal(*read[0], *s);
}

// B extends A by 2 trunk blocks: B writes those 2 blocks (and its MTP block) and its state file; the ledger and the
// counters agree; A and B both restore. A state whose blocks are all on disk writes only its state file.
void BlocksShared() {
  const auto ids = Tokens(5 * kRows + 9);
  const auto a = Make(Prefix(ids, 3 * kRows + 2), kRows + 5, 7);
  const auto b = Make(ids, 2 * kRows + 1, 8);
  Disk disk(Options('d', "shared"));
  SpillOk(disk, a);
  const uint64_t after_a = disk.DayWritten();
  assert(disk.Blocks() == 4 && after_a == DiskBytes(disk.Directory()));
  SpillOk(disk, b);
  const auto line = Find("result=written");
  assert(Field(line, "blocks") == 7 && Field(line, "new_blocks") == 3 && Field(line, "shared") == 4);
  assert(disk.Blocks() == 7 && disk.Stats().blocks_written == 7 && disk.Stats().blocks_shared == 4);
  const auto b_state = disk.Best(b->hist, Policy(), false, Any);
  uint64_t new_blocks = 0;
  for (const auto& file : Files(disk.Directory(), ".block")) new_blocks += fs::file_size(file);
  new_blocks -= after_a - fs::file_size(disk.Directory() / disk.Best(a->hist, Policy(), false, Any)->name);
  assert(disk.DayWritten() - after_a == new_blocks + b_state->file_bytes && Field(line, "written") == new_blocks + b_state->file_bytes);
  assert(disk.Stats().written_bytes == disk.DayWritten() && disk.Bytes() == DiskBytes(disk.Directory()));
  Restores(disk, *a);
  Restores(disk, *b);
  // C: A's rows and blocks with other tail bytes (another decode result): no new block, one state file.
  auto c_ids = Prefix(ids, 3 * kRows + 2);
  c_ids.back() = 999;
  const auto c = Make(c_ids, kRows + 5, 9);
  const uint64_t before = disk.DayWritten();
  SpillOk(disk, c);
  assert(Field(Find("result=written"), "new_blocks") == 0 && disk.Blocks() == 7);
  assert(disk.DayWritten() - before == disk.Best(c->hist, Policy(), false, Any)->file_bytes);
  Restores(disk, *c);
}

// C has A's tokens and other bytes in block 0: C writes its own block 0, and each restores its own bytes. A name by
// the token key alone would give C A's block.
void SameKeyOtherBytes() {
  const auto ids = Tokens(2 * kRows + 3);
  const auto a = Make(ids, 0, 10);
  const auto other = [](int lane, uint64_t index, uint64_t at) {
    return uint8_t(BlockByte(lane, index, at) + (index == 0 ? 1 : 0));
  };
  auto c = Make(ids, 0, 10, other);
  Disk disk(Options('e', "samekey"));
  SpillOk(disk, a);
  assert(disk.Blocks() == 2);
  Restores(disk, *a);
  auto c_ids = ids;
  c_ids.push_back(5);  // a longer key, so C's state file is new; its block 0 differs from A's
  c = Make(c_ids, 0, 10, other);
  SpillOk(disk, c);
  assert(disk.Blocks() == 3 && Field(Find("result=written"), "new_blocks") == 1);
  Restores(disk, *a);
  Restores(disk, *c);
}

// TenantsNeverShareDisk (W1): the same key and bytes in two tenants, each tenant from the policy: two sets of
// block files; a lookup of tenant 2 never finds tenant 1's state. Train 23's TenantsDoNotShare, with one tenant source.
void TenantsNeverShareDisk() {
  StateTenant one{}, two{};
  one[0] = 1;
  two[31] = 2;
  const auto s = Make(Tokens(2 * kRows + 1), kRows, 11);
  fs::path dir;
  {
    Disk disk(Options('g', "tenants"));
    dir = disk.Directory();
    SpillOk(disk, s, false, one);
    assert(disk.Blocks() == 3 && !disk.Best(s->hist, Policy(two), false, Any) && !disk.Present(s->hist, Policy(two), false));
    assert(!disk.Best(s->hist, Policy(), false, Any));  // the local tenant neither
    SpillOk(disk, s, false, two);
    assert(disk.Blocks() == 6 && disk.Entries() == 2 && Field(Find("result=written"), "new_blocks") == 3);
    const auto first = disk.Best(s->hist, Policy(one), false, Any), second = disk.Best(s->hist, Policy(two), false, Any);
    assert(first && second && first->name != second->name && first->blocks != second->blocks);
    Restores(disk, *s, two);
    // Tenant 1's state is staged; tenant 2's lookup does not see it.
    assert(StageWait(disk, *first).state == StageState::Ready);
    assert(!disk.Ready(s->hist, Policy(two), false, Any).snapshot);
    assert(disk.Ready(s->hist, Policy(one), false, Any).snapshot);
  }
  // A block file whose header names another tenant than its name leaves at start, with its states.
  const auto block = Files(dir, ".block").front();
  std::vector<uint8_t> bytes(4096);
  { std::ifstream in(block, std::ios::binary); in.read(reinterpret_cast<char*>(bytes.data()), 4096); }
  auto header = ParseBlockHeader(bytes.data(), bytes.size());
  header.tenant[5] ^= 1;
  const auto changed = BuildBlockHeader(header);
  { std::fstream out(block, std::ios::in | std::ios::out | std::ios::binary); out.write(reinterpret_cast<const char*>(changed.data()), std::streamsize(changed.size())); }
  Disk disk(Options('g', "tenants"));
  assert(disk.Entries() == 1 && disk.Blocks() == 3 && !fs::exists(block));
  assert(Field(Find("state_disk start"), "broken") == 2 && Field(Find("state_disk start"), "orphans") == 2);
}

StateTenant Tenant() {
  StateTenant tenant{};
  for (size_t i = 0; i < tenant.size(); ++i) tenant[i] = uint8_t(0xa5 ^ (i * 29));
  return tenant;
}
// The compile-time member count of the policy with the tenant is 16 (15 plus the KV fields of a later train, plus
// 1), so a std::array member does not miscount by brace elision. WritePolicy and ReadPolicy round-trip
// it, and two policies that differ only in the tenant are not equal.
void PolicyFieldCount() {
  static_assert(StateFieldCount<ConversationPolicy>() == 16 + StateKvFields<ConversationPolicy>());
  static_assert(std::is_same_v<decltype(ConversationPolicy::tenant), StateTenant>);
  ConversationPolicy policy;
  policy.prefill_rows = 4096;
  policy.draft_selection = {3, 5};
  policy.tenant = Tenant();
  StateBytesOut out;
  WritePolicy(out, policy);
  StateBytesIn in(out.Bytes().data(), out.Bytes().size());
  const ConversationPolicy read = ReadPolicy(in);
  assert(read == policy && read.tenant == Tenant() && in.At() == out.Bytes().size());
  // The tenant comes first, as the raw tenant before the policy in train 23's names and headers.
  const StateTenant tenant = Tenant();
  assert(std::equal(tenant.begin(), tenant.end(), out.Bytes().begin()));
  ConversationPolicy local = policy;
  local.tenant = kLocalTenant;
  assert(!(local == policy) && ConversationPolicy{}.tenant == kLocalTenant);
}

// W1 requirement 6: the local tenant's state and block files (names and bytes) equal train 23's (7b3106e8), so
// the format and its checks are unchanged. The disk identity includes the engine binary (StateDiskIdentityFor), so the
// first start of any new binary still uses a new directory and prefills each session once. A changed file prints its
// digest.
const std::string kLocalFiles23 = "9ba0407d086f443e0952e108ae1ed0267cc363b3aab23bd494597ace277b2c21";
void LocalTenantFilesUnchanged() {
  const auto s = Make(Tokens(2 * kRows + 1), kRows, 11);
  const auto options = Options('h', "local-files");
  {
    Disk disk(options);
    SpillOk(disk, s);
  }
  std::vector<fs::path> files = Files(options.root / DirName('h'), ".state");
  for (const auto& block : Files(options.root / DirName('h'), ".block")) files.push_back(block);
  assert(files.size() == 4);
  Sha256 hash;
  for (const auto& file : files) {
    const std::string name = file.filename().string();
    std::ifstream in(file, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    hash.Update(reinterpret_cast<const uint8_t*>(name.data()), name.size());
    hash.Update(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
  }
  const std::string digest = hash.HexDigest();
  if (digest != kLocalFiles23) std::printf("local files digest %s\n", digest.c_str());
  std::fflush(stdout);
  assert(digest == kLocalFiles23);
}

// Budget eviction of A keeps B's shared blocks; eviction of B removes its blocks. The index bytes equal the files on
// disk after each step.
void RefsAndEviction() {
  const auto ids = Tokens(4 * kRows);
  const auto a = Make(Prefix(ids, 2 * kRows + 1), 0, 12);
  const auto b = Make(ids, 0, 13);
  const auto other = Make(Tokens(4 * kRows, 500), 0, 14);
  auto options = Options('h', "refs");
  Disk probe(Options('h', "refs-probe"));
  SpillOk(probe, b);
  SpillOk(probe, other);
  options.budget = probe.Bytes() + 4096;  // B and one more like it; with A too, one state must leave
  Disk disk(options);
  SpillOk(disk, a);
  SpillOk(disk, b);
  assert(disk.Entries() == 2 && disk.Blocks() == 4 && disk.Bytes() == DiskBytes(disk.Directory()));
  SpillOk(disk, other);  // A is superseded: it leaves, and its blocks stay for B
  assert(disk.Entries() == 2 && !disk.Present(a->hist, Policy(), false) && disk.Blocks() == 8);
  assert(disk.Bytes() == DiskBytes(disk.Directory()) && disk.Bytes() <= options.budget);
  Restores(disk, *b);
  const auto last = Make(Tokens(4 * kRows, 900), 0, 15);
  SpillOk(disk, last);  // B was read after `other` was written: `other` is the least recently used and leaves
  assert(disk.Present(b->hist, Policy(), false) && !disk.Present(other->hist, Policy(), false));
  assert(disk.Blocks() == 8 && disk.Bytes() == DiskBytes(disk.Directory()));
  const auto fifth = Make(Tokens(4 * kRows, 950), 0, 16);
  SpillOk(disk, fifth);  // B leaves with its 4 blocks
  assert(!disk.Present(b->hist, Policy(), false) && disk.Blocks() == 8 && disk.Bytes() == DiskBytes(disk.Directory()));
  assert(disk.Stats().evicted == 3);
}

// Blocks with no state (a stop between the blocks and the state file) leave at start.
void CrashOrphanBlocks() {
  const auto s = Make(Tokens(3 * kRows), kRows, 17);
  fs::path dir;
  {
    Disk disk(Options('i', "orphans"));
    SpillOk(disk, s);
    dir = disk.Directory();
  }
  fs::remove(Files(dir, ".state").front());
  Disk disk(Options('i', "orphans"));
  assert(disk.Entries() == 0 && disk.Blocks() == 0 && Files(dir, ".block").empty());
  assert(Field(Find("state_disk start"), "orphans") == 4);
}

// A state that lists a removed block leaves at start (broken=1); its other blocks are orphans; other states stay.
void CrashMissingBlock() {
  const auto a = Make(Tokens(2 * kRows), 0, 18), e = Make(Tokens(2 * kRows, 300), 0, 19);
  fs::path dir;
  std::vector<std::string> a_blocks;
  {
    Disk disk(Options('j', "missing"));
    SpillOk(disk, a);
    SpillOk(disk, e);
    a_blocks = disk.Best(a->hist, Policy(), false, Any)->blocks;
    dir = disk.Directory();
  }
  fs::remove(dir / a_blocks[0]);
  Disk disk(Options('j', "missing"));
  assert(disk.Entries() == 1 && disk.Present(e->hist, Policy(), false) && disk.Blocks() == 2);
  const auto line = Find("state_disk start");
  assert(Field(line, "broken") == 1 && Field(line, "orphans") == 1 && !fs::exists(dir / a_blocks[1]));
  Restores(disk, *e);
}

// Temporary files leave at start; a block file cut short leaves with its states.
void CrashTornFiles() {
  const auto a = Make(Tokens(2 * kRows), 0, 20), e = Make(Tokens(2 * kRows, 300), 0, 21);
  fs::path dir;
  std::vector<std::string> a_blocks;
  {
    Disk disk(Options('k', "torn"));
    SpillOk(disk, a);
    SpillOk(disk, e);
    a_blocks = disk.Best(a->hist, Policy(), false, Any)->blocks;
    dir = disk.Directory();
  }
  std::ofstream(dir / (a_blocks[0] + ".tmp.77")) << "partial";
  std::ofstream(dir / "abc.state.tmp.5") << "partial";
  fs::resize_file(dir / a_blocks[1], fs::file_size(dir / a_blocks[1]) - 4096);
  Disk disk(Options('k', "torn"));
  assert(disk.Entries() == 1 && disk.Present(e->hist, Policy(), false));
  assert(!fs::exists(dir / (a_blocks[0] + ".tmp.77")) && !fs::exists(dir / "abc.state.tmp.5"));
  assert(!fs::exists(dir / a_blocks[0]) && !fs::exists(dir / a_blocks[1]));
  assert(disk.Bytes() == DiskBytes(dir));
}

// A start with 8 threads gives what a start with one thread gives, for a folder with good, cut, foreign and temporary
// files: the same files stay, the same counts, and the same eviction order (the log names each victim).
void RebuildThreadsSameResult() {
  const auto options = [](const std::string& name, int threads) {
    auto o = Options('r', name);
    o.io_threads = threads;
    return o;
  };
  fs::path dir;
  {
    Disk disk(options("rebuild0", 8));
    for (int k = 0; k < 30; ++k) {
      const auto ids = Tokens(4 * kRows + size_t(k), (k / 3) * 100 + 1);  // three turns of ten sessions
      SpillOk(disk, Make(Prefix(ids, (2 + size_t(k) % 3) * kRows + size_t(k)), 0, uint8_t(k)));
    }
    dir = disk.Directory();
  }
  std::mt19937 rng(5);
  const auto damage = [&](const char* suffix, size_t step) {
    const auto files = Files(dir, suffix);
    for (size_t i = 0; i < files.size(); i += step) {
      if (i % 2) fs::resize_file(files[i], fs::file_size(files[i]) - 4096);
      else Corrupt(files[i], 60 + rng() % 200);
    }
  };
  damage(".state", 9);
  damage(".block", 11);
  std::ofstream(dir / "a.state.tmp.7") << "partial";
  std::ofstream(dir / "z.block.tmp.7") << "partial";
  // Equal times too: the order of the names decides then.
  const auto states = Files(dir, ".state");
  const auto when = fs::last_write_time(states[0]);
  for (size_t i = 0; i < states.size(); ++i) fs::last_write_time(states[i], when + std::chrono::nanoseconds(rng() % 6));
  std::vector<std::string> results;
  for (const int threads : {1, 8, 8, 3}) {
    const std::string name = "rebuild-t" + std::to_string(results.size());
    fs::create_directories(Root() / ".cache");
    fs::copy(Root() / ".cache" / "rebuild0", Root() / ".cache" / name, fs::copy_options::recursive);
    const fs::path copy = Root() / ".cache" / name / dir.filename();
    for (const auto& file : fs::directory_iterator(dir)) fs::last_write_time(copy / file.path().filename(), fs::last_write_time(file.path()));
    auto o = options(name, threads);
    o.max_states = 9;
    std::string text;
    o.log = [&](const std::string& line) { text += std::regex_replace(line, std::regex("rebuild_ms=[0-9.]+"), "") + "\n"; };
    {
      Disk disk(o);
      assert(disk.Entries() == 9 && disk.Bytes() == DiskBytes(copy));
      text += std::to_string(disk.Bytes()) + " " + std::to_string(disk.Blocks()) + "\n";
      for (const auto& file : fs::directory_iterator(copy)) assert(fs::exists(dir / file.path().filename()));
      for (const char* suffix : {".state", ".block"})
        for (const auto& file : Files(copy, suffix)) text += file.filename().string() + "\n";
    }
    results.push_back(std::regex_replace(text, std::regex(name), "folder"));
    assert(results.back().find("broken=0") == std::string::npos && results.back().find("evict") != std::string::npos);
    assert(results.back() == results.front());
    fs::remove_all(Root() / ".cache" / name);
  }
  fs::remove_all(Root() / ".cache" / "rebuild0");
}

// A block file of another identity, or a valid block of another size under a listed block's name (a size or count
// mismatch), leaves at start with the states that list it; a block that another state uses under its own name stays.
void ForeignBlockHeader() {
  const auto ids = Tokens(3 * kRows);
  const auto a = Make(Prefix(ids, 2 * kRows), 0, 22), b = Make(ids, 0, 23);
  const auto e = Make(Tokens(2 * kRows, 300), 0, 24);
  fs::path dir;
  std::vector<std::string> a_blocks, b_blocks, e_blocks;
  {
    Disk disk(Options('l', "foreign"));
    for (const auto& s : {a, b, e}) SpillOk(disk, s);
    a_blocks = disk.Best(a->hist, Policy(), false, Any)->blocks;
    b_blocks = disk.Best(b->hist, Policy(), false, Any)->blocks;
    e_blocks = disk.Best(e->hist, Policy(), false, Any)->blocks;
    dir = disk.Directory();
  }
  assert(b_blocks.size() == 3 && b_blocks[0] == a_blocks[0] && b_blocks[2] != a_blocks[1]);
  // Another identity in the header of b's third block (its own name).
  std::vector<uint8_t> bytes(4096);
  { std::ifstream in(dir / b_blocks[2], std::ios::binary); in.read(reinterpret_cast<char*>(bytes.data()), 4096); }
  auto header = ParseBlockHeader(bytes.data(), bytes.size());
  header.identity = std::string(64, 'z');
  const auto changed = BuildBlockHeader(header);
  { std::fstream out(dir / b_blocks[2], std::ios::in | std::ios::out | std::ios::binary); out.write(reinterpret_cast<const char*>(changed.data()), std::streamsize(changed.size())); }
  // E's second block replaced by a valid block file of another size and digest.
  fs::copy_file(dir / b_blocks[1], dir / e_blocks[1], fs::copy_options::overwrite_existing);
  Disk disk(Options('l', "foreign"));
  assert(disk.Entries() == 1 && disk.Present(a->hist, Policy(), false));
  assert(!fs::exists(dir / b_blocks[2]) && !fs::exists(dir / e_blocks[1]) && !fs::exists(dir / e_blocks[0]));
  assert(fs::exists(dir / a_blocks[0]) && fs::exists(dir / a_blocks[1]) && disk.Blocks() == 2);
  assert(disk.Bytes() == DiskBytes(dir));
  Restores(disk, *a);
}

// One changed byte in a shared block: the read fails (checksum), the block and every state that lists it leave.
void DamagedBlockAtRead() {
  const auto ids = Tokens(3 * kRows);
  const auto a = Make(Prefix(ids, 2 * kRows), 0, 25), b = Make(ids, 0, 26), e = Make(Tokens(2 * kRows, 300), 0, 27);
  Disk disk(Options('m', "damaged"));
  for (const auto& s : {a, b, e}) SpillOk(disk, s);
  const auto meta = disk.Best(a->hist, Policy(), false, Any);
  Corrupt(disk.Directory() / meta->blocks[0], HeaderBytes(disk.Directory() / meta->blocks[0]) + 1000);
  const auto status = StageWait(disk, *meta);
  assert(status.state == StageState::Failed && status.reason == "checksum");
  assert(disk.Entries() == 1 && disk.Present(e->hist, Policy(), false) && !fs::exists(disk.Directory() / meta->blocks[0]));
  assert(!disk.Ready(a->hist, Policy(), false, Any).snapshot && disk.Blocks() == 2);
  assert(disk.Bytes() == DiskBytes(disk.Directory()));
  // A changed byte in a state file's rest leaves only that state.
  const auto e_meta = disk.Best(e->hist, Policy(), false, Any);
  SpillOk(disk, b);
  Corrupt(disk.Directory() / e_meta->name, HeaderBytes(disk.Directory() / e_meta->name) + 100);
  assert(StageWait(disk, *e_meta).reason == "checksum" && disk.Entries() == 1 && disk.Blocks() == 3);
  Restores(disk, *b);
}

// An eviction during a read does not remove its blocks: the read holds the state file and pins the blocks. The
// blocks leave after the read.
void ReadPinsBlocks() {
  const auto a = Make(Tokens(2 * kRows), kRows, 28), d = Make(Tokens(2 * kRows, 300), kRows, 29);
  auto options = Options('n', "pins");
  std::atomic<bool> once = true;
  Disk* self = nullptr;
  options.before_read = [&] {
    if (!once.exchange(false)) return;
    assert(Spill(*self, d).empty() && self->Drain(kDrainS));  // needs A's state file: A leaves during the read
  };
  Disk probe(Options('n', "pins-probe"));
  SpillOk(probe, a);
  options.budget = 2 * probe.Bytes() - 4096;
  Disk disk(options);
  self = &disk;
  SpillOk(disk, a);
  const auto meta = disk.Best(a->hist, Policy(), false, Any);
  assert(StageWait(disk, *meta).state == StageState::Ready);
  assert(!disk.Present(a->hist, Policy(), false) && disk.Present(d->hist, Policy(), false));
  const auto ready = disk.Ready(a->hist, Policy(), false, Any);
  assert(ready.snapshot);
  Equal(*ready.snapshot, *a);
  for (const auto& block : meta->blocks) assert(!fs::exists(disk.Directory() / block));
  assert(disk.Blocks() == 3 && disk.Bytes() == DiskBytes(disk.Directory()));
}

// A write hook moves the gather of each new block after the hash: the spill is refused (digest), and no block and
// no state stay.
void WriteDigestChecked() {
  auto options = Options('o', "digest");
  options.write_ranges = [](std::vector<StreamRange>& ranges) { std::rotate(ranges.begin(), ranges.begin() + 1, ranges.end()); };
  Disk disk(options);
  const auto s = Make(Tokens(2 * kRows + 4), 0, 30);
  assert(Spill(disk, s).empty() && disk.Drain(kDrainS));
  assert(disk.Entries() == 0 && disk.Blocks() == 0 && logs.Has("result=refused reason=digest"));
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
}

// a lazy snapshot keeps the full blocks of its tail on the device; the writer reads them in
// chunks through the staging buffer. Rows that divide the block and rows that do not; the file equals the one of an
// eager snapshot, and the queue counts the host bytes only.
struct LazyState {
  std::shared_ptr<TestSnapshot> snapshot;   // the lazy one
  std::shared_ptr<LazySource> source;
  std::vector<uint8_t> device;              // the "device" bytes that the lazy extents read
  uint64_t lazy_bytes = 0;
};
LazyState MakeLazy(const TestSnapshot& eager, size_t settled, LazySource::Reader reader = nullptr) {
  LazyState state;
  state.device = eager.bytes.Copy();
  if (!reader) reader = [](const void* from, void* to, size_t n) { std::memcpy(to, from, n); };
  state.source = std::make_shared<LazySource>(std::move(reader), settled);
  const auto lazy = LazyIntervals(Geometry(eager), kRows, settled);
  state.lazy_bytes = LazyBytesOf(lazy);
  struct DeviceSpan { const void* pointer; size_t bytes; };
  const std::vector<DeviceSpan> spans{{state.device.data(), state.device.size()}};
  const auto parts = SplitLazyParts(spans, lazy, state.source);
  state.snapshot = std::make_shared<TestSnapshot>(eager);
  std::vector<SnapshotRange> copies;
  state.snapshot->bytes = SnapshotBytes::Compose(parts, copies);
  CopySnapshotRanges(copies, state.snapshot->bytes, true);
  return state;
}

// Device rows that change between the hash and the write, with a source that still says valid: the writer checks each chunk
// of a lazy snapshot again and refuses the spill (digest). A derived spill counts as an eager job in the queue, but its
// snapshot can hold device rows too, so its new blocks get the same check.
void LazyRowsChangeAfterHash() {
  const auto s = Make(Tokens(4 * kRows + 3), 0, 64);
  for (const bool derived : {false, true}) {
    LazyState lazy = MakeLazy(*s, 4 * kRows);
    auto options = Options('o', derived ? "lazy-digest-derived" : "lazy-digest");
    std::atomic<bool> armed = false;
    options.before_chunk = [&] { if (armed.exchange(false)) for (auto& byte : lazy.device) byte ^= 0x5a; };
    options.io_threads = 1;  // the hook runs before the first gather
    Disk disk(options);
    if (derived) {
      // The base shares the first block only: the point writes the others.
      auto ids = s->hist;
      ids.push_back(1);
      SpillOk(disk, Make(ids, 0, 65, [&](int lane, uint64_t index, uint64_t at) {
        return uint8_t(BlockByte(lane, index, at) + uint8_t(ids[0] * 7) + (index ? 1 : 0));
      }));
      armed = true;
      assert(disk.SpillDerived(s->hist, Policy(), false, false, lazy.snapshot, *lazy.snapshot, ids, 1).empty());
    } else {
      armed = true;
      assert(Spill(disk, lazy.snapshot).empty());
    }
    assert(disk.Drain(kDrainS) && !armed);
    assert(disk.Entries() == size_t(derived) && disk.Stats().refused == 1);
    assert(Find("state_disk spill").find("result=refused reason=digest") != std::string::npos);
    assert(disk.Bytes() == DiskBytes(disk.Directory()));
  }
}

void LazySpillRoundTrip() {
  for (const size_t rows : {3 * kRows, 3 * kRows + 1, 5 * kRows - 1, 5 * kRows + 77}) {
    const auto s = Make(Tokens(rows, int(rows)), rows - rows / 3, uint8_t(rows));
    LazyState lazy = MakeLazy(*s, rows - 5);
    assert(lazy.lazy_bytes > 0 && lazy.snapshot->bytes.HostBytes() == s->bytes.size() - lazy.lazy_bytes);
    assert(lazy.snapshot->bytes.size() == s->bytes.size());
    const std::string name = "lazy" + std::to_string(rows);
    auto options = Options('l', name);
    std::promise<void> release;
    std::shared_future<void> gate = release.get_future().share();
    std::atomic<int> waiting = 0;
    options.before_write = [&] { ++waiting; gate.wait(); };
    LazyStaging::Instance().ResetPeak();
    {
      Disk disk(options);
      assert(Spill(disk, lazy.snapshot).empty());
      while (waiting == 0) std::this_thread::yield();
      // The queue pins the host bytes only (the old path pinned the whole payload).
      assert(disk.QueuedBytes() == lazy.snapshot->bytes.HostBytes() && disk.QueuedBytes() < s->bytes.size());
      release.set_value();
      assert(disk.Drain(kDrainS));
      assert(disk.Entries() == 1 && disk.QueuedBytes() == 0 && lazy.source->Reads() > 0);
      Restores(disk, *s);  // byte-identical to the eager snapshot
      // The restore of a lazily written file is counted and logged (the night summary reads it).
      assert(disk.Stats().lazy_written == 1 && disk.Stats().lazy_read >= 1);
      assert(Find("state_disk read").find(" lazy=1") != std::string::npos);
      assert(Find("result=written").find(" lazy=" + std::to_string(lazy.lazy_bytes)) != std::string::npos);
      assert(disk.Bytes() == DiskBytes(disk.Directory()));
    }
    assert(LazyStaging::Instance().Peak() <= 3);  // io_threads 3: one 8 MiB staging buffer for each reader
    fs::remove_all(Root() / ".cache" / name);
  }
}

// The slot rows change before the writer reads them (the source ends): the write is refused ("lost"), nothing stays on
// disk, the queue count returns to zero, and the disk takes the next spill.
void LazySourceLost() {
  const auto s = Make(Tokens(4 * kRows + 3), 2 * kRows, 61);
  for (const char* when : {"queued", "blocks"}) {
    LazyState lazy = MakeLazy(*s, 4 * kRows);
    auto options = Options('m', std::string("lost-") + when);
    std::atomic<bool> fired = false;
    if (when == std::string("queued")) options.before_write = [&] { lazy.source->Invalidate(); };
    if (when == std::string("blocks")) options.after_blocks = nullptr, options.before_chunk = [&] {
      if (!fired.exchange(true)) lazy.source->Invalidate();
    };
    Disk disk(options);
    assert(Spill(disk, lazy.snapshot).empty() && disk.Drain(kDrainS));
    assert(disk.Entries() == 0 && disk.Blocks() == 0 && disk.QueuedBytes() == 0 && logs.Has("result=refused reason=lost"));
    for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
    // The same disk takes an eager spill afterwards.
    SpillOk(disk, s);
    Restores(disk, *s);
    fs::remove_all(Root() / ".cache" / (std::string("lost-") + when));
  }
}

// Review finding 6 (round 3): the source ends in the middle of pass 1, the digest step that reads every lazy extent once
// before any file is written. The reader ends the source on its second read (a helper thread calls Invalidate, which waits
// for the read in progress; the reader leaves once the source shows invalid, so there is no timing luck). The later reads
// throw SnapshotLost, the write is refused ("lost") before any payload chunk, and nothing stays on disk.
void LazySourceLostInPass1() {
  const auto s = Make(Tokens(6 * kRows + 3), 2 * kRows, 62);
  std::atomic<int> reads = 0, chunks = 0;
  std::shared_ptr<LazySource> source;
  std::vector<std::thread> helpers;
  std::mutex helpers_mutex;
  LazyState lazy = MakeLazy(*s, 5 * kRows, [&](const void* from, void* to, size_t n) {
    if (++reads == 2) {
      std::lock_guard lock(helpers_mutex);
      helpers.emplace_back([&] { source->Invalidate(); });
      while (source->Valid()) std::this_thread::yield();  // Invalidate marks the source first, then waits for this read
    }
    std::memcpy(to, from, n);
  });
  source = lazy.source;
  auto options = Options('m', "lost-pass1");
  options.before_chunk = [&] { ++chunks; };
  Disk disk(options);
  assert(Spill(disk, lazy.snapshot).empty() && disk.Drain(kDrainS));
  for (auto& helper : helpers) helper.join();
  assert(reads >= 2 && !source->Valid());  // the source ended while the second read ran
  assert(chunks == 0);                     // pass 1 failed: no payload chunk was written
  assert(disk.Entries() == 0 && disk.Blocks() == 0 && disk.QueuedBytes() == 0 && logs.Has("result=refused reason=lost"));
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
  SpillOk(disk, s);
  Restores(disk, *s);
  fs::remove_all(Root() / ".cache" / "lost-pass1");
}

// a lazy job whose source ended leaves the queue at once. It does not wait for the
// writer to find the loss (a slow disk would keep its host bytes and its place in the daily estimate for minutes).
void LazyLostLeavesQueue() {
  const auto first = Make(Tokens(2 * kRows + 3, 1), kRows, 71);
  const auto second = Make(Tokens(3 * kRows + 5, 900), kRows, 72);
  LazyState lazy = MakeLazy(*second, 3 * kRows);
  auto options = Options('q', "lazy-lost-queue");
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  std::atomic<int> waiting = 0;
  options.before_write = [&] { ++waiting; gate.wait(); };
  const auto refused_lost = [&] {
    std::lock_guard lock(logs.mutex);
    return std::count_if(logs.lines.begin(), logs.lines.end(), [](const auto& line) { return line.find("result=refused reason=lost") != std::string::npos; });
  };
  const auto lost_before = refused_lost();
  Disk disk(options);
  assert(Spill(disk, first).empty());
  while (waiting == 0) std::this_thread::yield();  // the writer holds the first job
  assert(Spill(disk, lazy.snapshot).empty());
  const uint64_t both = disk.QueuedBytes();
  assert(both == first->bytes.size() + lazy.snapshot->bytes.HostBytes());
  assert(disk.DropLost() == 0);  // the source is still valid
  lazy.source->Invalidate();
  assert(disk.DropLost() == 1 && disk.QueuedBytes() == first->bytes.size());
  assert(disk.DropLost() == 0);
  assert(Find("queue_drop").find("reason=lost") != std::string::npos);
  release.set_value();
  assert(disk.Drain(kDrainS));
  assert(disk.Entries() == 1 && disk.QueuedBytes() == 0 && refused_lost() == lost_before);
  assert(lazy.source->Reads() == 0);  // the dropped job never read the device
  fs::remove_all(Root() / ".cache" / "lazy-lost-queue");
}

// Safety net: device rows that change under a valid source (a missed invalidation) give another digest in the block
// write, and the write is refused ("digest"), never stored under the wrong name.
void LazyChangedRowsRefused() {
  const auto s = Make(Tokens(3 * kRows + 5), kRows, 62);
  LazyState lazy = MakeLazy(*s, 3 * kRows);
  auto options = Options('n', "lazy-changed");
  options.io_threads = 1;  // one block at a time: the first chunk hook runs before every block's gather
  std::atomic<bool> fired = false;
  options.after_blocks = nullptr;
  options.before_chunk = [&] {
    if (fired.exchange(true)) return;
    const auto lazy_ranges = LazyIntervals(Geometry(*s), kRows, 3 * kRows);
    lazy.device[lazy_ranges.front().offset + 5] ^= 0x40;  // the first lazy byte region changes
  };
  Disk disk(options);
  assert(Spill(disk, lazy.snapshot).empty() && disk.Drain(kDrainS));
  assert(disk.Entries() == 0 && disk.Blocks() == 0 && logs.Has("result=refused reason=digest"));
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
}

// A and B share a block; a read of A finds it bad while a spill of C pins it: A and B leave, C is refused (damaged),
// and the block leaves after the last pin.
void BadBlockWhileShared() {
  const auto ids = Tokens(4 * kRows);
  const auto a = Make(Prefix(ids, kRows + 3), 0, 31), b = Make(Prefix(ids, 2 * kRows + 3), 0, 32);
  const auto c = Make(ids, 0, 33);
  auto options = Options('p', "badshared");
  Disk* self = nullptr;
  std::string shared;
  std::atomic<bool> armed = false;
  options.after_blocks = [&] {  // C's new blocks are on disk; its pin holds A's block 0
    if (!armed) return;
    const auto meta = self->Best(a->hist, Policy(), false, Any);
    Corrupt(self->Directory() / shared, HeaderBytes(self->Directory() / shared) + 10);
    assert(StageWait(*self, *meta).reason == "checksum");
    assert(self->Entries() == 0 && fs::exists(self->Directory() / shared));  // pinned: the file stays
  };
  Disk disk(options);
  self = &disk;
  SpillOk(disk, a);
  SpillOk(disk, b);
  shared = disk.Best(a->hist, Policy(), false, Any)->blocks[0];
  armed = true;
  assert(Spill(disk, c).empty() && disk.Drain(kDrainS));
  assert(logs.Has("result=refused reason=damaged") && disk.Entries() == 0 && disk.Blocks() == 0);
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
}

// Two equal blocks in one state: one block file, two references, a correct restore, and a clean removal.
void DuplicateBlockInState() {
  const Fill same = [](int lane, uint64_t, uint64_t at) { return uint8_t(at * 3 + lane + 1); };
  const auto s = Make(Tokens(3 * kRows), 0, 34, same, {{3, 0}});
  auto options = Options('q', "dup");
  {
    Disk disk(options);
    SpillOk(disk, s);
    const auto meta = disk.Best(s->hist, Policy(), false, Any);
    assert(meta->blocks.size() == 3 && meta->blocks[0] == meta->blocks[1] && disk.Blocks() == 1);
    assert(Field(Find("result=written"), "new_blocks") == 1 && disk.Bytes() == DiskBytes(disk.Directory()));
    Restores(disk, *s);
  }
  options.budget = 4096;  // the restart evicts the state: both references go, and the block with them
  Disk disk(options);
  assert(disk.Entries() == 0 && disk.Blocks() == 0 && Files(disk.Directory(), ".block").empty());
}

// 6 turns of one session: the newest 2 older states stay; a shared state and a state with a read in progress stay,
// and that read succeeds.
void PruneBranch() {
  const auto ids = Tokens(7 * kRows);
  std::vector<std::shared_ptr<TestSnapshot>> turns;
  for (size_t k = 1; k <= 6; ++k) turns.push_back(Make(Prefix(ids, k * kRows + 1), 0, uint8_t(40 + k)));
  {
    Disk disk(Options('r', "prune"));
    for (size_t k = 0; k < 5; ++k) SpillOk(disk, turns[k]);
    assert(disk.Entries() == 3 && disk.Stats().pruned == 2 && Field(Find("result=written"), "pruned") == 1);
    assert(!disk.Present(turns[0]->hist, Policy(), false) && !disk.Present(turns[1]->hist, Policy(), false));
    assert(disk.Blocks() == 5 && disk.Bytes() == DiskBytes(disk.Directory()));
    Restores(disk, *turns[2]);
  }
  auto options = Options('r', "prune2");
  std::atomic<bool> once = true;
  Disk* self = nullptr;
  options.before_read = [&] {
    if (!once.exchange(false)) return;
    for (size_t k = 2; k < 6; ++k) assert(Spill(*self, turns[k]).empty() && self->Drain(kDrainS));
  };
  Disk disk(options);
  self = &disk;
  SpillOk(disk, turns[0]);
  SpillOk(disk, turns[1], true);
  const auto meta = disk.Best(turns[0]->hist, Policy(), false, Any);
  assert(StageWait(disk, *meta).state == StageState::Ready);  // turns 3 to 6 spill during the read
  assert(disk.Present(turns[0]->hist, Policy(), false) && disk.Present(turns[1]->hist, Policy(), false));
  assert(!disk.Present(turns[2]->hist, Policy(), false) && disk.Entries() == 5);
  const auto ready = disk.Ready(turns[0]->hist, Policy(), false, Any);
  Equal(*ready.snapshot, *turns[0]);
}

// ---- the branch ladder ----

// The ladder at 1/256 of the engine sizes: near bands of 16 rows to 128, mid bands of 64 to 512, far bands of 256.
// A turn of 20 tokens stands for 5,000; 880 tokens for 225K; 800 for 205K.
constexpr size_t kTurn = 20, kTip = 880;
StateDiskOptions LadderOptions(char id, const std::string& name, bool ladder = true) {
  auto options = Options(id, name);
  options.ladder = ladder;
  options.ladder_near = 128, options.ladder_near_band = 16;
  options.ladder_mid = 512, options.ladder_mid_band = 64;
  options.ladder_far_band = 256;
  return options;
}
// One branch: a state at each turn end up to kTip, and a frontier at 870 and 875 (two states in the tip's band 0).
std::vector<std::shared_ptr<TestSnapshot>> LadderBranch(const std::vector<int>& ids) {
  std::vector<std::shared_ptr<TestSnapshot>> turns;
  for (size_t n = kTurn; n < kTip; n += kTurn) turns.push_back(Make(Prefix(ids, n), 0, uint8_t(n)));
  turns.push_back(Make(Prefix(ids, 870), 0, 1));
  turns.push_back(Make(Prefix(ids, 875), 0, 2));
  turns.push_back(Make(Prefix(ids, kTip), 0, 3));
  return turns;
}
// The lengths of the branch's states that are on disk.
std::vector<size_t> Kept(Disk& disk, const std::vector<std::shared_ptr<TestSnapshot>>& turns) {
  std::vector<size_t> kept;
  for (const auto& s : turns) if (disk.Present(s->hist, Policy(), false)) kept.push_back(s->hist.size());
  return kept;
}
// A prompt that leaves the branch after `at` tokens.
std::vector<int> Diverge(const std::vector<int>& ids, size_t at) {
  auto key = Prefix(ids, at);
  for (int i = 0; i < 40; ++i) key.push_back(5000 + i);
  return key;
}

// LadderKeepsBands: below the tip, each bucket keeps its longest state, and the newest 2 older states stay. A bucket is
// an aligned range of positions [k w, (k + 1) w); its width w comes from the state's distance below the tip (16 rows
// nearer than 128, 64 nearer than 512, else 256). The widths nest, so the longest state of a wide bucket was the longest
// of its narrow bucket too, and the set stays stable as the tip moves on. A prompt that leaves the branch x tokens
// below the tip finds a state at most 2 widths below x. Trunk keeps only 2 older states: the prompt that leaves at the
// "205K" point finds none.
void LadderKeepsBands() {
  const auto ids = Tokens(kTip + 40);
  const auto turns = LadderBranch(ids);
  Disk disk(LadderOptions('L', "ladder"));
  for (const auto& s : turns) SpillOk(disk, s);
  // The set after the 46 spills in order (each Prune applies the rule to the states that the earlier Prunes kept).
  // Near: 875 (870 is in the same bucket [864, 880) but stays as one of the newest 2), 860, ..., 760. Mid buckets of
  // 64: 740, 700, 620, 560, 500, 440, 380. Far buckets of 256: 300 ([256, 512); 380 is still mid) and 240 ([0, 256)).
  const std::vector<size_t> want = {240, 300, 380, 440, 500, 560, 620, 700, 740, 760, 780, 800, 820, 840, 860, 870,
                                    875, kTip};
  assert(Kept(disk, turns) == want);
  assert(disk.Entries() == want.size() && disk.Bytes() == DiskBytes(disk.Directory()));
  assert(disk.Stats().pruned == turns.size() - want.size());
  for (size_t x = 250; x < kTip; x += 5) {
    const auto meta = disk.Best(Diverge(ids, x), Policy(), false, Any);
    const size_t d = kTip - x, width = d < 128 ? 16 : d < 512 ? 64 : 256;
    // A turn is 20 tokens: no state exists nearer than that below x.
    assert(meta && meta->key.size() <= x && meta->key.size() + std::max(2 * width, kTurn) >= x);
  }
  Restores(disk, *turns[800 / kTurn - 1]);  // a rung restores the bytes that its spill wrote
}

// LadderOff: ladder=false keeps today's set (the tip and the newest 2 older states) and today's pruned count. The ladder
// writes no byte more than today (Part A costs 0 new write bytes: the K2 line of the day ledger).
void LadderOff() {
  const auto ids = Tokens(kTip + 40);
  const auto turns = LadderBranch(ids);
  auto off_options = LadderOptions('M', "ladder-off", false), on_options = LadderOptions('M', "ladder-on");
  off_options.today = on_options.today = [] { return std::string("2026-11-17"); };
  Disk off(off_options), on(on_options);
  for (const auto& s : turns) SpillOk(off, s), SpillOk(on, s);
  assert(off.Stats().written == turns.size() && on.Stats().written == turns.size());
  assert((Kept(off, turns) == std::vector<size_t>{870, 875, kTip}));
  assert(off.Stats().pruned == turns.size() - 3 && !off.Best(Diverge(ids, 805), Policy(), false, Any));
  assert(on.DayWritten() == off.DayWritten() && on.Stats().written_bytes == off.Stats().written_bytes);
  assert(on.Stats().blocks_written == off.Stats().blocks_written);
}

// LadderEvictOrder: under a squeeze (a restart with fewer state files allowed), the superseded state that is not a rung
// leaves first (870), then the rungs from the least recently used (240, then 300); the tip and an unrelated live state
// stay. The evict line says rung=0 or rung=1. After the restart (rung marks are in memory only), the start marks the
// rungs again before it evicts.
void LadderEvictOrder() {
  const auto ids = Tokens(kTip + 40);
  const auto turns = LadderBranch(ids);
  const auto live = Make(Tokens(300, 77), 0, 9);
  size_t entries = 0;
  {
    Disk disk(LadderOptions('N', "ladder-evict"));
    SpillOk(disk, live);
    for (const auto& s : turns) SpillOk(disk, s);
    entries = disk.Entries();
  }
  {
    std::lock_guard lock(logs.mutex);
    logs.lines.clear();
  }
  auto options = LadderOptions('N', "ladder-evict");
  options.max_states = entries - 3;
  Disk disk(options);
  assert(disk.Entries() == entries - 3);
  std::vector<std::string> evicts;
  {
    std::lock_guard lock(logs.mutex);
    for (const auto& line : logs.lines) if (line.starts_with("state_disk evict")) evicts.push_back(line);
  }
  assert(evicts.size() == 3);
  assert(Field(evicts[0], "tokens") == 870 && Field(evicts[0], "rung") == 0 && Field(evicts[0], "superseded") == 1);
  assert(Field(evicts[1], "tokens") == 240 && Field(evicts[1], "rung") == 1);
  assert(Field(evicts[2], "tokens") == 300 && Field(evicts[2], "rung") == 1);
  assert(disk.Present(live->hist, Policy(), false) && disk.Present(turns.back()->hist, Policy(), false));
}

// LadderDefaultOff: the ladder is off by default, so the default path
// equals the earlier one: the prune rule, the evict order and the evict line (no " rung=" field).
void LadderDefaultOff() {
  assert(!StateDiskOptions{}.ladder);
  const auto ids = Tokens(kTip + 40);
  const auto turns = LadderBranch(ids);
  const auto live = Make(Tokens(300, 77), 0, 9);
  size_t entries = 0;
  {
    Disk disk(LadderOptions('Q', "ladder-default", false));
    SpillOk(disk, live);
    for (const auto& s : turns) SpillOk(disk, s);
    entries = disk.Entries();
  }
  {
    std::lock_guard lock(logs.mutex);
    logs.lines.clear();
  }
  auto options = LadderOptions('Q', "ladder-default", false);
  options.max_states = entries - 1;
  Disk disk(options);
  std::vector<std::string> evicts;
  {
    std::lock_guard lock(logs.mutex);
    for (const auto& line : logs.lines) if (line.starts_with("state_disk evict")) evicts.push_back(line);
  }
  assert(evicts.size() == 1 && Field(evicts[0], "superseded") == 1);
  assert(evicts[0].find(" rung=") == std::string::npos);
}

// LadderRestart: a restart and the next write of the branch keep the same set as one process that never stopped.
void LadderRestart() {
  const auto ids = Tokens(kTip + 40);
  auto turns = LadderBranch(ids);
  const auto next = Make(Prefix(ids, kTip + 20), 0, 4);
  {
    Disk disk(LadderOptions('O', "ladder-restart"));
    for (const auto& s : turns) SpillOk(disk, s);
  }
  Disk restarted(LadderOptions('O', "ladder-restart"));
  SpillOk(restarted, next);
  Disk reference(LadderOptions('P', "ladder-reference"));
  for (const auto& s : turns) SpillOk(reference, s);
  SpillOk(reference, next);
  turns.push_back(next);
  assert(Kept(restarted, turns) == Kept(reference, turns));
  assert(restarted.Entries() == reference.Entries());
}

// ---- derived spills: the fork point at release ----

// A point snapshot whose trunk blocks below `blocks` hold zero bytes: the engine copies only the rest of a fork point to
// the host, so a writer that reads those blocks gets other bytes (its digest check or the restore fails).
std::shared_ptr<TestSnapshot> Hollow(const std::vector<int>& hist, uint8_t seed, uint64_t blocks) {
  const uint8_t session = uint8_t(hist[0] * 7);
  return Make(hist, 0, seed, [=](int lane, uint64_t index, uint64_t at) {
    return lane == 0 && index < blocks ? uint8_t(0) : uint8_t(BlockByte(lane, index, at) + session);
  });
}
std::string Derive(Disk& disk, const std::shared_ptr<TestSnapshot>& s, const std::vector<int>& base, uint64_t blocks) {
  return disk.SpillDerived(s->hist, Policy(), false, false, s, *s, base, blocks);
}

// DerivedSharesBase: a fork point 3 blocks and 20 rows into a tail of 6 trunk blocks and 1 MTP block. Its derived
// spill takes trunk blocks 0 to 2 from the tail, writes no block, and the day ledger charges its state file only. A read
// gives the bytes of the full point snapshot. After a restart (the tail's digests come from its header), a second
// derived spill does the same.
void DerivedSharesBase() {
  const auto ids = Tokens(6 * kRows + 40);
  const auto tail = Make(ids, kRows + 3, 60);
  const size_t p = 3 * kRows + 20, q = 4 * kRows + 8;
  const auto point = Make(Prefix(ids, p), 0, 61), second = Make(Prefix(ids, q), 0, 62);
  auto options = Options('D', "derived");
  options.today = [] { return std::string("2026-11-17"); };
  {
    Disk disk(options);
    SpillOk(disk, tail);
    const uint64_t before = disk.DayWritten(), blocks = disk.Stats().blocks_written;
    assert(Derive(disk, Hollow(point->hist, 61, 3), tail->hist, 3).empty() && disk.Drain(kDrainS));
    const auto line = Find("result=written");
    assert(Field(line, "tokens") == p && Field(line, "new_blocks") == 0 && Field(line, "shared") == 3);
    assert(Field(line, "derived") == 3);
    const auto meta = disk.Best(point->hist, Policy(), false, Any);
    assert(meta && meta->key.size() == p && fs::file_size(disk.Directory() / meta->name) == meta->file_bytes);
    assert(disk.DayWritten() - before == meta->file_bytes && Field(line, "written") == meta->file_bytes);
    assert(disk.Stats().blocks_written == blocks && disk.Bytes() == DiskBytes(disk.Directory()));
    Restores(disk, *point);
    Restores(disk, *tail);
  }
  Disk disk(options);
  Restores(disk, *point);
  assert(Derive(disk, Hollow(second->hist, 62, 4), tail->hist, 4).empty() && disk.Drain(kDrainS));
  assert(Field(Find("result=written"), "new_blocks") == 0);
  Restores(disk, *second);
}

// DerivedRefusals: the base is not on disk when the writer comes (its spill was refused or evicted): reason=base, and
// no file. A point that is not a prefix of the base, or more base blocks than the point's full blocks: policy (not
// queued). A point with MTP rows: mtp (v1; the MTP lane is not derived).
void DerivedRefusals() {
  const auto ids = Tokens(6 * kRows + 40);
  const auto tail = Make(ids, 0, 63);
  const size_t p = 3 * kRows + 20;
  const auto point = Hollow(Prefix(ids, p), 64, 3);
  Disk disk(Options('E', "derived-refused"));
  assert(Derive(disk, point, tail->hist, 3).empty() && disk.Drain(kDrainS));
  assert(Find("state_disk spill tokens=" + std::to_string(p)).find("result=refused reason=base") != std::string::npos);
  assert(!disk.Present(point->hist, Policy(), false) && disk.Entries() == 0 && disk.Blocks() == 0);
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
  SpillOk(disk, tail);
  assert(Derive(disk, point, tail->hist, 4) == "policy");
  auto other = ids;
  other[5] = 999;
  assert(Derive(disk, point, other, 3) == "policy");
  assert(Derive(disk, point, Prefix(ids, p), 3) == "policy");
  assert(Derive(disk, Make(Prefix(ids, p), kRows + 1, 65), tail->hist, 3) == "mtp");
  assert(disk.Entries() == 1);
}

// CRU-M2: When a full queue drops superseded prefix P (40K) for a derived fork point F (60K) whose base tail T (100K)
// sits behind P in the queue, F must never be placed ahead of T. T writes first, then F derives its trunk blocks from
// T and restores bit-for-bit, ahead of unrelated job U queued behind T.
void DerivedSupersessionKeepsBaseFirst() {
  struct CompactKvlSnapshot {
    std::vector<int> hist;
    RetainedPrefix retained;
    ConversationResume resume;
    SnapshotBytes bytes;
    std::vector<std::pair<int, int>> qsa_layout;
    bool qsa_pool_bf16 = true;
    int kv_layout = kQsaKvLayoutQ8Q4_1;
  };
  constexpr size_t kBlockRows = 4096;
  constexpr size_t kPTokens = 40000;
  constexpr size_t kFTokens = 60000;
  constexpr size_t kTTokens = 100000;
  constexpr size_t kUTokens = 5000;
  constexpr uint64_t kDerivedBlocks = kFTokens / kBlockRows;  // 14 full blocks (57,344 rows)
  const Layout layout = {{3, kQsaRawSlots}};
  const auto span_bytes = [&](size_t rows) {
    uint64_t b = 0;
    for (const auto& sp : QsaSnapshotSpans(kQsaKvLayoutQ8Q4_1, kQsaRawSlots, rows, true)) b += sp.bytes;
    return b;
  };
  const auto make_fast = [&](const std::vector<int>& hist, uint8_t rest_seed, uint64_t hollow_blocks) {
    auto s = std::make_shared<CompactKvlSnapshot>();
    s->hist = hist;
    RetainedPrefix::FromFields({hist.size(), hist.size() - 1, hist.size() - 2, 1}, s->retained);
    s->resume.length = hist.size();
    s->resume.prompt_only = true;
    s->resume.next_id = -1;
    s->qsa_layout = layout;
    const uint64_t total = kHead + span_bytes(hist.size()) + kTail;
    s->bytes = SnapshotBytes(size_t(total));
    const BlockPlan plan = PlanBlocks(SnapshotGeometry{layout, kQsaKvLayoutQ8Q4_1, hist.size(), 0, kHead, kTail, total,
                                                       kLayers, true},
                                      kBlockRows);
    assert(!plan.whole && plan.blocks.size() == hist.size() / kBlockRows);
    for (const auto& blk : plan.blocks) {
      const uint8_t val = blk.index < hollow_blocks ? uint8_t(0) : uint8_t(0x30 + (blk.index * 11) % 199);
      ForEachStreamPiece(blk.ranges, 0, RangeBytes(blk.ranges), [&](uint64_t off, uint64_t, uint64_t count) {
        s->bytes.ForEachPiece(size_t(off), size_t(count), [&](const SnapshotChunk& c, size_t in, size_t n, size_t) {
          std::memset(c.host + in, val, n);
        });
      });
    }
    ForEachStreamPiece(plan.rest, 0, RangeBytes(plan.rest), [&](uint64_t off, uint64_t, uint64_t count) {
      s->bytes.ForEachPiece(size_t(off), size_t(count), [&](const SnapshotChunk& c, size_t in, size_t n, size_t) {
        std::memset(c.host + in, rest_seed, n);
      });
    });
    return s;
  };

  const auto branch = Tokens(kTTokens, 17);
  const auto snap_w = make_fast(Tokens(kUTokens, 301), 1, 0);
  const auto snap_p = make_fast(Prefix(branch, kPTokens), 2, 0);
  const auto snap_t = make_fast(branch, 3, 0);
  const auto snap_u = make_fast(Tokens(kUTokens, 401), 4, 0);
  const auto snap_f_full = make_fast(Prefix(branch, kFTokens), 5, 0);
  const auto snap_f_hollow = make_fast(Prefix(branch, kFTokens), 5, kDerivedBlocks);

  const uint64_t p_bytes = snap_p->bytes.size();
  const uint64_t t_bytes = snap_t->bytes.size();
  const uint64_t u_bytes = snap_u->bytes.size();
  const uint64_t f_bytes = snap_f_hollow->bytes.size();
  // Queue fits P + T + U, overflows on P + T + U + F, and fits T + U + F once P is dropped.
  assert(f_bytes > p_bytes);
  const uint64_t queue_cap = t_bytes + u_bytes + f_bytes + 4096;
  assert(p_bytes + t_bytes + u_bytes <= queue_cap);
  assert(p_bytes + t_bytes + u_bytes + f_bytes > queue_cap);

  auto options = Options('F', "derived-supersession-m2");
  options.block_rows = kBlockRows;
  options.qsa_pool_bf16 = true;
  options.kv_layout = kQsaKvLayoutQ8Q4_1;
  options.queue_bytes = queue_cap;
  options.budget = uint64_t(1) << 30;
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  std::atomic<int> waiting = 0;
  options.before_write = [&] {
    if (++waiting == 1) gate.wait();
  };

  size_t log_start = 0;
  {
    std::lock_guard lock(logs.mutex);
    log_start = logs.lines.size();
  }
  StateDisk<CompactKvlSnapshot> disk(options);
  assert(disk.Spill(snap_w->hist, Policy(), false, false, false, snap_w, *snap_w).empty());
  while (waiting == 0) std::this_thread::yield();  // writer holds W

  // Waiting queue order: [P (40K), T (100K), U (5K)].
  assert(disk.Spill(snap_p->hist, Policy(), false, false, false, snap_p, *snap_p).empty());
  assert(disk.Spill(snap_t->hist, Policy(), false, false, false, snap_t, *snap_t).empty());
  assert(disk.Spill(snap_u->hist, Policy(), false, false, false, snap_u, *snap_u).empty());
  assert(disk.QueueFull(f_bytes));

  // F (60K, derived from base T) supersedes P (40K) and drops P, but MUST stay behind its base T (and ahead of U).
  assert(disk.SpillDerived(snap_f_hollow->hist, Policy(), false, false, snap_f_hollow, *snap_f_hollow, snap_t->hist,
                           kDerivedBlocks)
             .empty());
  assert(!disk.Waiting(snap_p->hist, Policy(), false));
  assert(disk.Waiting(snap_t->hist, Policy(), false));
  assert(disk.Waiting(snap_f_hollow->hist, Policy(), false));
  assert(disk.Waiting(snap_u->hist, Policy(), false));

  release.set_value();
  assert(disk.Drain(kDrainS));
  assert(disk.Present(snap_t->hist, Policy(), false));
  assert(disk.Present(snap_f_hollow->hist, Policy(), false));
  assert(disk.Present(snap_u->hist, Policy(), false));
  assert(!disk.Present(snap_p->hist, Policy(), false));

  const auto write_pos = [&](size_t tokens) {
    std::lock_guard lock(logs.mutex);
    const std::string needle = "state_disk spill tokens=" + std::to_string(tokens) + " ";
    for (size_t i = log_start; i < logs.lines.size(); ++i) {
      if (logs.lines[i].rfind(needle, 0) == 0 && logs.lines[i].find("result=written") != std::string::npos) return i;
    }
    assert(false);
    return size_t(0);
  };
  const size_t pos_t = write_pos(kTTokens);
  const size_t pos_f = write_pos(kFTokens);
  // U shares kUTokens with W, so locate U as the second written 5000-token line.
  size_t pos_u = 0;
  {
    std::lock_guard lock(logs.mutex);
    const std::string needle = "state_disk spill tokens=" + std::to_string(kUTokens) + " ";
    int seen = 0;
    for (size_t i = log_start; i < logs.lines.size(); ++i) {
      if (logs.lines[i].rfind(needle, 0) == 0 && logs.lines[i].find("result=written") != std::string::npos) {
        if (++seen == 2) { pos_u = i; break; }
      }
    }
  }
  assert(pos_t < pos_f && pos_f < pos_u);

  // Restore F and confirm its 14 trunk blocks were derived bit-for-bit from T.
  const auto meta_f = disk.Best(snap_f_full->hist, Policy(), false, Any);
  assert(meta_f && meta_f->key.size() == kFTokens);
  for (int i = 0; i < 4000; ++i) {
    const auto st = disk.Stage(*meta_f, UINT64_MAX);
    if (st.state != StageState::Reading) {
      assert(st.state == StageState::Ready);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  const auto ready = disk.Ready(snap_f_full->hist, Policy(), false, Any);
  assert(ready.snapshot && ready.snapshot->bytes == snap_f_full->bytes);
  disk.Consume(ready);
  fs::remove_all(options.root);
}

// The state file limit (max_states): the least recently used leaves.
void StateFileLimit() {
  auto options = Options('s', "limit");
  options.max_states = 8;
  Disk disk(options);
  for (int k = 0; k < 9; ++k) SpillOk(disk, Make(Tokens(kRows + 1, 100 * k), 0, uint8_t(k)));
  assert(disk.Entries() == 8 && !disk.Present(Tokens(kRows + 1, 0), Policy(), false));
  assert(disk.Present(Tokens(kRows + 1, 800), Policy(), false) && disk.Bytes() == DiskBytes(disk.Directory()));
}

// A stop after the last new block: the state file is written, and the next start restores it. The ledger has the bytes of
// that file too, so the next start counts them against the daily limit.
void StopFinishesState() {
  auto options = Options('t', "stop");
  options.today = [] { return std::string("2026-12-30"); };
  std::promise<void> blocks_done;
  options.after_blocks = [&] {
    blocks_done.set_value();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the destructor sets the stop flag meanwhile
  };
  const auto s = Make(Tokens(3 * kRows), kRows, 50);
  {
    Disk disk(options);
    assert(Spill(disk, s).empty());
    blocks_done.get_future().wait();
  }
  options.after_blocks = nullptr;
  Disk disk(options);
  assert(disk.Entries() == 1 && disk.Blocks() == 4);
  assert(disk.DayWritten() == DiskBytes(disk.Directory()));
  Restores(disk, *s);
}

// Security review H-3: an exception after the new blocks have their names, or on the thread that writes one,
// refuses the spill and leaves no file and no pin. The next spill of the same state writes all of it.
void FaultLeavesNoBlock() {
  using Hook = std::function<void(StateDiskOptions&, std::function<void()>)>;
  const std::vector<Hook> hooks = {
      [](StateDiskOptions& options, std::function<void()> fault) { options.after_blocks = std::move(fault); },
      [](StateDiskOptions& options, std::function<void()> fault) { options.after_ledger = std::move(fault); },
      [](StateDiskOptions& options, std::function<void()> fault) { options.before_chunk = std::move(fault); }};
  for (const auto& hook : hooks) {
    auto options = Options('9', "fault-blocks");
    std::atomic<bool> armed = true;
    hook(options, [&] { if (armed.exchange(false)) throw std::runtime_error("broken"); });
    Disk disk(options);
    const auto s = Make(Tokens(3 * kRows), kRows, 50);
    SpillOk(disk, s);
    assert(!armed && disk.Entries() == 0 && disk.Blocks() == 0 && disk.Bytes() == 0 && disk.Stats().refused == 1);
    assert(DiskBytes(disk.Directory()) == 0 && Files(disk.Directory(), "").size() == 1);  // .lock
    SpillOk(disk, s);
    assert(disk.Entries() == 1 && disk.Blocks() == 4 && disk.Bytes() == DiskBytes(disk.Directory()));
    Restores(disk, *s);
    for (const auto& file : Files(disk.Directory(), "")) if (file.filename() != ".lock") fs::remove(file);
  }
}

// The ledger counts each block at its rename: an I/O error in the third of 3 new blocks leaves the
// first 2 in the ledger, and no file.
void LedgerPerBlock() {
  auto options = Options('u', "ledger");
  options.io_threads = 1;
  std::atomic<int> calls = 0;
  options.io_fault = [&](const void*) { return ++calls == 3 ? EIO : 0; };
  Disk disk(options);
  const auto s = Make(Tokens(3 * kRows), 0, 51, nullptr, {{3, 0}});
  assert(Spill(disk, s).empty() && disk.Drain(kDrainS));
  assert(logs.Has("result=refused reason=io errno=5") && disk.Entries() == 0 && disk.Blocks() == 0);
  const auto plan = PlanBlocks(Geometry(*s), kRows);
  BlockHeader header{options.identity, kLocalTenant, {}, RangeBytes(plan.blocks[0].ranges), 0,
                     std::vector<uint64_t>(StateChunks(RangeBytes(plan.blocks[0].ranges)))};
  const uint64_t block_file = BuildBlockHeader(header).size() + StateRoundUp(header.payload);
  assert(disk.DayWritten() == 2 * block_file && disk.Stats().written_bytes == 2 * block_file);
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
}

// Eight block writers on a disk with slow syncs: the lock of the shared ledger has a bounded wait, and a writer that did
// not get it in time left its bytes out of the ledger.
void LedgerWithSlowSyncs() {
  auto options = Options('u', "ledger-slow");
  options.io_threads = 8;
  options.today = [] { return std::string("2026-12-30"); };
  Disk disk(options);
  const auto s = Make(Tokens(12 * kRows), 0, 56, nullptr, {{3, 0}});
  sync_delay_ms = 60;
  const bool written = Spill(disk, s).empty() && disk.Drain(kDrainS);
  sync_delay_ms = 0;
  assert(written && disk.Blocks() == 12);
  std::string day;
  uint64_t total = 0;
  std::ifstream(options.root / "write-ledger") >> day >> total;
  assert(day == "2026-12-30" && total == disk.DayWritten() && total == disk.Stats().written_bytes);
  // One sync of the ledger fails while a group waits for it. The others of its group charge again, one at a time: at the
  // same time they would wait for one lock until the limit. The next update also takes the bytes of the caller that failed.
  options = Options('u', "ledger-slow-fault");
  options.io_threads = 8;
  options.today = [] { return std::string("2026-12-30"); };
  Disk faulty(options);
  sync_delay_ms = 60;
  ledger_sync_fault = 2;
  const bool again = Spill(faulty, s).empty() && faulty.Drain(kDrainS);
  sync_delay_ms = 0;
  assert(again && faulty.Blocks() == 12 && ledger_sync_fault == 0);
  total = 0;
  std::ifstream(options.root / "write-ledger") >> day >> total;
  assert(faulty.DayWritten() == disk.DayWritten() && total == faulty.DayWritten());
}

// Bytes that a failed update left out of the shared ledger reach it with the next update or at the stop, and the day count
// has them together with the bytes of another engine. A new day drops them.
void LedgerKeepsFailedBytes() {
  std::atomic<bool> next_day = false;
  auto options = Options('u', "ledger-owed");
  options.today = [&] { return std::string(next_day ? "2026-12-31" : "2026-12-30"); };
  const auto line = [&] {
    std::string day;
    uint64_t total = 0;
    std::ifstream(options.root / "write-ledger") >> day >> total;
    return std::pair(day, total);
  };
  constexpr uint64_t kOther = 1000;
  uint64_t written = 0;
  {
    Disk disk(options);
    { std::ofstream(options.root / "write-ledger") << "2026-12-30 " << kOther << "\n"; }
    ledger_sync_fault = 1;
    SpillOk(disk, Make(Tokens(10), 0, 57));  // one state file, whose charge fails
    written = disk.Stats().written_bytes;
    assert(ledger_sync_fault == 0 && written && line().second == kOther && disk.DayWritten() == kOther + written);
    SpillOk(disk, Make(Tokens(10, 1), 0, 58));  // its charge takes the bytes of the first one too
    written = disk.Stats().written_bytes;
    assert(line().second == kOther + written && disk.DayWritten() == kOther + written);
    ledger_sync_fault = 1;
    SpillOk(disk, Make(Tokens(10, 2), 0, 59));
    written = disk.Stats().written_bytes;
    assert(ledger_sync_fault == 0 && line().second < kOther + written);
  }
  assert(line() == std::pair(std::string("2026-12-30"), kOther + written));  // the stop charged the last one
  Disk disk(options);
  assert(disk.DayWritten() == kOther + written);
  ledger_sync_fault = 1;
  SpillOk(disk, Make(Tokens(10, 3), 0, 60));
  next_day = true;
  const uint64_t before = disk.Stats().written_bytes;
  SpillOk(disk, Make(Tokens(10, 4), 0, 61));
  const uint64_t today = disk.Stats().written_bytes - before;
  assert(line() == std::pair(std::string("2026-12-31"), today) && disk.DayWritten() == today);
}

// Another engine has the ledger while this one stops. The last try waits for it, as each charge does.
void StopWaitsForLedger() {
  auto options = Options('u', "ledger-busy-stop");
  options.today = [] { return std::string("2026-12-30"); };
  crucible::StateFd ledger;
  {
    Disk disk(options);
    ledger = crucible::StateFd(::open((options.root / "write-ledger").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
    assert(ledger.Valid() && ::flock(ledger.Get(), LOCK_EX | LOCK_NB) == 0);
    SpillOk(disk, Make(Tokens(10), 0, 64));  // the update gives up
    assert(disk.Entries() == 1 && fs::file_size(options.root / "write-ledger") == 0);
    on_busy_lock = [&] { ledger = crucible::StateFd(); };  // free after the first try of the stop
  }
  assert(!on_busy_lock);
  Disk disk(options);
  assert(disk.Entries() == 1 && disk.DayWritten() == DiskBytes(disk.Directory()));
}

// Midnight between the start of an update and its lock: another engine opens the new day in the ledger first, and its bytes
// stay. The test puts midnight after each reading of the day in turn.
void LedgerKeepsNewDay() {
  constexpr uint64_t kOther = 1000;
  int readings = 1;
  for (int midnight = 1; midnight <= readings; ++midnight) {
    auto options = Options('u', "ledger-midnight-" + std::to_string(midnight));
    std::atomic<int> reading = -1000;  // counts from the charge on
    std::atomic<bool> next_day = false, other_charged = false;
    const auto line = [&] {
      std::string day;
      uint64_t total = 0;
      std::ifstream(options.root / "write-ledger") >> day >> total;
      return std::pair(day, total);
    };
    // As another engine: under the lock of the ledger, or later when an update of this engine holds it.
    const auto other = [&] {
      crucible::StateFd ledger(::open((options.root / "write-ledger").c_str(), O_RDWR | O_CLOEXEC));
      if (other_charged || !ledger.Valid() || ::flock(ledger.Get(), LOCK_EX | LOCK_NB) != 0) return;
      const auto [day, total] = line();
      const fs::path staging = options.root / "write-ledger.other";
      std::ofstream(staging) << "2026-12-31 " << kOther + (day == "2026-12-31" ? total : 0) << "\n";
      fs::rename(staging, options.root / "write-ledger");
      other_charged = true;
    };
    options.today = [&] {
      const std::string day = next_day ? "2026-12-31" : "2026-12-30";
      if (++reading == midnight) next_day = true, other();
      return day;
    };
    Disk disk(options);
    SpillOk(disk, Make(Tokens(10), 0, 62));
    const uint64_t before = disk.Stats().written_bytes;
    reading = 0;
    SpillOk(disk, Make(Tokens(10, 1), 0, 63));
    readings = std::max(readings, reading.load());
    const uint64_t written = disk.Stats().written_bytes - before;
    other();
    assert(next_day && other_charged && line().first == "2026-12-31");
    assert(line().second == kOther || line().second == kOther + written);
  }
  assert(readings >= 4);
}

// The queue-time daily check subtracts the full blocks of the longest state on disk that the new state extends
// with a budget below B's whole size, B still queues and writes.
void QueueEstimate() {
  const auto ids = Tokens(4 * kRows);
  const auto a = Make(Prefix(ids, 3 * kRows + 1), 0, 52), b = Make(ids, 0, 53);
  auto options = Options('v', "estimate");
  options.today = [] { return std::string("2026-10-17"); };
  Disk probe(Options('v', "estimate-probe"));
  SpillOk(probe, a);
  options.write_per_day = probe.DayWritten() + b->bytes.size();
  Disk disk(options);
  SpillOk(disk, a);
  assert(disk.DayWritten() == probe.DayWritten());
  assert(Spill(disk, b).empty() && disk.Drain(kDrainS) && disk.Present(b->hist, Policy(), false));
  // Without A on disk the whole size counts: an unrelated state of B's size is refused.
  assert(Spill(disk, Make(Tokens(4 * kRows, 300), 0, 54)) == "daily");
}

// The block writers of one spill charge the ledger at the same time: the day count is the ledger line, and the bytes on
// disk. The first charge waits after its ledger line until the others are done; a count that adds each file to the
// count of a later ledger line would show more than the files (flaky under load, Oct 29).
void ChargeOrder() {
  const auto s = Make(Tokens(6 * kRows + 3), 2 * kRows + 1, 55);
  auto options = Options('w', "charge-order");
  options.io_threads = 6;
  std::atomic<int> charges = 0;
  options.after_ledger = [&] {
    if (charges.fetch_add(1) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(400));
  };
  Disk disk(options);
  SpillOk(disk, s);
  assert(charges.load() >= 4);
  assert(disk.DayWritten() == DiskBytes(disk.Directory()) && disk.Stats().written_bytes == disk.DayWritten());
  fs::remove_all(Root() / ".cache" / "charge-order");
}

// After spills, reads, evictions, damage and a stop, the directory holds only the names that train 22 removes.
void OnlyTrain22NamesStay() {
  for (const auto& item : fs::recursive_directory_iterator(Root() / ".cache"))
    if (item.is_directory() && item.path().filename().string().size() == 50) OnlyTrain22Names(item.path());
}

// No token, no key byte and no tenant byte in any line: fixed words and numbers only.
void LogsHoldNoTokens() {
  const std::regex safe(R"(state_disk [a-z_]+( [a-z_]+=[a-z0-9_.\-]+)*)");
  std::lock_guard lock(logs.mutex);
  assert(logs.lines.size() > 50);
  for (const auto& line : logs.lines) {
    if (!std::regex_match(line, safe)) std::printf("bad log line: %s\n", line.c_str());
    assert(std::regex_match(line, safe));
  }
}

// TenantNotInLogs (W1, design section 9.4): a tenant's spill, read and restore write no tenant byte to a log
// line or a file name, in hex (either case) or raw. Runs before LogsHoldNoTokens checks the pattern of every line.
void TenantNotInLogs() {
  const StateTenant tenant = Tenant();
  std::string lower, upper, raw(tenant.begin(), tenant.end());
  for (const uint8_t byte : tenant) {
    char two[3];
    std::snprintf(two, sizeof(two), "%02x", byte);
    lower += two;
    std::snprintf(two, sizeof(two), "%02X", byte);
    upper += two;
  }
  const auto s = Make(Tokens(2 * kRows + 1, 5), kRows, 31);
  fs::path dir;
  {
    Disk disk(Options('t', "tenant-logs"));
    dir = disk.Directory();
    SpillOk(disk, s, false, tenant);
    Restores(disk, *s, tenant);
  }
  Disk disk(Options('t', "tenant-logs"));  // the start's index lines too
  assert(disk.Entries() == 1);
  std::vector<std::string> names;
  for (const auto& item : fs::recursive_directory_iterator(Root())) names.push_back(item.path().string());
  std::lock_guard lock(logs.mutex);
  for (const auto& texts : {std::cref(logs.lines), std::cref(names)})
    for (const auto& text : texts.get())
      for (const auto& form : {lower, upper, raw, lower.substr(0, 16), upper.substr(0, 16)})
        assert(text.find(form) == std::string::npos);
}

// Bench, not a gate: Rebuild time and the longest lock wait of a lookup with many states (IndexScale). The states
// share one block, so the files stay small; the keys have the real length.
void IndexScale() {
  const size_t states = std::getenv("STATE_BLOCKS_SCALE") ? 1000 : 100, tokens = 100000;
  auto options = Options('w', "scale");
  options.max_states = 2 * states;
  options.min_tokens = 1;
  options.block_rows = 0;  // the bench measures the index, not the blocks
  const auto start = std::chrono::steady_clock::now();
  {
    Disk disk(options);
    for (size_t k = 0; k < states; ++k) {
      auto s = std::make_shared<TestSnapshot>();
      s->hist = Tokens(tokens, int(k));
      s->resume.length = tokens;
      s->bytes = SnapshotBytes(4096);
      assert(disk.Spill(s->hist, Policy(), false, false, false, s, *s).empty());
      if (k % 32 == 31) assert(disk.Drain(kDrainS));
    }
    assert(disk.Drain(kDrainS) && disk.Entries() == states);
  }
  const double write_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  Disk disk(options);
  assert(disk.Entries() == states);
  const auto line = Find("state_disk start");
  const auto key = Tokens(tokens, 3);
  double worst = 0;
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    disk.Best(key, Policy(), false, Any);
    worst = std::max(worst, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::printf("index scale: %zu states of %zu tokens, write %.1f s, %s, worst Best %.2f ms\n", states, tokens, write_s,
              line.substr(line.find("rebuild_ms")).substr(0, 24).c_str(), worst);
  fs::remove_all(options.root);
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "DerivedSupersessionKeepsBaseFirst") {
    DerivedSupersessionKeepsBaseFirst();
    fs::remove_all(Root().parent_path());
    std::puts("DerivedSupersessionKeepsBaseFirst passed");
    return 0;
  }
  GeneratedHeaders();
  MissingResumeSection();
  PlanCover();
  PlanSpansMatchSave();
  PlanWholeOnMismatch();
  PlanEachKvLayout();
  Sha256Paths();
  Sha256NullptrZeroAndConcurrentUseExtensions();
  ComposedDigestEqualsFlat();
  ChecksumStreams();
  ChargeGroupCountsOnce();
  BadCoverRefused();
  BlocksRoundTrip();
  BlocksEqualWholeFile();
  BlocksShared();
  SameKeyOtherBytes();
  PolicyFieldCount();
  TenantsNeverShareDisk();
  LocalTenantFilesUnchanged();
  RefsAndEviction();
  CrashOrphanBlocks();
  CrashMissingBlock();
  CrashTornFiles();
  RebuildThreadsSameResult();
  ForeignBlockHeader();
  DamagedBlockAtRead();
  ReadPinsBlocks();
  WriteDigestChecked();
  LazyRowsChangeAfterHash();
  LazySpillRoundTrip();
  LazySourceLost();
  LazySourceLostInPass1();
  LazyLostLeavesQueue();
  LazyChangedRowsRefused();
  BadBlockWhileShared();
  DuplicateBlockInState();
  PruneBranch();
  LadderKeepsBands();
  LadderOff();
  LadderEvictOrder();
  LadderDefaultOff();
  LadderRestart();
  DerivedSharesBase();
  DerivedRefusals();
  DerivedSupersessionKeepsBaseFirst();
  StateFileLimit();
  StopFinishesState();
  FaultLeavesNoBlock();
  LedgerPerBlock();
  LedgerWithSlowSyncs();
  LedgerKeepsFailedBytes();
  StopWaitsForLedger();
  LedgerKeepsNewDay();
  QueueEstimate();
  ChargeOrder();
  OnlyTrain22NamesStay();
  TenantNotInLogs();
  LogsHoldNoTokens();
  IndexScale();
  fs::remove_all(Root().parent_path());
  std::puts("state_blocks_test passed");
}
